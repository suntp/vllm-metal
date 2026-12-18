# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MTP suffix indexes and request-local copy state."""

from array import array
from collections import deque

_MATCH = 12
_MAX_MATCH = 2 * _MATCH


class OutputCorpus:
    """FIFO of opted-in completions with a newest-occurrence suffix index."""

    def __init__(self, capacity: int, *, max_requests: int | None = None) -> None:
        self.capacity = capacity
        self.max_requests = max_requests
        self._docs: deque[tuple[str, array]] = deque()
        self._index: dict[tuple[str, bytes], tuple[array, int]] = {}
        self._size = 0

    @staticmethod
    def reliable(hits: int, misses: int) -> bool:
        # Require one matching span of evidence and at least that many
        # first-position successes per failure on the producing request.
        return hits >= _MATCH * max(1, misses)

    def __bool__(self) -> bool:
        return bool(self._index)

    def clear(self) -> None:
        self._docs.clear()
        self._index.clear()
        self._size = 0

    @staticmethod
    def _entries(scope: str, tokens: array):
        for end in range(_MATCH, len(tokens) - 1):
            yield (scope, tokens[end - _MATCH : end].tobytes()), end

    def add(self, scope: str, output: list[int]) -> None:
        if min(self.capacity, len(output)) < _MATCH + 2 or self.max_requests == 0:
            return
        tokens = array("I", output[-self.capacity :])
        while self._size + len(tokens) > self.capacity or (
            self.max_requests is not None and len(self._docs) >= self.max_requests
        ):
            old_scope, old = self._docs.popleft()
            for key, end in self._entries(old_scope, old):
                entry = self._index.get(key)
                if entry is not None and entry[0] is old and entry[1] == end:
                    del self._index[key]
            self._size -= len(old)
        self._docs.append((scope, tokens))
        self._size += len(tokens)
        for key, end in self._entries(scope, tokens):
            self._index[key] = tokens, end

    def propose(self, scope: str, history: list[int], limit: int) -> list[int]:
        if limit < 2 or len(history) < _MATCH or not self._index:
            return []
        entry = self._index.get((scope, array("I", history[-_MATCH:]).tobytes()))
        if entry is None:
            return []
        doc, start = entry
        return doc[start : start + limit].tolist()


class SuffixHistory:
    """An incremental index of committed tokens, owned by one request."""

    def __init__(self) -> None:
        self.length = 0
        self.cursor = 0
        self.matched_length = 0
        self.quiet = 0
        self._startup_prompt = b""
        self.anchors: dict[tuple[int, ...], list[int]] = {}

    def reset_progress(self) -> None:
        # Positions still describe committed tokens for this request, but
        # the previous batch's copy decision no longer covers this step.
        self.cursor = self.matched_length = self.quiet = 0

    def startup_match(self, history: list[int], generated: int, limit: int) -> int:
        """Return an unambiguous prompt offset before the regular index hits."""
        if generated > _MATCH + 1:
            self._startup_prompt = b""
            return 0
        if self.quiet or generated < _MATCH // 2 or limit < _MATCH:
            return 0
        boundary = len(history) - generated
        if boundary < _MATCH:
            return 0
        # Only the startup window needs a shorter key. Avoid building a
        # second dense index, and check token alignment on the byte search.
        tail = array("I", history[-min(generated, _MATCH) :])
        size = tail.itemsize
        # The prompt is immutable during a request. Avoid rebuilding it
        # on each of the consecutive probes in the startup window.
        if len(self._startup_prompt) != boundary * size:
            self._startup_prompt = array("I", history[:boundary]).tobytes()
        data = self._startup_prompt
        suffix = tail.tobytes()
        for length in range(len(tail), _MATCH // 2 - 1, -1):
            needle = suffix[-length * size :]
            first = data.find(needle)
            if first < 0:
                continue
            if first % size or data.find(needle, first + 1) >= 0:
                return 0
            start = first // size + length
            return start if start + _MATCH <= boundary else 0
        return 0

    def _match(self, history: list[int]) -> int:
        # Exactly one of the nine four-token keys in any 12-token suffix
        # starts on a stride boundary at each previous occurrence.
        width = 4
        stride = _MATCH - width + 1
        n = len(history)
        lower = max(0, self.length - width + 1)
        for pos in range(lower + (-lower) % stride, n - width + 1, stride):
            key = tuple(history[pos : pos + width])
            self.anchors.setdefault(key, []).append(pos)
        suffix = history[-_MATCH:]
        best = (_MATCH - 1, 0)
        for i in range(stride):
            key = tuple(suffix[i : i + width])
            for pos in reversed(self.anchors.get(key, ())):
                end = pos - i + _MATCH
                if not _MATCH <= end <= n - _MATCH - 2:
                    continue
                if best[0] == _MAX_MATCH and end <= best[1]:
                    break
                if history[end - _MATCH : end] != suffix:
                    continue
                match = _MATCH
                while (
                    match < min(_MAX_MATCH, end)
                    and history[end - match - 1] == history[-match - 1]
                ):
                    match += 1
                best = max(best, (match, end))
        self.length = n
        return best[1]

    def propose(self, history: list[int], limit: int, emitted: int) -> list[int]:
        cursor, self.cursor = self.cursor, 0
        if len(history) < max(self.length, self.matched_length):
            self.matched_length = 0
            self.length = self.quiet = cursor = 0
            self.anchors.clear()
            self._startup_prompt = b""
        if cursor and emitted <= 1:
            self.quiet = 8
        if self.quiet:
            self.quiet -= 1
            return []
        if limit < 2 or len(history) < 2 * _MATCH + 2:
            return []
        stop = len(history) - _MATCH
        if cursor:
            cursor += len(history) - self.matched_length
        if (
            cursor
            and cursor + 2 <= stop
            and history[cursor - _MATCH : cursor] == history[-_MATCH:]
        ):
            start = cursor
        else:
            start = self._match(history)
            if not start:
                return []
        self.cursor = start
        self.matched_length = len(history)
        return history[start : min(start + limit, stop)]


class BatchDepth:
    """Keep a fixed recurrent depth while copies use their own limit."""

    def __init__(self, *, depth_limit: int) -> None:
        self.depth_limit = depth_limit
        self.histories: dict[str, SuffixHistory] = {}
        self.batch: tuple[str, ...] = ()
        self.depth = 0
        self.copying = False

    def interrupt(self, keep: tuple[str, ...] = ()) -> None:
        # A changed batch invalidates timing and copy progress. Keep the
        # append-only prompt index of requests still owned by this batch.
        self.histories = {
            rid: history for rid, history in self.histories.items() if rid in keep
        }
        for history in self.histories.values():
            history.reset_progress()
        self.batch = ()
        self.copying = False

    def choose(self, ids: tuple[str, ...], limit: int) -> int:
        if ids != self.batch:
            self.interrupt(ids)
            self.batch = ids
        self.copying = False
        self.depth = min(limit, self.depth_limit)
        return self.depth
