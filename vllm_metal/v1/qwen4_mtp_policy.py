# SPDX-License-Identifier: Apache-2.0
"""Cost-based greedy Qwen4 MTP policy, local to a stable decode batch."""

from array import array
from collections import deque
from statistics import median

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
    """Compare committed tokens per second, including ordinary decode.

    Measure between successive target completions so the cost of the previous
    draft, rollback and scheduler handoff is counted once. Ignore transitions
    and clipped widths. Periodically remeasure to allow recovery after a park.
    """

    def __init__(
        self, *, adaptive: bool = True, depth_limit: int | None = None
    ) -> None:
        self.verification: VerificationBudget | None = None
        self.depth_limit = depth_limit
        self.adaptive = adaptive
        self.histories: dict[str, SuffixHistory] = {}
        self.batch: tuple[str, ...] = ()
        self.depth = 0
        self.last = 0.0
        self.previous: int | None = None
        self.costs: dict[int, deque[tuple[float, int]]] = {}
        self.remaining = 0
        self.copying = False

    def interrupt(self, keep: tuple[str, ...] = ()) -> None:
        # A changed batch invalidates timing and copy progress. Keep the
        # append-only prompt index of requests still owned by this batch.
        self.histories = {
            rid: history for rid, history in self.histories.items() if rid in keep
        }
        for history in self.histories.values():
            history.reset_progress()
        if self.verification is not None:
            self.verification.reset()
        self.batch = ()
        self.previous = None
        self.copying = False

    def choose(
        self,
        ids: tuple[str, ...],
        limit: int,
        widths: tuple[int, ...],
        emitted: int,
        now: float,
    ) -> int:
        if self.depth_limit is not None:
            limit = min(limit, self.depth_limit)
        if not self.adaptive or self.verification is not None:
            # Keep the configured recursive depth for every lookup miss.
            if ids != self.batch:
                self.interrupt(ids)
                self.batch = ids
            self.copying = False
            self.depth = limit
            return limit

        # Deeper recurrent heads add serial work. Longer proposals use the
        # context lookup, which needs no additional head passes.
        cap = min(2, limit)
        if self.batch != ids or len(self.costs) != cap + 1:
            self.interrupt(ids)
            self.batch = ids
            self.costs = {i: deque(maxlen=12) for i in range(cap + 1)}
            self.depth = 0
            self.remaining = 0
        complete = all(width == self.depth for width in widths)
        if self.copying:
            self.copying = False
            complete = False
        if complete and self.previous == self.depth and now > self.last:
            self.costs[self.depth].append((now - self.last, emitted))
            if self.remaining:
                self.remaining -= 1
                if not self.remaining and self.depth == 0:
                    # Ordinary decoding has no acceptance observations. Refresh
                    # its nearest alternative without discarding all timings.
                    if 1 in self.costs:
                        self.costs[1].clear()
        self.previous = self.depth if complete else None
        self.last = now
        if not self.remaining:
            for k, samples in self.costs.items():
                if len(samples) < 6:
                    self.depth = k
                    break
            else:
                self.depth = max(self.costs, key=self._rate)
                # At positive depth the moving window already tracks changing
                # acceptance and cost. No need to re-run every losing depth.
                self.remaining = 64 if self.depth == 0 else 12
        return self.depth

    def _rate(self, k: int) -> float:
        observations = self.costs[k]
        return (sum(n for _, n in observations) / len(observations)) / median(
            t for t, _ in observations
        )


_TRIAL_STEPS = 5


class VerificationBudget:
    """Use observed step costs and conditional acceptance within one decode batch."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.batch: tuple[str, ...] = ()
        self.sources: tuple[str, ...] = ()
        self.last: tuple[int, ...] = ()
        self.start = 0.0
        self.stats: dict[tuple[str, str, int], tuple[int, int]] = {}
        self.costs: dict[tuple[int, ...], deque[float]] = {}
        self.parked_steps = 0
        self.streak = 0
        self.alternative: tuple[int, ...] | None = None

    def _observe(
        self, widths: tuple[int, ...], emitted: tuple[int, ...], now: float
    ) -> None:
        if not self.last or len(widths) != len(self.last):
            return
        if widths == self.last and now > self.start:
            self.costs.setdefault(widths, deque(maxlen=12)).append(now - self.start)
        for rid, source, scheduled, proposed, count in zip(
            self.batch, self.sources, widths, self.last, emitted, strict=True
        ):
            if not count or scheduled > proposed:
                continue
            # A verifier observes accepted slots and at most one rejection.
            for position in range(min(scheduled, count)):
                key = (rid, source, position)
                ok, n = self.stats.get(key, (0, 0))
                self.stats[key] = (ok + int(position < count - 1), n + 1)

    def _rank(self, limits: tuple[int, ...]) -> list[tuple[float, int, int]]:
        slots = []
        for i, (rid, source, limit) in enumerate(
            zip(self.batch, self.sources, limits, strict=True)
        ):
            survival = 1.0
            for position in range(limit):
                ok, n = self.stats.get((rid, source, position), (0, 0))
                survival *= (ok + 1) / (n + 2)
                slots.append((survival, position, i))
        slots.sort(key=lambda item: (-item[0], item[1], item[2]))
        return slots

    def plan(
        self,
        ids: tuple[str, ...],
        sources: tuple[str, ...],
        limits: tuple[int, ...],
        widths: tuple[int, ...],
        emitted: tuple[int, ...],
        now: float,
    ) -> tuple[int, ...]:
        if ids != self.batch:
            self.reset()
            self.batch = ids
        self._observe(widths, emitted, now)
        if sources != self.sources:
            self.costs.clear()
            self.streak = self.parked_steps = 0
            self.alternative = None
            self.sources = sources
        self.start = now
        copies = any(src != "mtp" for src in sources)
        single = (1,) * len(ids)
        ordinary = (0,) * len(ids)
        full = tuple(
            min(k, 1) if copies and src == "mtp" else k
            for src, k in zip(sources, limits, strict=True)
        )
        if not all(limits):
            self.last = ()
            return tuple(
                min(k, 1) if src == "mtp" else k
                for k, src in zip(full, sources, strict=True)
            )
        if copies:
            # Avoid interrupting a proven copy stream for calibration.
            for rid, src in zip(ids, sources, strict=True):
                ok, n = self.stats.get((rid, src, 0), (0, 0))
                if src != "mtp" and n > ok:
                    break
            else:
                self.last = full
                return full
            probes = (full, single)
        else:
            # A single speculative row can overlap the target. Only spend
            # steps measuring a competing depth after sustained evidence.
            if self.alternative is None and widths == single:
                if all(count == 2 for count in emitted):
                    self.streak = max(self.streak, 0) + 1
                elif all(count == 1 for count in emitted):
                    self.streak = min(self.streak, 0) - 1
                else:
                    self.streak = 0
                if abs(self.streak) >= _TRIAL_STEPS:
                    # A run alone is common in long free-form responses.
                    # With the same smoothing as _rank, require another
                    # run to be more likely than not on each request.
                    deepen = self.streak > 0
                    for rid in ids:
                        hits, trials = self.stats.get((rid, "mtp", 0), (0, 0))
                        good = hits if deepen else trials - hits
                        # The recent run selected this trial. Exclude it
                        # from the evidence used to validate the selection.
                        if good < _TRIAL_STEPS:
                            break
                        prior = (good - _TRIAL_STEPS + 1) / (trials - _TRIAL_STEPS + 2)
                        if prior**_TRIAL_STEPS < 0.5:
                            break
                    else:
                        if not deepen:
                            self.alternative = ordinary
                        elif full != single:
                            self.alternative = full
            if self.alternative is None or any(
                j > k for j, k in zip(self.alternative, full, strict=True)
            ):
                self.last = single
                return single
            probes = (single, self.alternative)
            full = single if self.alternative == ordinary else self.alternative
        for sample in probes:
            if len(self.costs.get(sample, ())) < 3:
                self.last = sample
                return sample
        selected = self._choose_by_rate(full, probes)
        self.parked_steps = self.parked_steps + 1 if selected == ordinary else 0
        if self.parked_steps == 64:
            self.costs[single].clear()
            self.parked_steps = 0
            selected = single
        self.last = selected
        return selected

    def _choose_by_rate(self, full, probes) -> tuple[int, ...]:
        # The best B positions always form contiguous prefixes. Use measured
        # endpoints to price intermediate shapes; remeasure the winner.
        ranking = self._rank(full)
        measured = {s: median(self.costs[s]) for s in probes}
        costs = {sum(s): t for s, t in measured.items()}
        totals = sorted(costs)

        # A packed matrix and a ragged batch of the same total length can
        # dispatch different kernels. Price measured shapes before estimating
        # any unseen ones. Preserve the identity of each row and source.
        def rate(shape):
            gain = sum(p for p, j, i in ranking if j < shape[i])
            return (len(full) + gain) / measured[shape]

        best_rate, selected = max(
            ((rate(s), s) for s in probes), key=lambda item: item[0]
        )
        candidate = [0] * len(full)
        expected = float(len(full))
        for count in range(len(ranking) + 1):
            if count:
                probability, _, row = ranking[count - 1]
                expected += probability
                candidate[row] += 1
            if count < totals[0]:
                continue
            shape = tuple(candidate)
            samples = self.costs.get(shape)
            if samples and len(samples) >= 3:
                cost = median(samples)
            else:
                lo, hi = totals[0], totals[-1]
                cost = costs[lo]
                if hi > lo:
                    cost += (costs[hi] - cost) * (count - lo) / (hi - lo)
            if expected / cost > best_rate:
                best_rate = expected / cost
                selected = shape
        return selected
