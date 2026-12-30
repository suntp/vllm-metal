# SPDX-License-Identifier: Apache-2.0
"""Cost-based Qwen4 MTP policy, local to a stable decode batch."""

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


def prompt_continuation(prompt: list[int], width: int) -> int:
    """Find a unique earlier copy of a long prompt tail and a disjoint continuation."""
    span = max(_MAX_MATCH, 2 * width)
    if len(prompt) < 2 * span + width:
        return 0
    tokens = array("I", prompt)
    size = tokens.itemsize
    data = tokens.tobytes()
    end = (len(prompt) - span) * size
    suffix = data[end:]
    first = data.find(suffix)
    if first % size or first + (span + width) * size > end:
        return 0
    if data.find(suffix, first + 1) != end:
        return 0
    return first // size + span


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
    """Share one depth decision between the scheduler, lookup and draft head."""

    def __init__(self, ceiling: int, *, scheduled: bool, per_row: bool) -> None:
        # A schedule controls recurrent work independently of the copy window.
        self.copy_limit = ceiling if scheduled else None
        self.verification = VerificationBudget() if per_row and not scheduled else None
        self.depth_limit = ceiling if scheduled else (2 if per_row else 1)
        self.histories: dict[str, SuffixHistory] = {}
        self.batch: tuple[str, ...] = ()
        self.depth = 0
        self.copying = False

    def interrupt(self, keep: tuple[str, ...] = ()) -> None:
        # Retain each live prompt index, but no uncommitted copy progress.
        self.histories = {rid: h for rid, h in self.histories.items() if rid in keep}
        for history in self.histories.values():
            history.reset_progress()
        if self.verification is not None:
            self.verification.reset()
        self.batch = ()
        self.copying = False

    def begin(self, ids: tuple[str, ...], limit: int) -> int:
        if ids != self.batch:
            self.interrupt(ids)
            self.batch = ids
        self.copying = False
        self.depth = min(limit, self.depth_limit)
        return self.depth


_TRIAL_STEPS = 5
_RATE_SAMPLES = 3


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
        self.streaks: dict[str, int] = {}
        self.committed: dict[tuple[int, ...], deque[int]] = {}
        self.alternative: tuple[int, ...] | None = None

    def _observe(
        self, widths: tuple[int, ...], emitted: tuple[int, ...], now: float
    ) -> None:
        if not self.last or len(widths) != len(self.last):
            return
        if widths == self.last and now > self.start:
            self.costs.setdefault(widths, deque(maxlen=12)).append(now - self.start)
            self.committed.setdefault(widths, deque(maxlen=12)).append(sum(emitted))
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

    def _trial(
        self, full: tuple[int, ...], emitted: tuple[int, ...]
    ) -> tuple[int, ...] | None:
        # Do not require independent requests to hit the same streak on
        # the same step. Keep peers at one while pricing a deeper draft.
        trial = []
        for rid, cap, count in zip(self.batch, full, emitted, strict=True):
            prev = self.streaks.get(rid, 0)
            run = max(prev, 0) + 1 if count == 2 else min(prev, 0) - 1
            self.streaks[rid] = run
            k = 1
            if abs(run) >= _TRIAL_STEPS:
                hits, n = self.stats.get((rid, "mtp", 0), (0, 0))
                good = hits if run > 0 else n - hits
                if good >= _TRIAL_STEPS:
                    # Exclude the triggering run from the estimate.
                    prior = (good - _TRIAL_STEPS + 1) / (n - _TRIAL_STEPS + 2)
                    if prior**_TRIAL_STEPS >= 0.5:
                        k = cap if run > 0 else 0
            trial.append(k)
        if not any(trial):
            return tuple(trial)
        if max(trial) > 1:
            return tuple(max(k, 1) for k in trial)
        return None

    def _mixed_limits(self, limits: tuple[int, ...]) -> tuple[int, ...]:
        # Reserve one ordinary proposal per live MTP peer. Share the
        # remaining first-window work across all live streams. A proven
        # copy can expand, a rejection bounds the next speculative tail.
        live = sum(k > 0 for k in limits)
        initial = max(1, sum(limits) // max(1, live))
        result = []
        for rid, source, cap in zip(self.batch, self.sources, limits, strict=True):
            if source == "mtp" or cap <= 1:
                result.append(cap)
                continue
            accepted = 0
            for j in range(cap):
                hits, attempts = self.stats.get((rid, source, j), (0, 0))
                if not attempts:
                    break
                if hits < attempts:
                    cap = min(cap, j + 1)
                    break
                accepted += 1
            result.append(min(cap, max(initial, 2 * accepted)))
        wide = tuple(result)
        compact = tuple(min(k, 1) for k in wide)
        if compact == wide:
            return compact
        # Price the initial window first. When the mean capacity only
        # supports one draft, short-lived matches can end before we switch
        # the batch to a more expensive layout. Keep long copies eager.
        need_compact = len(self.costs.get(compact, ())) < _RATE_SAMPLES
        if initial == 1 and need_compact:
            return compact
        if len(self.costs.get(wide, ())) < _RATE_SAMPLES:
            return wide
        if need_compact:
            return compact
        # A single slow compact step or unusually fast wide step should
        # not change the batch layout. Compare the least favorable rates
        # after removing one observation from each sampled window.
        if self._trimmed_rate(wide, lower=True) > self._trimmed_rate(
            compact, lower=False
        ):
            return wide
        return compact

    def _trimmed_rate(self, shape: tuple[int, ...], *, lower: bool) -> float:
        costs = self.costs[shape]
        counts = self.committed[shape]
        elapsed, tokens = sum(costs), sum(counts)
        rates = (
            (tokens - n) / (elapsed - dt)
            for n, dt in zip(counts, costs, strict=True)
            if elapsed > dt
        )
        return min(rates) if lower else max(rates)

    def _measured_rate(self, shape: tuple[int, ...]) -> float:
        return sum(self.committed[shape]) / sum(self.costs[shape])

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
            self.streaks.clear()
            self.committed.clear()
            self.parked_steps = 0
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
        if copies and "mtp" in sources:
            self.last = self._mixed_limits(full)
            return self.last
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
                self.alternative = self._trial(full, emitted)
            if self.alternative is None or any(
                j > k for j, k in zip(self.alternative, full, strict=True)
            ):
                self.last = single
                return single
            # Credit a deeper probe only for its additional slots. The
            # unchanged slots keep the measured yield of the same batch.
            probe = self.costs.get(self.alternative)
            base = self.committed.get(single)
            if probe and base and max(self.alternative) > 1:
                extra = sum(self.alternative) - len(single)
                optimistic = (sum(base) / len(base) + extra) / median(probe)
                if optimistic <= self._measured_rate(single):
                    self.last = single
                    return single
            probes = (single, self.alternative)
            full = single if self.alternative == ordinary else self.alternative
        for sample in probes:
            if len(self.costs.get(sample, ())) < _RATE_SAMPLES:
                self.last = sample
                return sample
        selected = self._choose_by_rate(full, probes)
        self.parked_steps = self.parked_steps + 1 if selected == ordinary else 0
        if self.parked_steps == 64:
            self.costs[single].clear()
            self.committed.pop(single, None)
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
        def rate(shape, expected, cost):
            counts = self.committed.get(shape)
            times = self.costs.get(shape, ())
            if len(times) >= _RATE_SAMPLES and counts and len(counts) == len(times):
                return self._measured_rate(shape)
            return expected / cost

        def endpoint(shape):
            gain = sum(p for p, j, i in ranking if j < shape[i])
            return rate(shape, len(full) + gain, measured[shape])

        selected = max(probes, key=endpoint)
        # Reassigning two single drafts to one recursive pair adds a
        # serial head pass at the same total row count. Compare measured
        # depth trials directly. Only copy slots have no recurrent cost.
        if all(src == "mtp" for src in self.sources):
            return selected
        best_rate = endpoint(selected)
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
            if shape in measured:
                continue
            samples = self.costs.get(shape)
            if samples and len(samples) >= _RATE_SAMPLES:
                cost = median(samples)
            else:
                lo, hi = totals[0], totals[-1]
                cost = costs[lo]
                if hi > lo:
                    cost += (costs[hi] - cost) * (count - lo) / (hi - lo)
            score = rate(shape, expected, cost)
            if score > best_rate:
                best_rate, selected = score, shape
        return selected
