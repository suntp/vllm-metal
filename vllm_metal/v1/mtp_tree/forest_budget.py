# SPDX-License-Identifier: Apache-2.0
"""Price DFlash2 verification widths and calibrate candidate acceptance."""

from collections import deque
from functools import lru_cache
from itertools import accumulate
from math import ceil, sqrt
from statistics import median
from time import perf_counter

import numpy as np

from vllm_metal.attention.impls.qwen4_verify import Q8_FRAGMENT_ROWS, Q8_TILE_ROWS

from .cost import Budget
from .step_costs import HistoryCost, complete_curve, probe_widths, row_intervals


class ForestBudget(Budget):
    _PROBE_SAMPLES = 4

    def __init__(self, signature, *, cores=None, tf32=True, adaptive=False):
        super().__init__(signature)
        self.adaptive = adaptive and cores is not None
        self.cores = cores
        self.tf32 = tf32
        self._offer = None
        self._bound = set()
        self.context_cost = HistoryCost()
        self.history_work = 0
        self._priced_shapes = set()
        self.route_choices = {}
        self.histories = {}
        self._greedy_requests = frozenset()
        self.seeded = False
        self._reset_feedback()

    def _reset_feedback(self):
        """Discard outcome-dependent calibration, keeping device timing data."""
        self.pending = None
        self.last = {}
        self._offer = None
        self._primed = {}
        self.bias = []
        self.slope = 1.0
        self.labels = deque(maxlen=4096)
        self.cycles = 0
        self.lookup = ()
        self.copy_hits = self.copy_trials = 0

    def begin_sampling(self, reqs):
        # Seeded verification must not inherit timing or acceptance feedback.
        seeded = all(state.sampling_params.seed is not None for _, state in reqs)
        if seeded != self.seeded:
            self._reset_feedback()
            self.seeded = seeded

    def begin_greedy(self, reqs):
        # A fit belongs to one active cohort, independent of lane order.
        members = frozenset(rid for rid, _ in reqs)
        if members != self._greedy_requests or not members.issubset(self.histories):
            self._reset_feedback()
            self._greedy_requests = members

    @property
    def concurrent_greedy(self) -> bool:
        return len(self._greedy_requests) > 1

    @property
    def copy_probability(self):
        return (self.copy_hits + 1) / (self.copy_trials + 2)

    def _bind_plan(self, bucket, rows):
        if self.cores is None or bucket in self._bound:
            return
        from dataclasses import astuple

        from vllm_metal.attention.impls.qwen4_verify import (
            MIN_MATRIX_ROWS,
            verification_plan,
        )

        # Resolve the same plan object that the target will consume.
        # No live tensors, addresses or probability samples are saved.
        shape = (
            list(astuple(verification_plan(rows, self.cores, self.tf32)))
            if rows >= MIN_MATRIX_ROWS
            else [rows]
        )
        if self.adaptive and rows >= MIN_MATRIX_ROWS:
            shape.append(self.route_choices.get(shape[1], "direct"))
        if self.plan_keys.get(bucket) != shape:
            self._discard(bucket)
        elif bucket in self.prior:
            self.stats["restored_plans"] += 1
        self.plan_keys[bucket] = shape
        self._bound.add(bucket)

    def _prices(self, key, lanes, capacity, preferred, stochastic):
        # A timed probe can switch projection kernels and change greedy
        # rounding. A single stream retains its complete copy window.
        greedy = self._greedy_requests and not stochastic
        if not self.seeded and greedy and self.concurrent_greedy:
            return _greedy_costs(lanes, capacity, self.cores, self.tf32)
        clipped = capacity < preferred and (not capacity or not self.adaptive)
        if self.seeded or greedy or clipped:
            # Even a clipped step can contribute a timing on disk.
            self._bind_plan(f"{key}/{capacity}", lanes + capacity)
            return capacity
        preferred = min(preferred, capacity)
        times = {}
        revisit = None
        if not self.adaptive:
            # Preserve the original neighborhood when expanded pricing is off.
            intervals = ()
            widths = _price_widths(lanes, capacity, preferred)
        else:
            intervals = row_intervals(lanes, capacity, self.cores, self.tf32)
            widths = probe_widths(intervals, preferred)
        for n in widths:
            bucket = f"{key}/{n}"
            self._bind_plan(bucket, lanes + n)
            samples = self.samples[bucket]
            # A live check at the reference width validates the saved curve
            # only for the same batch and context bucket.
            if key in self._priced_shapes and not samples and bucket in self.prior:
                times[n] = self.prior[bucket]
                continue
            # Greedy compares all widths together. Give the next width
            # its turn after a full probe interval, then finish collecting
            # timings before comparing rates. Sampled bids are incremental
            # and need the preferred prefix calibrated first.
            if (
                not stochastic
                and len(samples) < self._PROBE_SAMPLES <= self.stats["rounds/" + bucket]
            ):
                if revisit is None:
                    revisit = n
                continue
            if len(samples) < 3:
                return n
            if bucket in self.prior and bucket not in self.validated:
                # Require actual submissions at this width. A matching file
                # alone cannot qualify a new runtime or a drifting device.
                live = median(t for t, _ in samples)
                gpu = [g for _, g in samples if g > 0]
                saved_gpu = self.prior.get("gpu/" + bucket)
                if abs(live / self.prior[bucket] - 1) >= 0.2 or (
                    gpu and saved_gpu and abs(median(gpu) / saved_gpu - 1) >= 0.2
                ):
                    for saved in tuple(self.prior):
                        if saved.startswith(key + "/"):
                            self._discard(saved)
                    self._priced_shapes.discard(key)
                    self.stats["stale_plans"] += 1
                else:
                    self.validated.add(bucket)
                    if self.adaptive:
                        self._priced_shapes.add(key)
                    self.stats["validated_plans"] += 1
            if len(samples) < self._PROBE_SAMPLES and bucket not in self.validated:
                return n
            times[n] = self.price(bucket)
        if revisit is not None:
            return revisit
        if intervals:
            for n in range(1, capacity + 1):
                if n not in times:
                    bucket = f"{key}/{n}"
                    if len(self.samples.get(bucket, ())) >= self._PROBE_SAMPLES:
                        times[n] = self.price(bucket)
                    elif key in self._priced_shapes and bucket in self.prior:
                        self._bind_plan(bucket, lanes + n)
                        if bucket in self.prior:
                            times[n] = self.prior[bucket]
            return complete_curve(intervals, times, lanes)
        return times

    def _discard(self, bucket):
        self.prior.pop(bucket, None)
        self.prior.pop("gpu/" + bucket, None)
        self.validated.discard(bucket)

    def prepare_prices(self, position, caps, preferred, *, stochastic):
        """Price the next target while the draft network is still executing."""
        key = f"forest/{len(caps)}/{position.bit_length()}"
        capacity = sum(caps)
        self._offer = (
            key,
            capacity,
            preferred,
            stochastic,
            self._prices(key, len(caps), capacity, preferred, stochastic),
        )

    def choose_rows(self, key, masses, caps, preferred, stochastic, *, contexts=()):
        """Price competing execution widths at the current lane count.

        Include the previous full projection fragment if it can serve
        the batch. A sampled node cannot influence its own admission.
        """
        lanes = len(masses)
        capacity = sum(caps)
        offered, self._offer = self._offer, None
        if offered is not None and offered[:4] == (
            key,
            capacity,
            preferred,
            stochastic,
        ):
            times = offered[4]
        else:
            # Scheduler clipping, a discarded handoff or a changed budget.
            times = self._prices(key, lanes, capacity, preferred, stochastic)
        if isinstance(times, int):
            return times
        # Equal bids use the same stable lane order as allocate_nodes.
        bids = sorted(
            (
                (-score, lane)
                for lane, (row, cap) in enumerate(zip(masses, caps, strict=True))
                for score in row[:cap]
            )
        )
        best = [-score for score, _ in bids]
        gains = list(accumulate(best, initial=0))
        if (
            self.adaptive
            and not self._greedy_requests
            and contexts
            and self.context_cost.xx
        ):
            if stochastic:
                # Do not use lane assignments of uncommitted descendants.
                mean = sum(contexts) / lanes
                work = [mean * (lanes + n) for n in range(capacity + 1)]
            else:
                work = list(
                    accumulate(
                        (contexts[lane] for _, lane in bids), initial=sum(contexts)
                    )
                )
            measured = {
                n: self.context_cost.adjust(f"{key}/{n}", t, work[n])
                for n, t in times.items()
                if len(self.samples.get(f"{key}/{n}", ())) >= self._PROBE_SAMPLES
                or f"{key}/{n}" in self.prior
            }
            if self.cores is not None and measured:
                times = complete_curve(
                    row_intervals(lanes, capacity, self.cores, self.tf32),
                    measured,
                    lanes,
                )

        def rate(n):
            return (lanes + gains[n] / 1.0e7) / times[n]

        if not stochastic:
            return max(times, key=rate)

        # The sampled child's descendants cannot fund its own admission.
        # Use only the next bid to bound a jump over a tile boundary.
        # A cheaper wider launch dominates a costlier narrow one even
        # with zero extra accepts. This filter uses timings alone.
        floor = float("inf")
        useful = []
        for n in sorted(times, reverse=True):
            if not self.adaptive or times[n] <= floor:
                floor = times[n]
                useful.append(n)
        ordered = useful[::-1]
        chosen = ordered[0]
        for width in ordered[1:]:
            extra = (width - chosen) * best[chosen]
            optimistic = lanes + (gains[chosen] + extra) / 1.0e7
            if optimistic / times[width] <= rate(chosen):
                break
            chosen = width
        return chosen

    def refit(self):
        """One damped Newton step on uncensored bids from the rolling window.

        The sibling cap makes the likelihood locally flat once a prediction
        exceeds the remaining parent probability. A unit ridge shrinks sparse
        depths toward identity. The Hessian is diagonal except for the shared
        slope, so its Schur complement avoids a dense matrix solve.
        """
        if not self.labels:
            return
        depth, packed, hit = np.asarray(self.labels, dtype=np.int64).T
        raw = np.clip((packed & 65535) / 65535, 1.0e-6, 1.0 - 1.0e-6)
        cap = (packed >> 16) / 32767
        feature = np.log(raw) - np.log1p(-raw)
        bias = np.asarray(self.bias)
        z = self.slope * feature + bias[depth]
        prob = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        active = prob <= cap
        residual = (hit - prob) * active
        variance = prob * (1 - prob) * active

        def group(values):
            return np.bincount(depth, weights=values, minlength=len(bias))

        gradient = group(residual) - bias
        diagonal = group(variance) + 1.0
        cross = group(variance * feature)
        g = (residual * feature).sum() + 1.0 - self.slope
        h = (variance * feature**2).sum() + 1.0
        delta = (g - (cross * gradient / diagonal).sum()) / (
            h - (cross**2 / diagonal).sum()
        )
        delta = max(-self.slope, delta)
        step = (gradient - delta * cross) / diagonal
        # Limit extrapolation when a new depth first appears.
        fraction = 1.0 / (1.0 + max(abs(delta), float(np.abs(step).max())))
        self.slope += float(fraction * delta)
        self.bias = (bias + fraction * step).tolist()

    def price(self, key):
        rows = self.samples[key]
        # A replay can bypass the input carrying the GPU timestamp. Price
        # all completed windows, just as in save() and startup validation.
        # Filtering to stamped windows can leave only the older slow path.
        t = median(elapsed for elapsed, _ in rows)
        if all(gpu > 0 for _, gpu in rows):
            t = median(gpu for _, gpu in rows) + max(
                0, median(elapsed - gpu for elapsed, gpu in rows)
            )
        prev = self.prior.get(key)
        if prev and key in self.validated:
            if abs(t / prev - 1) < 0.2:
                return (t * len(rows) + prev) / (len(rows) + 1)
            self._discard(key)
            self.stats["stale_plans"] += 1
        return t

    def observe(self, ctx, *, checking_prefix=False):
        pending, self.pending = self.pending, None
        if pending is None or self.seeded:
            return
        ids, key, widths, start, stamp = pending
        elapsed = perf_counter() - start
        if (
            ctx.prefill_reqs
            or tuple(rid for rid, _ in ctx.decode_reqs) != ids
            or tuple(len(seg.draft_token_ids) for seg in ctx.decode_segments) != widths
            or not all(ctx.decode_token_ids)
        ):
            self.stats["clipped"] += 1
            return
        gpu = stamp.seconds() if stamp is not None else 0.0
        primed = self._primed if self._greedy_requests else self.stats
        marker = "primed/" + key
        warming = primed.get(marker, 0) < 2
        if warming:
            primed[marker] = primed.get(marker, 0) + 1
            # Dynamic greedy widths may be rare. Their first target
            # decisions are valid labels even when the timing is cold.
            if not self.concurrent_greedy:
                return
        # Record the actual tokens and time, but never price recurring
        # work using the one-time capture or replay validation cost.
        if warming or checking_prefix:
            self.stats["unpriced/" + key] += 1
        else:
            self.samples[key].append((elapsed, gpu))
            if self.adaptive and not self._greedy_requests:
                self.context_cost.record(key, self.history_work, elapsed)
        self.stats["rounds/" + key] += 1
        self.stats["tokens/" + key] += sum(map(len, ctx.decode_token_ids))
        self.stats["gpu_us/" + key] += int(gpu * 1e6)
        self.stats["wall_us/" + key] += int(elapsed * 1e6)
        if self.lookup:
            for history, tokens in zip(self.lookup, ctx.decode_token_ids, strict=True):
                for predicted, actual in zip(history, tokens, strict=False):
                    self.copy_trials += 1
                    self.copy_hits += int(predicted == actual)
                    if predicted != actual:
                        break
            self.stats["lookup_trials"] = self.copy_trials
            self.stats["lookup_hits"] = self.copy_hits
        for i, (rid, tokens) in enumerate(zip(ids, ctx.decode_token_ids, strict=True)):
            if self.lookup and self.lookup[i]:
                # Merged edges include history-specific probabilities.
                continue
            row = self.last[rid]
            parent = 0
            for depth, token in enumerate(tokens):
                hit = None
                for j, (t, p, _, feature) in enumerate(row, 1):
                    if p == parent:
                        self.labels.append((depth, feature, int(t == token)))
                        if t == token:
                            hit = j
                # An unfunded match labels a sibling, but is not an
                # accepted edge and cannot expose another parent.
                if hit is None or hit > widths[i]:
                    break
                if hit != parent + 1:
                    self.stats["nonsequential_hit"] += 1
                parent = hit
        self.cycles += 1
        # Calibrate as the initial sample doubles. Thereafter amortize
        # the bounded fit across the same interval as steady generation.
        if self.cycles.bit_count() == 1 or self.cycles % 64 == 0:
            self.refit()
            self.stats["refits"] += 1


@lru_cache(maxsize=256)
def _greedy_costs(
    lanes: int, capacity: int, cores: int | None, tf32: bool
) -> dict[int, int]:
    """Estimate work in row units without consulting the runtime clock.

    Fixed work costs roughly two fragments. A new fragment adds about
    one tile of setup beyond the incremental row cost.
    """
    floor = min(capacity, max(lanes, Q8_TILE_ROWS - lanes))
    # At narrow widths fewer rows can mean more QSA partitions. Keep the
    # smallest width sharing the first full fragment's execution plan.
    first = Q8_FRAGMENT_ROWS - lanes
    if cores and floor < first <= capacity:
        floor = max(floor, row_intervals(lanes, first, cores, tf32)[-1][0])
    costs = {}
    for drafts in range(floor, capacity + 1):
        rows = lanes + drafts
        extra_fragments = (rows - 1) // Q8_FRAGMENT_ROWS
        costs[drafts] = 2 * Q8_FRAGMENT_ROWS + rows + extra_fragments * Q8_TILE_ROWS
    return costs


def _price_widths(lanes, capacity, preferred):
    widths = dict.fromkeys(
        (preferred, max(lanes, preferred - 1), min(capacity, preferred + 1))
    )
    rows = lanes + preferred
    boundary = rows - rows % Q8_FRAGMENT_ROWS - lanes
    if lanes <= boundary < preferred - 1:
        widths[boundary] = None
    return tuple(widths)


def candidate_budget(lanes, depth, adaptive=False):
    if not adaptive:
        return max(lanes * 2, ceil((depth + 1) * sqrt(lanes))) - lanes
    # This only centers the optional GPU quota and the first calibration
    # probe. The full proposal capacity remains available to StepCosts.
    complete = max(1, (2 * lanes + Q8_FRAGMENT_ROWS - 1) // Q8_FRAGMENT_ROWS)
    return min(lanes * depth, complete * Q8_FRAGMENT_ROWS - lanes)
