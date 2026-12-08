# SPDX-License-Identifier: Apache-2.0
"""Tune the next draft budget from completed decode steps."""

import logging
from collections import OrderedDict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

AUTO_K_SCHEDULER = "vllm_metal.v1.auto_k_scheduler.AutoKAsyncScheduler"

# Each arm gets one window in each order. Require a gain in both windows.
_STEPS_PER_WINDOW = 8
_MIN_STABLE_STEPS = 4
_MIN_THROUGHPUT_RATIO = 1.01
_MAX_SHAPES = 32


@dataclass
class _Trial:
    limits: tuple[int, ...]
    rates: list[float] = field(default_factory=list)
    elapsed: float = 0
    tokens: int = 0
    steps: int = 0

    @property
    def limit(self) -> int:
        return self.limits[len(self.rates)]

    def record(self, tokens: int, seconds: float) -> int | None:
        self.tokens += tokens
        self.elapsed += seconds
        self.steps += 1
        if self.steps < _STEPS_PER_WINDOW:
            return None
        self.rates.append(self.tokens / self.elapsed)
        self.tokens, self.elapsed, self.steps = 0, 0, 0
        if len(self.rates) < len(self.limits):
            return None

        middle = len(self.limits) // 2
        first, second = self.rates[:middle], self.rates[middle:][::-1]
        baseline = self.limits[0]
        baseline_drift = max(first[0], second[0]) / min(first[0], second[0])
        best_ratio = max(_MIN_THROUGHPUT_RATIO, baseline_drift)
        selected = baseline
        for k, left, right in zip(self.limits[:middle], first, second, strict=True):
            gain = min(left / first[0], right / second[0])
            if gain > best_ratio:
                selected, best_ratio = k, gain
        return selected


class AutoSpeculativeK:
    """Choose K per active batch size, KV length band, and scheduler budget.

    The current target pass verifies drafts from the previous step. Only time
    steps bracketed by proposals with the same K and request cohort. Short
    or changing cohorts can use the scheduler budget while tuning is pending.
    """

    def __init__(self) -> None:
        self._shapes: OrderedDict[tuple[int, int, int], _Trial | int] = OrderedDict()
        self._previous: tuple[tuple[int, int, int], tuple[str, ...]] | None = None
        self._previous_k = -1
        self._consecutive = 0
        self._measurement: tuple[tuple[int, int, int], _Trial] | None = None

    def interrupt(self) -> None:
        self._previous = None
        self._previous_k = -1
        self._consecutive = 0
        self._measurement = None

    @staticmethod
    def _key(limit: int, batch: int, max_kv: int) -> tuple[int, int, int]:
        return batch, (max_kv - 1).bit_length(), limit

    def budget(self, limit: int, batch: int, max_kv: int) -> int:
        """Read the current choice without counting an in-flight step as complete."""
        state = self._shapes.get(self._key(limit, batch, max_kv), limit)
        return state if isinstance(state, int) else state.limit

    def choose(self, limit: int, request_ids: tuple[str, ...], max_kv: int) -> int:
        """Return the limit for the next proposal without changing the scheduler."""
        self._measurement = None
        if limit <= 0 or not request_ids:
            self.interrupt()
            return limit

        key = self._key(limit, len(request_ids), max_kv)
        current = (key, request_ids)
        same_cohort = current == self._previous
        self._consecutive = self._consecutive + 1 if same_cohort else 1
        self._previous = current

        result = limit
        state = self._shapes.get(key)
        if state is not None:
            self._shapes.move_to_end(key)
        if isinstance(state, int):
            result = state
        elif self._consecutive >= _MIN_STABLE_STEPS:
            if state is None:
                order = (limit, *range(limit))
                state = _Trial(order + order[::-1])
                self._shapes[key] = state
                if len(self._shapes) > _MAX_SHAPES:
                    self._shapes.popitem(last=False)
            result = state.limit
            if same_cohort and result == self._previous_k:
                self._measurement = key, state

        self._previous_k = result
        return result

    def record(self, tokens: int, seconds: float) -> None:
        measurement, self._measurement = self._measurement, None
        if measurement is None or tokens <= 0 or seconds <= 0:
            return
        key, trial = measurement
        selected = trial.record(tokens, seconds)
        if selected is None:
            return
        self._shapes[key] = selected
        batch, length_band, limit = key
        logger.info(
            "Metal auto K selected %d (scheduled cap %d, batch %d, max KV <= %d)",
            selected,
            limit,
            batch,
            1 << length_band,
        )
