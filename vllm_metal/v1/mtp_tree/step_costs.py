# SPDX-License-Identifier: Apache-2.0
"""Cost of a forest of verification rows, excluding clipped submissions."""

from dataclasses import astuple
from functools import lru_cache
from itertools import groupby
from math import isfinite

from vllm_metal.attention.impls.qwen4_verify import (
    MIN_MATRIX_ROWS,
    Q8_TILE_ROWS,
    verification_plan,
)


@lru_cache(maxsize=512)
def row_class(rows, cores, tf32):
    """Only interpolate between widths with the same executable plan."""
    if rows < MIN_MATRIX_ROWS:
        return (rows,)
    plan = verification_plan(rows, cores, tf32)
    # The router and input bank can add a half tile within a Q8 fragment.
    return ((rows - 1) // Q8_TILE_ROWS, *astuple(plan)[1:])


@lru_cache(maxsize=256)
def row_intervals(lanes, capacity, cores, tf32):
    def shape(n):
        return row_class(lanes + n, cores, tf32)

    intervals = []
    for _, group in groupby(range(1, capacity + 1), shape):
        widths = list(group)
        intervals.append((widths[0], widths[-1]))
    return tuple(intervals)


def interpolate(intervals, prices):
    """Price all widths within each measured span, preserving interior measurements."""
    result = dict(prices)
    for low, high in intervals:
        left = low
        for right in range(low + 1, high + 1):
            if right not in prices:
                continue
            if left in prices:
                slope = (prices[right] - prices[left]) / (right - left)
                for n in range(left + 1, right):
                    result[n] = prices[left] + (n - left) * slope
            left = right
    return result


class HistoryCost:
    """Learn seconds per visited context token from repeated equal-width runs.

    Differences within one width cancel projection cost. Center predictions on
    that width's observations to avoid charging the attention pass twice.
    """

    def __init__(self):
        self.means = {}
        self.xy = self.xx = 0.0

    def record(self, key, work, elapsed):
        if not work or not isfinite(elapsed) or elapsed <= 0:
            return
        if key not in self.means:
            self.means[key] = work, elapsed
            return
        x, y = self.means[key]
        dx = work - x
        dy = min(2 * y, elapsed) - y
        self.means[key] = x + dx / 8, y + dy / 8
        self.xy = self.xy * 0.98 + dx * dy
        self.xx = self.xx * 0.98 + dx * dx

    def adjust(self, key, seconds, work):
        if not self.xx or key not in self.means or work <= 0:
            return seconds
        # The fixed projection cost cannot be negative. At most the entire
        # measured step scales with context, even if a queue stall happened
        # to coincide with a one-token increase in history.
        center, _ = self.means[key]
        slope = min(seconds / center, max(0, self.xy / self.xx))
        return seconds + (work - center) * slope


@lru_cache(maxsize=256)
def probe_widths(intervals, preferred):
    """Check the reference and adjacent dispatch spans; learn other prices in use."""
    # A switch in QSA partition count can split the next projection
    # tile in two. Probe its far side as well as the immediate jump.
    capacity = intervals[-1][1]
    far = min(preferred + Q8_TILE_ROWS, capacity)
    start, end = next(pair for pair in intervals if pair[0] <= far <= pair[1])
    probes = [preferred, max(1, preferred - 1), min(capacity, preferred + 1)]
    if far != preferred:
        probes.extend((start, end))
    return tuple(dict.fromkeys(probes))


def complete_curve(intervals, measured, lanes):
    prices = interpolate(intervals, measured)
    # No interpolation across different dispatches. For an unseen class
    # use the cost of the next larger launch, or charge proportional work
    # above the measured range. An actual timing supersedes the estimate.
    hi = max(prices)
    next_cost = prices[hi]
    for n in range(intervals[-1][1], 0, -1):
        if n in prices:
            next_cost = prices[n]
        else:
            prices[n] = next_cost if n < hi else prices[hi] * (lanes + n) / (lanes + hi)
    return prices
