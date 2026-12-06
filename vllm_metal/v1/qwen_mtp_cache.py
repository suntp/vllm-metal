# SPDX-License-Identifier: Apache-2.0
"""Budget for the request-local MLX-VLM KV buffers used by Qwen MTP."""

from __future__ import annotations

import mlx.core as mx
from mlx_vlm.models.cache import KVCache
from mlx_vlm.models.qwen4_exp.language import QSAKVCache
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)


class DraftKVFullError(Exception):
    """This draft append would exceed the shared draft backing allowance."""


class QwenMTPKVCacheBudget:
    def __init__(self) -> None:
        self.total_bytes: int | None = None
        self.limit_bytes = 0
        self.used_bytes = 0
        self.peak_bytes = 0
        self.denied_growths = 0

    def plan(
        self,
        total_bytes: int,
        *,
        target_block_bytes: int,
        block_size: int,
        draft_token_bytes: int,
        max_model_len: int,
        max_num_seqs: int,
        lookahead: int,
    ) -> int:
        """Split the final KV budget and return the scheduler-visible target share."""
        # Cost one target block's worth of tokens on both sides. Hybrid padding,
        # prefix sharing and late draft admission can change the actual occupancy;
        # allocations are independently admitted against limit_bytes at runtime.
        draft_block_bytes = block_size * draft_token_bytes
        share = (
            max(total_bytes, 0)
            * draft_block_bytes
            // (target_block_bytes + draft_block_bytes)
        )
        chunk_bytes = KVCache.step * draft_token_bytes
        max_chunks = max_num_seqs * cdiv(max_model_len + lookahead, KVCache.step)
        self.total_bytes = total_bytes
        self.limit_bytes = min(share // chunk_bytes, max_chunks) * chunk_bytes
        return total_bytes - self.limit_bytes

    def bind_target(self, target_bytes: int) -> None:
        """Honor the actual shared backing, including a vLLM block override."""
        if self.total_bytes is None:
            raise RuntimeError("Qwen MTP KV budget was not planned before binding")
        if target_bytes > self.total_bytes:
            raise ValueError(
                f"Target KV allocation ({target_bytes} bytes) exceeds the combined "
                f"Qwen MTP KV budget ({self.total_bytes} bytes). "
                "Lower --num-gpu-blocks-override or increase the KV budget."
            )
        self.limit_bytes = min(self.limit_bytes, self.total_bytes - target_bytes)

    def make_cache(self, layers: int) -> list[KVCache]:
        return [_BudgetedKVCache(self) for _ in range(layers)]

    def require_growth(self, growth: int) -> None:
        if growth <= 0 or self.used_bytes + growth <= self.limit_bytes:
            return
        if not self.denied_growths:
            logger.info(
                "Qwen MTP draft KV full: %d of %d bytes in use, append "
                "needs %d more. Skipping drafting for the affected request.",
                self.used_bytes,
                self.limit_bytes,
                growth,
            )
        self.denied_growths += 1
        raise DraftKVFullError

    def charge(self, growth: int) -> None:
        self.used_bytes += growth
        self.peak_bytes = max(self.peak_bytes, self.used_bytes)


class _BudgetedKVCache(KVCache):
    def __init__(self, budget: QwenMTPKVCacheBudget) -> None:
        super().__init__()
        self._budget = budget

    @property
    def charged_bytes(self) -> int:
        return self.nbytes

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        end = self.offset + keys.shape[2]
        if self.keys is not None and end <= self.keys.shape[2]:
            return super().update_and_fetch(keys, values)

        # The pinned MLX-VLM allocator can append a rounded input chunk to
        # an already padded buffer. Its reserve API rounds the *total* instead.
        capacity = cdiv(end, self.step) * self.step
        buffers = (keys, values) if self.keys is None else (self.keys, self.values)
        token_bytes = sum(
            b.shape[0] * b.shape[1] * b.shape[3] * b.itemsize for b in buffers
        )
        previous = self.nbytes
        growth = capacity * token_bytes - previous
        budget = self._budget
        budget.require_growth(growth)

        # On the first append update_and_fetch itself allocates this capacity.
        try:
            self.prefix_cache_reserve(end)
            return super().update_and_fetch(keys, values)
        finally:
            budget.charge(self.nbytes - previous)


class BudgetedQSAKVCache(QSAKVCache):
    def __init__(self, budget: QwenMTPKVCacheBudget, token_bytes: int) -> None:
        super().__init__()
        self._budget = budget
        self._token_bytes = token_bytes
        self.charged_bytes = 0

    def reserve_append(self, length: int) -> None:
        # Reserve for every stream before the native indexer can mutate its
        # cache. Trimming releases logical rows while their views can retain
        # backing from the largest step, so keep the charge until eviction.
        end = self.offset + length
        capacity = cdiv(end, self.step) * self.step
        growth = capacity * self._token_bytes - self.charged_bytes
        if growth > 0:
            self._budget.require_growth(growth)
            self.prefix_cache_reserve(end)
            self._budget.charge(growth)
            self.charged_bytes += growth
