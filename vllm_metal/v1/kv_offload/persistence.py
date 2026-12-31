# SPDX-License-Identifier: Apache-2.0
"""Spill completed MLX prefixes as the allocator reaches cached pages.

The scheduler owns the block pool. Only hashes survive request teardown.
Resolve them again before handing immutable pages to the filesystem tier.
"""

from __future__ import annotations

from collections import OrderedDict
from copy import copy

from vllm.v1.core.kv_cache_utils import get_block_hash

from vllm_metal.v1.kv_offload.config import request_chunk_count


class PrefixPersistence:
    def __init__(self, scheduler, *, batch_tokens: int):
        self._batch_tokens = batch_tokens
        self.scheduler = scheduler
        self._empty_step = None
        self._local: set[str] = set()
        self.pool = None
        self._retained = OrderedDict()
        self._retained_pages = 0
        cfg = scheduler.manager.metal_config
        full, boundaries = [], []
        for group in cfg.groups:
            target = full if group.sliding_window_size_in_chunks is None else boundaries
            target.append(group.group_id)
        self._full_groups, self._boundaries = tuple(full), tuple(boundaries)
        self._page = cfg.groups[0].tokens_per_block * cfg.cache.blocks_per_chunk
        self._stride = scheduler.config.kv_group_configs[0].hashes_per_chunk

    def reset(self) -> None:
        self._local.clear()
        self._retained.clear()
        self._retained_pages = 0

    def _hashes(self, request, count: int):
        return request.block_hashes[
            self._stride - 1 : count * self._stride : self._stride
        ]

    def remember(self, status) -> None:
        if self.pool is None or not self._full_groups:
            return
        req = status.req
        if req.resumable or req.num_computed_tokens < req.num_prompt_tokens:
            return
        limit = req.num_prompt_tokens - 1
        if status.max_offload_tokens is not None:
            limit = min(limit, status.max_offload_tokens)
        if limit <= 0:
            return
        count = limit // self._page
        hashes = tuple(self._hashes(req, count))
        if len(hashes) != count:
            return
        # Plain decode can restore a partial page. Its KV and recurrent
        # state share the final hash, exactly as in the vLLM handoff.
        if self.scheduler.config.supports_partial_tail:
            units = limit // self.scheduler.config.tokens_per_hash
            if units % self._stride and units <= len(req.block_hashes):
                tail = req.block_hashes[units - 1]
                if self.pool.get_cached_block(tail, self._boundaries):
                    self._retain_prefix(hashes + (tail,))
        if not hashes:
            return
        # The last logical page need not have a retained recurrent
        # checkpoint. An unreachable suffix must not invalidate its parent.
        if self._boundaries:
            while count and not self.pool.get_cached_block(
                hashes[count - 1], self._boundaries
            ):
                count -= 1
            if not count:
                return
            hashes = hashes[:count]
        self._retain_prefix(hashes)

    def _retain_prefix(self, hashes) -> None:
        count = len(hashes)
        if hashes[-1] in self._retained:
            self._retained.move_to_end(hashes[-1])
            return
        self._retained[hashes[-1]] = hashes
        self._retained_pages += count
        while self._retained_pages > self.pool.num_gpu_blocks:
            self._retained_pages -= len(self._retained.popitem(last=False)[1])

    def pending_pages(self, request_ids, *, window: int, copy_pages: int = 0) -> int:
        """Look ahead through unfinished prompt chunks, excluding local hits."""
        config = self.scheduler.manager.metal_config
        per_chunk = config.cache.blocks_per_chunk
        hash_tokens = self._page // self._stride
        chunks = outstanding = checkpoints = tails = 0
        for rid in request_ids:
            status = self.scheduler._req_status.get(rid)
            if status is None:
                continue
            req = status.req
            remaining = req.num_prompt_tokens - req.num_computed_tokens
            if remaining <= 0:
                continue
            chunks += request_chunk_count(config, remaining)
            outstanding += remaining
            checkpoints += (remaining - 1) // self._batch_tokens
            tails += 1
            # A fine-grained prefix can retain the preceding hash as well
            # as the terminal state. Both need distinct recurrent pages.
            if self._stride > per_chunk:
                last = (req.num_prompt_tokens - 1) // hash_tokens * hash_tokens
                if last - hash_tokens > req.num_computed_tokens:
                    checkpoints += 1
        if not outstanding:
            return 0

        # The offload chunk count covers terminal states only. Include
        # intermediate checkpoints and the same private tails as at release
        # before deciding whether a single growth window will suffice.
        blocks = chunks * per_chunk
        extra = checkpoints * len(self._boundaries) * per_chunk
        if blocks + extra + copy_pages <= window:
            return blocks
        # The current step has already allocated the partial attention page.
        # Keep one growth window beyond the estimated retained frontier.
        full = sum(
            outstanding // (group.tokens_per_block * per_chunk)
            for group in config.groups
            if group.sliding_window_size_in_chunks is None
        )
        states = (checkpoints + tails) * len(self._boundaries)
        return max(blocks, (full + states) * per_chunk + window)

    def before_alloc(self, request, local) -> None:
        if not self._retained:
            return
        pool = self.pool
        missing = max(0, request.num_prompt_tokens - local)
        demand = request_chunk_count(self.scheduler.manager.metal_config, missing)
        if missing >= self._page:
            # Look ahead by the estimated write size of the oldest retained
            # prefix. A longer archive needs more time to drain. Keep sub-page
            # continuations on the immediate eviction path: their short
            # forward cannot hide speculative SSD traffic.
            oldest = next(iter(self._retained.values()))
            demand += len(oldest) * len(self._full_groups) + len(self._boundaries)
        queue = pool.free_block_queue
        block = queue.fake_free_list_head.next_free_block
        victims = set()
        for _ in range(min(pool.get_num_free_blocks(), demand)):
            if block.block_hash is not None:
                victims.add(get_block_hash(block.block_hash))
            block = block.next_free_block
        # A continuation reuses its attention pages, but may release
        # the prior recurrent checkpoint as it moves the frontier.
        if local:
            shared = self._hashes(request, local // self._page)
            victims.difference_update(shared)
            if self._boundaries and shared and shared[-1] in self._retained:
                self.scheduler.manager.archive_resident(
                    pool, (), self._boundaries, (shared[-1],)
                )
        if victims:
            self.persist(victims)

    def persist(self, victims=None) -> None:
        if not self._retained:
            return
        manager = self.scheduler.manager
        for tail, hashes in list(self._retained.items()):
            if victims is not None and victims.isdisjoint(hashes):
                continue
            if manager.archive_resident(
                self.pool, self._full_groups, self._boundaries, hashes
            ):
                del self._retained[tail]
                self._retained_pages -= len(hashes)

    def local_only(self, request, local) -> bool:
        # Only whole-page archives can skip the SSD probe on a finer
        # local hit. Plain decoding may have a later partial state.
        sched = self.scheduler
        status = sched._req_status[request.request_id]
        if (
            not request.resumable
            and not status.transfer_jobs
            and local
            and local // self._page >= request.num_tokens // self._page
        ):
            sched._acquire_step()
            status.num_locally_computed_tokens = local
            status.update_num_hit_chunks(local)
            self.before_alloc(request, local)
            self._local.add(request.request_id)
            return True
        self._local.discard(request.request_id)
        # vLLM's lazy chunk-key views follow the request hashes directly.
        return False

    def build(self, output, build_meta, only: set[str] | None = None):
        # Preserve upstream load and preemption handling. The retained
        # source is offered once after completion, never by an active
        # prefill or by the scheduler's normal finished-request store pass.
        # In a resident step only the manager's schedule-end work remains.
        # Reuse an empty input, never its output: polls, job fences and the
        # scheduler's step lock still belong to the upstream connector.
        if (
            only is None
            and not output.finished_req_ids
            and not output.scheduled_new_reqs
            and not output.preempted_req_ids
            and not output.kv_cache_block_copies
            and not self._local
            and not self.scheduler._block_id_to_pending_jobs
            and not self.scheduler._current_batch_load_jobs
        ):
            if self._empty_step is None:
                self._empty_step = type(output).make_empty()
            return build_meta(self._empty_step)

        limits = []
        try:
            for rid in output.finished_req_ids:
                if only is not None and rid not in only:
                    continue
                status = self.scheduler._req_status.get(rid)
                if status is not None:
                    self.remember(status)
                    limits.append((status, status.max_offload_tokens))
                    status.max_offload_tokens = 0
            view = copy(output)

            # A mixed step can include ordinary requests which must keep
            # all of their native vLLM transfer jobs and block table deltas.
            def immediate_stores(items):
                if only is None:
                    return {}
                return {rid: item for rid, item in items.items() if rid not in only}

            view.num_scheduled_tokens = immediate_stores(output.num_scheduled_tokens)
            if self._local:
                view.scheduled_new_reqs = [
                    r for r in output.scheduled_new_reqs if r.req_id not in self._local
                ]
                self._local.clear()
            # Cached block deltas normally reconstruct a growing source
            # table for incremental stores. There are no such stores on
            # this path. Preserve the original table for any reuse fence.
            if (
                only is None
                and not self.scheduler._block_id_to_pending_jobs
                and not self.scheduler._current_batch_load_jobs
            ):
                view.scheduled_cached_reqs = type(
                    output.scheduled_cached_reqs
                ).make_empty()
            state = output.kv_connector_block_state
            if state is not None and state.boundary_state_offloads:
                view.kv_connector_block_state = copy(state)
                view.kv_connector_block_state.boundary_state_offloads = (
                    immediate_stores(state.boundary_state_offloads)
                )
            return build_meta(view)
        finally:
            for status, limit in limits:
                status.max_offload_tokens = limit
