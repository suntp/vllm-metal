# SPDX-License-Identifier: Apache-2.0
"""Share mixed-step prefill work across prompts while decodes stream."""

from itertools import chain, islice
from typing import NamedTuple
from weakref import WeakKeyDictionary, WeakSet

from vllm import envs as vllm_envs
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.request import Request, RequestStatus

import vllm_metal.envs as envs
from vllm_metal.v1.sampling_policy import is_greedy_temperature
from vllm_metal.v1.scheduler_limits import (
    PREFILL_TAIL_TOKENS,
    temporary_scheduler_limits,
)

_MAX_PREFILLS = 2


class _MixedStep(NamedTuple):
    decode_ids: set[str]
    tokens: int
    slots: int
    share: int


def _can_decode(scheduler: Scheduler, request: Request) -> bool:
    # An async sample can supply the next input, unless it is the last
    # output in flight. Holding prefills then could leave an empty step.
    pending = request.num_output_placeholders
    if pending:
        # Pending slots include unverified drafts. Match vLLM's stop rule
        # even if the worker rejects the whole window.
        done = getattr(scheduler, "_needs_no_more_steps", None)
        if done is not None:
            if done(request):
                return False
        elif (
            request.num_computed_tokens + 2 - pending
            >= request.num_prompt_tokens + request.max_tokens
        ):
            return False
    return (
        not request.is_prefill_chunk
        and request.next_decode_eligible_step <= scheduler.current_step + 1
        and request.num_computed_tokens < request.num_tokens_with_spec + pending
        and request.num_computed_tokens < scheduler.max_model_len - 1
        and request.num_output_tokens < request.max_tokens
    )


class AdaptiveChunkScheduler(Scheduler):
    """Budget one token per eligible decode and split the rest between prompts."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._min_chunk = envs.VLLM_METAL_ADAPTIVE_PREFILL_MIN_CHUNK
        self._interleave_steps = envs.VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE
        self._interleave_min_tokens = (
            envs.VLLM_METAL_ADAPTIVE_PREFILL_INTERLEAVE_MIN_TOKENS
        )
        self._decode_steps_left = 0

    def _mixed_step(self) -> _MixedStep | None:
        config = self.scheduler_config
        running, waiting = self.get_request_counts()
        if not running or not config.enable_chunked_prefill:
            return None
        prompts = [r for r in self.running if r.is_prefill_chunk]
        waiting -= self.num_waiting_for_streaming_input
        occupied = running + self.num_waiting_for_streaming_input
        candidates = min(waiting, self.max_num_active_reqs - occupied)
        if len(prompts) == running or (not prompts and candidates <= 0):
            return None

        decode_ids = {r.request_id for r in self.running if _can_decode(self, r)}
        decodes = len(decode_ids)
        available = (
            min(self.max_num_scheduled_tokens, config.max_num_batched_tokens) - decodes
        )
        if not decodes or available <= 0:
            return None

        base = config.long_prefill_token_threshold or config.max_num_batched_tokens
        limit = min(base, available)
        budget = min(limit, max(self._min_chunk, base // (1 + decodes)))
        # A prefill-only step may already have admitted more than two.
        # Keep them all moving before admitting any more.
        prompt_limit = min(budget, _MAX_PREFILLS)
        admissions = max(0, min(candidates, prompt_limit - len(prompts)))
        if admissions:
            queues = chain(self.kv_holding_waiting, self.waiting, self.async_kv_waiting)
            prompts.extend(islice(queues, admissions))
        if config.disable_chunked_mm_input and any(
            p.has_encoder_inputs for p in prompts
        ):
            # A whole image block may need more than a prompt's share.
            return None
        if self._decode_steps_left:
            # Throttling alone still admits single-token prefix cache hits.
            return _MixedStep(decode_ids, self.max_num_scheduled_tokens, occupied, 0)

        # A prefill can precede a decode in RUNNING. Bound each row as well
        # as the total, so even that decode keeps its reserved token.
        share = max(1, budget // len(prompts))
        tail_limit = min(limit, budget + PREFILL_TAIL_TOKENS - 1) // len(prompts)
        for prompt in prompts:
            remaining = prompt.num_tokens - prompt.num_computed_tokens
            if share < remaining <= tail_limit:
                share = remaining
        tokens = decodes + min(available, share * len(prompts))
        return _MixedStep(decode_ids, tokens, occupied + admissions, share)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        step = self._mixed_step()
        if step is None:
            self._decode_steps_left = 0
            return super().schedule(throttle_prefills=throttle_prefills)

        defer = self._decode_steps_left > 0
        with temporary_scheduler_limits(
            self,
            tokens=step.tokens,
            slots=step.slots,
            prefill_tokens=step.share,
            defer_prefill=defer,
        ):
            output = super().schedule(throttle_prefills=throttle_prefills or defer)

        if defer:
            self._decode_steps_left -= 1
        elif self._interleave_steps:
            # Cache hits, KV pressure and preemption can shrink the actual batch.
            prefilled = sum(
                count
                for key, count in output.num_scheduled_tokens.items()
                if key not in step.decode_ids
            )
            if prefilled >= self._interleave_min_tokens:
                self._decode_steps_left = self._interleave_steps
        return output


class AsyncAdaptiveChunkScheduler(AdaptiveChunkScheduler, AsyncScheduler):
    """Apply the same limits with vLLM's async placeholder bookkeeping."""


class AsyncMTPChunkScheduler(AsyncScheduler):
    """Share prompt capacity, then amortize prefill over bounded decode bursts."""

    _deferred_chunks: frozenset[str] = frozenset()
    _finish_budget: int | None = None
    _prefill_shares: dict[str, int] | None = None
    _neighbor_alignment: int | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            MambaManager,
        )

        from vllm_metal.patches.qwen4_registry import is_qwen4_dflash
        from vllm_metal.v1.model_provider import is_qwen4_moe

        spec = self.vllm_config.speculative_config
        local = self.vllm_config.parallel_config.distributed_executor_backend == "uni"
        self._prefill_depth = (
            self.vllm_config.max_concurrent_batches
            if local and spec is None and self.scheduler_config.enable_chunked_prefill
            else 1
        )
        self._seen_chunked_prefill = False
        self._align_greedy_start = (
            vllm_envs.VLLM_BATCH_INVARIANT
            and is_qwen4_moe(self.vllm_config.model_config.hf_config)
            and self.vllm_config.cache_config.enable_prefix_caching
            and local
        )
        self._last_join_step = -1
        self._draft_block = 0
        if is_qwen4_dflash(spec):
            block = getattr(spec.draft_model_config.hf_config, "block_size", None)
            if isinstance(block, int) and 1 < block <= self.num_spec_tokens:
                self._draft_block = block
                self._last_committed: WeakKeyDictionary[Request, tuple[int, bool]] = (
                    WeakKeyDictionary()
                )
        self._decode_frontier: dict[str, int] = {}
        self._shared_prefills: WeakSet[Request] = WeakSet()
        self._draft_prefix_hashes = bool(
            spec is not None
            and spec.method == "dflash"
            and self.vllm_config.cache_config.enable_prefix_caching
        )
        self._prefix_groups = ()
        manager = self.kv_cache_manager
        co = manager.coordinator
        if (
            not self.mamba_partial_cache_hit
            or self.num_hash_lookahead_tokens
            or self.prefix_replay_tokens
            or manager.block_pool.enable_kv_cache_events
        ):
            return
        groups = tuple(
            m
            for m in co.single_type_managers
            if isinstance(m, FullAttentionManager)
            and m.enable_caching
            and m.supports_fine_grained_hash_lookup
        )
        if not groups or any(m.block_size != self.block_size for m in groups):
            return
        # Local Metal drafts are private. There is no draft KV group to
        # mark as EAGLE, but target groups can still retain observed forks.
        self._prefix_groups = groups
        # The scan capability belongs to the target, including plain decode.
        if self.mamba_prefill_checkpoint_alignment and is_qwen4_moe(
            self.vllm_config.model_config.hf_config
        ):
            alignment = self.mamba_prefill_checkpoint_alignment
            if self.hash_block_size % alignment == 0:
                self._neighbor_alignment = alignment
        self._checkpoint_groups = tuple(
            m for m in co.single_type_managers if isinstance(m, MambaManager)
        )
        self._junction_groups = [
            g.kv_cache_group_id
            for g in co.single_type_managers
            if g in groups or isinstance(g, MambaManager)
        ]
        self._last_junction = None
        self.mamba_shared_prefix_checkpoint = True
        manager.mamba_shared_prefix_checkpoint = True
        for group in co.single_type_managers:
            if isinstance(group, MambaManager):
                group.shared_prefix_checkpoint = True

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        # vLLM skips a running request with a zero aligned slice before
        # allocating blocks. Its queue position and state stay intact.
        if self._deferred_chunks and request.request_id in self._deferred_chunks:
            return 0
        # Only clip cold requests. A prefix hit can bring a prompt
        # within budget and should finish without an extra split.
        if (
            self._prefill_shares
            and request.request_id in self._prefill_shares
            and not request.num_computed_tokens
            and not num_new_local_computed_tokens
            and not num_external_computed_tokens
        ):
            num_new_tokens = min(
                num_new_tokens, self._prefill_shares[request.request_id]
            )
        # On a cold stream let the engine look for arrivals before filling
        # the asynchronous queue with a full prompt. Never split a cache hit.
        if (
            self._prefill_depth > 1
            and self._seen_chunked_prefill
            and not self.running
            and self.get_request_counts()[1] == 1
            and not request.num_computed_tokens
            and not num_new_local_computed_tokens
            and not num_external_computed_tokens
            and request.num_prompt_tokens > self.max_num_scheduled_tokens
            and not request.mm_features
        ):
            unit = self.block_size
            pages = max(
                1, self.max_num_scheduled_tokens // (self._prefill_depth * unit)
            )
            num_new_tokens = min(num_new_tokens, pages * unit)
        count = super()._mamba_block_aligned_split(
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
        if not (
            self.mamba_shared_prefix_checkpoint
            and self.mamba_has_prefill_checkpoint_blocks
            and self.mamba_partial_cache_hit
        ):
            return count

        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        end = start + count
        if end == request.num_prompt_tokens and request in self._shared_prefills:
            # A final chunk spanning pages exports its prompt-tail state into
            # the previous page's slot. Preserve the last full page as well,
            # even when no sibling has exposed the shared prefix yet.
            unit = self.hash_block_size
            boundary = (end - 1) // unit * unit
        elif end == request.shared_prefix_boundary and end < request.num_prompt_tokens:
            # Materialize an observed fork via the partial-tail copy path.
            boundary = end
        else:
            return count

        page_start = boundary - boundary % self.block_size
        if start < page_start < boundary:
            return page_start - start
        # vLLM 0.36 can export the last checkpoint inside a final chunk.
        # On a contended prompt, publish it before advancing the live slot.
        if start < boundary < end:
            return boundary - start
        return count

    def _refresh_junction(self) -> None:
        """Give the last partial fork one more LRU turn during prefill.

        Whole pages are recoverable from the archive. A partial state is
        not. Look it up by hash each time, never pin a page or retain IDs.
        """
        if self._last_junction is None:
            return
        pool = self.kv_cache_manager.block_pool
        *parents, tail = self._last_junction
        blocks = pool.get_cached_block(tail, self._junction_groups)
        if not blocks:
            self._last_junction = None
            return
        # A retained checkpoint is unreachable after the first missing
        # attention page. Refresh the chain only if it is still complete.
        groups = [g.kv_cache_group_id for g in self._prefix_groups]
        pages = list(blocks)
        for key in reversed(parents):
            prefix = pool.get_cached_block(key, groups)
            if not prefix:
                self._last_junction = None
                return
            pages.extend(prefix)
        idle = [b for b in pages if not b.ref_cnt and not b.is_null]
        if idle:
            pool.touch(idle)
            pool.free_blocks(idle)

    def _retain_previous_checkpoint(
        self,
        output: SchedulerOutput,
        req: Request,
        last: int,
        retained: list[KVCacheBlock],
    ) -> None:
        """Export the preceding hash during the scan reaching the prompt tail.

        The final hash is optimal for an identical prompt. A changed suffix
        makes even the immediately preceding attention hit unusable without
        its own recurrent state. Never alias the two states.
        """
        boundary = last - self.hash_block_size
        start = req.num_computed_tokens
        if (
            boundary <= start
            or not self._neighbor_alignment
            or (boundary - start) % self._neighbor_alignment
            or not self.kv_cache_manager.prefix_cache_lookup_enabled(req)
        ):
            return
        pool = self.kv_cache_manager.block_pool
        managers = self._checkpoint_groups
        if not managers or pool.get_num_free_blocks() < len(managers):
            return
        # At a split the primary state is the normal end-of-step write.
        # For an internal cut vLLM must have reserved its checkpoint.
        if start + output.num_scheduled_tokens[req.request_id] != last:
            checkpoints = output.mamba_prefill_checkpoints or {}
            for group in managers:
                checkpoint = checkpoints.get(group.kv_cache_group_id, {}).get(
                    req.request_id
                )
                if not checkpoint or start + checkpoint[0] != last:
                    return
        # Keep the whole-page fallback too. When the final scan spans a
        # page boundary, retain its state as well as the preceding hash.
        # Reuse the same scan and allocator, and only publish distinct cuts.
        cuts = [boundary]
        full = last // self.block_size * self.block_size
        if start < full < boundary and getattr(
            self.connector, "requires_full_checkpoint", False
        ):
            cuts.insert(0, full)
        groups = [m.kv_cache_group_id for m in managers]
        for cut in cuts:
            key = req.block_hashes[cut // self.hash_block_size - 1]
            if pool.get_cached_block(key, groups):
                continue
            if pool.get_num_free_blocks() < len(groups):
                break
            blocks = pool.get_new_blocks(len(groups))
            for group_id, block in zip(groups, blocks, strict=True):
                pool.cache_partial_block(
                    request=req,
                    block=block,
                    num_tokens=cut,
                    kv_cache_group_id=group_id,
                    block_size=self.block_size,
                )
            if not hasattr(output, "metal_prompt_checkpoints"):
                output.metal_prompt_checkpoints = {}
            output.metal_prompt_checkpoints.setdefault(req.request_id, []).append(
                (cut, tuple(b.block_id for b in blocks))
            )
            retained.extend(blocks)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        if (
            getattr(self, "_draft_prefix_hashes", False)
            and scheduler_output.scheduled_new_reqs
        ):
            # Preserve the scheduler's salted prefix identity at admission.
            # Physical page numbers can change after evictions or SSD loads.
            for incoming in scheduler_output.scheduled_new_reqs:
                req = self.requests[incoming.req_id]
                if (
                    req.block_hashes
                    and not req.mm_features
                    and req.prompt_embeds is None
                    and req.lora_request is None
                ):
                    count = req.num_prompt_tokens // self.hash_block_size
                    # NewRequestData is the local Python scheduler receipt.
                    # Copy references to immutable hashes, never the live list.
                    incoming.metal_prefix_hashes = (
                        self.hash_block_size,
                        tuple(req.block_hashes[:count]),
                    )
        if self._prefix_groups:
            self._retain_prompt_checkpoints(scheduler_output)
            if (
                self._deferred_chunks
                and self._neighbor_alignment
                and not self.num_spec_tokens
                and len(scheduler_output.num_scheduled_tokens) > 1
                and not vllm_envs.VLLM_BATCH_INVARIANT
            ):
                scheduler_output.metal_finishing_prefills = True
        if block := getattr(self, "_draft_block", 0):
            self._limit_draft_window(scheduler_output, block)
        super()._update_after_schedule(scheduler_output)

    def _retain_prompt_checkpoints(self, scheduler_output: SchedulerOutput) -> None:
        retained: list[KVCacheBlock] = []
        for rid, n in scheduler_output.num_scheduled_tokens.items():
            req = self.requests[rid]
            if req.num_computed_tokens >= req.num_prompt_tokens:
                continue
            # Competing work changes which pages a chunk crosses. Remember
            # contention until the prompt ends, even if its peers exit.
            # An unopposed prefill keeps the one-pass internal checkpoint.
            if (
                n < scheduler_output.total_num_scheduled_tokens
                and req.num_computed_tokens + n < req.num_prompt_tokens
                # Splitting a finishing prompt on a full page leaves its
                # final state available to the next internal scan.
                and not (
                    self._prefill_shares
                    and rid in self._prefill_shares
                    and not req.num_computed_tokens
                    and not n % self.block_size
                    and req.num_prompt_tokens - n <= self.block_size
                )
            ):
                self._shared_prefills.add(req)
            unit = self.hash_block_size
            last = (req.num_prompt_tokens - 1) // unit * unit
            boundary = req.shared_prefix_boundary
            if not boundary and req.num_computed_tokens % self.block_size:
                boundary = req.num_computed_tokens
            if (
                0 < boundary < last
                and boundary % self.block_size
                and not boundary % unit
                and boundary <= len(req.block_hashes) * unit
            ):
                self._last_junction = tuple(
                    req.block_hashes[end // unit - 1]
                    for end in range(self.block_size, boundary, self.block_size)
                ) + (req.block_hashes[boundary // unit - 1],)
            if not req.num_computed_tokens < last <= req.num_computed_tokens + n:
                continue
            page, tail = divmod(last, self.block_size)
            if (
                self._neighbor_alignment
                and req.num_computed_tokens + n in (req.num_prompt_tokens, last)
                and last <= len(req.block_hashes) * unit
            ):
                self._retain_previous_checkpoint(scheduler_output, req, last, retained)
            if tail <= unit or last > len(req.block_hashes) * unit:
                continue
            # A published attention page proves all its shorter prefixes.
            # Index only its last partial page. Recurrent states are never
            # aliased. vLLM will split at a detected junction and register
            # the exact state using MambaManager's own CoW lifecycle.
            for group in self._prefix_groups:
                blocks = group.req_to_blocks.get(rid, ())
                if page >= len(blocks) or blocks[page].block_hash_num_tokens != last:
                    continue
                for offset in range(unit, tail, unit):
                    group.block_pool.cache_partial_block(
                        request=req,
                        block=blocks[page],
                        num_tokens=page * self.block_size + offset,
                        kv_cache_group_id=group.kv_cache_group_id,
                        block_size=self.block_size,
                    )
        if retained:
            # Hold every destination until the batch is built, even
            # when the connector does not defer frees. Otherwise one
            # prompt could recycle another's slot in the same scan.
            self._free_cow_retained_blocks(retained, self.sched_step_seq)

    def _limit_draft_window(
        self, scheduler_output: SchedulerOutput, block: int
    ) -> None:
        # Reserve a longer span for a unique prompt continuation or
        # sustained full blocks. Only the worker can confirm the new token.
        expand = True
        for rid in scheduler_output.num_scheduled_tokens:
            req = self.requests[rid]
            n = req.num_output_tokens
            last, start = self._last_committed.get(req, (n, False))
            params = req.sampling_params
            greedy = params is not None and params.temperature == 0
            if (
                greedy
                and not n
                and req.prompt_token_ids
                and (
                    req.num_computed_tokens + scheduler_output.num_scheduled_tokens[rid]
                    == req.num_prompt_tokens
                )
            ):
                from .mtp_tree.tree import MAX_TREE_ROWS
                from .qwen4_mtp_policy import prompt_continuation

                start = bool(
                    prompt_continuation(
                        req.prompt_token_ids,
                        min(MAX_TREE_ROWS, self.num_spec_tokens + 1),
                    )
                )
            start = start and n <= 1
            self._last_committed[req] = n, start
            if not greedy or (not start and n - last < block):
                expand = False
        if not expand:
            scheduler_output.num_spec_tokens_to_schedule = min(
                scheduler_output.num_spec_tokens_to_schedule, block - 1
            )

    _decode_rows_left = 0

    def _prompt_slots(self, count: int) -> int:
        """Reserve the unallocated part of concurrent chunked prefills.

        Upstream checks each incoming sequence against *current* free pages.
        Earlier admissions may still own only their first chunk. Count just
        non-recycling groups here; vLLM retains all per-request checks.
        """
        cache = self.kv_cache_manager
        groups = [
            (i, m)
            for i, m in enumerate(cache.coordinator.single_type_managers)
            if type(m) is FullAttentionManager
        ]
        if not groups:
            return count
        free = cache.block_pool.get_num_free_blocks()
        for req in self.running:
            if req.is_prefill_chunk:
                for _, group in groups:
                    free -= max(
                        0,
                        -(-req.num_tokens // group.block_size)
                        - len(group.req_to_blocks.get(req.request_id, ())),
                    )
        queued = list(islice(self.waiting, count))
        if len(queued) != count or any(
            r.status != RequestStatus.WAITING for r in queued
        ):
            return count
        costs = [
            sum(-(-r.num_tokens // m.block_size) for _, m in groups) for r in queued
        ]
        if sum(costs) <= free:
            return count
        # Only replay a read-only hit lookup under pressure. Pages already
        # pinned by a running request cost nothing; each shared free page
        # becomes pinned just once. SSD matches still need destination pages.
        pinned = set()
        for index, (req, demand) in enumerate(zip(queued, costs, strict=True)):
            if cache.prefix_cache_lookup_enabled(req):
                hits, _, _ = cache.coordinator.find_longest_cache_hit(
                    req.block_hashes, req.get_max_cache_hit_length()
                )
                for group_index, _ in groups:
                    for block in hits[group_index]:
                        if block.ref_cnt or block.block_id in pinned:
                            demand -= 1
                        pinned.add(block.block_id)
            free -= demand
            if free < 0:
                # Always allow the head of an idle queue to make progress.
                return max(index, int(not self.running))
        return count

    def _shared_checkpoint_pending(self, admissions: int) -> bool:
        """Can one prompt publish the missing state for all its waiting peers?"""
        if self.num_waiting_for_streaming_input or len(self.running) > 1:
            return False

        cache = self.kv_cache_manager
        peers = islice(self.waiting, admissions)
        if self.running:
            # A partial checkpoint may need a cut at the preceding whole
            # page. Keep its producer alone until it reaches the junction.
            head = self.running[0]
            if not head.is_prefill_chunk:
                return False
            boundary = head.shared_prefix_boundary
            start = head.num_computed_tokens
            missing = boundary - start
        else:
            if admissions < 2:
                return False
            head = next(peers)
            if (
                head.status != RequestStatus.WAITING
                or not cache.prefix_cache_lookup_enabled(head)
            ):
                return False
            # Read-only, as in _prompt_slots. vLLM reconciles the attention
            # and recurrent hits and reports their difference in tokens.
            _, start, missing = cache.coordinator.find_longest_cache_hit(
                head.block_hashes, head.get_max_cache_hit_length()
            )
            boundary = start + missing

        if missing <= 0:
            # A cold cohort has no published junction yet. Let the first
            # producer publish an end-of-prompt checkpoint while *all*
            # waiting peers can reuse it. Recheck on every scheduling turn.
            if (
                self.policy != SchedulingPolicy.FCFS
                or not (
                    self.mamba_has_prefill_checkpoint_blocks or self._neighbor_alignment
                )
                or not cache.prefix_cache_lookup_enabled(head)
                or head.num_output_tokens
            ):
                return False
            unit = self.hash_block_size
            last = (head.num_prompt_tokens - 1) // unit * unit
            boundary = last - unit if self._neighbor_alignment else last
            # A warm producer can be running its private tail. As soon
            # as it reaches the shared cut, let all peers probe again.
            if boundary < self.max_num_scheduled_tokens or start >= boundary:
                return False
        elif (
            missing > self.max_num_scheduled_tokens
            or boundary >= head.num_prompt_tokens
        ):
            return False
        end, partial = divmod(boundary, self.hash_block_size)
        if partial or not 0 < end <= len(head.block_hashes):
            return False
        key = head.block_hashes[end - 1]
        return all(
            req.status == RequestStatus.WAITING
            and cache.prefix_cache_lookup_enabled(req)
            and req.get_max_cache_hit_length() >= boundary
            and len(req.block_hashes) >= end
            and req.block_hashes[end - 1] == key
            for req in peers
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        # Keep the first cold prefill at full width. Once the engine has
        # scheduled a chunked prompt, allow earlier checks for new arrivals.
        if self._prefill_depth > 1 and not self._seen_chunked_prefill:
            self._seen_chunked_prefill = any(r.is_prefill_chunk for r in self.running)
        if (
            self._align_greedy_start
            and not throttle_prefills
            and self.running
            and (self.waiting or self.kv_holding_waiting or self.async_kv_waiting)
            and self._can_join_greedy_start()
        ):
            # Reuse vLLM's decode eligibility check. Keep the original order,
            # slots and async placeholders, even if the next admission fails.
            held = [(r, r.next_decode_eligible_step) for r in self.running]
            self._last_join_step = self.current_step + 1
            try:
                for r, _ in held:
                    r.next_decode_eligible_step = self._last_join_step + 1
                return self._schedule_step(False)
            finally:
                for r, previous in held:
                    r.next_decode_eligible_step = previous
        return self._schedule_step(throttle_prefills)

    def _can_join_greedy_start(self) -> bool:
        """Align the first decode when waiting cache hits fit in one step."""
        if (
            self.current_step == self._last_join_step
            or self.num_waiting_for_streaming_input
        ):
            return False
        if not all(
            not r.is_prefill_chunk
            and r.num_computed_tokens == r.num_prompt_tokens
            and r.sampling_params is not None
            and is_greedy_temperature(r.sampling_params)
            and _can_decode(self, r)
            for r in self.running
        ):
            return False

        queues = self.kv_holding_waiting, self.waiting, self.async_kv_waiting
        if len(self.running) + sum(map(len, queues)) > self.max_num_active_reqs:
            return False
        budget = self.max_num_scheduled_tokens
        cache = self.kv_cache_manager
        for req in chain(*queues):
            if (
                req.sampling_params is None
                or not is_greedy_temperature(req.sampling_params)
                or req.num_output_tokens
                or not self._can_start_waiting(req)
            ):
                return False
            hit = req.num_computed_tokens
            if not hit and cache.prefix_cache_lookup_enabled(req):
                _, hit, _ = cache.coordinator.find_longest_cache_hit(
                    req.block_hashes, req.get_max_cache_hit_length()
                )
            remaining = req.num_prompt_tokens - hit
            if not hit or not 0 < remaining <= budget:
                return False
            budget -= remaining
        return True

    def _schedule_step(self, throttle_prefills: bool) -> SchedulerOutput:
        if (
            self.waiting
            and self.scheduler_reserve_full_isl
            and len(self.waiting) == self.get_request_counts()[1]
        ):
            occupied = len(self.running) + self.num_waiting_for_streaming_input
            count = min(len(self.waiting), self.max_num_active_reqs - occupied)
            if count > 0 and (
                count > 1 or any(r.is_prefill_chunk for r in self.running)
            ):
                slots = self._prompt_slots(count)
                if slots < count:
                    with temporary_scheduler_limits(
                        self,
                        tokens=self.max_num_scheduled_tokens,
                        slots=occupied + slots,
                    ):
                        return self._schedule_chunks(throttle_prefills)
        return self._schedule_chunks(throttle_prefills)

    def _finishing_prompts(self, admissions: int, budget: int) -> frozenset[str]:
        """Give short arrivals a bounded chance to finish before another full chunk."""
        if (
            not self.need_mamba_block_aligned_split
            or self.policy != SchedulingPolicy.FCFS
            or self.num_waiting_for_streaming_input
        ):
            return frozenset()
        large = frozenset(
            r.request_id
            for r in self.running
            if r.is_prefill_chunk and r.num_tokens - r.num_computed_tokens > budget
        )
        if not large:
            self._finish_budget = None
            return large
        # Only count a contiguous set of admissible arrivals. Do not
        # bypass the head of a waiting queue or guess its cache hits.
        active = sum(
            r.is_prefill_chunk and r.request_id not in large for r in self.running
        )
        arrivals = []
        for r in islice(chain(self.waiting, self.async_kv_waiting), admissions):
            if r.num_tokens > budget:
                break
            arrivals.append(r)
        completing = active + len(arrivals)
        if not completing or self._finish_budget == 0:
            self._finish_budget = None
            return frozenset()

        join = None
        if (
            not self.num_spec_tokens
            and self._neighbor_alignment
            and not active
            and len(arrivals) > 1
            and not any(r.mm_features or r.resumable for r in arrivals)
        ):
            # With internal state checkpoints the head can finish in
            # one pass and strand its peers. Share the first pass only
            # when every arrival can make page-aligned progress.
            available = budget - sum(_can_decode(self, r) for r in self.running)
            if (
                sum(r.num_tokens for r in arrivals) > available
                and available >= len(arrivals) * self.block_size
            ):
                self._prefill_shares = dict.fromkeys(
                    (r.request_id for r in arrivals), available // len(arrivals)
                )
                join = getattr(self.connector, "plan_finishing_prefills", None)
                if join is not None:
                    join(set(self._prefill_shares))

        if self._finish_budget is None:
            # One turn per initial prompt, plus the whole-page lookup.
            # The partial-tail probe and one miss-joining poll each get
            # one more turn. New arrivals cannot renew the deadline.
            probes = int(self.connector is not None) + (2 if join else 0)
            self._finish_budget = completing + probes
        self._finish_budget -= 1
        return large

    def _schedule_chunks(self, throttle_prefills: bool) -> SchedulerOutput:
        running, waiting = self.get_request_counts()
        waiting -= self.num_waiting_for_streaming_input
        occupied = running + self.num_waiting_for_streaming_input
        admissions = max(0, min(waiting, self.max_num_active_reqs - occupied))
        if admissions and self.connector is not None:
            plan = getattr(self.connector, "plan_idle_prefills", None)
            if plan is not None:
                prompts = chain(self.waiting, self.async_kv_waiting)
                batch = (
                    islice(prompts, admissions)
                    if not occupied and admissions > 1
                    else ()
                )
                plan(r for r in batch if r.num_tokens > self.max_num_scheduled_tokens)
        if self._prefix_groups and (
            admissions or any(r.is_prefill_chunk for r in self.running)
        ):
            self._refresh_junction()
            if (
                admissions
                and waiting == len(self.waiting)
                and self._shared_checkpoint_pending(admissions)
            ):
                # Re-probe on the next step. Only vLLM publishes the state
                # and decides whether a sibling can safely take a CoW hit.
                with temporary_scheduler_limits(
                    self, tokens=self.max_num_scheduled_tokens, slots=1
                ):
                    return super().schedule(throttle_prefills=throttle_prefills)
        if running + admissions <= 1:
            self._finish_budget = None
            self._decode_frontier.clear()
            self._decode_rows_left = 0
            return super().schedule(throttle_prefills=throttle_prefills)

        budget = self.max_num_scheduled_tokens
        remaining = [
            r.num_tokens - r.num_computed_tokens
            for r in self.running
            if r.is_prefill_chunk
        ]
        pending = len(remaining) + admissions
        if remaining and not throttle_prefills and (admissions or len(remaining) > 1):
            deferred = self._finishing_prompts(admissions, budget)
            if deferred:
                self._deferred_chunks = deferred
                try:
                    out = super().schedule(throttle_prefills=False)
                finally:
                    self._prefill_shares = None
                    self._deferred_chunks = frozenset()
                self._decode_frontier.clear()
                self._decode_rows_left = budget if out.total_num_scheduled_tokens else 0
                return out
        # Re-evaluate after upstream prefix matching. A long prompt can now
        # be only a short tail, which must join decode without waiting.
        if not admissions and sum(remaining) <= budget:
            self._decode_frontier.clear()
            self._decode_rows_left = 0
            return super().schedule(throttle_prefills=throttle_prefills)

        # Account for speculative rows even when the previous sample is pending.
        # Let vLLM own placeholder bookkeeping, prefix matching and state alignment.
        decode = [r for r in self.running if _can_decode(self, r)]
        # A plain decode can have its last sample in flight. The local
        # executor would otherwise run the next long chunk before returning
        # that sample. Drain the async queue once, then resume prefill.
        drain = (
            not decode
            and not self.num_spec_tokens
            and any(
                r.num_output_placeholders
                and r.num_output_tokens + r.num_output_placeholders >= r.max_tokens
                for r in self.running
            )
        )
        if (
            (decode or drain)
            and not admissions
            and self._decode_rows_left > 0
            and min(remaining) > budget
        ):
            with temporary_scheduler_limits(
                self, tokens=budget, slots=occupied, defer_prefill=True
            ):
                out = super().schedule(throttle_prefills=True)
            # The scheduled width includes the maximum copy reservation
            # for every lane. Charge actual stream progress across calls,
            # with a floor of one row per lane to bound prefill deferral.
            progress = 0
            for req in decode:
                count = req.num_output_tokens
                last = self._decode_frontier.get(req.request_id, count)
                progress += max(1, count - last)
                self._decode_frontier[req.request_id] = count
            self._decode_rows_left = 0 if drain else self._decode_rows_left - progress
            return out

        reserve = sum(
            r.num_tokens_with_spec + r.num_output_placeholders - r.num_computed_tokens
            for r in decode
        )
        cap = (budget - reserve) // pending
        # The upstream cap applies to verification rows too. Never truncate
        # them to a prompt's share, or split a lone unopposed prefill.
        if pending > 1 and cap > self.num_spec_tokens:
            with temporary_scheduler_limits(
                self, tokens=budget, slots=self.max_num_active_reqs, prefill_tokens=cap
            ):
                out = super().schedule(throttle_prefills=throttle_prefills)
        else:
            out = super().schedule(throttle_prefills=throttle_prefills)
        self._decode_frontier.clear()
        self._decode_rows_left = budget if out.total_num_scheduled_tokens else 0
        return out
