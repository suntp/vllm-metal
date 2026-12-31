# SPDX-License-Identifier: Apache-2.0
"""Scheduler fixtures and serving lifecycle instrumentation.

Keep vLLM imports local so importing the lifecycle hooks during test
collection does not initialize the platform.
"""

import json


def track_preemptions_and_resumptions(
    scheduler, stats, *, resumption_key="resumptions"
):
    """Count preemptions and the next scheduling of each preempted request."""
    pending_preempted_ids = set()
    schedule = scheduler.schedule

    def record_schedule(*args, **kwargs):
        result = schedule(*args, **kwargs)
        stats["preemptions"] += len(result.preempted_req_ids)
        pending_preempted_ids.update(result.preempted_req_ids)
        pending_preempted_ids.difference_update(result.finished_req_ids)
        # V2 readmits preempted requests through scheduled_new_reqs.
        resumed_req_ids = pending_preempted_ids.intersection(
            result.num_scheduled_tokens
        )
        stats[resumption_key] += len(resumed_req_ids)
        pending_preempted_ids.difference_update(resumed_req_ids)
        return result

    scheduler.schedule = record_schedule


def make_scheduler(
    tmp_path, *, num_blocks=4096, mamba_spec=None, checkpoint_alignment=None, **options
):
    """Build the platform-selected scheduler with a real KV allocator, no weights."""
    import torch
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
    )
    from vllm.v1.structured_output import StructuredOutputManager

    from tests.tiny_configs import TINY_QWEN3_CONFIG
    from vllm_metal.config import reset_config

    model = dict(
        TINY_QWEN3_CONFIG,
        max_position_embeddings=max(9216, options.get("max_model_len", 9216)),
    )
    (tmp_path / "config.json").write_text(json.dumps(model))
    options = {
        "max_model_len": 9216,
        "enable_prefix_caching": False,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 8192,
        **options,
    }
    reset_config()
    try:
        cfg = EngineArgs(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            **options,
        ).create_engine_config()
    finally:
        reset_config()
    if cfg.cache_config.enable_prefix_caching:
        init_none_hash(sha256)
    block_size = cfg.cache_config.block_size
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    cache = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)})
        ],
        kv_cache_layout="LBNHC",
    )
    if mamba_spec is not None:
        cfg.cache_config.mamba_block_size = mamba_spec.block_size
        cache.kv_cache_groups.append(
            KVCacheGroup.from_layers(
                {
                    "ssm": MambaManager.layer_config(
                        mamba_spec,
                        enable_prefix_caching=cfg.cache_config.enable_prefix_caching,
                        num_prefill_checkpoint_blocks=int(
                            checkpoint_alignment is not None
                        ),
                        prefill_checkpoint_alignment=checkpoint_alignment,
                    )
                }
            )
        )
    cfg.cache_config.num_gpu_blocks = cache.num_blocks
    return cfg.scheduler_config.get_scheduler_cls()(
        vllm_config=cfg,
        kv_cache_config=cache,
        block_size=block_size,
        hash_block_size=cfg.cache_config.prefix_match_unit,
        structured_output_manager=StructuredOutputManager(cfg),
    )


def add_request(scheduler, name, size, *, max_tokens=32):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    params = SamplingParams(temperature=0, max_tokens=max_tokens)
    hasher = None
    if scheduler.cache_config.enable_prefix_caching:
        hasher = get_request_block_hasher(scheduler.block_size, sha256)
    scheduler.add_request(Request(name, [10] * size, params, None, block_hasher=hasher))


def update_scheduler(scheduler, output, *, pending=None, rows=None):
    """Sample a token for each completed prefill and decode."""
    from vllm.v1.outputs import ModelRunnerOutput

    ids = list(output.num_scheduled_tokens if rows is None else rows)
    samples = ModelRunnerOutput(
        req_ids=ids,
        sampled_token_ids=[
            [] if scheduler.requests[key].is_prefill_chunk else [23] for key in ids
        ],
    )
    if pending is None:
        scheduler.update_from_output(output, samples)
    else:
        # Keep one sample in flight as on the two-entry async engine queue.
        pending.append((output, samples))
        if len(pending) == 2:
            scheduler.update_from_output(*pending.popleft())
