# SPDX-License-Identifier: Apache-2.0
"""Small KV fixtures shared by planner, attention and draft tests."""

from collections.abc import Sequence

from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpec,
    KVCacheTensor,
)


def full_attention_group(names: Sequence[str], spec: KVCacheSpec) -> KVCacheGroup:
    return KVCacheGroup(
        kv_cache_specs=dict.fromkeys(names, spec),
        manager_config=FullAttentionManager.config(),
        block_size=spec.block_size,
    )


def shared_draft_storage(names: Sequence[str], spec: KVCacheSpec, num_blocks: int):
    """Bind target and draft layers to one LBNHC region."""
    from vllm_metal.attention.caches.storage import KVCacheStorage

    size = num_blocks * spec.page_size_bytes
    return KVCacheStorage(
        KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_groups=[full_attention_group(names, spec)],
            kv_cache_tensors=[
                KVCacheTensor(
                    size=len(names) * size,
                    layers=list(names),
                    layer_stride=size,
                    block_stride=spec.page_size_bytes,
                )
            ],
            kv_cache_layout="LBNHC",
        )
    )


def layer_specs(policy) -> dict[str, KVCacheSpec]:
    """Inspect physical specs through the same layer configuration used by the worker."""
    return {
        name: layer.spec for name, layer in policy.get_kv_cache_layer_configs().items()
    }
