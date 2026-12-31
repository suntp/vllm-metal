# SPDX-License-Identifier: Apache-2.0
"""Physical sharing and native writes using vLLM-created cache views."""

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from weakref import finalize

import mlx.core as mx
import numpy as np
import pytest
import torch
from vllm.config import AttentionConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheTensor,
    MambaSpec,
)

from tests.kv_cache_helpers import full_attention_group
from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper, _GDNForwardState
from vllm_metal.metal import get_ops


def make_storage(num_blocks=4, *, with_state=True):
    attention = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float16
    )
    state = MambaSpec(
        block_size=16,
        shapes=((2, 4), (1, 4, 32)),
        dtypes=(torch.float16, torch.float32),
        page_size_padded=attention.page_size_bytes,
    )
    page = attention.page_size_bytes
    groups = [full_attention_group(["a0", "a1"], attention)]
    if with_state:
        groups.append(
            KVCacheGroup(
                dict.fromkeys(["s0", "s1"], state),
                MambaManager.config(enable_prefix_caching=True),
                state.block_size,
            )
        )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * num_blocks * page,
                layers=group.layer_names,
                layer_stride=num_blocks * page,
                block_stride=page,
            )
            for group in groups
        ],
        kv_cache_layout="LBNHC",
        needs_kv_cache_zeroing=with_state,
    )
    return KVCacheStorage(config)


def test_strided_state_writes_share_upstream_backing():
    storage = make_storage()
    conv, recurrent = storage.state_views(["s0", "s1"])
    for views, value in ((conv, 7), (recurrent, 9)):
        rows = mx.full((1, *views[1].shape[1:]), value, dtype=views[1].dtype)
        views[1] = get_ops().gdn_state_scatter(views[1], rows, mx.array([3]))
    mx.eval(*storage.buffers)
    np.testing.assert_array_equal(np.array(conv[1][3]), 7)
    np.testing.assert_array_equal(np.array(recurrent[1][3]), 9)
    # Source Torch views see the same bytes, without a reverse conversion.
    page = storage.tensors["s1"][3].flatten()
    assert torch.all(page[:16].view(torch.float16) == 7)
    assert torch.all(page[16:528].view(torch.float32) == 9)
    assert not storage.tensors["s0"].any()
    assert storage.nbytes == 16384


@pytest.mark.parametrize("reader", ["storage", "cross_stream"])
def test_native_gdn_write_reaches_shared_state_readers(reader):
    storage = make_storage()
    cache = PagedStateCache(storage.state_views(["s0", "s1"]))
    inner = SimpleNamespace(num_k_heads=1, num_v_heads=1, head_k_dim=32, head_v_dim=4)
    wrapper = GDNPagedAttentionWrapper(inner, 0, 0, cache)
    mx.eval(*storage.buffers)
    q = mx.broadcast_to(mx.array([1.0] + [0.0] * 31), (1, 2, 1, 32))
    output = wrapper._run_recurrent_fallback(
        q,
        q,
        mx.full((1, 2, 1, 4), 2, dtype=mx.float32),
        mx.ones((1, 2, 1)),
        mx.full((1, 2, 1), 0.5),
        _GDNForwardState(
            x=mx.zeros((1, 2, 4)),
            cu_seqlens=[0, 1, 2],
            num_requests=2,
            total_tokens=2,
            slot_ids=[2, 0],
            num_decode_requests=2,
        ),
    )
    expected = np.zeros((4, 1, 4, 32), dtype=np.float32)
    expected[[2, 0], ..., 0] = 1
    if reader == "storage":
        mx.eval(*storage.buffers)
    else:
        with mx.stream(mx.new_stream(mx.gpu)):
            observed = cache.recurrent_states[0] + 0
            mx.eval(observed)
        np.testing.assert_array_equal(np.array(observed), expected)
    # Read the original backing before evaluating output, which could hide a
    # missing cache-owner dependency. The fp16 conv state occupies 16 bytes.
    pages = storage.tensors["s0"].squeeze(dim=(1, 2))
    host_state = pages[:, 16:528].view(torch.float32).reshape(4, 1, 4, 32)
    np.testing.assert_array_equal(host_state.numpy(), expected)
    assert not storage.tensors["s1"].any()
    np.testing.assert_array_equal(np.array(output), 1)


def test_copy_cycles_snapshot_sources_and_deduplicate_aliases(monkeypatch):
    def no_runtime_bridge(*args, **kwargs):
        raise AssertionError("cache runtime must not cross the Torch/MLX bridge")

    storage = make_storage()
    monkeypatch.setattr(
        "vllm_metal.attention.caches.storage.torch_to_mlx", no_runtime_bridge
    )
    storage.tensors["a0"][1].fill_(1)
    storage.tensors["a0"][2].fill_(2)
    storage.tensors["a1"][1].fill_(3)
    storage.tensors["a1"][2].fill_(4)
    storage.copy_blocks([(1, 2), (2, 1)])
    mx.eval(*storage.buffers)
    for layer, expected in (("a0", (2, 1)), ("a1", (4, 3))):
        assert torch.all(storage.tensors[layer][1] == expected[0])
        assert torch.all(storage.tensors[layer][2] == expected[1])
    storage.zero_blocks([2])
    mx.eval(*storage.buffers)
    assert not storage.tensors["a0"][2].any()
    assert not storage.tensors["s1"][2].any()
    assert torch.all(storage.tensors["a0"][1] == 2)


def test_scatter_rows_writes_into_requested_block_slots():
    storage = make_storage(num_blocks=4)
    dst = [1, 3]
    rows = [
        mx.full((len(dst), *page.shape[1:]), i + 1, dtype=page.dtype)
        for i, page in enumerate(storage.pages)
    ]
    storage.zero_blocks(range(4))
    storage.scatter_rows(rows, dst)
    mx.eval(*storage.buffers)
    for i, page in enumerate(storage.pages):
        assert mx.array_equal(page[dst], rows[i])
        assert not page[[0, 2]].any().item()


def test_scatter_rows_rejects_row_count_mismatch():
    storage = make_storage(num_blocks=4)
    rows = [mx.zeros((1, 1), dtype=mx.uint8)]
    with pytest.raises(ValueError, match="one row array per page"):
        storage.scatter_rows(rows, [0])


def test_packed_kv_store_preserves_strides_and_shared_backing():
    storage = make_storage()
    cache = MetalPagedKVCache.from_upstream(storage, ["a0", "a1"])
    tensor = storage.tensors["a0"].transpose(1, 2)
    key, value = tensor.split(32, dim=-1)
    new_k, new_v = get_ops().reshape_and_cache(
        mx.full((1, 1, 32), 3, dtype=mx.float16),
        mx.full((1, 1, 32), 5, dtype=mx.float16),
        cache.key_caches[0],
        cache.value_caches[0],
        mx.array([35], dtype=mx.int64),
    )
    cache.replace_layer_cache(0, new_k, new_v)
    mx.eval(*storage.buffers)
    assert torch.all(key[2, 3] == 3)
    assert torch.all(value[2, 3] == 5)
    assert torch.all(key[2, 2] == 0)


def test_block_stride_spans_the_upstream_page():
    storage = make_storage()
    cache = MetalPagedKVCache.from_upstream(storage, ["a0", "a1"])
    page = storage.specs["a0"].page_size_bytes
    assert cache.block_stride_for_layer(1) == page // 2


def test_budget_above_buffer_limit_uses_shared_regions(monkeypatch):
    from types import SimpleNamespace

    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups

    from tests.stub_runner import make_cache_config
    from vllm_metal.tensor_bridge import torch_to_mlx
    from vllm_metal.v1.cache_policy import WorkerCachePlanner

    groups = make_storage().config.kv_cache_groups
    buffer_limit = 16_384
    imported = []

    def import_region(tensor):
        assert tensor.nbytes <= buffer_limit
        imported.append(tensor)
        return torch_to_mlx(tensor)

    monkeypatch.setattr(
        "vllm_metal.attention.caches.storage.torch_to_mlx", import_region
    )
    config = SimpleNamespace(
        attention_config=AttentionConfig(),
        cache_config=make_cache_config(gpu_memory_utilization=0.5),
    )
    runner = SimpleNamespace(
        is_hybrid=True,
        scheduler_memory_reporting_mode=lambda: "paged_attention_layout_budget",
        profile_run=lambda: 0,
    )
    planner = WorkerCachePlanner(
        SimpleNamespace(
            model_runner=runner,
            vllm_config=config,
            get_cache_block_size_bytes=lambda: 1,
        )
    )
    monkeypatch.setattr(planner, "get_model_memory_usage", lambda: 0)
    monkeypatch.setattr(
        mx,
        "device_info",
        lambda: {
            "max_recommended_working_set_size": 4 * buffer_limit,
            "max_buffer_length": buffer_limit,
        },
    )

    budget = planner.determine_available_memory()
    one_block = get_kv_cache_config_from_groups(config, groups, num_blocks=1)
    planned = get_kv_cache_config_from_groups(
        config, groups, num_blocks=budget // one_block.kv_cache_tensors[0].size
    )
    planned.kv_cache_layout = config.cache_config.kv_cache_layout
    storage = KVCacheStorage(planned)

    assert storage.nbytes == budget == 2 * buffer_limit
    assert len(imported) == len(storage.buffers) == 2
    assert len({tensor.untyped_storage().data_ptr() for tensor in imported}) == 1
    assert sum(buffer.nbytes for buffer in storage.buffers) == storage.nbytes
    assert storage.state_views(["s0", "s1"])[0][0].shape[0] == planned.num_blocks


def test_release_frees_the_backing_and_existing_views_see_reallocated_memory():
    storage = make_storage(num_blocks=64, with_state=False)
    tensor = storage.tensors["a0"]
    views = storage.views([tensor])
    offsets = storage.region_offsets

    storage.release()
    asleep = (storage.released, tensor.untyped_storage().nbytes())
    storage.reallocate()
    tensor.fill_(3)

    assert asleep == (True, 0)
    assert storage.region_offsets == offsets
    np.testing.assert_array_equal(np.array(views[0]), 3)


@pytest.fixture
def metal_residency_device():
    if (
        not mx.metal.is_available()
        or int(platform.mac_ver()[0].split(".")[0]) < 15
        or not mx.device_info()["device_name"].startswith("Apple M")
    ):
        pytest.skip("Requires residency sets on Apple Silicon")


def test_metal_residency_includes_each_physical_region_once(metal_residency_device):
    storage = make_storage()
    # Four logical layers overlay two distinct physical buffers.
    assert storage._residency.allocation_count == 2


def test_unavailable_residency_preserves_shared_kv_and_warns(monkeypatch, caplog):
    monkeypatch.setattr(
        get_ops(),
        "KVCacheResidency",
        lambda regions: SimpleNamespace(
            allocation_count=0, creation_error="driver refused the residency set"
        ),
    )
    storage = make_storage(with_state=False)
    tensor = storage.tensors["a0"]
    tensor.fill_(7)
    np.testing.assert_array_equal(np.array(storage.views([tensor])[0]), 7)
    assert any(
        record.levelname == "WARNING" and "driver refused" in record.getMessage()
        for record in caplog.records
    )


def _exercise_full_mlx_queue(probe_path: str) -> None:
    probe = ctypes.CDLL(probe_path)
    mx.set_wired_limit(16 << 20)
    mx.synchronize()
    probe.observe_kv_residency()
    # This new queue is created after the observers, including its first MLX set.
    with mx.stream(mx.new_stream(mx.gpu)):
        _check_kv_submissions(probe)


def _check_kv_submissions(probe) -> None:
    mx.synchronize()
    initial = probe.queue_set_count()
    assert 0 < initial < 32
    owner = make_storage()
    peer = make_storage()
    assert probe.queue_set_count() == initial

    probe.set_small_mlx_sets()
    buffers = []
    for i in range(40):
        if probe.mlx_set_count() == 32:
            break
        buf = mx.arange(4096, dtype=mx.float32) + i
        mx.eval(buf)
        buffers.append(buf)
    mx.synchronize()
    assert probe.mlx_set_count() == probe.queue_set_count() == 32

    def write_block(storage):
        before = probe.kv_buffer_uses()
        storage.tensors["a0"][0].fill_(7)
        storage.copy_blocks([(0, 1)])
        mx.eval(*storage.buffers)
        mx.synchronize()
        assert storage.tensors["a0"][1].eq(7).all()
        assert probe.kv_buffer_uses() > before

    write_block(owner)
    assert probe.kv_registered_buffers() == 4
    assert probe.kv_requests() == 1 and probe.kv_endings() == 0
    owner.release()
    write_block(peer)
    assert probe.kv_registered_buffers() == 2
    owner.reallocate()
    write_block(owner)
    assert probe.kv_registered_buffers() == 4
    owner.release()
    # Exercise more declarations than the per-buffer limit on *distinct* sets.
    ids = mx.array([0])
    row = mx.ones((1, 8))
    scratch = mx.zeros((2, 8))
    for _ in range(40):
        scratch = get_ops().gdn_state_scatter(scratch, row, ids)
    mx.eval(scratch)
    mx.synchronize()
    assert probe.max_uses_per_buffer() >= 40
    peer.release()
    assert probe.kv_registered_buffers() == 0
    assert probe.kv_requests() == probe.kv_endings() == 1
    before = probe.kv_buffer_uses()
    mx.eval(get_ops().gdn_state_scatter(scratch, row, ids))
    mx.synchronize()
    assert probe.kv_buffer_uses() == before


def test_kv_command_buffers_stay_resident_as_mlx_fills_its_queue(
    tmp_path, metal_residency_device
):
    # Isolate the Metal observers and the MLX allocator's process-wide test cap.
    if (
        shutil.which("xcrun") is None
        or subprocess.run(
            ["xcrun", "--find", "clang++"], capture_output=True
        ).returncode
    ):
        pytest.skip("Requires the Xcode C++ compiler for the Metal observation probe")
    mlx = Path(mx.__file__).parent
    probe = tmp_path / "kv_residency_probe.dylib"
    subprocess.run(
        [
            "xcrun",
            "clang++",
            "-std=c++20",
            "-DNDEBUG",
            "-fobjc-arc",
            "-dynamiclib",
            "-I",
            str(mlx / "include"),
            "-I",
            str(mlx / "include/metal_cpp"),
            str(Path(__file__).with_name("kv_residency_probe.mm")),
            "-L",
            str(mlx / "lib"),
            "-lmlx",
            f"-Wl,-rpath,{mlx / 'lib'}",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-o",
            str(probe),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from tests.attention.test_shared_cache_storage import "
            "_exercise_full_mlx_queue; _exercise_full_mlx_queue(sys.argv[1])",
            str(probe),
        ],
        cwd=Path(__file__).resolve().parents[2],
        env={
            **os.environ,
            "MTL_DEBUG_LAYER": "1",
            "MTL_DEBUG_LAYER_ERROR_MODE": "assert",
            "MLX_MAX_OPS_PER_BUFFER": "256",
        },
        check=True,
    )


def test_residency_is_released_on_sleep_and_covers_new_regions_on_wake(monkeypatch):
    requests = []

    class Residency:
        def __init__(self, regions):
            self.allocation_count = len(regions)
            requests.append([id(region) for region in regions])

    monkeypatch.setattr(get_ops(), "KVCacheResidency", Residency)
    storage = make_storage()
    original = [id(region) for region in storage.buffers]
    backing = storage.tensors["a0"].untyped_storage()
    size_at_release = []
    finalize(storage._residency, lambda: size_at_release.append(backing.nbytes()))
    storage.release()
    assert size_at_release == [storage.nbytes]
    storage.reallocate()
    assert requests == [original, [id(region) for region in storage.buffers]]


def test_reallocate_zeroes_pages_when_vllm_needs_kv_cache_zeroing():
    storage = make_storage(num_blocks=64)
    tensor = storage.tensors["a0"]
    views = storage.views([tensor])
    tensor.fill_(7)

    storage.release()
    storage.reallocate()

    np.testing.assert_array_equal(np.array(views[0]), 0)


def test_unbound_runtime_refuses_sleep_release():
    from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime

    runtime = SDPAPagedAttentionRuntime(block_size=16, dtype=mx.float32)

    with pytest.raises(RuntimeError, match="Shared KV storage"):
        runtime.release_kv_memory()


def test_state_gathers_read_slots_past_32_bit_offsets():
    """State component views stride inside a wider packed per-block page, so a
    slot's element offset is ``slot x page stride``. MLX gathers such views
    with 32-bit offsets and slots past the limit came back as garbage (#1112),
    as #1081 found for KV rows. This fixture imports an uninitialized backing
    directly, without requesting Metal residency for the full allocation.
    """
    from vllm_metal.attention.caches.state_cache import StateSlotArraysCache
    from vllm_metal.attention.caches.storage import CacheViews
    from vllm_metal.tensor_bridge import torch_to_mlx

    page = 1 << 20
    conv_row, rec_row = (2, 16), (1, 4, 8)
    num_slots = (1 << 31) // page + 2  # the last slot starts past INT32_MAX
    raw = torch.empty((num_slots, page), dtype=torch.uint8)
    conv_t = raw.as_strided((num_slots, *conv_row), (page, conv_row[1], 1))
    rec_t = raw.as_strided((num_slots, *rec_row), (page, 32, 8, 1), storage_offset=64)
    storage = SimpleNamespace(region_offsets=[0], buffers=[torch_to_mlx(raw)])
    cache = PagedStateCache(
        [CacheViews(storage, [conv_t]), CacheViews(storage, [rec_t])]
    )

    low, high = 3, num_slots - 1
    for slot, value in ((low, 5), (high, 9)):
        raw[slot, :32] = value
        raw[slot, 64:96] = value + 1

    ids = mx.array([low, high], dtype=mx.int32)
    arrays = StateSlotArraysCache(cache, 0, ids)
    for component, rows in ((0, (5, 9)), (1, (6, 10))):
        expected = np.stack(
            [np.full(arrays[component].shape[1:], v, np.uint8) for v in rows]
        )
        np.testing.assert_array_equal(np.array(arrays[component]), expected)

    # Slot copies read their sources through the same gather.
    cache.copy_slots([high], [1], [0])
    mx.eval(*storage.buffers)
    assert (raw[1, :32] == 9).all() and (raw[1, 64:96] == 10).all()


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_hybrid_layer_configs_publish_prefix_caching_policy(prefix_caching):
    from tests.stub_runner import (
        make_cache_config,
        make_gdn_hybrid_plan,
        make_stub_runner,
    )

    plan = make_gdn_hybrid_plan(
        2,
        [0],
        conv_kernel_dim=3,
        conv_dim=8,
        num_v_heads=1,
        value_head_dim=4,
        key_head_dim=4,
    )
    runner = make_stub_runner(
        is_hybrid=True,
        num_layers=2,
        num_kv_heads=1,
        head_dim=32,
        kv_cache_dtype=mx.float16,
        hybrid_runtime_plan=plan,
        cache_config=make_cache_config(
            block_size=16,
            mamba_block_size=16 if prefix_caching else 2048,
            enable_prefix_caching=prefix_caching,
        ),
    )
    layers = runner.get_kv_cache_layer_configs()
    attention = layers["layers.0.self_attn"]
    state = layers[f"layers.1.{plan.family.layer_name}"]
    assert attention.manager_cls is FullAttentionManager
    assert state.manager_cls is MambaManager
    assert state.manager_config.params.enable_prefix_caching is prefix_caching
    assert isinstance(state.spec, MambaSpec)
    group = KVCacheGroup.from_layers({"state": state})
    assert group.max_allocated_blocks_per_request(runner.vllm_config) == (
        2 if prefix_caching else 1
    )
