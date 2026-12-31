# SPDX-License-Identifier: Apache-2.0
"""Tests for the shared region, and the spec driving upstream's tiering."""

import mmap
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import numpy as np
import psutil
import pytest
import torch
from vllm.v1.kv_offload.base import (
    LookupResult,
    Medium,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

from tests.test_kv_offload_fs_tier import _key, _keys, _lookup
from vllm_metal.v1.kv_offload.config import AUTO_POOL_KEY
from vllm_metal.v1.kv_offload.fs_tier import (
    HYBRID_PAGE_BYTES_KEY,
    MetalFileSystemTierManager,
)
from vllm_metal.v1.kv_offload.persistence import PrefixPersistence
from vllm_metal.v1.kv_offload.shared_region import MetalSharedOffloadRegion
from vllm_metal.v1.kv_offload.spec import MetalTieringOffloadingSpec

_SPEC_LOGGER = "vllm_metal.v1.kv_offload.spec"

NUM_CHUNKS = 4
BLOCKS_PER_CHUNK = 2
BLOCK_BYTES = 1 << 14


def _region(engine_id=None, rank=None, num_chunks=NUM_CHUNKS):
    return MetalSharedOffloadRegion(
        engine_id=engine_id or uuid.uuid4().hex,
        num_chunks=num_chunks,
        rank=rank,
        kv_bytes_per_chunk=2 * mmap.PAGESIZE,
        cpu_page_size=2 * mmap.PAGESIZE,
    )


def _attach(storage, rank, engine_id):
    from tests.kv_offload_helpers import make_region

    return make_region(
        storage,
        blocks_per_chunk=BLOCKS_PER_CHUNK,
        num_cpu_chunks=NUM_CHUNKS,
        rank=rank,
        engine_id=engine_id,
    )


@pytest.mark.parametrize("turboquant", [False, True], ids=["fp16", "turboquant"])
def test_memoryview_round_trips_chunk_rows(turboquant: bool) -> None:
    """The fs tier reads and writes whole chunk rows through the
    scheduler-side memoryview; a load must restore from those bytes."""
    from tests import kv_offload_helpers as kv

    storage = kv.make_turboquant_storage() if turboquant else kv.make_storage()
    engine_id = f"test-{uuid.uuid4().hex[:8]}"
    worker = kv.make_worker(
        storage,
        blocks_per_chunk=BLOCKS_PER_CHUNK,
        num_cpu_chunks=NUM_CHUNKS,
        region=_attach(storage, 0, engine_id),
    )
    scheduler = _attach(storage, None, engine_id)
    view = scheduler.create_kv_memoryview()
    flat = view.cast("B")
    try:
        kv.randomize(storage)
        original = kv.snapshot_blocks(storage, [3, 4])
        assert worker.submit_store(
            1, kv.device_ptrs(worker, [3, 4]), CPULoadStoreSpec([1])
        )

        # Address rows as the fs tier does. Move chunk 1 to chunk 3, so
        # a carve that disagrees with the view cannot cancel out.
        assert view.strides is not None
        row = view.strides[0]
        stored = bytes(flat[row : 2 * row])
        assert any(stored)
        flat[3 * row : 4 * row] = stored
        flat[row : 2 * row] = b"\x00" * row

        kv.zero_blocks(storage, [3, 4])
        assert worker.submit_load(
            2, CPULoadStoreSpec([3]), kv.device_ptrs(worker, [3, 4])
        )
        for a, b in zip(original, kv.snapshot_blocks(storage, [3, 4]), strict=True):
            np.testing.assert_array_equal(a, b)
    finally:
        del flat, view
        worker.shutdown()
        scheduler.cleanup()


def test_region_registry_shares_and_releases() -> None:
    engine_id = f"test-{uuid.uuid4().hex[:8]}"
    a = _region(engine_id, 0)
    b = _region(engine_id)
    a._base[0] = 42
    assert int(b._base[0]) == 42

    other = _region()
    assert int(other._base[0]) == 0
    other.cleanup()

    # Releasing one attachment, even twice, keeps the buffer for the other.
    a.cleanup()
    a.cleanup()
    c = _region(engine_id)
    assert int(c._base[0]) == 42
    b.cleanup()
    c.cleanup()

    # After the last release a new attachment gets a fresh buffer.
    d = _region(engine_id)
    assert int(d._base[0]) == 0
    d.cleanup()


def test_chunk_advice_coalesces_only_adjacent_rows(monkeypatch):
    region = _region(num_chunks=8)
    stride = region.total_size_bytes // 8
    monkeypatch.setattr(mmap, "MADV_FREE_REUSABLE", 7, raising=False)
    monkeypatch.setattr(mmap, "MADV_FREE_REUSE", 8, raising=False)
    try:
        with patch.object(region._state, "mapping") as mapping:
            region.release_chunks([7, 2, 3, 2, 1])
            region.reuse_chunks([3, 1, 2, 7])
            assert mapping.madvise.call_args_list == [
                call(advice, start * stride, length * stride)
                for advice in (7, 8)
                for start, length in ((1, 3), (7, 1))
            ]

            # Neither operation is safe without a matching reuse call.
            monkeypatch.delattr(mmap, "MADV_FREE_REUSE")
            mapping.reset_mock()
            region.release_chunks([1])
            region.reuse_chunks([1])
            mapping.madvise.assert_not_called()
    finally:
        region.cleanup()


def test_released_region_frees_its_pages() -> None:
    """Sleep frees the pool in place. USS is the footprint on macOS."""
    region = _region(num_chunks=2048)
    sample = region.total_size_bytes
    try:
        # Random bytes, so the compressor cannot shrink the pages first.
        rng = np.random.default_rng(0)
        region._base.numpy()[:] = rng.integers(-128, 128, sample, dtype=np.int8)
        before = psutil.Process().memory_full_info().uss
        region.release_pages()
        released = psutil.Process().memory_full_info().uss
        assert before - released > sample // 2

        # Writes before reuse_pages are not counted and the kernel may drop
        # them. The pool is counted again once it is reused.
        region.reuse_pages()
        region._base.numpy()[:] = rng.integers(-128, 128, sample, dtype=np.int8)
        reused = psutil.Process().memory_full_info().uss
        assert reused - released > sample // 2
    finally:
        region.cleanup()


def test_failed_release_keeps_the_pool(caplog) -> None:
    """Freeing the pool is an optimisation, so a failure must not fail sleep."""
    region = _region()

    def refuse(advice):
        raise OSError("madvise refused")

    assert region._state is not None
    mapping = region._state.mapping
    region._state.mapping = SimpleNamespace(madvise=refuse)
    try:
        region._base[0] = 7
        region.release_pages()
        assert int(region._base[0]) == 7
        assert "Could not free" in caplog.text
    finally:
        region._state.mapping = mapping
        region.cleanup()


def test_failed_reuse_raises() -> None:
    """Wake must not go on: the kernel can drop writes to pages not taken back."""
    region = _region()

    def refuse(advice):
        raise OSError("madvise refused")

    assert region._state is not None
    mapping = region._state.mapping
    region._state.mapping = SimpleNamespace(madvise=refuse)
    try:
        with pytest.raises(OSError):
            region.reuse_pages()
    finally:
        region._state.mapping = mapping
        region.cleanup()


def test_released_pool_round_trips_after_reuse() -> None:
    """After wake the same views store and load, and the scheduler side
    reads the stored bytes, so the disk tier still sees them."""
    from tests import kv_offload_helpers as kv

    storage = kv.make_storage()
    engine_id = f"test-{uuid.uuid4().hex[:8]}"
    worker = kv.make_worker(
        storage,
        blocks_per_chunk=BLOCKS_PER_CHUNK,
        num_cpu_chunks=NUM_CHUNKS,
        region=_attach(storage, 0, engine_id),
    )
    scheduler = _attach(storage, None, engine_id)
    try:
        kv.randomize(storage)
        ptrs = kv.device_ptrs(worker, [3, 4])
        assert worker.submit_store(1, ptrs, CPULoadStoreSpec([1]))
        worker.release_host_pool()
        worker.restore_host_pool()

        kv.randomize(storage, seed=1)
        original = kv.snapshot_blocks(storage, [3, 4])
        assert worker.submit_store(2, ptrs, CPULoadStoreSpec([1]))
        row = scheduler.total_size_bytes // NUM_CHUNKS
        assert bytes(scheduler._base[row : 2 * row].numpy()) == bytes(
            worker.region._base[row : 2 * row].numpy()
        )
        assert any(scheduler._base[row : 2 * row].numpy())

        kv.zero_blocks(storage, [3, 4])
        assert worker.submit_load(3, CPULoadStoreSpec([1]), ptrs)
        for a, b in zip(original, kv.snapshot_blocks(storage, [3, 4]), strict=True):
            np.testing.assert_array_equal(a, b)
    finally:
        worker.shutdown()
        scheduler.cleanup()


def test_region_geometry_mismatch_rejected() -> None:
    engine_id = f"test-{uuid.uuid4().hex[:8]}"
    a = _region(engine_id, 0)
    try:
        with pytest.raises(ValueError, match="mismatched geometry"):
            _region(engine_id, num_chunks=NUM_CHUNKS + 1)
    finally:
        a.cleanup()


def test_empty_pool_rejected_before_registering() -> None:
    engine_id = f"test-{uuid.uuid4().hex[:8]}"
    with pytest.raises(ValueError, match="holds no chunks"):
        _region(engine_id, num_chunks=0)
    # Nothing was left in the registry under that id.
    region = _region(engine_id)
    assert int(region._base[0]) == 0
    region.cleanup()


def _offloading_config(
    blocks_per_chunk: int = 1,
    tokens_per_block: int = 16,
    extra_config: dict | None = None,
    enable_kv_cache_events: bool = False,
    max_model_len: int = 0,
):
    """A real ``OffloadingConfig``, built without a model download."""
    from vllm.v1.kv_offload.config import (
        OffloadingCacheConfig,
        OffloadingConfig,
        OffloadingGroupConfig,
        OffloadingModelConfig,
        OffloadingParallelConfig,
    )

    return OffloadingConfig(
        groups=(
            OffloadingGroupConfig(
                tokens_per_block=tokens_per_block, layer_names=("l0",), group_id=0
            ),
        ),
        worker_kv_bytes_per_block=BLOCK_BYTES,
        enable_kv_cache_events=enable_kv_cache_events,
        extra_config=extra_config or {"cpu_bytes_to_use": 64 << 20},
        engine_id=uuid.uuid4().hex,
        model=OffloadingModelConfig(
            name="test-model", dtype="float16", max_model_len=max_model_len
        ),
        cache=OffloadingCacheConfig(
            tokens_per_hash=tokens_per_block, blocks_per_chunk=blocks_per_chunk
        ),
        parallel=OffloadingParallelConfig(
            local_world_size=1,
            rank=0,
            world_size=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=0,
            is_parallelism_agnostic=True,
        ),
    )


@contextmanager
def _tiering(tmp_path, *, tiers=1, chunks=2, blocks_per_chunk=1, **extra):
    config = _offloading_config(
        blocks_per_chunk=blocks_per_chunk,
        enable_kv_cache_events=True,
        extra_config={
            "cpu_bytes_to_use": chunks * blocks_per_chunk * BLOCK_BYTES,
            "secondary_tiers": [
                {
                    "type": "fs",
                    "root_dir": str(tmp_path / str(i)),
                    "max_size_gib": 1,
                    "enable_kv_events": True,
                    "n_read_threads": 1,
                    "n_write_threads": 1,
                }
                for i in range(tiers)
            ],
            **extra,
        },
    )
    spec = MetalTieringOffloadingSpec(config)
    manager = spec.get_manager()
    try:
        yield spec, manager
    finally:
        manager.shutdown()


def _request(manager):
    ctx = ReqContext(req_id=uuid.uuid4().hex)
    manager.on_new_request(ctx)
    return ctx


def _drain(manager, pending=None):
    # End the submitting step, wait for IO, then poll in a fresh step.
    step = ScheduleEndContext(
        set(), set(), live_plan_req_ids={pending.req_id} if pending else set()
    )
    manager.on_schedule_end(step)
    for tier in manager.secondary_tiers:
        tier._pool.wait_idle()
    manager.on_schedule_end(step)


def _store(manager, keys):
    ctx = _request(manager)
    result = manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert result.keys_to_store == keys
    manager.complete_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
    _drain(manager)
    return ctx


def _promote(manager, keys):
    ctx = _request(manager)
    for key in keys:
        assert _lookup(manager.secondary_tiers[0], key, ctx) is LookupResult.HIT
        assert manager.lookup(key, ctx) is LookupResult.HIT_PENDING
    assert manager.commit_hits(keys, ctx) is not None
    _drain(manager, ctx)
    return ctx


def _counts(primary):
    """Free, evictable and write-pending chunks, respectively."""
    return (
        primary._get_num_free_chunks(),
        primary._num_evictable_cache_chunks,
        primary._num_write_pending_chunks,
    )


def test_staging_drops_after_cascade_and_reuses_the_slot_for_promotion(tmp_path):
    with _tiering(tmp_path, chunks=1) as (spec, manager):
        primary = manager.primary_tier
        (tier,) = manager.secondary_tiers
        assert isinstance(tier, MetalFileSystemTierManager)
        ctx = _request(manager)
        key = _key(b"prefix")
        pool = np.asarray(primary.get_kv_memoryview()).view(np.uint8)
        data = np.random.default_rng(0).integers(
            256, size=spec.kv_bytes_per_chunk, dtype=np.uint8
        )
        region = primary._mmap_region
        with patch.object(
            region, "release_chunks", wraps=region.release_chunks
        ) as release:
            result = manager.prepare_store([key], ctx, trigger=StoreTrigger.ON_COMPUTE)
            assert _counts(primary) == (0, 0, 1)
            pool[result.store_spec.chunk_ids] = data
            manager.complete_store([key], ctx, trigger=StoreTrigger.ON_COMPUTE)
            assert primary.lookup(key, ctx) is LookupResult.HIT
            assert _counts(primary) == (0, 0, 0)
            release.assert_not_called()
            _drain(manager)
            release.assert_called_once_with([0])
        assert primary.lookup(key, ctx) is LookupResult.MISS
        assert _counts(primary) == (1, 0, 0)
        assert [
            (e.medium, e.removed) for e in manager.take_events() if key in e.keys
        ] == [(Medium.CPU, False), (Medium.CPU, True), (Medium.STORAGE, False)]

        # Reoffering the same prefix must not gather the GPU pages a
        # second time. A subsequent promotion still needs a real slot.
        repeat = manager.prepare_store(
            [key], _request(manager), trigger=StoreTrigger.ON_COMPUTE
        )
        assert not repeat.keys_to_store
        assert _counts(primary) == (1, 0, 0)
        ctx = _request(manager)
        assert _lookup(tier, key, ctx) is LookupResult.HIT
        with patch.object(region, "reuse_chunks", wraps=region.reuse_chunks) as reuse:
            assert manager.lookup(key, ctx) is LookupResult.HIT_PENDING
            # Promotion claims the slot on a load worker.
            pool.fill(0)
            assert manager.commit_hits([key], ctx) is not None
            _drain(manager, ctx)
            reuse.assert_called_once()
            assert list(reuse.call_args.args[0]) == [0]
        assert manager.lookup(key, ctx) is LookupResult.HIT
        load = manager.prepare_load([key], ctx)
        np.testing.assert_array_equal(pool[load.chunk_ids[0]], data)
        manager.complete_load([key], ctx)
        assert _counts(primary) == (1, 0, 0)


def test_idle_prefills_defer_only_the_initial_miss(monkeypatch):
    from vllm_metal.v1.kv_offload import connector

    now = 0.0
    monkeypatch.setattr(connector, "time", SimpleNamespace(monotonic=lambda: now))
    batch = connector._ColdPrefills()
    pair = {"a", "b"}
    batch.begin_step(pair)
    assert batch.defer("a")
    batch.begin_step(pair)
    # B resolves first on the retry. Don't split the batch in reverse.
    assert batch.defer("b") and batch.defer("a")
    batch.begin_step(pair)
    assert not batch.defer("a") and not batch.defer("b")

    # Both probes start asynchronously. The first miss must not race
    # ahead while the other lookup is still pending.
    batch.begin_step({"c", "d"})
    batch.begin_step({"c", "d"})
    assert batch.defer("c")
    now += 2 * connector.sys.getswitchinterval()
    batch.begin_step({"c", "d"})
    assert not batch.defer("c") and not batch.defer("d")

    batch.begin_step(pair)
    assert batch.defer("b")
    now += 2 * connector.sys.getswitchinterval()
    batch.begin_step(pair)
    assert not batch.defer("b")
    batch.begin_step({"a"})
    assert not batch.defer("a")


def test_finishing_prefills_join_only_first_cold_miss(monkeypatch):
    from vllm_metal.v1.kv_offload import connector

    cls = connector.MetalOffloadingConnector
    conn = object.__new__(cls)
    conn._persistence = None
    conn._joining = set()
    conn._cold_prefills = connector._ColdPrefills()
    a, b = (SimpleNamespace(request_id=k) for k in ("a", "b"))
    monkeypatch.setattr(
        connector.OffloadingConnector,
        "get_num_new_matched_tokens",
        lambda self, req, local: (req.hit, False),
    )

    def step(left, right, *, local=0):
        a.hit, b.hit = left, right
        conn.plan_idle_prefills(())
        conn.plan_finishing_prefills({"a", "b"})
        return (
            conn.get_num_new_matched_tokens(a, local)[0],
            conn.get_num_new_matched_tokens(b, 0)[0],
        )

    assert step(None, None) == (None, None)
    assert step(0, None) == (None, None)
    # No waiting for a stalled peer after the first completed miss.
    assert step(0, None) == (0, None)
    conn._cold_prefills = connector._ColdPrefills()
    assert step(0, 16, local=4) == (0, 16)
    conn.plan_idle_prefills(())
    assert conn.get_num_new_matched_tokens(a, 0) == (0, False)


def test_stage_ahead_of_decode_peeks_without_consuming_recycled_pages():
    from unittest.mock import Mock

    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock

    from vllm_metal.v1.kv_offload.connector import MetalOffloadingConnector

    queue = FreeKVCacheBlockQueue([KVCacheBlock(i) for i in (4, 1, 7)])
    owner = Mock()
    pool = owner._kv_cache_manager.block_pool
    pool.free_block_queue = queue
    pool.get_num_free_blocks.return_value = 3
    storage = Mock(resident_blocks=4, growth_blocks=3)
    storage.config.num_blocks = 8
    storage.config.kv_cache_groups = [Mock()]
    storage.config.kv_cache_groups[0].block_size = 8
    storage.config.prefix_cacheable_group_ids = (0, 1)
    worker = SimpleNamespace(_engine_id="e", _scheduler_connectors={"e": owner})
    req = SimpleNamespace(num_prompt_tokens=6, num_computed_tokens=6, max_tokens=3)
    owner.connector_scheduler._req_status = {"r": SimpleNamespace(req=req)}
    step = SimpleNamespace(num_scheduled_tokens={"r": 6}, scheduled_new_reqs=[])
    # Two more tokens fit on the page after the sample from the prompt.
    MetalOffloadingConnector._stage_decode_pages(worker, storage, step)
    storage.prepare_growth.assert_not_called()
    req.max_tokens += 1
    MetalOffloadingConnector._stage_decode_pages(worker, storage, step)
    storage.prepare_growth.assert_called_once_with(5)
    storage.prepare_growth.reset_mock()
    req.num_prompt_tokens = 12
    MetalOffloadingConnector._stage_decode_pages(worker, storage, step)
    storage.prepare_growth.assert_not_called()
    step.scheduled_new_reqs = [SimpleNamespace(req_id="r")]
    MetalOffloadingConnector._stage_decode_pages(worker, storage, step)
    storage.prepare_growth.assert_called_once_with(5)
    assert [b.block_id for b in queue.popleft_n(3)] == [4, 1, 7]


def test_checkpoint_copy_headroom_respects_idle_and_release_fences():
    from unittest.mock import Mock

    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_metal.v1.kv_offload.connector import MetalOffloadingConnector

    # Two followers need one writable page per cache group. Pretend
    # a previous asynchronous step still holds the last published page.
    pool = Mock()
    pool.blocks = [
        SimpleNamespace(block_id=i, ref_cnt=0, block_hash=None) for i in range(16)
    ]
    pool.cached_block_hashes_by_block = pool._reuse_watchers = {}
    pool.blocks[5].ref_cnt = 1
    pool.get_usage.return_value = 0.1
    policy = SimpleNamespace(pool=pool, scheduler=SimpleNamespace(_req_status={}))
    owner = SimpleNamespace(_whole_page_policy=policy)
    worker = Mock(_engine_id="test", _scheduler_connectors={"test": owner})
    worker._vllm_config.scheduler_config.max_num_seqs = 3
    runtime = Mock()
    storage = runtime.storage
    storage.config.num_blocks = 16
    storage.config.prefix_cacheable_group_ids = (0, 1)
    storage.initial_blocks = storage.resident_blocks = 10
    storage.growth_blocks = 8
    out = SchedulerOutput.make_empty()
    out.finished_req_ids = {"done"}

    def reconcile():
        MetalOffloadingConnector.prepare_residency(worker, runtime, out)

    reconcile()  # Four free pages suffice.
    storage.resize_residency.assert_not_called()
    pool.blocks[6].ref_cnt = 1
    policy.scheduler._req_status["active"] = object()
    reconcile()
    storage.resize_residency.assert_not_called()
    policy.scheduler._req_status.clear()
    reconcile()
    storage.resize_residency.assert_called_once_with(15)
    storage.resize_residency.reset_mock()
    storage.resident_blocks = 16
    reconcile()
    storage.resize_residency.assert_not_called()
    pool.blocks[5].ref_cnt = pool.blocks[6].ref_cnt = 0
    pool.get_usage.return_value = 0
    reconcile()
    storage.resize_residency.assert_called_once_with(10)


def _hybrid_archive_config():
    from dataclasses import replace

    config = _offloading_config()
    full = config.groups[0]
    recurrent = replace(
        full, group_id=1, layer_names=("l1",), sliding_window_size_in_chunks=1
    )
    return replace(config, groups=(full, recurrent))


def test_residency_counts_intermediate_states_across_partial_prefix_hits():
    scheduler = SimpleNamespace(
        manager=SimpleNamespace(metal_config=_hybrid_archive_config()),
        config=SimpleNamespace(kv_group_configs=[SimpleNamespace(hashes_per_chunk=1)]),
        _req_status={
            key: SimpleNamespace(
                req=SimpleNamespace(num_prompt_tokens=64, num_computed_tokens=used)
            )
            for key, used in [("a", 16), ("b", 48)]
        },
    )
    policy = PrefixPersistence(scheduler, batch_tokens=32)
    # The 48 + 16 unmatched tokens advance four full pages, one intermediate
    # checkpoint and two terminal states. Retain room for the next wave.
    assert policy.pending_pages(["a", "b"], window=4) == 11
    # Six final pages fit, but the intermediate checkpoint needs a seventh.
    assert policy.pending_pages(["a", "b"], window=6) == 13
    assert policy.pending_pages(["a", "b"], window=7) == 6
    assert policy.pending_pages(["a", "b"], window=7, copy_pages=1) == 14
    # The same 64 remaining tokens can instead be two terminal steps.
    for status in scheduler._req_status.values():
        status.req.num_computed_tokens = 32
    assert policy.pending_pages(["a", "b"], window=6) == 6
    # One fine-grained prompt can also keep the previous hash. The other
    # has already computed it, so only its final checkpoint is pending.
    scheduler.config.kv_group_configs[0].hashes_per_chunk = 2
    scheduler._req_status["b"].req.num_computed_tokens = 48
    policy = PrefixPersistence(scheduler, batch_tokens=32)
    assert policy.pending_pages(["a", "b"], window=5) == 11


def test_archive_retains_partial_state_and_whole_page_fallback():
    scheduler = SimpleNamespace(
        manager=SimpleNamespace(metal_config=_hybrid_archive_config()),
        config=SimpleNamespace(
            kv_group_configs=[SimpleNamespace(hashes_per_chunk=2)],
            tokens_per_hash=8,
            supports_partial_tail=True,
        ),
    )
    policy = PrefixPersistence(scheduler, batch_tokens=32)
    available = {b"page", b"tail"}
    policy.pool = SimpleNamespace(
        num_gpu_blocks=16, get_cached_block=lambda key, groups: key in available
    )
    req = SimpleNamespace(
        num_prompt_tokens=32,
        num_computed_tokens=32,
        resumable=False,
        block_hashes=[b"a", b"page", b"tail", b"end"],
    )
    status = SimpleNamespace(req=req, max_offload_tokens=None)
    scheduler._req_status = {"short": status}
    handoffs = {"short": [(1, 3, 24)], "long": [(1, 5, 64)]}
    step = SimpleNamespace(
        finished_req_ids={"short"},
        num_scheduled_tokens={"short": 1, "long": 16},
        kv_connector_block_state=SimpleNamespace(boundary_state_offloads=handoffs),
    )
    view = policy.build(step, lambda output: output, {"short"})
    assert view.num_scheduled_tokens == {"long": 16}
    assert view.kv_connector_block_state.boundary_state_offloads == {
        "long": handoffs["long"]
    }
    assert step.num_scheduled_tokens["short"] == 1 and "short" in handoffs
    assert policy._retained == {b"tail": (b"page", b"tail"), b"page": (b"page",)}
    policy.reset()
    available.remove(b"tail")
    policy.remember(status)
    assert policy._retained == {b"page": (b"page",)}


def test_resident_prefix_archived_ahead_of_reuse(tmp_path):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        RequestOffloadState,
    )
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    from vllm_metal.v1.kv_offload import block_io

    with _tiering(tmp_path) as (_, manager):
        pool = BlockPool(4, True, 16)
        (block,) = pool.get_new_blocks(1)
        key = _key(b"resident")
        digest = key[:-4]
        pool._insert_block_hash(make_block_hash_with_group_id(digest, 0), block, 16)
        pool.free_blocks([block])
        rows = torch.zeros((4, BLOCK_BYTES), dtype=torch.uint8)
        rows[block.block_id].fill_(17)
        manager.primary_tier._mmap_region.bind_rows(rows)
        group = SimpleNamespace(group_idx=0, hashes_per_chunk=1, tokens_per_chunk=16)
        config = SimpleNamespace(
            kv_group_configs=[group], tokens_per_hash=16, supports_partial_tail=False
        )
        req = SimpleNamespace(
            request_id="a",
            num_tokens=17,
            num_prompt_tokens=17,
            num_computed_tokens=17,
            block_hashes=[digest],
            resumable=False,
            kv_transfer_params=None,
        )
        status = RequestOffloadState(config, req, _request(manager), None)
        assert list(status.group_states[0].offload_keys) == [key]
        scheduler = SimpleNamespace(
            manager=manager,
            config=config,
            _acquire_step=lambda: None,
            _req_status={"a": status},
            _block_id_to_pending_jobs={1: {1}},
        )
        policy = PrefixPersistence(scheduler, batch_tokens=16)
        policy.pool = pool
        # Only the unmatched tail needs private target pages.
        req.num_computed_tokens = 16
        assert policy.pending_pages(["a"], window=1) == 1
        req.num_computed_tokens = 17
        assert policy.pending_pages(["a"], window=1) == 0
        handoff = SimpleNamespace(boundary_state_offloads={"a": [(0, 1, 16)]})
        step = SimpleNamespace(
            num_scheduled_tokens={"a": 1},
            finished_req_ids={"a"},
            kv_connector_block_state=handoff,
        )

        def inspect(view):
            assert status.max_offload_tokens == 0
            assert not view.num_scheduled_tokens
            assert not view.kv_connector_block_state.boundary_state_offloads

        policy.build(step, inspect)
        # A resident step must still poll the manager. A pending store
        # must see the real cached-request table for its reuse fence.
        from vllm.v1.core.sched.output import SchedulerOutput

        resident = SchedulerOutput.make_empty()
        resident.scheduled_cached_reqs.req_ids = ["a"]
        resident.num_scheduled_tokens = {"a": 2}
        assert policy.build(resident, lambda v: v.scheduled_cached_reqs.req_ids) == [
            "a"
        ]
        scheduler._block_id_to_pending_jobs.clear()
        scheduler._current_batch_load_jobs = {}
        assert policy.build(resident, lambda v: v.scheduled_cached_reqs.req_ids) == []
        assert resident.scheduled_cached_reqs.req_ids == ["a"]
        assert status.max_offload_tokens is None
        assert step.num_scheduled_tokens and handoff.boundary_state_offloads
        tier = manager.secondary_tiers[0]
        assert policy.local_only(req, 16)
        assert status.group_states[0].num_hit_chunks == 1
        req.num_tokens = 32
        assert not policy.local_only(req, 16)
        req.num_tokens = 17
        status.transfer_jobs.add(1)
        assert not policy.local_only(req, 16)
        status.transfer_jobs.clear()
        # Two uncached pages precede the one-page archive. A single new
        # page still leaves a full archive of slack.
        policy.before_alloc(SimpleNamespace(num_prompt_tokens=16), 0)
        assert not tier._direct_writes
        # A sub-page continuation must not initiate an early write even
        # when just one uncached page remains.
        held = pool.get_new_blocks(1)
        policy.before_alloc(SimpleNamespace(num_prompt_tokens=1), 0)
        assert not tier._direct_writes
        pool.free_blocks(held)
        # The allocator will touch this shared page ahead of new allocations.
        policy.before_alloc(
            SimpleNamespace(num_prompt_tokens=48, block_hashes=[digest]), 16
        )
        assert not tier._direct_writes
        # Two new pages exhaust the slack. Start the write before the
        # allocator actually needs the third page.
        policy.before_alloc(req, 0)
        assert len(tier._direct_writes) == 1
        policy.remember(status)
        policy.before_alloc(req, 0)
        assert len(tier._direct_writes) == 1
        pool.get_new_blocks(3)
        rows.zero_()
        tier.drain_jobs()
        assert not list(tier.get_finished_jobs())
        restored = bytearray(BLOCK_BYTES)
        block_io.read_page(tier.file_mapper.get_file_name(key), memoryview(restored))
        assert restored == bytes([17]) * BLOCK_BYTES


def test_draft_and_boundary_are_charged_and_evicted_as_one_file(tmp_path):
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    from vllm_metal.v1.kv_offload import block_io

    with _tiering(tmp_path) as (_, manager):
        pool = BlockPool(2, True, 16)
        (block,) = pool.get_new_blocks(1)
        key = _key(b"draft")
        digest = key[:-4]
        pool._insert_block_hash(make_block_hash_with_group_id(digest, 0), block, 16)
        pool.free_blocks([block])
        tier = manager.secondary_tiers[0]
        window = b"one private window"
        tier.stream_region = SimpleNamespace(
            draft=SimpleNamespace(
                export_snapshot=lambda h: (window,) if h == digest else None
            )
        )
        rows = np.zeros((2, BLOCK_BYTES), dtype=np.uint8)
        assert tier.archive_resident(1, pool, rows, (), (0,), (digest,))
        tier.drain_jobs()
        assert not list(tier.get_finished_jobs())
        path = Path(tier.file_mapper.get_file_name(key))
        target = block_io.HEADER_BYTES + BLOCK_BYTES
        assert tier._store_bytes == path.stat().st_size == target + len(window)
        tier._evict_to(target)
        assert not path.exists() and tier._store_bytes == 0


def test_archive_pins_unchanged_group_until_checkpoint_is_complete(tmp_path):
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    with _tiering(tmp_path) as (_, manager):
        tier = manager.secondary_tiers[0]
        retained, other = _key(b"prefix"), _key(b"other")
        _store(manager, [retained])
        _store(manager, [other])
        tier._max_store_bytes = tier._store_bytes
        pool = BlockPool(2, True, 16)
        (block,) = pool.get_new_blocks(1)
        digest = retained[:-4]
        pool._insert_block_hash(make_block_hash_with_group_id(digest, 1), block, 16)
        pool.free_blocks([block])
        rows = np.zeros((2, BLOCK_BYTES), dtype=np.uint8)
        assert tier.archive_resident(42, pool, rows, (0,), (1,), (digest,))
        tier.drain_jobs()
        assert not list(tier.get_finished_jobs())
        assert {entry[1] for entry in tier._store_index.values()} == {
            retained,
            _key(b"prefix", 1),
        }


def test_streaming_auto_pool_covers_concurrent_target_pages(tmp_path):
    layout = {
        "num_blocks": 3,
        "page_bytes": [BLOCK_BYTES],
        "valid_bytes": {"0": [BLOCK_BYTES]},
    }
    extra = {HYBRID_PAGE_BYTES_KEY: layout}
    with _tiering(tmp_path, chunks=2, **extra) as (spec, _):
        assert spec.num_chunks == 2  # Respect an explicit host budget.
    extra[AUTO_POOL_KEY] = True
    with _tiering(tmp_path, chunks=2, **extra) as (spec, manager):
        assert spec.stream_pages
        assert manager.primary_tier._mmap_region.num_chunks == 3


def test_staging_drops_after_the_last_promoted_reader(tmp_path):
    with _tiering(tmp_path) as (spec, manager):
        key = _key(b"shared")
        primary = spec.get_manager().primary_tier
        region = primary._mmap_region
        tier = manager.secondary_tiers[0]
        tier.file_slots = region.file_slots
        pool = np.asarray(primary.get_kv_memoryview()).view(np.uint8)
        pool.fill(37)
        _store(manager, [key])
        pool.fill(0)
        ctx = _promote(manager, [key])
        assert not pool.any()
        assert list(region.file_slots.values()) == [tier.file_mapper.get_file_name(key)]
        # The live plan pins this slot until prepare_load takes ownership.
        assert _counts(primary) == (1, 0, 0)
        other = _request(manager)
        manager.prepare_load([key], ctx)
        manager.prepare_load([key], other)
        manager.complete_load([key], ctx)
        assert primary.lookup(key, other) is LookupResult.HIT
        assert region.file_slots
        manager.complete_load([key], other)
        assert not region.file_slots
        assert primary.lookup(key, other) is LookupResult.MISS
        assert _counts(primary) == (2, 0, 0)


@pytest.mark.parametrize("options", [{"tiers": 0}, {"keep_host_cache": True}])
def test_host_cache_preserves_ram_hits(tmp_path, options):
    with _tiering(tmp_path, **options) as (_, manager):
        key = _key(b"cached")
        ctx = _store(manager, [key])
        manager.prepare_load([key], ctx)
        manager.complete_load([key], ctx)
        assert manager.lookup(key, ctx) is LookupResult.HIT
        assert _counts(manager.primary_tier) == (1, 1, 0)


@pytest.mark.parametrize("second", ["pending", "skipped", "failed"])
def test_staging_requires_a_successful_store_on_each_tier(tmp_path, second):
    bp = {"backpressure_cls": "EMABackpressureDetector"}
    with _tiering(tmp_path, tiers=2, backpressure=bp) as (_, manager):
        first, last = manager.secondary_tiers
        key = _key(b"prefix")
        keys = [key]
        if second == "pending":
            delay = patch.object(last, "get_finished_jobs", return_value=[])
        elif second == "skipped":
            delay = patch.object(last.bp_detector, "should_store", return_value=False)
        else:
            path = Path(last.file_mapper.get_file_name(key))
            path.parent.parent.mkdir(parents=True, exist_ok=True)
            path.parent.touch()  # The last tier cannot create the block's directory.
            delay = nullcontext()
        with delay:
            ctx = _store(manager, keys)
        assert Path(first.file_mapper.get_file_name(key)).is_file()
        assert manager.primary_tier.lookup(key, ctx) is LookupResult.HIT
        _drain(manager)
        if second == "pending":
            assert manager.primary_tier.lookup(key, ctx) is LookupResult.MISS
            # A subsequent promotion only confirms the first tier's copy.
            ctx = _promote(manager, keys)
        manager.prepare_load(keys, ctx)
        manager.complete_load(keys, ctx)
        assert manager.primary_tier.lookup(key, ctx) is LookupResult.HIT
        assert _counts(manager.primary_tier) == (1, 1, 0)


def test_oversized_cascade_keeps_the_trimmed_tail_in_ram(tmp_path):
    with _tiering(tmp_path) as (_, manager):
        # The first file fits, but its child is evicted at job completion.
        tier = manager.secondary_tiers[0]
        tier._max_store_bytes = BLOCK_BYTES * 3 // 2
        first, last = _keys(2)
        ctx = _store(manager, [first, last])
        assert manager.primary_tier.lookup(first, ctx) is LookupResult.MISS
        assert manager.primary_tier.lookup(last, ctx) is LookupResult.HIT
        assert _counts(manager.primary_tier) == (1, 1, 0)


def test_file_eviction_revokes_persistence_before_last_read(tmp_path):
    with _tiering(tmp_path) as (_, manager):
        key = _key(b"evicted")
        _store(manager, [key])
        ctx = _promote(manager, [key])
        manager.prepare_load([key], ctx)
        manager.secondary_tiers[0]._evict_to(0)
        manager.complete_load([key], ctx)
        assert manager.primary_tier.lookup(key, ctx) is LookupResult.HIT
        assert _counts(manager.primary_tier) == (1, 1, 0)


@pytest.mark.parametrize("reset", [False, True], ids=["lru", "reset"])
def test_reallocated_key_cannot_reuse_a_previous_report(tmp_path, reset):
    with _tiering(tmp_path, chunks=1) as (_, manager):
        key = _key(b"reallocated")
        _store(manager, [key])
        plan = _promote(manager, [key])
        if reset:
            manager.reset_cache()
            manager.on_reset_flushed()
        else:
            # vLLM 0.36 pins a live plan until the consumer releases it.
            manager.commit_hits([], plan)
            _store(manager, [_key(b"replacement")])
        # No new cascade. The previous promotion's report must be gone.
        primary = manager.primary_tier
        ctx = _request(manager)
        assert primary.prepare_store(
            [key], ctx, trigger=StoreTrigger.ON_COMPUTE
        ).keys_to_store == [key]
        primary.complete_store([key], ctx, trigger=StoreTrigger.ON_COMPUTE)
        manager.prepare_load([key], ctx)
        manager.complete_load([key], ctx)
        assert primary.lookup(key, ctx) is LookupResult.HIT


@pytest.mark.parametrize("stream", [False, True])
def test_partial_promotion_releases_verified_prefix_and_repairs_corruption(
    tmp_path, stream
):
    with _tiering(tmp_path) as (_, manager):
        tier = manager.secondary_tiers[0]
        if stream:
            tier.file_slots = manager.primary_tier._mmap_region.file_slots
        keys = _keys(2)
        _store(manager, keys)
        first, last = keys
        path = Path(tier.file_mapper.get_file_name(last))
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        ctx = _promote(manager, keys)
        assert manager.lookup(first, ctx) is LookupResult.HIT
        assert manager.lookup(last, ctx) is LookupResult.MISS
        assert not path.exists()
        manager.prepare_load([first], ctx)
        manager.complete_load([first], ctx)
        assert _counts(manager.primary_tier) == (2, 0, 0)

        _store(manager, [last])
        ctx = _promote(manager, [last])
        assert manager.lookup(last, ctx) is LookupResult.HIT
        manager.prepare_load([last], ctx)
        manager.complete_load([last], ctx)
        assert _counts(manager.primary_tier) == (2, 0, 0)


@pytest.mark.parametrize("padded", [False, True], ids=["full", "hybrid"])
def test_worker_restores_staged_pages_from_disk_after_sleep(tmp_path, padded):
    from tests import kv_offload_helpers as kv

    storage = kv.make_storage(head_dim=64, block_size=16)
    page_sizes = [page.shape[1] for page in storage.pages]
    widths = [64, page_sizes[1] // 2] if padded else page_sizes
    extra = {}
    if padded:
        extra[HYBRID_PAGE_BYTES_KEY] = {
            "page_bytes": page_sizes,
            "valid_bytes": {"0": widths},
        }
    with _tiering(tmp_path, blocks_per_chunk=2, **extra) as (spec, manager):
        spec.bind_storage(storage)
        worker = spec.get_worker(kv.canonical_caches(storage))
        try:
            keys = _keys(2)
            blocks = [5, 1, 7, 3]
            kv.randomize(storage)
            expected = kv.snapshot_blocks(storage, blocks)
            ptrs = kv.device_ptrs(worker, blocks)
            ctx = _request(manager)
            result = manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
            assert worker.submit_store(1, ptrs, result.store_spec)
            manager.complete_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
            _drain(manager)
            assert _counts(manager.primary_tier) == (2, 0, 0)
            manager.reset_cache()
            worker.release_host_pool()
            worker.restore_host_pool()
            manager.on_reset_flushed()
            kv.zero_blocks(storage, blocks)
            ctx = _promote(manager, keys)
            assert worker.submit_load(2, manager.prepare_load(keys, ctx), ptrs)
            manager.complete_load(keys, ctx)
            assert _counts(manager.primary_tier) == (2, 0, 0)
            for before, after, width in zip(
                expected, kv.snapshot_blocks(storage, blocks), widths, strict=True
            ):
                before[:, width:] = 0
                np.testing.assert_array_equal(before, after)
        finally:
            worker.shutdown()


@pytest.mark.parametrize(
    ("blocks_per_chunk", "max_model_len", "disk_tier", "auto_pool", "needs"),
    [
        (1, 16 * 4097, True, False, 4097),
        (2, 32 * 2049, False, True, 2049),
        # Include the partial final chunk.
        (1, 16 * 4097 - 1, True, False, 4097),
    ],
)
def test_pool_under_one_request_warns(
    tmp_path,
    caplog,
    blocks_per_chunk: int,
    max_model_len: int,
    disk_tier: bool,
    auto_pool: bool,
    needs: int | None,
) -> None:
    """The 64 MiB pool holds 4096 blocks of 16 KiB."""
    extra_config: dict = {"cpu_bytes_to_use": 64 << 20}
    if disk_tier:
        extra_config["secondary_tiers"] = [
            {"type": "fs", "root_dir": str(tmp_path), "max_size_gib": 1}
        ]
    if auto_pool:
        extra_config[AUTO_POOL_KEY] = True
    config = _offloading_config(
        blocks_per_chunk=blocks_per_chunk,
        extra_config=extra_config,
        max_model_len=max_model_len,
    )
    spec = MetalTieringOffloadingSpec(config)
    assert spec.num_chunks == 4096 // blocks_per_chunk
    with caplog.at_level("WARNING", logger=_SPEC_LOGGER):
        spec.get_manager().shutdown()

    if needs is None:
        assert "host pool holds" not in caplog.text
        return
    assert f"one --max-model-len request needs {needs}." in caplog.text
    # Both cases need just over 1/16 GiB, rounded up to 0.07.
    assert "--kv-offloading-size to 0.07 GiB or more" in caplog.text
    assert ("can stall" in caplog.text) == disk_tier
    assert ("This is the default pool." in caplog.text) == auto_pool
    assert ("GiB or more, or use a shorter" in caplog.text) == (not auto_pool)


def test_reset_empties_the_host_pool_index() -> None:
    """Sleep frees the pool's pages. That is only safe because the connector's
    reset runs first and leaves no hit that would read them."""
    manager = MetalTieringOffloadingSpec(_offloading_config()).get_manager()
    try:
        ctx = ReqContext(req_id="r-sleep")
        manager.on_new_request(ctx)
        key = _key(b"slept")
        assert (
            manager.prepare_store([key], ctx, trigger=StoreTrigger.ON_COMPUTE)
            is not None
        )
        manager.complete_store([key], ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert manager.lookup(key, ctx) is LookupResult.HIT

        manager.reset_cache()
        assert manager.lookup(key, ctx) is LookupResult.MISS
    finally:
        manager.shutdown()
