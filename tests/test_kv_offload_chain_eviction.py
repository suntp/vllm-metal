# SPDX-License-Identifier: Apache-2.0
"""Prefix reachability under the Metal filesystem tier's disk cap."""

import os
from contextlib import contextmanager
from pathlib import Path

import pytest
from vllm.v1.kv_offload.base import LookupResult, ReqContext, get_offload_block_hash
from vllm.v1.kv_offload.config import OffloadingGroupConfig

from tests.test_kv_offload_fs_tier import (
    BLOCK,
    FILE_BYTES,
    _fake_spec,
    _finish,
    _job,
    _key,
    _lookup,
    _removed_keys,
    _tier,
)
from vllm_metal.v1.kv_offload.block_io import read_parent
from vllm_metal.v1.kv_offload.fs_tier import (
    EVICTED_BLOCKS_METRIC,
    HYBRID_PAGE_BYTES_KEY,
)

A, B, C, D, X, Y, Z = map(_key, (b"A", b"B", b"C", b"D", b"X", b"Y", b"Z"))
CHILD_BYTES = FILE_BYTES + len(get_offload_block_hash(A))


@contextmanager
def _chain_tier(tmp_path, cap=0, *, hybrid=False):
    spec = _fake_spec(BLOCK)
    spec.config.groups = tuple(
        OffloadingGroupConfig(16, (f"layer{i}",), i, window)
        for i, window in enumerate((None, 1) if hybrid else (None,))
    )
    if hybrid:
        spec.config.extra_config[HYBRID_PAGE_BYTES_KEY] = {
            "page_bytes": [BLOCK],
            "valid_bytes": {"0": [BLOCK], "1": [128], "2": [64]},
        }
    tier = _tier(
        tmp_path, spec=spec, max_size_gib=cap / (1 << 30), enable_kv_events=True
    )
    try:
        yield tier
    finally:
        tier.shutdown()


def _transfer(tier, job_id, keys, *, req_id=None, load=False):
    job = _job(job_id, keys, 0, promotion=load)
    if req_id is not None:
        job.req_context = ReqContext(req_id=req_id)
    if load:
        tier.submit_load(job)
    else:
        tier.submit_store(job)
    assert _finish(tier, job_id).success


def _assert_store(tier, tmp_path, keys):
    files = set(tmp_path.rglob("*.bin"))
    assert files == {Path(tier.file_mapper.get_file_name(key)) for key in keys}
    assert tier._store_bytes == sum(path.stat().st_size for path in files)


def _finish_jobs(tier, job_ids):
    tier.drain_jobs()
    assert {
        job.job_id: job.success for job in tier.get_finished_jobs()
    } == dict.fromkeys(job_ids, True)


def test_restart_keeps_a_complete_hybrid_checkpoint(tmp_path: Path) -> None:
    a, b = _key(b"A", 1), _key(b"B", 1)
    with _chain_tier(tmp_path, hybrid=True) as tier:
        _transfer(tier, 1, [A, a])
        _transfer(tier, 2, [B, b])
        # Parallel writers completed both state pages after both KV pages.
        for t, key in enumerate((A, B, a, b), 1):
            os.utime(tier.file_mapper.get_file_name(key), (t, t))
        cap = tier._store_bytes // 2
    with _chain_tier(tmp_path, cap=cap, hybrid=True) as tier:
        _assert_store(tier, tmp_path, [B, b])


def test_store_continues_previous_store_and_promoted_prefix(tmp_path: Path) -> None:
    with _chain_tier(tmp_path) as tier:
        for job_id, key in enumerate((A, B), 1):
            job = _job(job_id, [key], 0)
            job.req_context = ReqContext(req_id="first")
            tier.submit_store(job)
        _finish_jobs(tier, [1, 2])
        _transfer(tier, 3, [A, B], req_id="next", load=True)
        _transfer(tier, 4, [C], req_id="next")
        parents = [read_parent(tier.file_mapper.get_file_name(k)) for k in (A, B, C)]
        assert parents == [None, get_offload_block_hash(A), get_offload_block_hash(B)]
        _assert_store(tier, tmp_path, [A, B, C])


def test_finished_request_does_not_link_a_reused_id(tmp_path: Path) -> None:
    with _chain_tier(tmp_path) as tier:
        job = _job(1, [A, B], 0)
        tier.submit_store(job)
        tier.on_request_finished(job.req_context)
        assert _finish(tier, 1).success
        _transfer(tier, 2, [X], req_id=job.req_context.req_id)
        assert read_parent(tier.file_mapper.get_file_name(X)) is None


def test_sliding_window_and_unknown_groups_stay_independent(tmp_path: Path) -> None:
    with _chain_tier(tmp_path, hybrid=True) as tier:
        # Interleave different payload sizes. Group 2 has no group config.
        keys = [A, _key(b"A", 1), _key(b"A", 2), B, _key(b"B", 1), _key(b"B", 2)]
        _transfer(tier, 1, keys)
        parents = [read_parent(tier.file_mapper.get_file_name(k)) for k in keys]
        assert parents == [None, None, None, get_offload_block_hash(A), None, None]
        _assert_store(tier, tmp_path, keys)


def test_missing_group_metadata_uses_plain_lru(tmp_path: Path) -> None:
    spec = _fake_spec(BLOCK)
    del spec.config.groups
    tier = _tier(tmp_path, spec=spec, max_size_gib=2 * FILE_BYTES / (1 << 30))
    try:
        _transfer(tier, 1, [A, B, C])
        _assert_store(tier, tmp_path, [B, C])
    finally:
        tier.shutdown()


def test_cap_trims_tail_and_leaves_a_hittable_prefix(tmp_path: Path) -> None:
    with _chain_tier(tmp_path, FILE_BYTES + 2 * CHILD_BYTES) as tier:
        _transfer(tier, 1, [A, B, C])
        _transfer(tier, 2, [X])
        _assert_store(tier, tmp_path, [A, B, X])
        ctx = ReqContext(req_id="probe")
        assert [_lookup(tier, k, ctx) for k in (A, B, C)] == [
            LookupResult.HIT,
            LookupResult.HIT,
            LookupResult.MISS,
        ]
        _transfer(tier, 3, [Y])
        _assert_store(tier, tmp_path, [A, X, Y])


def test_extension_cannot_displace_its_own_prefix(tmp_path: Path) -> None:
    # The last parent hash puts the chain one byte over the cap.
    with _chain_tier(tmp_path, FILE_BYTES + 2 * CHILD_BYTES - 1, hybrid=True) as tier:
        _transfer(tier, 1, [A, B], req_id="long")
        _transfer(tier, 2, [C], req_id="long")
        _assert_store(tier, tmp_path, [A, B])
        window = _key(b"D", 1)
        _transfer(tier, 3, [D, window], req_id="long")
        _assert_store(tier, tmp_path, [A, B, window])
        assert all(D not in event.keys for event in tier.take_events())
        assert tier._store_bytes <= tier._max_store_bytes


@pytest.mark.parametrize("promoted", [[C], [A, C]], ids=["tail", "middle_in_host"])
def test_load_of_tail_refreshes_ancestors_over_another_chain(
    tmp_path: Path, promoted
) -> None:
    with _chain_tier(tmp_path, 2 * FILE_BYTES + 3 * CHILD_BYTES) as tier:
        _transfer(tier, 1, [A, B, C])
        _transfer(tier, 2, [X, Y])
        # Skipping B in a promotion must preserve C's existing parent.
        _transfer(tier, 3, promoted, load=True)
        _transfer(tier, 4, [Z])
        _assert_store(tier, tmp_path, [A, B, C, X, Z])


def test_cascade_skips_pinned_child_until_load_finishes(tmp_path: Path) -> None:
    with _chain_tier(tmp_path, FILE_BYTES + 2 * CHILD_BYTES) as tier:
        _transfer(tier, 1, [A, B, C])
        ctx = ReqContext(req_id="probe")
        assert _lookup(tier, C, ctx) is LookupResult.HIT
        tier.submit_load(_job(2, [B], 1, promotion=True))
        # Force an interior victim. Its grandchild can be removed immediately.
        path = tier.file_mapper.get_file_name
        tier._store_index.move_to_end(path(A), last=False)
        tier.submit_store(_job(3, [X], 0))
        assert Path(path(B)).exists() and not Path(path(C)).exists()
        assert set(_removed_keys(tier)) == {A, C}
        assert tier.lookup(C, ctx) is LookupResult.MISS

        _finish_jobs(tier, [2, 3])
        _assert_store(tier, tmp_path, [X])
        assert _removed_keys(tier) == [B]
        assert tier.get_stats().reduce()[EVICTED_BLOCKS_METRIC] == 3


@pytest.mark.parametrize("missing", [True, False], ids=["missing", "corrupt"])
def test_failed_load_discards_unreachable_suffix(tmp_path: Path, missing: bool) -> None:
    with _chain_tier(tmp_path) as tier:
        _transfer(tier, 1, [A, B, C])
        bad = Path(tier.file_mapper.get_file_name(B))
        if missing:
            bad.unlink()
        else:
            os.truncate(bad, bad.stat().st_size - 1)
        load = _job(2, [A, B, C], 1, promotion=True)
        tier.submit_load(load)
        assert _finish(tier, 2).successful_keys == (A,)
        _assert_store(tier, tmp_path, [A])
        assert set(_removed_keys(tier)) == {B, C}
        _transfer(tier, 3, [B, C], req_id=load.req_context.req_id)
        _assert_store(tier, tmp_path, [A, B, C])
        assert read_parent(str(bad)) == get_offload_block_hash(A)


def test_restart_reaps_orphans_and_orders_by_newest_descendant(tmp_path: Path) -> None:
    with _chain_tier(tmp_path) as first:
        _transfer(first, 1, [A, B, C])
        _transfer(first, 2, [D])
        _transfer(first, 3, [X, Y, Z])
        path = first.file_mapper.get_file_name
        os.remove(path(X))
        # D is newer than both ancestors, but older than the tip of their chain.
        for i, key in enumerate((A, B, D, C), 1):
            os.utime(path(key), (i, i))

    with _chain_tier(tmp_path, FILE_BYTES + CHILD_BYTES) as second:
        _assert_store(second, tmp_path, [A, B])
        assert set(_removed_keys(second)) == {Y, Z, D, C}
        assert second.get_stats().reduce()[EVICTED_BLOCKS_METRIC] == 4
