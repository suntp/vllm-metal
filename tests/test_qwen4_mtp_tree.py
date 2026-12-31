# SPDX-License-Identifier: Apache-2.0
from itertools import product
from types import SimpleNamespace

import pytest

from vllm_metal.v1.mtp_tree.tree import DraftTree


def test_tree_follows_target_draws_including_the_sibling():
    # The right child has a different conditional distribution. Changing
    # the left branch must not change this path or its probability.
    tree = DraftTree((1, 0, 2), (0, 1, 0))
    assert tree.paths == [(0,), (0, 1), (0, 1, 2), (0, 3)]
    for draws in product(range(3), repeat=4):
        path, tokens = tree.accept(draws)
        expected = [0]
        if draws[0] == 1:
            expected.extend([1, 2] if draws[1] == 0 else [1])
        elif draws[0] == 2:
            expected.append(3)
        assert path == expected
        assert tokens == [draws[i] for i in expected]


def test_dflash2_uses_qwen4_verification_only_for_its_own_target_and_draft(monkeypatch):
    from vllm_metal.patches.qwen4_registry import uses_qwen4_verifier

    target = SimpleNamespace(model_type="qwen4_moe")
    draft = SimpleNamespace(architectures=["DFlash2DraftModel"])
    spec = SimpleNamespace(
        method="dflash",
        target_model_config=SimpleNamespace(hf_config=target),
        draft_model_config=SimpleNamespace(hf_config=draft),
    )
    assert uses_qwen4_verifier(spec)

    from vllm_metal.patches.qwen4_registry import Qwen4MoeModelConfig

    spec.rejection_sample_method = "block"
    spec.num_speculative_tokens = 3
    spec.draft_sample_method = "probabilistic"
    config = SimpleNamespace(
        speculative_config=spec,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        model_config=SimpleNamespace(multimodal_config=None),
    )
    Qwen4MoeModelConfig.verify_and_update_config(config)
    monkeypatch.setenv("VLLM_METAL_BACKEND", "mlx")
    config.parallel_config = SimpleNamespace(
        pipeline_parallel_size=1, tensor_parallel_size=1
    )
    config.lora_config = None
    config.aux_output_config = SimpleNamespace(enabled=False)
    spec.enable_adaptive_verification = True
    Qwen4MoeModelConfig.verify_and_update_config(config)
    assert spec.enable_adaptive_verification
    assert not config.speculative_config.enable_adaptive_verification
    assert config.speculative_config._metal_adaptive_verification
    config.speculative_config = spec
    config.lora_config = object()
    with pytest.raises(ValueError, match="LoRA"):
        Qwen4MoeModelConfig.verify_and_update_config(config)
    spec.draft_sample_method = "greedy"
    with pytest.raises(NotImplementedError, match="probabilistic DFlash2"):
        Qwen4MoeModelConfig.verify_and_update_config(config)
    draft.architectures = ["DFlashQwen3ForCausalLM"]
    assert not uses_qwen4_verifier(spec)
    draft.architectures = ["DFlash2DraftModel"]
    target.model_type = "qwen3"
    assert not uses_qwen4_verifier(spec)


def test_ragged_forest_allocates_the_best_reachable_nodes():
    from vllm_metal.v1.mtp_tree.tree import allocate_nodes

    # A scheduler clip must discard descendants of the clipped parent.
    rows = [[0.92, 0.85, 0.69], [0.58, 0.22], [0.71, 0.6]]
    assert allocate_nodes(rows, [3, 2, 2], 5) == [3, 0, 2]
    assert allocate_nodes(rows, [1, 2, 2], 5) == [1, 2, 2]
    # A sibling and a cousin may both predict the same token.
    tree = DraftTree((2, 4, 3, 4, 5, 6, 7), (0, 1, 0, 3, 4, 2, 5))
    assert tree.accept([3, 4, 6, 4, 5, 7, 2, 9]) == (
        [0, 3, 4, 5, 7],
        [3, 4, 5, 7, 9],
    )


@pytest.mark.parametrize("invariant", [False, True])
def test_dflash_shared_page_keeps_each_prompt_tail(monkeypatch, invariant):
    from collections import Counter, OrderedDict

    import mlx.core as mx

    from vllm_metal.v1.qwen4_dflash import Qwen4DFlashProposer

    monkeypatch.setattr("vllm.envs.VLLM_BATCH_INVARIANT", invariant)
    with mx.stream(mx.cpu):
        worker = object.__new__(Qwen4DFlashProposer)

        projected = []

        def history_keys(x, _):
            projected.append(x.shape[0])
            return x[None, None]

        worker.model = SimpleNamespace(
            config={"sliding_window": 8},
            history_token_bytes=4,
            history_keys=history_keys,
        )
        worker.lanes = 1
        worker.config_cache = SimpleNamespace(
            prefix_match_unit=4, block_size=8, enable_prefix_caching=True
        )
        worker.cache_budget = SimpleNamespace(limit_bytes=4 * 8 * 4)
        worker.tree_budget = SimpleNamespace(stats=Counter())
        worker.snapshots = OrderedDict()
        # One full physical page and two private continuations of equal length.
        prefix = list(range(8))
        prompts = []
        states = {}
        batch = []
        for i in (1, 2):
            tokens = prefix + [i] * 4
            rid = str(i)
            states[rid] = SimpleNamespace(
                block_ids=[[7, 7 + i]], mrope_position_delta=None
            )
            prompts.append(
                SimpleNamespace(
                    req_id=rid,
                    start_pos=12,
                    prompt_len=13,
                    sampling_params=SimpleNamespace(temperature=0),
                    lora_id=None,
                    full_prompt_token_ids=tokens,
                    token_ids=[0],
                )
            )
            batch.append((rid, 8, mx.array(tokens[8:])[:, None], None))
        ctx = SimpleNamespace(
            request_states=states,
            prefill_reqs=prompts,
            decode_reqs=[],
            decode_segments=[],
            decode_token_ids=[],
            cu_seqlens=[0, 1, 2],
            num_decode_segments=0,
        )
        shared = mx.array(prefix).reshape(1, 1, 8, 1)
        worker.snapshots[worker._snapshot_key(ctx, prompts[0], 8)] = (shared,)
        worker.slots = {p.req_id: (8, shared) for p in prompts}
        worker._append_batch(ctx, batch)
        assert projected == ([4, 4] if invariant else [8])
        assert worker.snapshot_bytes == 16 * 4
        assert len(worker.snapshots) == 3
        worker.slots.clear()
        worker._collect_batch(ctx, mx.zeros((2, 1)))
        assert [worker.slots[p.req_id][1].reshape(-1).tolist() for p in prompts] == [
            p.full_prompt_token_ids[-8:] for p in prompts
        ]
        worker.slots.clear()
        prompts[0].full_prompt_token_ids[-1] = 77
        worker._collect_batch(ctx, mx.zeros((2, 1)))
        assert set(worker.slots) == {"2"}

        # The physical page can change when the archive restores a prefix.
        # Only the exact salted scheduler identity can follow a remap.
        state = states["2"]
        state.draft_prefix_hashes = (4, (b"a", b"b", b"c"))
        key = worker._snapshot_key(ctx, prompts[1], 12)
        assert key is not None
        state.block_ids = [[17, 19]]
        assert worker._snapshot_key(ctx, prompts[1], 12) == key
        state.draft_prefix_hashes = (4, (b"x", b"y", b"z"))
        assert worker._snapshot_key(ctx, prompts[1], 12) != key
        assert worker._snapshot_key(ctx, prompts[1], 11) is None

        # One projection covers a live window and both reusable anchors.
        worker.snapshots.clear()
        worker.slots.clear()
        worker.cache_budget.limit_bytes = 5 * 8 * 4
        ctx.prompt_checkpoints = {"2": 8}
        state.draft_prefix_hashes = (4, (b"a", b"b", b"c", b"d"))
        worker._append_batch(ctx, [("2", 0, mx.arange(16)[:, None], None)])
        for end in (8, 12, 16):
            key = worker._snapshot_key(ctx, prompts[1], end)
            snap = worker._window(worker.snapshots[key])
            assert snap.reshape(-1).tolist() == list(range(end - 8, end))


def test_dflash_archive_uses_the_whole_page_before_both_hash_tails():
    from collections import OrderedDict

    import mlx.core as mx

    from vllm_metal.v1.qwen4_dflash import Qwen4DFlashProposer

    with mx.stream(mx.cpu):
        worker = object.__new__(Qwen4DFlashProposer)
        worker.archive_prefixes = True
        worker.model = SimpleNamespace(
            config={
                "sliding_window": 8,
                "num_hidden_layers": 1,
                "num_key_value_heads": 1,
                "head_dim": 1,
            },
            history_token_bytes=4,
            history_keys=lambda x, _: x.T[None, :, :, None],
        )
        worker.lanes = 1
        worker.slots = {}
        worker._ring = None
        worker.snapshots = OrderedDict()
        worker.config_cache = SimpleNamespace(
            prefix_match_unit=2, block_size=8, enable_prefix_caching=True
        )
        worker.cache_budget = SimpleNamespace(limit_bytes=256, peak_bytes=0)
        p = SimpleNamespace(req_id="r", lora_id=None)
        state = SimpleNamespace(
            mrope_position_delta=None,
            draft_prefix_hashes=(2, tuple(bytes([i]) for i in range(7))),
        )
        ctx = SimpleNamespace(
            prefill_reqs=[p], request_states={"r": state}, prompt_checkpoints={"r": 10}
        )
        x = mx.arange(28).reshape(14, 2).astype(mx.bfloat16)
        worker._append_batch(ctx, [("r", 0, x, None)])
        digest = state.draft_prefix_hashes[1][3]
        frame = bytearray(b"".join(worker.export_snapshot(digest)))
        worker.snapshots.clear()
        worker.import_snapshot(b"another prefix", frame)
        assert not worker.snapshots
        worker.import_snapshot(digest, frame)
        (restored,) = worker.snapshots[8, digest]
        assert mx.array_equal(restored[0, :, :, 0], x[:8].T).item()
        assert worker.snapshot_bytes == 8 * worker.model.history_token_bytes


def test_tree_forward_scopes_cache_binding_for_sparse_steps(monkeypatch):
    import mlx.core as mx

    from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
    from vllm_metal.v1.model_runner import MetalModelRunner
    from vllm_metal.v1.qwen4_mtp_proposer import Qwen4MTPProposer

    name = "MLX_MAX_MB_PER_BUFFER"
    monkeypatch.delenv(name, raising=False)
    runtime = object.__new__(HybridPagedAttentionRuntime)
    runtime.storage = SimpleNamespace(nbytes=6 << 30)
    proposer = object.__new__(Qwen4MTPProposer)
    proposer.tree_budget = SimpleNamespace(pending=object())
    runner = SimpleNamespace(
        _drafter=proposer,
        _paged_attention_runtime=runtime,
    )

    def submit(prefill=()):
        scheduled = SimpleNamespace(
            scheduled_spec_decode_tokens={"a": [1, 2, 3, 4], "b": []}
        )
        with MetalModelRunner._paged_buffer_scope(
            runner, prefill, [("a", None), ("b", None)], scheduled
        ):
            return mx.config.get(name, -1)

    with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=70):
        assert submit() > 6144
        assert mx.config.get(name, -1) == 70
        prompt = SimpleNamespace(token_ids=[1], start_pos=0)
        assert submit([prompt]) == 70
        prompt.start_pos = 1
        assert submit([prompt]) == runtime.cache_binding_limit
        assert mx.config.get(name, -1) == 70
        prompt.token_ids *= 256
        assert submit([prompt]) == 70
        monkeypatch.setenv(name, "70")
        prompt.token_ids = [1]
        assert submit([prompt]) == 70
        assert submit() == 70


def test_qsa_batch_invalidates_on_append_and_reorder():
    from vllm_metal.attention.context import PageRevision

    a, b, c = PageRevision([2]), PageRevision([2]), PageRevision([5])
    before = PageRevision.device_batch([a, b, c])
    assert PageRevision.device_batch([a, b, c]) is before
    b = b.extend_snapshot([7])
    assert PageRevision.device_batch([a, b, c]).tolist() == [[2, 0], [2, 7], [5, 0]]
    assert PageRevision.device_batch([a, c, b]).tolist() == [[2, 0], [5, 0], [2, 7]]
    assert before.tolist() == [[2], [2], [5]]


def test_forest_pair_keeps_sampled_lane_mapping(monkeypatch):
    from vllm_metal.v1 import qwen4_dflash
    from vllm_metal.v1.mtp_tree import verify

    monkeypatch.setattr(verify, "TreeBatch", lambda *args, **kwargs: SimpleNamespace())
    worker = SimpleNamespace(
        forest={"a": DraftTree((10,), (0,)), "b": DraftTree((20,), (0,))},
        draw_cache=("labels", "probs", {"a": (0, 1), "b": (1, 1)}),
        _native=lambda _: True,
        _greedy=lambda _: False,
        block_verification=True,
        tree_budget=SimpleNamespace(stats={"bound/2": 0}),
    )
    segs = [
        SimpleNamespace(req_id=rid, draft_token_ids=[token])
        for rid, token in (("b", 20), ("a", 10))
    ]
    tree = qwen4_dflash.Qwen4DFlashProposer.bind_tree(worker, segs, (), True)
    assert tree is not None and tree.proposal == ("labels", "probs", (1, 0))
    assert not worker.forest and worker.draw_cache is None


def test_seeded_caps_avoid_partial_tiles_without_tie_breaking_by_lane():
    from vllm_metal.v1.mtp_tree.forest import _seeded_caps

    # Five lanes, each with three available guesses. Sixteen rows
    # leave one spare after the anchors and two guesses per lane.
    def limits(progress, *, total=None, ends=None):
        reqs = [
            (
                str(i),
                SimpleNamespace(
                    generated_tokens=n,
                    sampling_params=SimpleNamespace(
                        seed=7, max_tokens=ends[i] if ends else 16
                    ),
                    token_ids=[1],
                ),
            )
            for i, n in enumerate(progress)
        ]
        return _seeded_caps(
            reqs, [3] * len(reqs), 3 * len(reqs) if total is None else total
        )

    assert limits([0, 2, 2, 2, 2]) == [3, 2, 2, 2, 2]
    assert limits([2, 2, 2, 2, 0]) == [2, 2, 2, 2, 3]
    assert limits([0, 0, 2, 2, 2]) == [2] * 5
    assert limits([0] * 4) == [3] * 4
    # Trading the only guess in a pair must keep the total constant.
    # There is no catch-up to fund for a one-token lead or tied peers.
    assert limits([0, 2], total=2) == [2, 0]
    assert limits([2, 0], total=2) == [0, 2]
    assert limits([0, 2], total=2, ends=[8, 16]) == [1, 1]
    assert limits([0, 2], total=2, ends=[None, None]) == [1, 1]
    assert limits([0, 1], total=2) == [1, 1]
    assert limits([0, 0, 2], total=3) == [1, 1, 1]
    # Five anchors and two guesses each leave one slot. Only a remainder
    # already available before sampling may fund the extra guess.
    assert limits([2, 2, 0, 2, 2], total=11) == [2, 2, 3, 2, 2]
    assert limits([2, 2, 0, 2, 2], total=10) == [2] * 5


def test_seeded_draft_depth_keeps_paired_attention_and_shortlist_kernels():
    from vllm_metal.v1.mtp_tree.forest import seeded_draft_depth

    # Six lanes can reach only two children each. The anchor and an
    # additional position complete a pair. Splitting the history more
    # finely would change the proposal distribution at the same seed.
    assert seeded_draft_depth(6, 7, cores=20, heads=2) == 3
    assert seeded_draft_depth(6, 7, cores=40, heads=2) == 7
    # Even with unchanged partitions, 4 x 3 would switch to the small
    # vocabulary projection kernel. The next paired depth is safe.
    assert seeded_draft_depth(4, 7, cores=16, heads=2) == 5


def test_seeded_block_draws_follow_the_request_across_ragged_reordering():
    import mlx.core as mx
    from vllm import SamplingParams

    from vllm_metal.v1.mtp_tree.sampling import draw
    from vllm_metal.v1.mtp_tree.verify import TreeBatch
    from vllm_metal.v1.qwen4_dflash import Qwen4DFlashProposer

    if mx.default_device() != mx.gpu:
        pytest.skip("Requires Metal")
    worker = object.__new__(Qwen4DFlashProposer)
    worker.block_verification = True
    worker.sampled_budget = SimpleNamespace(adaptive=False)
    worker.model = SimpleNamespace(config={"vocab_size": 32})
    worker._controller = SimpleNamespace(draft_sampler=object())
    reqs = [
        (
            str(i),
            SimpleNamespace(
                sampling_params=SamplingParams(
                    seed=i, temperature=1, top_p=0.95, top_k=24
                ),
                generated_tokens=i + 1,
            ),
        )
        for i in range(3)
    ]
    assert worker._native(reqs)

    def no_engine_rng():
        raise AssertionError("Seeded block verification advanced the engine stream")

    def verify(order):
        batch = [reqs[i] for i in order]
        trees = [DraftTree(tuple(range(i + 1)), tuple(range(i + 1))) for i in order]
        segments = [
            SimpleNamespace(input_token_ids=(0, *t.tokens), cache_start_pos=10)
            for t in trees
        ]
        tree = TreeBatch(segments, batch, trees=trees)
        tree.block_verification = True
        tree.proposal = (
            mx.broadcast_to(mx.arange(16), (3, 3, 16)),
            mx.full((3, 3, 16), 1 / 16),
            order,
        )
        ps = [batch[i][1].sampling_params for i in tree.owners]
        # Include atoms outside the proposal support.
        logits = mx.broadcast_to(mx.arange(32, dtype=mx.float32) * 0.01, (len(ps), 32))
        tokens = draw(tree, logits, ps, 32, no_engine_rng, batch).tolist()
        # A lane entering after the proposal can invalidate the joint law.
        tree.proposal = None
        tree.submit(logits[None], batch, 32, no_engine_rng)
        assert all(tree.accepted())
        return {
            i: tokens[a:b]
            for i, a, b in zip(order, tree.starts[:-1], tree.starts[1:], strict=True)
        }

    assert verify((0, 1, 2)) == verify((2, 0, 1))
    reqs[0][1].sampling_params.seed = None
    assert not worker._native(reqs)
    worker.block_verification = False
    assert not worker._native(reqs[1:])


def test_dflash_greedy_follows_sibling_without_random_draws():
    import mlx.core as mx
    from vllm import SamplingParams

    from vllm_metal.v1.mtp_tree.verify import TreeBatch
    from vllm_metal.v1.qwen4_dflash import Qwen4DFlashProposer

    req = SimpleNamespace(
        sampling_params=SamplingParams(temperature=0), generated_tokens=0
    )
    reqs = [("a", req)]
    assert Qwen4DFlashProposer._greedy(reqs)
    nodes = DraftTree((1, 2, 2), (0, 1, 0))
    seg = SimpleNamespace(input_token_ids=(0, *nodes.tokens), cache_start_pos=4)
    batch = TreeBatch([seg], reqs, trees=[nodes])
    batch.greedy = True
    # The highest raw logit belongs to a padded vocabulary column.
    logits = mx.array(
        [
            [
                [0.0, 1.0, 2.0, 9.0],
                [0.0, 2.0, 1.0, 9.0],
                [0.0, 2.0, 1.0, 9.0],
                [2.0, 1.0, 0.0, 9.0],
            ]
        ]
    )

    def reject_rng():
        raise AssertionError("Greedy verification must not consume random draws")

    batch.submit(logits, reqs, 3, reject_rng)
    assert batch.accepted() == [[2, 0]]
    assert batch.rows.tolist()[:2] == [0, 3]
    req.sampling_params = SamplingParams(temperature=0, repetition_penalty=1.1)
    assert not Qwen4DFlashProposer._greedy(reqs)


def test_dflash_native_prefix_hash_follows_parents_and_stops_at_eos():
    import numpy as np

    ops = pytest.importorskip("vllm_metal.metal._tree_ops")
    if not hasattr(ops, "tree_indices"):
        pytest.skip("Rebuild the optional tree replay extension to test PLE hashing")

    # Both 5 and 7 follow the anchor 3. Only 7 is an ancestor of 11.
    # The previous EOS masks the older 13 for the anchor's trigram.
    result = np.empty(8, dtype=np.int64)
    ops.tree_indices(
        [3, 5, 7, 11],
        [0, 0, 2],
        [13, 0],
        0,
        np.array([1, 2, 4], dtype=np.int64),
        np.array([97, 97], dtype=np.int64),
        np.array([0, 97], dtype=np.int64),
        result,
    )
    expected = []
    for token, parent, grandparent in [(3, 0, 0), (5, 3, 0), (7, 3, 0), (11, 7, 3)]:
        pair = token ^ (parent * 2)
        expected.extend([pair, 97 + (pair ^ (grandparent * 4))])
    np.testing.assert_array_equal(result, expected)


def test_dflash_prefix_without_native_extension_falls_back(monkeypatch):
    import sys

    from vllm_metal.v1.qwen4_dflash import Qwen4DFlashProposer

    monkeypatch.setitem(sys.modules, "vllm_metal.metal._tree_ops", None)
    worker = SimpleNamespace(_prefix_body=object(), _prefix=None)
    assert Qwen4DFlashProposer.start_prefix(worker, None, None) is None
    assert worker._prefix_body is None


def test_dflash_prefix_requires_same_receipt_and_live_history():
    from vllm_metal.v1.mtp_tree.prefix import Flight, RecurrentPrefix

    slot = 3
    backing = object()
    cache = SimpleNamespace(
        conv_states=SimpleNamespace(backing=lambda i: backing),
        step_slot_ids=lambda ctx, i, n: [slot],
    )
    ple = SimpleNamespace(_state_cache=cache, _cache_idx=0)
    prefix = RecurrentPrefix([None, SimpleNamespace(ple=ple), None], 2, {})
    nodes = DraftTree((3, 8), (0, 0))
    seg = SimpleNamespace(req_id="a")
    tree = SimpleNamespace(
        trees=[nodes],
        segments=[seg],
        input_tokens=[5, 3, 8],
        greedy=True,
        max_rows=3,
        prefix_result=None,
    )
    history = [10, 11]
    ctx = SimpleNamespace(draft_tree=tree, ngram_context=[history])
    states = [(None, i, object(), object()) for i in range(3)]
    job = Flight(
        "a",
        5,
        states,
        (),
        None,
        [],
        history,
        tree=nodes,
        slot=(slot,),
        backing=backing,
        rest=[],
    )
    prefix.pending = job
    prefix.bind(tree)
    assert prefix.pending is None and tree.prefix_result is job
    assert prefix.ready(ctx) and job.same_states(states[1:], False)
    assert not job.same_states([(None, 0, states[0][2], object())], True)
    seg.req_id = "b"
    assert not job.matches(tree)
    seg.req_id = "a"
    tree.trees = [DraftTree(nodes.tokens, (0, 1))]
    assert not job.matches(tree)
    tree.trees = [nodes]
    slot += 1
    assert not prefix.ready(ctx)
    slot -= 1
    backing = object()
    assert not prefix.ready(ctx)
    prefix.pending = job
    prefix.clear()
    assert prefix.pending is None


def test_completed_prompt_joins_next_forest_without_moving_decode_rows(monkeypatch):
    import mlx.core as mx

    from vllm_metal.v1 import qwen4_dflash as df

    # The first lane commits two tokens. The new lane's first draw, not
    # its last prompt token, must seed its own independently capped draft.
    old, new = SimpleNamespace(token_ids=[3, 4]), SimpleNamespace(token_ids=[5, 6])
    ctx = SimpleNamespace(
        decode_reqs=[("old", old)],
        decode_segments=[SimpleNamespace(start_row=0, cache_start_pos=7)],
        decode_token_ids=[[3, 4]],
        prefill_reqs=[SimpleNamespace(req_id="new", start_pos=0, token_ids=[5])],
        prefill_token_ids=[6],
        prefill_result_modes=["final"],
        request_states={"new": new, "old": old},
        num_decode_segments=1,
        cu_seqlens=[0, 2, 3],
        num_speculative_tokens=3,
        verify_state_roots=(),
    )
    proposer = object.__new__(df.Qwen4DFlashProposer)
    proposer.tree_budget = proposer.greedy_budget = SimpleNamespace(
        observe=lambda *_a, **_kw: None
    )
    proposer._controller = SimpleNamespace(
        draft_sampler=None,
        draft_eligibility=lambda *_: df.DraftEligibility.ELIGIBLE,
    )
    proposer.depth = 3
    proposer.tree_current = proposer._ahead = None
    proposer.cache_budget = SimpleNamespace(limit_bytes=64, peak_bytes=0)
    proposer.snapshot_bytes = 0
    proposer.slots = {}
    proposer._draft_length = lambda rid, _: {"old": 2, "new": 1}[rid]
    proposer._greedy = lambda _: True
    proposer.model = SimpleNamespace(
        config={"sliding_window": 1, "block_size": 4},
        nax=True,
        history_token_bytes=4,
        score_batch=lambda _, anchors, ends, *_args: (anchors, ends),
    )

    def append(_, batch):
        for rid, pos, x, _token in batch:
            proposer.slots[rid] = pos + x.shape[0], x
        return [proposer.slots[rid][0] for rid, *_ in batch]

    proposer._append_batch = append
    monkeypatch.setattr(
        df,
        "propose_forest",
        lambda _, ctx, ids, scores, caps, **kw: (ids, scores, caps, kw["reqs"]),
    )
    with mx.stream(mx.cpu):
        ctx.target_hidden_states = mx.zeros((3, 1))
        # Joining a partially assembled prompt batch must not create a
        # tree before the existing requests have verified one.
        assert proposer._propose(ctx) is None
        proposer.tree_current = SimpleNamespace()
        assert proposer._propose(ctx) == (
            [4, 6],
            [9, 1],
            [2, 1],
            [("old", old), ("new", new)],
        )
        proposer.tree_current = SimpleNamespace()
        ctx.prefill_result_modes = ["intermediate"]
        assert proposer._propose(ctx) is None
