# SPDX-License-Identifier: Apache-2.0
from itertools import product
from types import SimpleNamespace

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
        hybrid_runtime_plan=None,
        _forward_paged=lambda *_: mx.config.get(name, -1),
    )
    scheduled = SimpleNamespace(
        scheduled_spec_decode_tokens={"a": [1, 2, 3, 4], "b": []}
    )

    def submit(prefill=()):
        MetalModelRunner._start_paged_forward(
            runner, None, prefill, [("a", None), ("b", None)], scheduled
        )
        return runner._execute_model_state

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
