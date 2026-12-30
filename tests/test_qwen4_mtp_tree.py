# SPDX-License-Identifier: Apache-2.0
from itertools import product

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


def test_qsa_batch_invalidates_on_append_and_reorder():
    from vllm_metal.attention.context import PageRevision

    a, b, c = PageRevision([2]), PageRevision([2]), PageRevision([5])
    before = PageRevision.device_batch([a, b, c])
    assert PageRevision.device_batch([a, b, c]) is before
    b = b.extend_snapshot([7])
    assert PageRevision.device_batch([a, b, c]).tolist() == [[2, 0], [2, 7], [5, 0]]
    assert PageRevision.device_batch([a, c, b]).tolist() == [[2, 0], [5, 0], [2, 7]]
    assert before.tolist() == [[2], [2], [5]]
