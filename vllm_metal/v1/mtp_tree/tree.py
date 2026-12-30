# SPDX-License-Identifier: Apache-2.0
"""MTP candidate paths and reference target-draw traversal.

A parent precedes its children. Token 0 of the input span is the already
committed anchor. No sibling is a context token for another sibling.
"""

from dataclasses import dataclass

# The Metal layout uses path[16] per request, including the anchor.
MAX_TREE_ROWS = 16


@dataclass(frozen=True, slots=True)
class DraftTree:
    tokens: tuple[int, ...]
    parents: tuple[int, ...]

    def __post_init__(self):
        if len(self.tokens) != len(self.parents) or any(
            not 0 <= p < i for i, p in enumerate(self.parents, 1)
        ):
            raise ValueError("Each draft node must have an earlier parent")
        if len(set(zip(self.parents, self.tokens, strict=True))) != len(self.parents):
            raise ValueError("A parent cannot have duplicate child tokens")

    @property
    def paths(self):
        paths = [(0,)]
        for i, p in enumerate(self.parents, 1):
            paths.append((*paths[p], i))
        return paths

    def accept(self, decisions):
        if len(decisions) != len(self.tokens) + 1:
            raise ValueError("One target decision required per node")
        links = {
            (p, t): i
            for i, (p, t) in enumerate(zip(self.parents, self.tokens, strict=True), 1)
        }
        path = [0]
        while (child := links.get((path[-1], decisions[path[-1]]))) is not None:
            path.append(child)
        return path, [decisions[i] for i in path]


def allocate_nodes(masses, caps, budget):
    """Merge best-first frontiers. No child can outbid its parent."""
    from heapq import heappop, heappush

    if len(caps) != len(masses) or any(
        cap < 0 or cap > len(row) for cap, row in zip(caps, masses, strict=True)
    ):
        raise ValueError("Invalid forest capacity")
    counts = [0] * len(caps)
    frontier = []
    for i, cap in enumerate(caps):
        if cap:
            heappush(frontier, (-masses[i][0], i))
    for _ in range(min(budget, sum(caps))):
        _, lane = heappop(frontier)
        counts[lane] += 1
        if counts[lane] < caps[lane]:
            heappush(frontier, (-masses[lane][counts[lane]], lane))
    return counts


def merge_chain(edges, tokens, probability, *, limit=None):
    """Combine a deterministic lookup path with its model siblings.

    Existing edges keep their descendants even if a matching lookup promotes
    them above other nodes. The result is prefix-closed after any truncation.
    """
    if not tokens:
        return edges
    nodes = [tuple(edge) for edge in edges]
    links = {(p, t): j for j, (t, p, _) in enumerate(nodes, 1)}
    parent = 0
    copied = {}
    for token in tokens:
        child = links.get((parent, token))
        if child is None:
            nodes.append((token, parent, 0))
            child = len(nodes)
        copied[parent] = child
        parent = child

    # Bids are joint reach probabilities. Reserve the promoted child's
    # share first. Redistribute the remaining mass proportionally, keeping
    # the conditional probabilities below every unaffected edge intact.
    prior = [10_000_000, *(bid for _, _, bid in nodes)]
    bids = [prior[0]] + [0] * len(nodes)
    children = [[] for _ in prior]
    for i, (_, parent, _) in enumerate(nodes, 1):
        children[parent].append(i)
    for parent, siblings in enumerate(children):
        if not siblings:
            continue
        available = bids[parent]
        # A shortlist can omit successors. Keep their probability mass
        # unassigned and tolerate integer rounding of the GPU bids.
        total = max(prior[parent], sum(prior[i] for i in siblings))
        if (pinned := copied.get(parent)) is not None:
            siblings.remove(pinned)
            bids[pinned] = max(
                int(available * probability),
                prior[pinned] * available // max(total, 1),
            )
            available -= bids[pinned]
            total -= prior[pinned]
        if total:
            for i in siblings:
                bids[i] = prior[i] * available // total
    size = len(edges) if limit is None else limit
    old = sorted(range(len(nodes)), key=lambda i: -bids[i + 1])[:size]
    ordinals = {i + 1: j + 1 for j, i in enumerate(old)}
    ordinals[0] = 0
    return [(nodes[i][0], ordinals[nodes[i][1]], bids[i + 1]) for i in old]


def extend_sampled_prefix(edges, history, probability, limit):
    """Append lookup-only descendants without relabeling random draws.

    Only the *next* model bid competes with the next history bid. Its value
    was fixed before that proposal was drawn. A decision to fund this draw
    cannot depend on its token or a later draw, even if the paths coincide.
    Model nodes stay in their original order so the rejection sampler can
    keep using their conditional distributions after scheduler clipping.
    """
    if not history or not limit:
        return edges, limit
    links = {}
    chain = []
    model_count = 0
    parent = 0
    reach = 10_000_000
    for token in history:
        reach = int(reach * probability)
        while (
            not chain
            and (parent, token) not in links
            and model_count < limit
            and edges[model_count][2] >= reach
        ):
            t, p, _ = edges[model_count]
            model_count += 1
            links[p, t] = model_count
        child = links.get((parent, token))
        if child is None:
            if model_count + len(chain) == limit:
                break
            chain.append((token, parent, reach))
            child = model_count + len(chain)
        parent = child
    if not chain:
        return edges, limit
    # Once we enter the copy-only path, filling another model slot could
    # duplicate an edge. Never inspect the discarded draws to fill a gap.
    return edges[:model_count] + chain, model_count
