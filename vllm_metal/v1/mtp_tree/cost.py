# SPDX-License-Identifier: Apache-2.0
"""Measure realized reward per verification cycle without synchronizing MLX."""

import json
import os
from collections import Counter, defaultdict, deque
from hashlib import sha256
from math import isfinite, isqrt, sqrt
from pathlib import Path
from statistics import median
from time import perf_counter


def cost_key(checkpoint, args, device, config):
    """Use stable geometry and weight metadata, never a temporary PLE manifest."""
    import platform
    from importlib.metadata import version

    root = checkpoint.resolve()
    model = sha256((root / "config.json").read_bytes()).hexdigest()
    shards = []
    for file in sorted(root.glob("*.safetensors")):
        stat = file.stat()
        shards.append((file.name, stat.st_size, stat.st_mtime_ns))
    storage = getattr(args, "ple_storage", None) or {}
    cache = config.cache_config
    scheduler = config.scheduler_config
    return json.dumps(
        {
            "version": 6,
            "draft_sampling": getattr(
                config.speculative_config, "draft_sample_method", None
            ),
            "model": model,
            "weights": shards,
            "metal": [
                device.get(k) for k in ("device_name", "architecture", "memory_size")
            ],
            "runtime": [
                platform.mac_ver()[0],
                version("mlx"),
                version("mlx-vlm"),
                version("vllm"),
            ],
            "ple": [bool(storage), storage.get("cache_rows")],
            "layout": [
                str(config.model_config.dtype),
                str(cache.cache_dtype),
                str(cache.mamba_ssm_cache_dtype),
                cache.block_size,
            ],
            "scheduler": [
                scheduler.max_num_seqs,
                scheduler.max_num_batched_tokens,
                config.speculative_config.num_speculative_tokens,
            ],
            "offload": getattr(config.kv_transfer_config, "kv_connector", None),
        },
        sort_keys=True,
    )


class Budget:
    def __init__(self, signature):
        self.samples = defaultdict(lambda: deque(maxlen=32))
        self.reward = defaultdict(Counter)
        self.primary = defaultdict(Counter)
        self.lanes = {}
        self.stats = Counter()
        self.pending = None
        self.timer = None
        self.model = Counter()
        self.history = Counter()
        self.bins = 8
        self.validated = set()
        self.path = (
            Path.home()
            / ".cache"
            / "vllm-metal"
            / "mtp"
            / (sha256(signature.encode()).hexdigest() + ".json")
        )
        self.prior = {}
        self.plan_keys: dict[str, list] = {}
        try:
            data = json.loads(self.path.read_text())
            if isinstance(data, dict):
                keys = data.pop("plans", None)
                if isinstance(keys, dict):
                    self.plan_keys = keys
                self.prior = {
                    k: v
                    for k, v in data.items()
                    if isinstance(v, (int, float)) and 0 < v < 60 and isfinite(v)
                }
        except (OSError, ValueError):
            pass

    @staticmethod
    def suffix(tokens, generated):
        """Find the most recent repeated pair inside the request's own answer."""
        if generated < 5:
            return None
        # This only runs when a sibling is funded. Do not index the prompt
        # or a different request's answer here.
        for i in range(len(tokens) - 4, len(tokens) - generated, -1):
            if tokens[i] == tokens[-1] and tokens[i - 1] == tokens[-2]:
                return tokens[i + 1]
        return None

    def keep_model(self, confidence):
        import mlx.core as mx

        # Independent updates use the actual first target token regardless
        # of which edge was funded. Back off to rank mass for sparse buckets.
        lookup = [
            (self.model[i] + (i + 0.5) / self.bins) / (self.model[i, "n"] + 1)
            for i in range(self.bins)
        ]
        history = (self.history["ok"] + 1) / (self.history["n"] + 2)
        return (
            mx.array(lookup)[
                mx.minimum((confidence * self.bins).astype(mx.int32), self.bins - 1)
            ]
            > history
        )

    def parent(self, rid):
        # Compare misses observed at each depth on the same lanes.
        # A second-level alternative only helps when the primary matched.
        seen, hits, trials, seconds = self.lanes.get(rid, (0, 0, 0, 0))
        primary = (hits + 1) / (seen + 2)
        next_hit = (seconds + 1) / (trials + 2)
        return int(primary * (1 - next_hit) > 1 - primary)

    def calibrate(self, tree, outputs):
        for seg, out, level, parent in zip(
            tree.segments, outputs, tree.bins, tree.parents, strict=True
        ):
            self.stats["continuation_branch" if parent else "root_branch"] += 1
            if parent and (len(out) < 2 or out[0] != seg.draft_token_ids[0]):
                continue
            self.stats["sibling_hit"] += (
                len(out) > parent + 1 and out[parent] == seg.draft_token_ids[2]
            )
            if parent:
                self.model[level, "n"] += 1
                self.model[level] += out[1] == seg.draft_token_ids[2]
                self.stats["model_edge"] += 1
                continue
            candidate = tree.history.get(seg.req_id)
            primary, _, backup = seg.draft_token_ids
            if candidate and candidate[0] != primary:
                self.history["n"] += 1
                self.history["ok"] += candidate[0] == out[0]
                if candidate[0] == backup:
                    self.stats["history_edge"] += 1
                    self.stats["history_hit"] += out[0] == backup
                    continue
            self.model[level, "n"] += 1
            self.model[level] += out[0] == backup
            self.stats["model_edge"] += 1

    def save(self):
        costs = {
            k: median(t for t, _ in rows)
            for k, rows in self.samples.items()
            if len(rows) >= 3
        }
        costs.update(
            {
                "gpu/" + k: median(g for _, g in rows if g > 0)
                for k, rows in self.samples.items()
                if sum(g > 0 for _, g in rows) >= 3
            }
        )
        if not costs:
            return
        try:
            self.path.parent.mkdir(exist_ok=True, parents=True)
            tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
            entries: dict[str, object] = {**self.prior, **costs}
            if self.plan_keys:
                entries["plans"] = {
                    k: plan for k, plan in self.plan_keys.items() if k in entries
                }
            tmp.write_text(json.dumps(entries))
            tmp.replace(self.path)
        except OSError:
            self.stats["cache_error"] += 1

    def mark(self, tensor, *, start):
        if self.pending is None or self.pending[-1] is None:
            return tensor
        return self.pending[-1].mark(tensor, start)

    def observe(self, ctx):
        pending, self.pending = self.pending, None
        if pending is None:
            return
        ids, key, n, start, stamp = pending
        widths = n if isinstance(n, tuple) else (n,) * len(ids)
        if (
            ctx.prefill_reqs
            or ids != tuple(r for r, _ in ctx.decode_reqs)
            or tuple(len(s.draft_token_ids) for s in ctx.decode_segments) != widths
            or not all(ctx.decode_token_ids)
            or any(
                len(x) > (4 if key.endswith("/chain") else 3)
                for x in ctx.decode_token_ids
            )
        ):
            self.stats["clipped"] += 1
            return
        elapsed = perf_counter() - start
        gpu = stamp.seconds() if stamp is not None else 0
        if not 0 < elapsed < 60:
            return
        emitted = sum(map(len, ctx.decode_token_ids))
        rows = self.samples[key]
        # A new lane's first round can still pay for prefill and asynchronous
        # state publication. Count its tokens and acceptance, but don't price
        # the steady-state verifier using request setup time.
        steady = all(rid in self.lanes for rid in ids)
        if steady:
            rows.append((elapsed, gpu))
        if steady and len(rows) == 3 and key in self.prior:

            def stale(k, values):
                return (
                    k in self.prior
                    and values
                    and abs(median(values) / self.prior[k] - 1) > 0.20
                )

            if stale(key, [t for t, _ in rows]) or stale(
                "gpu/" + key, [g for _, g in rows if g > 0]
            ):
                self.stats["stale"] += 1
                self.prior.pop(key, None)
                self.prior.pop("gpu/" + key, None)
            else:
                self.stats["validated"] += 1
                self.validated.add(key)
        self.stats[f"rounds/{key}"] += 1
        self.stats[f"tokens/{key}"] += emitted
        self.stats[f"gpu_us/{key}"] += int(gpu * 1e6)
        self.stats[f"wall_us/{key}"] += int(elapsed * 1e6)
        # Price the primary under exactly the same target draws as each
        # alternative. A lucky short run must not lock in expensive widths.
        hits = sum(
            len(out) > 1 and out[0] == s.draft_token_ids[0]
            for s, out in zip(ctx.decode_segments, ctx.decode_token_ids, strict=True)
        )
        self.primary[key.rsplit("/", 1)[0]].update(hits=hits, lanes=len(ids))
        # Retain no request IDs outside the live batch.
        latest = {}
        for rid, seg, out in zip(
            ids, ctx.decode_segments, ctx.decode_token_ids, strict=True
        ):
            seen, ok, trials, seconds = self.lanes.get(rid, (0, 0, 0, 0))
            matched = len(out) > 1 and out[0] == seg.draft_token_ids[0]
            tested = matched and len(seg.draft_token_ids) >= 2
            latest[rid] = (
                seen + 1,
                ok + matched,
                trials + tested,
                seconds
                + (tested and len(out) > 2 and out[1] == seg.draft_token_ids[1]),
            )
        self.lanes = latest
        extra = emitted - len(ids) - hits
        # A linear three-proposal path has two possible additional
        # successes beyond the first edge. Price both with the same draws.
        self.reward[key].update(
            extra=extra,
            lanes=len(ids),
            third=sum(len(out) == 4 for out in ctx.decode_token_ids),
        )
        self.stats["extra/" + key] += extra

    def allocate(self, ids, caps, choice):
        """Compare prefix-closed subsets against the measured packed alternatives.

        A lane's second token is useful only if the first and second
        both match. Rank the incremental probabilities and price each
        possible total once. Never extend a clipped lane or split a tree.
        """
        if self.pending is None or choice == 3 or len(ids) < 2:
            return None
        prefix = self.pending[1].rsplit("/", 1)[0]
        pair = self.samples.get(prefix + "/1", ())
        chain = self.samples.get(prefix + "/2", ())
        if min(len(pair), len(chain)) < 3:
            return None
        # Even a guaranteed extra token cannot pay more than this.
        base = median(t for t, _ in pair)
        full = median(t for t, _ in chain)
        primary = self.primary[prefix]
        anchor = len(ids) * (1 + primary["hits"] / primary["lanes"])
        if choice == 1 and full >= base * (anchor + len(ids)) / anchor:
            return None
        rank = []
        for i, (rid, cap) in enumerate(zip(ids, caps, strict=True)):
            if cap < 2:
                continue
            seen, ok, n, hits = self.lanes.get(rid, (0, 0, 0, 0))
            rank.append(((ok + 1) / (seen + 2) * (hits + 1) / (n + 2), i))
        ranked = sorted(rank, reverse=True)
        if not ranked:
            return None
        best = anchor / base
        total = anchor
        winner = 0
        for size, (prob, _) in enumerate(ranked, 1):
            total += prob
            key = f"{prefix}/tail{size}"
            samples = self.samples.get(key, ())
            seconds = (
                median(t for t, _ in samples)
                if len(samples) >= 3
                else base + (full - base) * size / len(ids)
            )
            if total / seconds > best:
                best = total / seconds
                winner = size
        if not 0 < winner < len(ids):
            return None
        chosen = [1] * len(ids)
        for _, i in ranked[:winner]:
            chosen[i] = 2
        self.pending = (ids, f"{prefix}/tail{winner}", tuple(chosen), *self.pending[3:])
        self.stats["variable_windows"] += 1
        return chosen

    @staticmethod
    def _lower_bound(successes: int, count: int) -> float:
        p = successes / count
        return (successes + 0.5 - sqrt(count * p * (1 - p) + 0.25)) / (count + 1)

    @property
    def linear_three(self):
        return self.pending is not None and self.pending[1].endswith("/chain")

    def _prune_restarts(self, keys):
        """Reprice unobserved alternatives against the measured anchor pair.

        A second match requires the primary. The linear third match also
        requires it. A competing edge can at most rescue a miss. Recheck
        this ceiling whenever the primary rate or its measured cost changes.
        """
        pair = keys[1]
        if pair not in self.validated or len(self.samples[pair]) < 6:
            return
        primary = self.primary[pair.rsplit("/", 1)[0]]
        p = primary["hits"] / primary["lanes"]
        wall = median(t for t, _ in self.samples[pair])
        per_token = wall / (1 + p)
        for plan, ceiling in ((2, 1 + 2 * p), (3, 2 + p), ("chain", 1 + 3 * p)):
            key = keys.get(plan)
            if (
                key
                and not self.samples[key]
                and self.prior.get(key, 0) > ceiling * per_token
            ):
                del keys[plan]
                self.stats["deferred/" + str(plan)] += 1

    def select(self, ids, offsets, cap, mode, *, mixed=False):
        # Keep distinct kernel costs for different widths, active lanes,
        # sampling mode and logarithmic KV working sets.
        self.stats["eligible"] += 1
        prefix = f"{mode}/{len(ids)}/{max(offsets).bit_length()}"
        keys = {i: f"{prefix}/{i}" for i in range(1, min(cap, 3) + 1)}

        # A separate price for the same total row count. The deeper
        # path pays a further recursive MTP pass but may emit four tokens.
        chain = "chain"
        if cap >= 3 and not mixed:
            keys[chain] = f"{prefix}/chain"

        if not mixed:
            self._prune_restarts(keys)

        def rate(n):
            k = keys[n]
            rows = self.samples[k]
            wall = median(t for t, _ in rows)
            gpu = [g for _, g in rows if g > 0]
            if len(gpu) >= 3:
                # Price the GPU work plus the typical exposed host gap.
                gpu_cost = median(gpu)
                if k in self.validated and "gpu/" + k in self.prior:
                    gpu_cost = (len(gpu) * gpu_cost + self.prior["gpu/" + k]) / (
                        len(gpu) + 1
                    )
                wall = gpu_cost + max(0, median(t - g for t, g in rows if g > 0))
            if k in self.validated:
                wall = (len(rows) * wall + self.prior[k]) / (len(rows) + 1)
            c = self.reward[k]
            primary = self.primary[k.rsplit("/", 1)[0]]
            base = 1 + primary["hits"] / primary["lanes"]
            # One extra token is possible per lane, either on the
            # successor or on the sibling. Use a one-standard-error
            # Wilson lower bound for its incremental probability.
            count = c["lanes"]
            gain = self._lower_bound(c["extra"] - c["third"], count)
            if n == chain:
                gain += self._lower_bound(c["third"], count)
            return (base + gain) / wall

        # Probe contiguous blocks so the measured cost includes feedback
        # but isn't dominated by transitions from pair to tree.
        # Stop an uncompetitive probe as soon as even a perfect
        # continuation would not pay for it. Do not keep measuring wide
        # shapes on every batch change.
        choice = None
        pair_rate = None
        for n, k in keys.items():
            rows = self.samples[k]
            if len(rows) < 3:
                choice = n
                break
            if n == 1:
                # Establish a stable reference before probing wider layouts.
                if len(rows) < 6:
                    choice = 1
                    break
                continue
            max_rate = (4 if n == chain else 3) / median(t for t, _ in rows)
            if pair_rate is None:
                pair_rate = rate(1)
            if max_rate <= pair_rate:
                continue
            if k not in self.validated and len(rows) < 6:
                choice = n
                break
        if choice is None:
            choice = (
                1
                if len(keys) == 1
                else max(keys, key=lambda n: pair_rate if n == 1 else rate(n))
            )
            if choice != 1:
                # Periodically challenge a wide incumbent with the cheap
                # pair. Its cost must not remain frozen at startup.
                narrow = self.reward[keys[1]]["lanes"]
                wide = self.reward[keys[choice]]["lanes"]
                if wide * len(ids) > narrow * narrow:
                    choice = 1
        if mixed and cap >= 3:
            # Price a competing history edge separately from plain trees.
            # Keep the existing copy budget when the lane mix is uncalibrated
            # for the ordinary pair or a full-window copy is already useful.
            if len(self.samples[keys[1]]) < 3:
                return 1
            keys[3] = "mixed/" + keys[3]
            if len(self.samples[keys[3]]) < 3 or rate(3) > rate(1):
                choice = 3
            else:
                return 1
        # Wall time and realized acceptance are always recorded. Once the
        # pair has a full window, subsample GPU completion handlers, retaining
        # at least sqrt(window) observations per rolling window.
        key = keys[choice]
        rows = self.samples[key]
        sample = (
            choice != 1
            or len(rows) < rows.maxlen
            or self.stats["rounds/" + key] % isqrt(rows.maxlen) == 0
        )
        stamp = self.timer() if self.timer and sample else None
        width = 3 if choice == chain else choice
        self.pending = (ids, keys[choice], width, perf_counter(), stamp)
        self.stats[f"chosen/{choice}"] += 1
        return width
