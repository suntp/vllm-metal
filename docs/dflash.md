# Experimental DFlash serving

The following Qwen3 instructions apply to the original block drafter. For the separate Qwen4 path, see [Qwen4 DFlash2](#qwen4-dflash2).

This implements the first experimental serving stage of
[RFC #825](https://github.com/vllm-project/vllm-metal/issues/825): synchronous
DFlash drafting with native Metal block attention and
scheduler-owned KV. The standalone model qualification tools remain available.

The first reference checkpoint is
[z-lab/Qwen3-4B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16/tree/b74e3a329c4d963783143b1e970d95b002be72bd),
paired with Qwen3-4B. It has **five draft layers** and a 16-position block:
one anchor and 15 predictions. It does not fulfill the RFC's preferred
three-layer milestone. Quantized target conversions borrow their own actual
embedding and output projection; comparisons use that same target precision.

## Serve the qualified pair

```bash
vllm serve mlx-community/Qwen3-4B-4bit \
    --enable-prefix-caching --no-async-scheduling \
    --max-model-len 4096 --max-num-seqs 4 \
    --speculative-config '{"method":"dflash","model":"z-lab/Qwen3-4B-DFlash-b16","num_speculative_tokens":3}'
```

Use `temperature=0` without penalties, token constraints, or sample logprobs to
exercise drafting. Other requests use ordinary target sampling. The current
serving path requires a single-device Qwen3 text target, matching FP16 or BF16
target/draft activation precision, and a native cache block size (8, 16, or 32).
LoRA, TurboQuant, and KV offloading fail explicitly. Remove
`--kv-offloading-size` and any offloading connector from `--kv-transfer-config`;
the Metal offloader does not support restoring the target and draft cache groups.
For this checkpoint, the configured maximum draft width may be 1–15. Near the context limit,
requests continue with target-only decoding when a complete block cannot fit.

## Choose draft widths by batch size

DFlash also accepts vLLM's `num_speculative_tokens_per_batch_size` schedule.
For example, this drafts three tokens for one scheduled request and pauses
drafting for larger batches:

```bash
vllm serve mlx-community/Qwen3-4B-4bit \
    --enable-prefix-caching --no-async-scheduling \
    --max-model-len 4096 --max-num-seqs 4 \
    --speculative-config '{
      "method": "dflash",
      "model": "z-lab/Qwen3-4B-DFlash-b16",
      "num_speculative_tokens": 3,
      "num_speculative_tokens_per_batch_size": [[1, 1, 3], [2, 4, 0]]
    }'
```

Ranges are inclusive and count requests scheduled in the current step, including
prefill. The upstream scheduler validates the schedule, carries widths through
gaps and the tail, and caps them at `num_speculative_tokens`. Intermediate widths
such as `[[1,1,3],[2,2,1],[3,4,0]]` are supported too. Each selected width controls
the next proposals; verification still consumes the previously issued width.
The context-limit check uses the selected width, so a shorter block can still fit
when the maximum width cannot.

At K=0, target sampling continues and committed features still update draft KV.
This lets drafting resume on the next step without replaying the prefix. Draft
weights, capture/projection work, KV capacity, and maximum-width lookahead remain
allocated or active, so a paused drafter does not have target-only memory or cost.
Compiled callables are reused per encountered nonzero width. The first use of a
new width/batch shape can incur compilation; warm the tiers before measuring.

This is an explicit batch-size policy, not a learned confidence or cost planner.
Measure it on your workload: fixed-width drafting can be slower than the target
alone at higher concurrency. The default remains fixed-width when no schedule
is supplied.

## Cache lifecycle and validation

Draft weights load before memory profiling. Draft layer specs are included in
the scheduler's cache budget, and target/draft views share its `KVCacheStorage`.
Captured target features are projected once per committed position. The
compiled block reads that paged context and writes the anchor/masks into the
scheduler's lookahead slots; each query sees the whole block. After verification,
only committed target-feature rows enter draft context. These overwrite temporary
KV even for accepted draft tokens. Preemption and cancellation clear logical
coverage before pages or request IDs are reused.

Prefix caching is supported for synchronous serving. A fresh or resumed prefill
starts at the scheduler's common cache hit across target and draft layers, then
projects only the remaining target features. A missing block in either group
shortens the common hit and causes suffix recomputation. Cached full blocks stay
read-only; temporary draft slots and partial tails are not reusable prefixes.
The upstream speculative-decoding policy conservatively drops the last matched
block, so a hit can be shorter than the shared prompt.

All active requests populate committed draft KV, including sampled, constrained,
and zero-width fallback requests. Their prefixes can therefore serve later
greedy requests. All context writes in a batch finish before drafting from shared
pages. Reused request IDs adopt their new scheduler boundary after cleanup;
eviction and cache reset remain owned by the scheduler. A prefix beyond the
effective draft context limit continues with target-only decoding.

The full-prefix callable below is for qualification. Serving uses
`DFlashPagedCache.compile_draft`, passing cache views and fixed-width block
tables as graph inputs, so it does not gather or reproject the full prefix.
Different batch sizes can compile different graphs; context growth within the
configured limit does not change the block-table shape.

Run the real-checkpoint lifecycle test with:

```bash
pytest -m slow tests/e2e/test_block_draft_serving_e2e.py
pytest -m slow tests/e2e/test_block_draft_schedule_e2e.py
pytest -m slow tests/e2e/test_block_draft_prefix_caching_e2e.py -k dflash
python -m tools.check_parity --method dflash --model mlx-community/Qwen3-4B-4bit --max-tokens 32 --output-dir /path/to/new-parity-results
python -m tools.check_parity --method dflash --model mlx-community/Qwen3-4B-4bit --max-tokens 32 --batch-size 1 2 4 \
    --draft-schedule '[[1,1,3],[2,2,1],[3,4,0]]' \
    --output-dir /path/to/new-scheduled-parity-results
```

The prefix-caching test pins the reference target and draft revisions, compares
cache-enabled outputs with cache-disabled outputs, and requires actual cache
hits, reduced prefill work, and verified drafts after hits. It also exercises
shared prompts, fallback producers, cancellation, and cache-pressure resume in
both verification layouts. A separate preemption case retains cached pages and
requires a nonzero hit on resume. One deliberately incorrect draft candidate
forces rejection while preserving the original greedy output; this avoids
depending on the checkpoint making a natural mistake on repetitive prompts.
First-window assertions check the sampled anchor and absolute position and
compare first-proposal IDs with cache-disabled serving. They cover cold, cached,
and resumed prefills, where output parity alone could hide a draft-alignment
regression behind target corrections. These trained drafters are not expected
to have the near-perfect acceptance of an identical target/draft-model control.
It saves token IDs, prefill counts, and elapsed times
in pytest's temporary directory. These short cases do not establish general
bitwise losslessness or a speedup; the broader numerical limitations below remain.

The lifecycle tests check target-only parity, page boundaries, chunked prefill,
acceptance and rejection, constrained-cache preemption, cancellation, and
context-limit fallback. They also cover EOS, stop tokens, short output budgets,
and mixed batches with sampling/logprob fallback, including cache-page release
after completion.
The scheduled-width test covers shrinking/growing blocks, consecutive K=0 steps,
cancellation, and preemption/recomputation. The parity tool records selected
widths and verified drafts; a configured K=0 batch need not verify any drafts.
Floating-point reduction differences between single-token and multi-token target
forwards can change greedy choices near ties. Report exact matches separately
from mutual top-k agreement; the latter checks only the first differing token.

Add `--audit-continuations` to the parity command for the shared
[full-continuation audit](tools.md#speculative-decoding). It checks every
emitted token against both the serving verifier and a native replay of its
actual prefix. Any greedy mismatch fails, including mismatches after an initial
near tie; candidate ranks and score gaps remain diagnostics.

Measure throughput for your target, draft width, and workload before enabling
this experimental mode in a deployment.

## Model contract

- Checkpoint target layer ID `i` selects Hugging Face `hidden_states[i + 1]`.
  Intermediate entries are decoder outputs before final normalization; the
  final entry is **after** the target's final norm. Use `DFlashTargetCapture`
  to adapt the shared bridge's pre-norm outputs to this contract. It preserves
  order and duplicates, and applies the target norm only for a final-layer tap.
  The reference checkpoint's `[1, 9, 17, 25, 33]` maps to bridge indices
  `[2, 10, 18, 26, 34]` and needs no final normalization.
- Each block attends to the complete committed context and every position
  within its own block. Proposal logits come from slots 1 onward.
- The caller supplies the target projections and full-prefix features.
  The model stores no borrowed target weights or persistent KV state.
- The initial loader accepts a local, unsharded z-lab Qwen3 checkpoint with
  uniform FP32, FP16, or BF16 weights, full attention, and default RoPE.
  Incompatible tensor names, shapes, precision, non-finite weights, and
  unsupported checkpoint semantics fail explicitly.
- Target geometry checks establish structural compatibility. Use the target
  named by the checkpoint's model card; equal geometry alone does not establish
  tokenizer identity or training compatibility. `load_dflash` requires the
  target's configuration as `target_config` and checks it before loading weights.
- `draft_logits` accepts valid target token IDs, normally supplied by the target
  sampler, and does not read token values back to the CPU. Validate external
  token IDs with `draft.validate_anchors(anchors)` at the input boundary, outside
  the compiled or repeated draft forward. Shape and dtype checks remain in the
  forward; mask IDs and anchors are represented as int64 without narrowing.

## Reproduce the numerical comparison

Download these snapshots with the Hugging Face CLI; it prints each local path:

```bash
hf download mlx-community/Qwen3-4B-4bit \
    --revision 4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25
hf download z-lab/Qwen3-4B-DFlash-b16 \
    --revision b74e3a329c4d963783143b1e970d95b002be72bd
```

Save the official MIT-licensed
[model_mlx.py at 07ebd93](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model_mlx.py)
locally, then run from the repository's development environment:

```bash
python -m tools.dflash_parity \
    --target /path/to/target/snapshot \
    --draft /path/to/draft/snapshot \
    --reference /path/to/model_mlx.py \
    --output /path/to/new-results.json
```

The tool uses both capture implementations and compares eager and
compiled draft logits and greedy proposal IDs at batch sizes 1 and 2,
context lengths 17, 33, 65, 255, 256, 257, 769, 1022, 1023, 1024, and 1025,
and block sizes 2, 5, 8, 9, and 16.
It reuses the compiled callables across lengths, including attention dispatch
boundaries.
It records exact equality separately from the numerical tolerance
(`atol=rtol=1e-3`), rejects non-finite or incomplete comparisons,
and fails on any proposal mismatch. The report includes snapshot paths, native and
reference source hashes, and library versions. Use a new output file for each run.
If a checkpoint selects the final target layer, the tool normalizes the reference
hook's output to match the PyTorch/Hugging Face contract and records that adjustment
as `reference_final_norm_applied`. Independent tests compare captured features with
an actual Hugging Face Qwen3 forward, including the final layer and compiled replay.

This is forward parity, not generated-sequence parity or a performance benchmark.
The independent small-model tests also compare against explicit CPU attention
math and check that a causal block mask produces a different result.

## Remaining milestones

This is DFlash serving, not full DSpark support. A smaller qualified checkpoint,
DSpark serving integration (following [model/head qualification](dspark.md)),
confidence/cost-based planning, sampled verification, and
asynchronous execution remain separate roadmap items. Keep each
change independently reviewable and qualify its lifecycle and serving behavior.

## Qwen4 DFlash2

This opt-in experiment pairs the text backbone of Qwen4-35B-A3B with its
five-layer causal DFlash2 checkpoint. It shares the Qwen4 MTP target verifier
and runs the draft on MLX. Supply local model directories and keep the
checkpoint's original config and single BF16 safetensors file.

```bash
VLLM_METAL_MULTIMODAL_MODE=text-only VLLM_METAL_KV_OFFLOAD=1 \
vllm serve /path/to/qwen4-target \
    --language-model-only --dtype bfloat16 --mamba-ssm-cache-dtype float32 \
    --distributed-executor-backend uni --async-scheduling \
    --enable-prefix-caching --enable-chunked-prefill \
    --max-num-seqs 4 --block-size 16 --max-model-len 67584 --max-num-batched-tokens 4224 \
    --additional-config '{"ple_offload":{"mode":"on"}}' \
    --speculative-config '{"method":"dflash","model":"/path/to/qwen4-draft","num_speculative_tokens":7}'
```

The eight-position draft block holds one committed input and up to seven
candidate nodes. The scheduler may allocate fewer nodes. Siblings share a
parent and compete for the same output position. Each accepted token follows
a single path. Only that path updates the target and draft histories.

For longer verbatim continuations, set `num_speculative_tokens` to 15
in the same configuration. This raises the verification ceiling to 16
positions including the anchor. The model still proposes at most seven
tokens. The asynchronous scheduler can reserve extra space when every
stream has committed a full block or has a long prompt suffix with a
unique earlier occurrence. To start copying directly after prefill, the
worker also checks that the first target token matches the source. Every
stream must qualify. A mismatch, an ambiguous source, a state checkpoint
or limited output space can prevent extension. During a confirmed copy
the worker can skip draft scoring and advance the recurrent state along
one path. The target still verifies each token and only the accepted path
updates the history. Sampled proposals keep their original
distribution and width. Keep the seven-token setting for the original
verification ceiling.

The default `draft_sample_method` is `greedy`. It applies to draft selection.
For the measured target sampling settings, send `temperature=0.7`, `top_k=20`
and `top_p=0.95` without specifying a seed. With a full 2,048-token draft
window, native sampling and NAX, the worker builds independent trees and
shares a verification budget across requests. The default selector also
merges request-local suffix matches with model proposals and prices a small
set of nearby batch widths.

For experimental wide verification, include `"enable_adaptive_verification": true`
inside the DFlash2 speculative configuration. Omit it to keep the original
selector. On this MLX path the model configuration adapter passes the
request to the Metal proposer before scheduling. This does not require
CUDA graph capture. Use single-device text generation without LoRA,
sampling replay or auxiliary output.

For sampled requests, the experimental selector groups feasible
verification widths by projection tiles, attention partitions and HC plans.
It measures representative steps online and interpolates within a measured
span. Unmeasured spans use the next larger launch or a proportional estimate
above the measured range. Repeated observations at the same width estimate
the additional cost of attending to longer histories.

Sampling only uses bids reachable from funded draws. Cost observations
from clipped or mixed steps are excluded. Saved costs are checked
against live submissions before reuse.

The Qwen4 warmup compares ordinary routed projections with paired and
chained expert passes on representative wide matrices. A candidate must
match the reference and win both timing orders. A single request's longest
branching window determines recurrent state capacity, while projections
and QSA partitioning use the total number of verification rows.

For an unconstrained greedy target, send `temperature=0`. When the full
draft window is available and the batch supports native greedy selection,
the same NAX path can verify a tree. The worker ranks guesses deterministically
even when the server allows probabilistic drafts. At each node it takes the
target argmax over the valid vocabulary and follows the matching child, if
any. Greedy and sampled trees maintain separate verification cost estimates.
Mixed sampling modes or unsupported controls can fall back to chain
verification. Near ties can resolve differently across verification layouts.

A single greedy request keeps its available window, including any
confirmed copy. For concurrent greedy requests, the worker ranks candidates
by the probability of reaching them. It chooses the total width that
maximizes expected output per unit of work, including one guaranteed
target token per request. The work estimate includes a fixed cost, a
per-row cost and an extra charge for crossing a Q8 projection fragment.
Neither saved timings nor live measurements determine greedy width, even
when experimental wide verification is enabled. If a full Q8 fragment
fits, the device plan sets a lower bound to avoid extra attention
partitions at narrower widths.

When some requests use suffix matches and others rely on model guesses,
the two sources have different confidence estimates. The worker keeps
the shared model budget within the available slots and still assigns
individual slots by probability. This prevents a high copy rate from
shrinking the budget for the rest of the batch.

Calibration restarts when the active request set changes. Each verified
parent gives feedback about all its proposed children, including children
that did not fit the budget. Only verified tokens can be committed.
Changing batching, prompt chunking, cache hits or precision may change
the selected tokens, especially when the top logits are close.

To use probabilistic drafts, replace the speculative configuration in the
example with the following argument.

```bash
--speculative-config '{"method":"dflash","model":"/path/to/qwen4-draft","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```

For unseeded sampled trees the worker uses measured execution time to price verification widths.
It assigns nodes across requests one at a time. The score for a node is
fixed before drawing its token. The probability of that draw can reduce
the scores of its descendants, while the selected node stays funded. The worker draws
siblings without replacement. The rejection sampler uses their conditional
probabilities and preserves target mass outside the shortlist. A matching
suffix can extend the tree with a request-local history path. The sampler
can follow those extra edges after correction, but never uses them as
random model proposals. Unsupported sampling constraints can move verification
to the ordinary chain path.

For probabilistic DFlash2 proposals, the default verification method is
`standard`. To experiment with joint acceptance across a branch, add
`"rejection_sample_method":"block"` to the same speculative configuration.
This option supports native Top-k and Top-p sampling on a proposal tree.
A sampled child carries its prefix probability into the
next decision. Siblings compete for the residual distribution in draw
order. Copy-only edges can match the selected token without consuming
proposal probability. Ordinary chains retain their existing sampler.
Timing data is kept separately for the two verification methods.

With probabilistic drafts and block verification, a batch of seeded requests
can also use the native tree with the default width selector. Each request
receives an equal share of the batch budget before proposal draws. A clipped
request leaves its unused slots free. Timing samples and previous requests
do not set this share. Verification keys use the request seed, committed
output length and row within the tree. Reordering unchanged trees preserves
their draws. Changes to batch size, available context, model logits or tree
shape can still change the generated text for the same seed.

Seeded requests retain chain verification for the experimental adaptive
selector, standard rejection, deterministic drafts and batches that mix
seeded and unseeded sampling.

During continuous tree verification, GDN can retain a materialized root
and two sets of selected updates. A prefix checkpoint or request switch
uses the reconstructed state. This optimization leaves the logical cache
boundaries unchanged.

The draft projects the five target features with eight-bit affine weights
and uses four-bit affine projections in its five decoder layers. The
candidate shortlist is rescored with the target head. A rotating draft
history reserves one private block for uncommitted rows. The committed
history remains available when a proposal is discarded.
The target retains its own weights. Numerical results can vary with matrix
shape and attention partitioning. No Splash runtime is required.

The optional native extension can overlap the first three recurrent target
layers with scheduling for a single greedy request. For this local experiment,
build it with the same Python environment as the server. The extension uses
MLX 0.33.0 internals and must be rebuilt if the environment changes.

```sh
PYTHON="$(command -v python)" bash vllm_metal/metal/tree_replay/build.sh
```

A complete model-only proposal can start the first layer while the scheduler
receives the tree. The next two layers need the resolved PLE rows. Before
reuse, the worker checks the selected tree, request, history and state
bindings. It compares each new replay plan with the ordinary forward pass
on first use. Only the accepted path can update the cache. Clipped trees,
LoRA, unsupported layouts and installations without the extension use the
ordinary verifier. Full-model command replay remains experimental and is
excluded from serving.

The worker can reuse its private draft window after a matching local target
prefix hit. For eligible text prompts the async scheduler provides vLLM's
prefix hashes, including the cache salt. A matching draft snapshot can
survive changes in physical page numbers during an SSD restore. Only target
cache pages and recurrent state use the SSD connector. The draft window is
private to the worker. A restart or a missing snapshot rebuilds draft history
from the newly processed rows. This can affect acceptance. The tested scope
is text-only, single-device serving. The Qwen3 qualification and scheduling
claims above do not extend to this path.
