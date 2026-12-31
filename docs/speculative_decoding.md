# Speculative Decoding

vllm-metal supports the following speculative decoding methods on the paged-attention
path. Use vLLM's [speculative decoding guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/)
for method behavior and configuration details.

| | MTP | Draft model | N-gram |
|---|---|---|---|
| `--speculative-config` method | `mtp` | `draft_model` | `ngram` |
| Target models | Gemma4, Qwen3.5-family GDN models and experimental Qwen4 MoE | Non-hybrid paged-attention models | Non-hybrid paged-attention models and hybrid GDN targets |
| Draft source | Matching Gemma4 assistant or Qwen MTP layer | Separate smaller model | Prompt and output token history |
| `num_speculative_tokens` | Configurable (2–3 typical) | Configurable (3–5 typical) | Configurable (3–5 typical) |
| Additional model weights | Assistant or MTP layer | Draft model | None |
| Additional KV cache | Gemma4 shares target KV. Qwen keeps request-local KV. | Second scheduler-managed cache | None |

Experimental [DFlash serving](dflash.md) is also available for a qualified Qwen3
target/draft pair, with scheduler-owned prefix reuse. It supports fixed widths and
vLLM's batch-size-based draft schedule, including K=0 pause/resume.

The experimental Qwen4 MoE path also accepts a compatible
`DFlash2DraftModel` through the same `dflash` method. See
[Qwen4 DFlash2](dflash.md#qwen4-dflash2) for its separate cache and
sampling constraints.

Experimental [DSpark serving](dspark.md) uses the same scheduler-owned cache
lifecycle with DSpark's own embeddings and Markov prediction head. It supports
scheduler-owned prefix reuse and verifies greedy proposals on the target.

These methods currently have these Metal-specific constraints:

- All methods draft plain greedy requests (`temperature=0`). See the
  [Qwen MTP sampling rules](#sampling-and-request-admission) for random requests
  and per-request fallback.
- The MLX worker can fill asynchronous draft slots for text-only dense
  N-gram and Qwen4 MTP with the single-process executor and no KV
  connector. Qwen4 uses the stock scheduler for both deterministic and
  probabilistic drafts. The worker resolves reserved slots from the preceding step
  after committing the accepted path. Dynamic depth, prompt copies,
  output limits and recurrent checkpoints can all shorten the proposal.
  Unused reservations do not count as attempted drafts.
- Pipeline parallelism is not supported with speculative decoding.
- Qwen3.5-family MTP supports mixed image and text batches on the native MLX
  multimodal path when the adapter can reproduce the target output head. Other
  speculative methods require text-only batches for multi-token verification.
- Heterogeneous draft vocabularies are not supported.
- `long_prefill_token_threshold`, when set, must be at least
  `1 + num_speculative_tokens`.

## Qwen4 MoE

MTP is off by default, including for checkpoints with an embedded MTP head.
Enable it through vLLM's `--speculative-config` or the corresponding Python
`speculative_config` argument. The native head shares the target embedding
and output head. Greedy and plain random text requests can draft, including
after a prefix hit. By default, the head proposes deterministic tokens. The target draws
from the requested distribution at each valid position. A mismatch emits
the target draw and ends the window. See
[sampling and request admission](#sampling-and-request-admission) for the
supported options and fallback behavior.
The draft cache, including QSA index keys, consumes part of the KV budget.
vLLM allocates one raw QSA ring per request. The draft budget estimate counts
only growing attention pages per block. Actual target storage, including those
rings, still takes priority when the worker binds the shared allocation.

```bash
vllm serve /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --trust-remote-code --max-num-seqs 1 --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' --mamba-ssm-cache-dtype float32 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

The target can reuse [aligned prefixes](configuration.md#qwen4-prefix-caching).
With [MTP checkpoints](kv_offloading.md#asynchronous-qwen4-mtp) the
draft head can restore committed history at a complete page boundary.
Otherwise it starts a fresh request-local cache at the first uncached
position, so acceptance can change. Verification still uses the target's full context. Drafts stop at
recurrent state checkpoints so the next request can reuse committed state.
During prefill, the head updates its cache without requesting lookahead.
It starts proposing on the first decode-only step. This keeps a new prompt
admitted on the next scheduler tick on the same prefill path at either depth.

For local Qwen4 MTP, the drafter keeps its own KV state. Prefix hashes cover
only target tokens, so two prompts can share a complete page even when the
following token differs. External KV transfer and KV events keep the upstream
hash policy.

Use the same FP32 recurrent state for both sides of a greedy comparison.
`num_speculative_tokens` limits the entire proposal, including copies.
Automatic depth starts at one recurrent draft on a miss. To fix the recurrent
depth at three while reserving a larger copy window, use
`--speculative-config '{"method":"mtp","num_speculative_tokens":127,"num_speculative_tokens_per_batch_size":[[1,4,3]]}'`.
Metal uses positive Dynamic SD entries as the recurrent depth. Prompt
copies can use the global maximum in synchronous mode. The asynchronous
worker is also bounded by the slots vLLM reserved for that batch. A zero
entry parks both. The scheduler may shorten
a window at a checkpoint or output boundary. Verification replaces speculative
history with committed target rows and retains only complete index groups.
Wider windows can reduce throughput when acceptance is low.

On multi-request decode steps the draft layer packs the newly committed rows
and recurrent feedback for shared projections and expert evaluation. Each
request attends to its own cache. If the combined reservation exceeds the
budget, the worker admits draft updates in request order.

On NAX devices, a long verification window can share matrix projections
with other requests, including shorter windows, in a pure decode batch
of at least six rows. Uniform multi-request windows have the same minimum.
Each QSA row retains its own causal end and request page table. A change of reduction
order can change greedy tokens near a tie. Setting `VLLM_BATCH_INVARIANT=1`
keeps the per-depth projections. Wide verification uses the fused HC
matrix at 64 or more rows. The routed MoE also needs enough routes for
MLX's sorted matrix reduction (128 rows with 256 experts and top-8).
The first use compares each fused result with its reference bit for bit.
A mismatch keeps the reference for that shape. The 64-row threshold
also requires at least one request to have a verification width above
three. Attention still observes each request's own causal boundaries.

When several cached prompts have short sparse tails, QSA can project
the tails together while keeping preceding one-token decode rows separate.
This only changes projections. Cache ownership and positions stay with
the scheduler's original requests.


Eligible two-row batches and wide verification windows with 8 to 16
rows can use one affine matrix for the HC up projection. A 16-row NAX
tile interleaves the four stream gates and writes only the live rows.
The worker checks the fused result against the original MLX projection
of the same matrix followed by stream mixing. MLX can round the
dequantized weights to BF16 on this path. Projecting each depth
separately can instead use FP32 dequantization. Greedy tokens may
change even when the fused and unfused matrix results match exactly.

K=1 verification can also combine GDN rollback and convolution state updates across requests, using each layer's
own block mapping. On a local worker, consecutive two-row
windows can reuse the accepted GDN state directly. Request order, positions
and every layer's physical slots must match. For multiple requests the
two-row kernel retains the first recurrent state and the second row's
solved update. It applies that update inside the next compatible step only
for requests that accepted both rows. A change of layout, a checkpoint or
a cache transfer can still materialize the accepted state for paged
writeback. Capture, acceptance and resume each check their first result
against the original path for each batch width.

Qwen4 MTP normally reuses a continuation after matching at least 12 committed
tokens in the same request. New searches prefer the longest match up to
24 tokens, breaking ties by recency. A sparse index records one four-token
key every nine tokens. A 12-token match always contains one such key.
A request with an established match can continue copying while peers
start. The remaining peers can start together with 6–13 generated tokens
if each independently matches at least six tokens at a unique location in
its own prompt, with room for at least 12 drafts.
Lookup runs automatically when at least two
draft slots are available. The scheduler limit, distance to a state
checkpoint and remaining output allowance minus one all apply. For
example, a scheduler limit of 15 permits one recurrent draft on a miss
and up to 15 copied tokens on a match. With per-row commit, different requests can
copy, use the MTP head, or reach a checkpoint in the same batch. The
target verifies each proposal. Requests that copy or park release their
draft KV and resume from the next available target position. Mixed prefill
updates draft state without issuing speculative tokens.

A dedicated trusted server can opt into worker-local reuse of completed
outputs with `--speculative-config '{"method":"mtp","num_speculative_tokens":127,"suffix_decoding_corpus_tokens":32768}'`.
MTP keeps the corpus off when both upstream suffix limits are at their
defaults or either is zero. Set a nondefault positive corpus size to opt in.
The worker evicts whole outputs when either the token or request limit would be exceeded.
Only explicitly participating requests with the same nonempty
`vllm_xargs.qwen4_corpus_scope` can share. Use a trusted gateway to set
the scope and enforce access control separately. The worker cannot see
cache salts, cancellation reasons or frontend filtering. Keep this
disabled on shared services. Greedy text ending at the output limit,
EOS or a stop token is eligible. Requests with stop strings, adapters or
structured output are excluded. The corpus excludes prompt and terminal
stop IDs. To avoid long guesses from unpredictable completions, a producer
needs at least 12 first-draft hits and at least 12 hits per miss on eligible
decode steps. Old outputs are evicted first.
The configured bound counts tokens, with additional host index overhead.

With multiple draft slots, per-row MTP selects depth automatically
unless a Dynamic SD schedule is supplied. Use a constant schedule of one
for fixed depth one. The local controller does not require enabling
vLLM's CUDA graph verification option. With per-row commits the worker estimates
the chance of reaching each draft position from the current batch’s
observed acceptances, separately
for recurrent drafts, local copies and scoped copies. For each observed vector of widths, it divides
committed tokens by elapsed time, including drafting and rollback.
It interpolates costs and estimates accepted prefixes for unseen vectors.

This experimental branch also prices short verification trees for local
asynchronous Qwen4 sampling with BF16 activations, FP32 recurrent state,
per-row commits, NAX and the coarse draft head. For example, use
`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`.
The reservation permits up to three candidate nodes. The first two form
a chain. A third slot can hold an alternative to the first token, either
a second model candidate or a request-local history match. Lanes with more
expected misses at the second depth can instead put their spare edge
under the primary candidate. A short suffix
can only compete for this alternative slot. It cannot start a long copy.

The worker samples the target distribution at each node and follows
matching edges until a miss, stop or output limit. The accepted path
determines the GDN state, convolution history, QSA writes and the hidden
rows used by the next draft. Draft layers can run while the host resolves
the path. Padding stays private to the draft cache and is trimmed before
the next proposal. The three-node tree can commit at most three tokens
including the correction or bonus.

The worker measures the GPU span of target command buffers and elapsed
cycle time. It checks stored cost estimates against live observations.
Cost files under `~/.cache/vllm-metal/mtp` contain timings only. The
worker keeps acceptance counters in memory. All lanes share the short
tree shape. A checkpoint or a short remaining output can cap the whole
batch. Unseeded native target sampling with deterministic proposals is
the experimental path. Seeded requests, probabilistic drafting, explicit
batch schedules and mixed prefill retain their existing behavior.

Outside this experiment a request can try a second recurrent draft after
five consecutive hits.
The earlier observations must predict at least a 50% chance of another
such run, excluding the five triggering steps. Peers can stay at one.
If all requests meet the corresponding rejection criterion the worker
tries ordinary decoding. If a deeper step would lose to one draft even
with every proposed token accepted at its measured cost, the worker stops
repeating that trial while the current measurements hold. These trials
never grow to the copy capacity.
Supplying a positive Dynamic SD entry explicitly sets the recurrent depth.

In a mixed batch the first copy window is limited to the mean available
width across live requests. Ordinary peers keep one draft when eligible.
When the mean rounds down to one, the worker first measures this compact
window before trying a wider one. Larger initial windows can start copying
immediately. An accepted copy prefix allows up to twice its length,
subject to the same capacity and checkpoint constraints. A rejection
limits further attempts at that position. When a mixed batch sustains a
wider copy window, the worker also measures one draft per eligible request.
The wider window must still commit more tokens per second after excluding
its most favorable observation and the compact window's least favorable
observation. Ties and inconclusive measurements favor the compact window.
A copy-only batch can use the
full window immediately. The common-prefix fallback retains batch-wide
selection.

During decode, Qwen4 MTP can propose from the first 100,352 rows of a
248,320-row affine Q6 head. All requests projecting drafts together must
have generated at least two tokens. For each, at most 3/256 of its last
256 tokens (or the available history if shorter) may have IDs from the
prefix size up to but excluding 248,044. Otherwise, a greedy draft can
use a 2-bit copy of the Q6 head to select candidates for rescoring with
the original weights. The shared copy costs about 136 MiB for
Qwen4-35B. Paused requests do not participate. The target always
verifies against the full vocabulary. Set `VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB=0` to disable both
draft vocabulary optimizations or change `VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE` before startup.

For multi-request greedy pairs, the built-in MTP head also screens
the fixed shortlist with the two-bit projection when available. It
rescores up to 32 entries from that prefix using the original Q6 weights.
When the fixed shortlist does not apply, the built-in MTP head can
adapt the prefix to the active text. The largest text ID among the last 32 tokens of all
active requests selects a shared prefix of 95,744 or 148,288 entries,
or the full vocabulary. IDs from 248,000 onward stay available.
With a narrowed range the two-bit projection proposes 32 candidates
for rescoring by the original head. The full range still uses 64.
The target always verifies over the full vocabulary. Proposal changes
can affect acceptance and the batch shapes seen by later steps.

When a peer finishes, each continuing request keeps its own committed
suffix index. Batch timing and copy progress reset. A shorter history
invalidates the index. During the first few generated tokens, startup
matching can reuse a packed copy of the prompt local to that request.

With asynchronous Qwen4 MTP, one more anchor can already be queued
when a request reaches its output cap. If another request has a live
draft and the completed request has only that anchor left, the worker
preserves its empty result slot and runs the live queries. The scheduler
still owns request retirement and KV release. The ordinary sampling
path stays in place when no speculative peer is active.

Set `--max-num-seqs` to the desired concurrency within the available KV
and draft cache budgets. Metal uses the active text windows at the scheduled draft
depth. When prefill shares the step with other requests, the runner updates
the draft cache without reserving new verification rows. Omit the speculative
configuration to turn MTP off.

For a pair of target rows with a deterministic MTP proposal, the worker
can pass the sampled tokens straight to the next draft on the GPU. This
covers greedy requests, seeded sampling and unseeded sampling. A rejection,
stop or output limit drops the unused bonus. Requests with explicit
generators unrelated to a request seed, unsupported controls or sample
scores keep the sequential verification path.

Seeded draws use the ordinary request key at each output position.
Unseeded draws preview the current engine key and the next one. On the GPU,
each unseeded bonus uses its position among random requests that matched
and can continue. Seeded peers occupy a position in this ordering. Greedy
peers do not. When the runner commits the output, it advances the engine
counter once per depth containing a committed unseeded draw. This preserves
the random stream for a given sequence of scheduled batches.

For top-p alone, Metal compacts likely candidates and selects the inclusive
cutoff using the original softmax weights. If the scratch buffer overflows
or the selected mass is insufficient, the same kernel searches the entire
row. Equal logits follow the native descending sort's token order. Selection,
Gumbel sampling and bonus indexing need no host check. The host still reads
the committed output and maintains scheduler state. As with other parallel
reductions, a rounding difference at the cutoff can change a boundary token.

For either kind of pair, the worker can reuse a resident proposal vector
even if vLLM reserved more than one slot per request. The scheduler still
owns the original reservations and rolls back any unused slots.
The worker trims rejected rows before reusing each cache. It resolves draft IDs when
the synchronous scheduler collects proposals or when the async worker
fills the next step's reserved slots. Each row keeps its own
request ID and draft length, including checkpoint caps. Set
`VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE=0` to wait in the worker for any
batch containing a one-token draft.

With the default `VLLM_METAL_QWEN4_MTP_COMMIT=per_row`, each eligible
request drafts independently. A request that accepts its draft can emit
multiple tokens while another rejects its draft or decodes one token without
drafting. A token stop or output limit truncates only that request.

Set `VLLM_METAL_QWEN4_MTP_COMMIT=common_prefix` to reproduce the original
exit order for a fixed group. Drafting waits until every live peer can
draft, and all requests advance by the shortest verified length. A peer
without a draft, stopping on its first token, or reaching its output limit
on that token limits the group to one token. The target samples the next
position only if every peer can commit it. Dynamic arrivals and client-side
string stops can still change the batch schedule.

### Greedy reproducibility for Qwen4 cached continuations

The default (`VLLM_BATCH_INVARIANT` unset or `0`) favors throughput. The
runner batches prompt tails and DFlash2 history projections and lets each
request start decoding as soon as it is ready.

Set `VLLM_BATCH_INVARIANT=1` **before starting the server** to reduce
sensitivity to how cached greedy requests enter a batch. For eligible
text-only Qwen4 continuations, the runner processes final prompt tails and
DFlash2 history projections per request. The asynchronous scheduler can
delay the first decode by one step if the other ready cache hits fit in the
next step. Ongoing generation does not wait for future arrivals.

Hybrid KV offload uses a separate SSD namespace in this mode, so switching
modes can require a new prefill. The default keeps its existing cache.

This can increase time to first token. Compare outputs within one decoding
method and with the same cached prefix. This path does not guarantee identical
tokens across decoding methods, arbitrary arrival patterns or sampling modes.

## Hybrid GDN targets

Hybrid GDN targets (Qwen3.5/Qwen3.8-style linear-attention hybrids) support
text-only n-gram speculation and the Qwen family's native MTP layer.

- The verification forward runs the draft span through the same paged kernels
  as plain decode — full-attention layers take the extra query rows, and the
  GDN layers run their state scan over the span. No kernels changed.
- GDN state is *staged*: each verify span defers its span-final state, and a
  partial acceptance re-scans the accepted prefix from the untouched
  pre-span state (see `vllm_metal/attention/impls/gdn_spec.py`). When every
  request in the batch fully accepts its span, no acceptance re-scan runs.
  Only verify requests that reject a draft are re-scanned. Other decode
  requests and any prefill spans keep their state from the original forward.
- Hybrid verification requires the lazy GDN kernels
  (`VLLM_METAL_GDN_LAZY_KERNELS`, on by default); disabling them is rejected
  at startup.
- The resolved recurrent-state dtype must be `float32`. Set
  `--mamba-ssm-cache-dtype float32` if `auto` resolves to a lower precision.
  Low precision recurrent state is rejected with hybrid speculation because
  the multi-token scan and ordinary decode round state at different depths;
  a supported BF16 cache configuration failed exact greedy parity. Model
  weights and convolution state do not need to be FP32.
- Hybrid verification requires one window segment per request and attention
  head sizes of at most 256. An incompatible layout is rejected during
  model warmup rather than falling back to expanded per-token segments.
- With align-mode prefix caching, per-request drafts are capped at the
  state-block boundary so prefix checkpoints stay exact.
- **When to enable**: n-gram drafting needs repeated token spans in the
  prompt or generated history, and verification must accept enough drafts
  to offset its cost. Long-context rejections and mixed-batch state re-scans
  can make speculation slower than ordinary decode. Measure acceptance and
  end-to-end serving throughput on representative workloads and concurrency
  before enabling it.

The MLX backend rejects other hybrid speculative pairings at startup.

## Qwen3.5-family MTP

On the default MLX backend, pass `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`.
The proposer loads the target checkpoint's `mtp.*` weights before KV profiling
and shares the target embedding and output head. For a conversion with the
MTP weights in a separate checkpoint, also pass
`--additional-config '{"qwen_mtp_drafter":"/path/to/matching-split-drafter"}'`.
Embedded MTP uses the loaded target snapshot by default. Completing a Hub
snapshot can fetch additional safetensors shards at that commit, including
shards unused for text generation. A split drafter must declare
`model_type=qwen3_5_mtp`. With a local target, `revision` in
`--speculative-config` can select a split Hub revision. With a Hub target,
vLLM can also use that revision to look up the target's draft configuration.
For a tag that exists only in the split repository, pass its pinned local
snapshot path in `qwen_mtp_drafter` and omit the speculative revision.

### Sampling and request admission

| Request with speculative decoding configured | Behavior |
|---|---|
| Plain greedy or random sampling with temperature, top-k, top-p, and an optional seed | Qwen MTP can draft. |
| Non-neutral penalties, token constraints such as `allowed_token_ids` or `bad_words`, or random sampling with structured outputs | The request uses ordinary decoding. |
| Fewer generated tokens than `min_tokens` | Ordinary decoding until the minimum is met. The request can then draft. |

Qwen proposes greedy tokens by default. For a random request, the target samples each
verification position and accepts matching drafts until it emits a correction
or a bonus token.

For native Qwen4 MTP, an explicit `draft_sample_method` pins the proposal
method. `greedy` uses argmax and a point mass. `probabilistic` draws from
the draft distribution and retains its probabilities for verification.
Only `rejection_sample_method="standard"` is supported.

Standard `vllm serve` defaults to greedy drafting, including for sampled
targets.

For example, set
`--speculative-config '{"method":"mtp","num_speculative_tokens":1,"draft_sample_method":"probabilistic"}'`
to sample proposals for random requests. On a multi-request step with one
draft per request, top-p alone, and a compatible quantized draft head, the
worker samples the next draft from its rescored shortlist. The proposal
assigns zero probability to all other tokens. Other model proposal paths
use the full draft vocabulary. The target always considers the full
vocabulary before applying request filters.

Metal can combine top-p selection, acceptance and residual sampling for
these pairs and pass the result directly to the next draft. Each request
uses separate random coordinates for the acceptance test, correction and
bonus. Only proposals that survive scheduler and output limits are retained.
Switching proposal paths can change individual seeded draws.

The proposal distribution `q` inherits the request temperature. A positive
`draft_temperature_scale` applies to
the draft temperature alone, with a minimum of 0.01. The upstream config
resolves a zero scale to greedy drafting.
The target distribution `p` also applies request filters. The verifier accepts token
`d` with probability `min(1, p[d] / q[d])`. On rejection it samples from
the positive part of `p - q`, normalized over the vocabulary. If rounding
leaves no residual mass, the verifier samples from the filtered target. After all drafts match, it samples a bonus from the target. Greedy requests remain
deterministic. Both methods require standard rejection sampling.

One FP32 distribution per sampled model proposal stays on device until
verification. A history copy stores only token IDs and their starting
position. Its proposal distribution puts all mass on the copied token.
A direct draw from the filtered target therefore gives both acceptance
and correction. For seeded native requests without output scores, the
worker can verify multiple matches together when top-p leaves a single
possible token. Other rows retain the ordinary sampling path. Seeded requests use separate proposal and verification keys
per output position. The same seed can produce different text across
draft methods. Unseeded requests depend on scheduling order.

Greedy structured output without sample scores can still draft. The synchronous
scheduler trims grammar-invalid draft suffixes before verification.

Set `logprobs=0` for the emitted token's score, or a positive `logprobs` up
to the server limit for the top alternatives as well. Qwen MTP returns target
scores for each accepted draft and the correction or bonus in the configured
`--logprobs-mode`. Sampled verification returns scores from the same target
draw. Processed scores include temperature and candidate filtering. Prompt
scores follow the regular prefill path. Specific output token-ID scoring and
structured output with scores retain their existing eligibility rules.

### Draft KV budget

Each active Qwen drafter keeps request-local KV in the same byte budget as
the target pool. This applies to automatic sizing and to an explicit
`--kv-cache-memory-bytes`. Startup reports the target backing and the draft
allowance. The planner splits the budget in proportion to the target and
draft attention bytes per token, capped by the configured context length,
lookahead and concurrency. It hands the target share to vLLM for layout and
automatic context-length selection. A block-count override can reduce the
remaining draft allowance. If the target override alone exceeds the combined
budget, startup reports the required bytes and stops.

The runtime charges the actual K/V backing (including chunk rounding and
draft lookahead). For Qwen3.8-27B, one BF16 MTP layer with four KV heads of
dimension 256 costs 4 KiB per cached position. Trimming a rejected draft
keeps its allocated capacity charged. If an append cannot fit, the target
still returns its committed tokens. The affected request skips that round
of drafting and can start a new draft cache from a later target row.
With zero draft allowance, eligible requests use target decoding throughout.
Completion, cancellation and preemption release the request’s draft backing. Model weights,
activations and temporary MLX buffers are separate from the KV budget.

### Dynamic widths and drafting statistics

Qwen MTP uses the scheduler's `num_speculative_tokens_per_batch_size` schedule.
For example, `[[1, 1, 3], [2, 2, 2], [3, 3, 1], [4, 4, 0]]` sets the width
for batches of one through four scheduled requests. K=0 pauses new proposals
while Qwen MTP continues ingesting committed target rows into its draft KV
cache. A later positive width can resume drafting for the same request.

Read a snapshot per worker through the collective RPC API:

```python
stats_per_worker = llm.collective_rpc("get_qwen_mtp_stats")
```

| Counter | What it counts |
|---|---|
| `num_drafted_request_steps`, `num_drafted_tokens` | Nonempty proposals and their token counts before the scheduler uses them. |
| `num_draft_vocab_shortlist_request_steps` | Qwen4 request steps that use the draft vocabulary prefix, counted once per step regardless of depth. |
| `num_sampling_fallback_request_steps` | Continuing requests with sampling parameters outside MTP eligibility. |
| `num_zero_width_request_steps` | Eligible requests paused by a scheduled K of zero. |
| `num_boundary_clipped_request_steps` | Positive widths reduced by the output budget or an aligned state-block boundary. |
| `num_boundary_fallback_request_steps` | The subset of boundary clips that leave zero draft tokens. |
| `num_draft_kv_fallback_request_steps` | Requests with positive effective width that could not draft because the draft KV allowance was zero or an allocation was denied. |

The fallback counters count at most one reason per request per step that
produced target output. Sampling eligibility is checked before the scheduled
width and boundary caps. A partial clip can still lead to a proposal or a
draft KV fallback. Terminal token steps and intermediate prefill chunks do
not contribute to these counters. The snapshot also includes
`draft_kv_limit_bytes`, `draft_kv_used_bytes` and `draft_kv_denied_growths`.
The last field counts all failed cache growth attempts, including prompt
ingestion while proposals are paused. Counters survive request
cleanup and snapshot reads, and reset when the proposer is recreated. Workers
without Qwen MTP return `None`. vLLM continues to report verification and
acceptance through its scheduler metrics.

## Gemma4 MTP

Follow the upstream [MTP guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/)
for Gemma4 assistant behavior. Use matching target and assistant families:

| Target | Assistant |
|---|---|
| Gemma4 E2B-it | Gemma4 E2B-it assistant bf16 |
| Gemma4 E4B-it | Gemma4 E4B-it assistant bf16 |
| Gemma4 31B-it bf16 | Gemma4 31B-it assistant bf16 |

Start with `num_speculative_tokens=3`. On the measured E4B workload, higher
values improved single-stream throughput but reduced saturated throughput.
Benchmark the intended batch shape before changing it.

### Example

```bash
export TARGET=/path/to/gemma-4-E2B-it
export ASSISTANT=/path/to/gemma-4-E2B-it-assistant-bf16

vllm serve "$TARGET" \
    --gpu-memory-utilization 0.5 \
    --max-model-len 1024 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 4 \
    --no-async-scheduling \
    --speculative-config "{\"method\":\"mtp\",\"model\":\"$ASSISTANT\",\"num_speculative_tokens\":3}"
```

Remote Hugging Face checkpoints are supported. Pin `revision` in
`speculative_config` when publishing benchmark results.

## Draft model

Follow the upstream [draft-model guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/draft_model/)
for configuration details. The draft must use the target vocabulary and full
attention. Sliding-window and hybrid draft models are rejected at startup.
Its committed KV and speculative lookahead share the Metal KV memory budget
with the target. The scheduler allocates both; no separate draft scratch pool
is reserved. Drafting stops when its write span would exceed the smaller of
the draft model's context limit and the engine's final target context limit.
When no configured positive draft width can fit, the engine logs the request
and effective context limit once and continues with target-only decoding.
Temporary dynamic-width skips and K=0 steps do not trigger this message.

For benchmark diagnostics, read one statistics snapshot per worker. The RPC
returns a list with one entry per worker (`None` for non-draft-model workers):

```python
stats_per_worker = llm.collective_rpc("get_draft_model_stats")
stats = stats_per_worker[0]  # single-worker setups
```

Each ordinary draft-model worker returns `num_context_limit_fallback_requests`,
`min_draft_tokens`, and `max_model_len`. The counter counts affected request
lifetimes once, survives preemption and completion, and resets when the drafter
is recreated. Reading it does not reset it. `min_draft_tokens` is the smallest
positive width reachable in the configured batch-size schedule (zero if all
widths are zero); `max_model_len` is the effective target/draft limit.
Other decoding methods return `None`. These worker diagnostics are not exported
as Prometheus metrics or added to vLLM's scheduler statistics.

### Example

```bash
vllm serve Qwen/Qwen3-8B \
    --gpu-memory-utilization 0.55 \
    --max-model-len 2048 \
    --no-async-scheduling \
    --speculative-config '{"method":"draft_model","model":"Qwen/Qwen3-0.6B","num_speculative_tokens":3}'
```

### Dynamic speculative decoding

See the upstream [dynamic speculative decoding guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/dynamic_speculative_decoding/)
for configuration details. This example sets `K=3` for one scheduled request
and `K=0` for two:

```bash
vllm serve Qwen/Qwen3-8B \
    --gpu-memory-utilization 0.55 \
    --max-model-len 2048 \
    --max-num-seqs 2 \
    --no-async-scheduling \
    --speculative-config '{
      "method": "draft_model",
      "model": "Qwen/Qwen3-0.6B",
      "num_speculative_tokens": 3,
      "num_speculative_tokens_per_batch_size": [[1, 1, 3], [2, 2, 0]]
    }'
```

## N-gram

Follow the upstream [N-gram guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/n_gram/)
for configuration details. N-gram speculation needs no additional model or KV
cache. Its benefit depends on repeated token spans in the request history.

On the async MLX path, the worker fills the scheduler's reserved slots with
available drafts and verifies only those tokens. Greedy requests with
structured outputs use ordinary decoding in this mode. Use
`--no-async-scheduling` for a synchronous baseline or for structured-output drafting.
The worker defers sampling until the scheduler needs the output or the next
forward needs the committed history. When an earlier batch has tokens ready
for delivery, a following prefill of at least 4,096 new tokens for one request
waits until the queued output can be read. Both shorter prefills and decode-only
steps can overlap the following GPU forward with delivery.

With `num_speculative_tokens_per_batch_size`, the scheduler can pause N-gram
drafting by selecting K=0. Eligible greedy decode steps without output score
requests then pass sampled tokens directly to the next MLX forward on device.
Steps that verify earlier drafts or clean up finished requests still use host
sampling. The runner backfills pending tokens before drafting resumes.

### Example

```bash
  vllm serve Qwen/Qwen3-8B \
    --max-model-len 2048 \
    --async-scheduling \
    --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":3}'
```

### Interleaving long prefills

Set `VLLM_METAL_NGRAM_INTERLEAVE=1` at server startup to reduce long pauses
between streamed tokens when a new prompt competes with active decodes.
This option is off by default. It uses vLLM's custom scheduler interface
for async dense N-gram with first-come-first-served scheduling, chunked
prefill, dynamic K, prefix caching disabled and no explicit long-prefill cap.

```bash
VLLM_METAL_NGRAM_INTERLEAVE=1 vllm serve Qwen/Qwen3-4B \
  --async-scheduling --no-enable-prefix-caching \
  --max-num-batched-tokens 8192 --max-num-seqs 4 \
  --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":3,"num_speculative_tokens_per_batch_size":[[1,1,3],[2,4,0]]}'
```

When the mixed batch would select K=0 and the new prompt and scheduling
budget are each at least 4,096 tokens, active streams can get up to eight
decode-only steps to deliver their first eight tokens. Once prefill starts,
each mixed step schedules up to 1,024 prompt tokens alongside the decode
rows and lets a final chunk absorb up to 64 extra prompt tokens. With vLLM's
default prefill cadence, one decode-only step may run at 2,048-token prompt
boundaries before the next chunk, while another request can still generate.
For prompts of at least 8,192 tokens with two or more decodes and K=0 for
that decode batch, the first 8,192 tokens use the 3,072-, 4,096- and
5,120-token boundaries for those decode-only steps.
When at least two streams are decoding at K=0 and the next two uncached
prompts both have at least 8,192 tokens, the scheduler can share one
1,024-token mixed step between them, with up to 512 prompt tokens per row.
Queued K=0 outputs count toward the eight-token head start. Sharing the
step reduces separate forwards before the later prompt starts streaming,
while the earlier of the paired prompts may receive its first token later.
Decode and prefill both count against the configured step budget. A lone
prompt keeps the normal budget.

Extra forwards can reduce throughput or delay later requests. Compare time
to the first eight tokens, the longest gap between streamed tokens and total
request time together. A shorter time to first token can raise reported TPOT
even if the completion time stays constant. Different chunk boundaries can
also change greedy choices when logits are nearly tied.

## Benchmarking

The [DFlash guide](dflash.md) covers its experimental serving restrictions and
standalone checkpoint qualification.

Use vLLM's benchmark CLI for serving workloads. For a reproducible Gemma4
target-only versus MTP comparison, use the in-tree benchmark:

```bash
python -m tools.benchmark.gemma4_mtp_benchmark --help
```

`tools/README.md` documents the before-and-after commands and the natural-prompt
dataset used for speculative-decoding measurements.
