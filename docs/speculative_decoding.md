# Speculative Decoding

vllm-metal supports the following speculative decoding methods on the paged-attention
path. Use vLLM's [speculative decoding guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/)
for method behavior and configuration details.

| | MTP | Draft model | N-gram |
|---|---|---|---|
| `--speculative-config` method | `mtp` | `draft_model` | `ngram` |
| Target models | Gemma4, Qwen3.5-family GDN models, and Qwen4 MoE | Non-hybrid paged-attention models | Non-hybrid paged-attention models and supported hybrid GDN targets |
| Draft source | Matching Gemma4 assistant or Qwen MTP layer | Separate smaller model | Prompt and output token history |
| `num_speculative_tokens` | Configurable (2–3 typical) | Configurable (3–5 typical) | Configurable (3–5 typical) |
| Additional model weights | Assistant or MTP layer | Draft model | None |
| Additional KV cache | Gemma4 shares target KV. Qwen keeps request-local KV. | Second scheduler-managed cache | None |

Experimental [DFlash serving](dflash.md) is also available for a qualified Qwen3
target/draft pair, with scheduler-owned prefix reuse. It supports fixed widths and
vLLM's batch-size-based draft schedule, including K=0 pause/resume.

Experimental [DSpark serving](dspark.md) uses the same scheduler-owned cache
lifecycle with DSpark's own embeddings and Markov prediction head. It supports
scheduler-owned prefix reuse and verifies greedy proposals on the target.

These methods currently have these Metal-specific constraints:

- All methods draft plain greedy requests (`temperature=0`). Qwen MTP also
  drafts random requests with temperature, top-k, top-p, min-p and an
  optional seed. Both greedy and sampled Qwen requests can ask for output
  top-k logprobs. Qwen proposes greedy tokens. For a random request the
  target samples each position and accepts matching drafts until it emits a
  correction or a bonus token. Requests with penalties, token constraints or
  pending `min_tokens` use ordinary decoding.
- Scheduling must be synchronous. The Metal platform disables async scheduling
  when speculative decoding is configured.
- Pipeline parallelism is not supported with speculative decoding.
- Qwen3.5-family MTP supports mixed image and text batches on the native MLX
  multimodal path when the adapter can reproduce the target output head. Other
  speculative methods require text-only batches for multi-token verification.
- Heterogeneous draft vocabularies are not supported.
- `long_prefill_token_threshold`, when set, must be at least
  `1 + num_speculative_tokens`.

## Hybrid GDN targets

Qwen3.5-family GDN targets support text-only n-gram speculation and native MTP.
Qwen4 MoE supports its embedded native MTP head for text generation.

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

Set `logprobs=0` for the emitted token's score, or a positive `logprobs` up
to the server limit for the top alternatives as well. Qwen MTP returns target
scores for each accepted draft and the correction or bonus in the configured
`--logprobs-mode`. Sampled verification returns scores from the same target
draw. Processed scores include temperature and candidate filtering. Prompt
scores follow the regular prefill path. Specific output token-ID scoring and
structured output with scores retain their existing eligibility rules.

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

## Qwen4 MoE MTP

Serve an MLX checkpoint containing the embedded MTP weights, such as
Qwen4-35B-A3B-oQ4e-mtp:

```bash
vllm serve /path/to/Qwen4-35B-A3B-oQ4e-mtp --trust-remote-code \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```

Start with two draft tokens per step. By default, Qwen4 uses ordinary decode
when four or more requests are running or waiting for prefill and resumes
drafting as the cohort shrinks. Set `num_speculative_tokens_per_batch_size`
in the speculative config to override this schedule. With a custom scheduler,
the default schedule uses the number of requests selected for the step.
At depth two, a lone greedy request also pauses drafting for 64 output
tokens if it averages fewer than one accepted draft token per round
over eight verification rounds.
On compatible 6-bit Qwen4 output heads, singleton depth-two drafting can score
a vocabulary prefix when nearly all recent text token IDs fall within it.
The drafter uses the full vocabulary when the recent context falls outside
that range. Target verification always scores the full vocabulary.

Qwen4 MTP shares the target embedding and output head. Its request-local
draft cache includes the QSA indexer and counts against the service KV budget.
With automatic recurrent-state dtype selection, Metal uses FP32 GDN state
for MTP. Prefix caching stays disabled for Qwen4 MoE. Use the same
`--mamba-ssm-cache-dtype float32` on both sides of a greedy parity comparison.

On partial acceptance, GDN replays the accepted prefix and PLE selects the
matching convolution window. QSA retains the raw keys needed to reconstruct
the open compression group at the accepted offset.
Plain decode and speculative verification use the same row-wise target
reductions for generation, including across the dense-to-sparse QSA boundary.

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

### Example

```bash
  vllm serve Qwen/Qwen3-8B \
    --max-model-len 2048 \
    --no-async-scheduling \
    --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":3}'
```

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
