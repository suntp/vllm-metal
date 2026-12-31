# Configuration

## Environment Variables

vllm-metal validates its `VLLM_METAL_*` and `VLLM_MLX_*` variables when the engine configuration is created and reports every invalid value together, so a typo fails the startup. Its boolean switches treat `1` as on and any other value as off. Native `MLX_*` settings retain MLX's parsing.

| Variable | Default | Description |
|----------|---------|-------------|
| `VLLM_MLX_DEVICE` | `gpu` | MLX device (`gpu` or `cpu`) |
| `VLLM_BATCH_INVARIANT` | `0` | Upstream vLLM flag. Set to `1` before startup for [more reproducible Qwen4 greedy continuations](speculative_decoding.md#greedy-reproducibility-for-qwen4-cached-continuations). This can reduce throughput and uses a separate hybrid SSD cache. |
| `VLLM_METAL_KV_OFFLOAD` | `1` | Automatically enable a host pool and disk tier for [eligible prefix caches](kv_offloading.md#default-on). Set to `0` to disable automatic placement. Async Qwen4 MTP automatically selects prefixes for persistence. Explicit offloading flags still apply. |
| `VLLM_METAL_KV_OFFLOAD_DIR` | `$VLLM_CACHE_ROOT/metal_kv_offload` | Directory for the automatic KV disk tier. Explicit tiers use their own `root_dir`. |
| `VLLM_METAL_DISABLE_NAX` | `0` | Emergency override for automatic M5 NAX prefill attention. Set to `1` to force the non-NAX fallback. |
| `VLLM_METAL_QSA_PAGED_INDEX` | `1` | Score eligible Qwen4 batched text decode rows directly from compressed index pages. Set to `0` to gather before scoring. |
| `VLLM_METAL_QSA_PACK_INDEX_PAGES` | `1` | Pack Qwen4 compressed index keys across token ranges when prefix caching and KV transfer are off. With Metal KV offloading, eligible layers share a physical index page while preserving the token range, precision and MTP history. Changing the layout starts a separate SSD cache namespace. Set to `0` for one index page per layer and token block. |
| `VLLM_METAL_QSA_PAIRED_ATTN` | `1` | Share paged KV loads between adjacent heads in eligible BF16 QSA text decode and verification batches. Fully sparse verification windows share one launch across depths with a separate causal endpoint and partial group for each row. Falls back to gather + MLX SDPA if the pipeline or rounding check fails. Set to `0` to disable. |
| `VLLM_METAL_QSA_BATCH_INDEX` | `1` | Batch paged index scoring and Top-K for eligible QSA decode rows. Mask incomplete groups when the compressed histories differ. |
| `VLLM_METAL_QSA_VARLEN_DECODE` | `1` | Batch Qwen4 BF16 text decode. Paired decode also batches projections, page updates and indexing when the compressed lengths agree. Uniform MTP windows share QKV and index projections and score each causal prefix. Each request keeps its own rollback state. The paired attention kernel and its fallback are unchanged. Sparse batches require both paged and batched indexing. |
| `VLLM_METAL_QSA_VARLEN_PROJECTIONS` | `1` | Batch compatible QSA projections for mixed text batches and multi-request verification. Keep the original reductions for short prefill tiles. |
| `VLLM_METAL_QWEN4_QK_FUSION` | `1` | Fuse Qwen4 BF16 text prefill Q/K normalization and RoPE on supported GPUs. Set to `0` to use the stock path. |
| `VLLM_METAL_QWEN4_GDN_DECODE_COMPACT` | `1` | Pass one GDN state row directly between single-token text decode steps. Flush pending state when the slot changes. |
| `VLLM_METAL_QWEN4_GDN_VARLEN_PREWORK` | `1` | Fuse Qwen4 GDN prework for multi-request verification and mixed batches. Pack eligible fallback convolutions across requests. |
| `VLLM_METAL_QWEN4_PLE_VARLEN` | `1` | Gather Qwen4 PLE n-gram and convolution histories in packed request order. Set to `0` for per-request slicing. |
| `VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK` | `1` | Run the GDN QKV, Z, A and B projections in one affine Q8 matmul for single-request BF16 text decode. The original linears share row views of the packed weights. Eligible MTP verification windows reuse the bank with separate compact outputs. Set to `0` for separate projections. |
| `VLLM_METAL_QWEN4_GDN_DECODE_GATES` | `1` | Compute FP32 decay and BF16 beta together for one Qwen4-35B text decode row. Check both outputs bitwise on first use. Set to `0` for separate gates. |
| `VLLM_METAL_QWEN4_QSA_DECODE_INPUT_BANK` | `1` | Run QSA Q, K, V and index Q/K in one affine Q8 matmul for single-request BF16 text decode. Both input banks check against the original linears before rebinding their weight views. Eligible MTP verification windows reuse the bank with separate compact outputs. Set to `0` for separate projections. |
| `VLLM_METAL_QWEN4_QSA_DECODE_INDICES` | `1` | Reuse QSA page and position indices for single-token BF16 text decode. Translate each selected block once and append only the visible tail. |
| `VLLM_METAL_QWEN4_QSA_DECODE_INDEX_FUSED` | `1` | With decode indices enabled, score one rotated BF16 query directly against paged keys. Check FP32 scores and ordered MLX argpartition results once per kernel variant, page layout and tile alignment class. A mismatch keeps that class on gathered scoring. Set to `0` to always gather. |
| `VLLM_METAL_QWEN4_QSA_PAGED_DECODE` | `1` | Read packed K/V pages directly for single-row QSA decode. A cached SDPA probe checks how MLX rounds attention partials. An unknown result uses the gather path. Set to `0` to gather K/V and use MLX SDPA. Paired attention and multi-token verification keep their own routes. |
| `VLLM_METAL_QWEN4_QSA_DECODE_QK` | `1` | Fuse Q/K normalization and RoPE for single-token BF16 text decode on supported GPUs. Check both outputs against mlx-vlm on first use. |
| `VLLM_METAL_QWEN4_QSA_DECODE_PACKED_QK` | `1` | With decode indices and Q/K fusion enabled, also emit packed K/V rows and the contiguous output gate. Check all three outputs bitwise on first use. Set to `0` to pack separately. |
| `VLLM_METAL_QWEN4_QSA_DECODE_GATE` | `1` | Compile the QSA sigmoid and output multiplication together for single-token BF16 text decode. |
| `VLLM_METAL_QWEN4_COMPILED_HC` | `1` | Compile the four-stream BF16 hyper-connection mix for single-token text decode. Check the result against mlx-vlm on first use. |
| `VLLM_METAL_QWEN4_HC_DECODE_NORM` | `1` | Use FP32 RMSNorm with a separate centered weight per 2,048-channel stream for single-token BF16 text decode. Check the result against mlx-vlm on first use. |
| `VLLM_METAL_QWEN4_HC_DECODE_DOWN` | `1` | Fuse the Qwen4-35B grouped norm, affine8 down projection, SiLU and injection gate. Include residual writeback when mixed HC is active. |
| `VLLM_METAL_QWEN4_HC_DECODE_UP_MIX` | `1` | Fuse the Qwen4-35B affine8 up projection, sigmoid and four-stream BF16 mean, including the final mixer. |
| `VLLM_METAL_QWEN4_HC_FINAL` | `1` | With mixed HC active, fuse the last residual write with the final mixer's grouped norm, down projection and SiLU. The Q6 LM head consumes the same BF16 stream. |
| `VLLM_METAL_QWEN4_STAGED_SUBMIT` | `1` | Submit Qwen4 GDN input projections asynchronously in pure prefill and intermediate layer outputs on steps with active decode rows. Set to `0` to disable staging. The last layer output is never submitted early. |
| `VLLM_METAL_QWEN4_SUBMIT_WARMUP` | `6` | Submit after each of the first N layers. Accepts nonnegative integers. |
| `VLLM_METAL_QWEN4_SUBMIT_INTERVAL` | `3` | After warmup submit when the zero-based layer index is a multiple of this positive integer. With zero warmup, layer 0 still qualifies. |
| `VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION` | `1` | Project Qwen4-35B BF16 inputs through the affine8 HC down and injection weights in one dispatch for one-request decode and two- or three-row verification. During single-request MTP verification, normalize the four residual streams independently and compute the injection gates alongside the activated down projection when both fusions are enabled. Check bitwise equality on first use. Set to `0` to disable this path when the fused decode kernel does not handle the projection. |
| `VLLM_METAL_QWEN4_MIXED_HC` | `1` | Fuse residual writeback, grouped RMSNorm and injection in eligible mixed batches and Qwen4 text decode. Batched MTP shares the residual kernel across complete verification windows while preserving independent request state. Check the residual, normalization and injection bitwise on first use per decode or verification width. The fused single-request projection also checks the activated low-rank output. Set to `0` to disable this fusion independently of the hybrid projection. |
| `VLLM_METAL_INT8_PREFILL` | `0` | Experimental Qwen4 prefill on NAX. Quantize each group of 64 input features to signed INT8 for eligible MLX affine projections (4/5/8-bit, group size 64 or 128). Routed experts reuse the input codes and requantize the SwiGLU output for Down when the batch averages at least six routes per expert. Eligible affine4 group-64 routed experts are repacked once at setup. All paths share those weights. Repacking increases startup time and temporarily needs space for one projection. For plain text generation, a mixed step with one eligible prompt chunk of at least 65 rows can also run that chunk separately using INT8. Decode rows retain their original activation precision. This can change model outputs. Uses a separate SSD cache namespace. |
| `VLLM_METAL_QWEN4_PREFILL_HC` | `1` | Fuse Qwen4 hyper-connection residual writeback, grouped normalization and injection on eligible pure text prefills. |
| `VLLM_METAL_QWEN4_MTP_BATCH_RESCAN` | `1` | Collect GDN corrections across layers. Eligible paired steps combine row selection, rejection replay and convolution tails for each layer using its own block mapping. Set to `0` for blocking per-layer corrections. |
| `VLLM_METAL_QWEN4_MTP_ASYNC_SINGLE` | `1` | Submit one-token proposals asynchronously. Eligible greedy pairs can start drafting before the host reads the acceptance counts. Set to `0` to read a batch immediately when any draft has width one, including a clipped pair. |
| `VLLM_METAL_QWEN4_MTP_GRAPH_ACCEPT` | `1` | Submit greedy acceptance with a single Qwen4 MTP verify window. Read the accepted count and correction or bonus ID together. Scored, structured and lockstep sampling keep the existing verifier. |
| `VLLM_METAL_QWEN4_MTP_SLIM_GRAPH` | `1` | Reuse verify indices, bind single GDN slabs directly and omit redundant views for two or three Qwen4 MTP text rows. |
| `VLLM_METAL_QWEN4_MTP_CACHE_VERIFY` | `1` | Snapshot Qwen4 MTP fusion switches per verify forward and reuse checked affine projection bindings. |
| `VLLM_METAL_QWEN4_MTP_INDEX_PLE` | `1` | For an uncached Qwen4 MTP mmap table in safetensors shards, look up only the shards containing requested verify rows. Parallel readers handle mapped shard misses directly and retain pread for larger payloads. |
| `VLLM_METAL_QWEN4_VERIFY_GDN_FUSED` | `1` | In the Qwen4 MTP experiment, use shared affine8 projections and compact GDN convolution, Q/K normalization, scan and gated norm for one BF16 text request with two or three verify rows. Keep the pre-window state for rollback. |
| `VLLM_METAL_QWEN4_VERIFY_MOE_FUSED` | `1` | Fuse Qwen4 routed experts during verification. Complete packed matrices can also batch the router and shared projections. Other verification batches retain their per-depth layout. The first call compares the fused result against the reference for that layout. |
| `VLLM_METAL_QWEN4_VERIFY_QSA_FUSED` | `1` | Share affine8 projections, Q/K normalization and RoPE, page indices and the output gate across those MTP rows. Each query attends only to its own visible prefix. |
| `VLLM_METAL_QWEN4_VERIFY_HC_FUSED` | `1` | Use grouped FP32 RMSNorm for complete verification windows. Fuse the affine8 up projection and four-stream mix across complete MTP windows in request order. Check each layout against the per-depth projection before reuse. Existing residual fusion remains under `VLLM_METAL_QWEN4_MIXED_HC`. |
| `VLLM_METAL_QWEN4_MTP_COMMIT` | `per_row` | Draft, commit and roll back independently for each Qwen4 MTP request. Use `common_prefix` for the original fixed-group exit order. |
| `VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB` | `1` | Use the draft vocabulary prefix for eligible requests. An eligible Q6 head can also use a 2-bit selector and rescore 64 candidates independently per greedy draft row outside the prefix. See [Qwen4 MTP](speculative_decoding.md#qwen4-moe) for memory cost. The target verifies over the full vocabulary. |
| `VLLM_METAL_QWEN4_MTP_DRAFT_VOCAB_SIZE` | `100352` | Number of rows in the draft prefix. Values at or below zero or at least 248,320 disable the shortlist. |
| `VLLM_METAL_QWEN4_MOE_PREFILL` | `1` | Use segmented affine4 expert projections and an ordered weighted sum for Qwen4 text prefill rows on Metal tensor units. Mixed steps keep decode rows on the existing path. Set to `0` to disable. |
| `VLLM_METAL_QWEN4_MOE_DECODE_FUSED` | `1` | Fuse routing, routed and shared experts, and their weighted sum for single-request, one-token Qwen4-35B oQ4e BF16 decode. Batches of one-token requests fuse only the routed experts and preserve the batched router and shared expert. Set to `0` to use the original MoE block. |
| `VLLM_METAL_QWEN4_HC_UP_MIX` | `1` | Fuse the affine8 HC up projection and gated stream mix in eligible Qwen4 prefill and batched decode steps. In mixed steps only the prefill rows use the fused up projection. Set to `0` to disable. |
| `VLLM_METAL_QWEN4_QSA_NAX` | `1` | Use Metal tensor units for eligible Qwen4 BF16 sparse (QSA) prefill rows once the query can see the full group budget. The index scorer sizes its query windows to keep each FP32 score matrix within 128 MiB. For MTP, pack up to four causal positions per index tile and split the selected KV across the GPU according to the active query rows and KV heads. Floating-point reduction order can change greedy outputs. Set to `0` to use grouped sparse prefill and ordinary verification. |
| `VLLM_METAL_NAX_GQA_PREFILL` | `1` | Allow grouped MLX NAX for eligible causal BF16/D256 prefill. GQA6 and GQA8 prefills on NAX-capable devices with a detected GPU core count may partition KV across threadgroups. Set to `0` for ordinary NAX. Restart workers after changing this flag. [Supported widths and limits](gqa-prefill.md). |
| `VLLM_METAL_DISABLE_GQA_DECODE` | `0` | The MLX backend automatically uses grouped-query attention (GQA) for eligible one-token decode rows, including the decode prefix of a mixed batch. Eligibility depends on the head layout and the amount of cached context. Set to `1` before starting the server to use the per-token or split-KV kernels for those rows. |
| `VLLM_METAL_TQ_PREFILL` | `auto` | Materialize eligible TurboQuant prefills when NAX is available. `1` explicitly enables the tiled fallback on other GPUs; `0` keeps compressed attention. Set before worker startup. |
| `VLLM_METAL_TQ_PREFILL_MAX_MIB` | `auto` | TurboQuant prefill workspace, reserved inside `gpu_memory_utilization` before KV sizing. `auto` caps the device allowance by model and scheduler limits for non-speculative serving, and can fall below 256 MiB. A number sets an explicit MiB limit; `0` disables materialization. See [automatic sizing and memory bounds](turboquant.md#prefill-acceleration). |
| `VLLM_METAL_MULTIMODAL_MODE` | `auto` | Multimodal serve mode: `auto` uses the compatibility allowlist (Gemma 4 gets the vision sidecar when its checkpoint allows); `multimodal-native` disables overrides; `text-only` forces the text-only path for every multimodal checkpoint |
| `VLLM_METAL_MM_PREFIX_PATH` | `kernel` | Gemma 4 image-block attention path: `kernel` hands each query row's image-block range to the tiled Metal prefill kernel; `recompute` keeps the MLX SDPA recompute of the block rows after the kernel (the reference path). Any other value fails the startup |
| `VLLM_USE_MODELSCOPE` | `False` | Set True to change model registry to <https://www.modelscope.cn/> |
| `VLLM_METAL_MODELSCOPE_CACHE` | None | Specify the absolute path of the local model |
| `VLLM_METAL_GDN_LAZY_KERNELS` | `1` | Enable lazy GDN kernels for eligible hybrid batches. Set to `0` to force the eager conv / C++ recurrent fallback path. |
| `VLLM_METAL_DECODE_PIPELINE` | `1` | Eligible pure-decode greedy or native-random steps (including seeded requests) defer sampling sync so the next graph build overlaps the GPU forward. Async dense N-gram uses the device pipeline on eligible greedy steps when dynamic K=0, no output scores are requested and no draft verification or request cleanup is pending. Other N-gram steps defer host sampling until the runner needs the committed tokens. Set to `0` to sample each step inline. |
| `VLLM_METAL_ADAPTIVE_PREFILL_CHUNK` | `0` | Enable [adaptive prefill chunks](#adaptive-prefill-chunks) for plain MLX generation. |
| `VLLM_METAL_ADAPTIVE_PREFILL_MIN_CHUNK` | `256` | Minimum shared prefill budget in tokens, subject to scheduler limits. Must be positive. |
| `VLLM_METAL_ADAPTIVE_PREFILL_DECODE_INTERLEAVE` | `1` | Maximum number of decode-only steps after a large mixed step. Set to `0` to keep chunk shrinking alone. |
| `VLLM_METAL_ADAPTIVE_PREFILL_INTERLEAVE_MIN_TOKENS` | `1024` | Minimum total newly scheduled prefill tokens in a mixed step that triggers interleaving. Must be positive. |
| `VLLM_METAL_QWEN4_FAST_HOST` | `1` | Snapshot dispatch flags once per single-request Qwen4 text decode forward and reuse validated layer bindings. Set to `0` for live eligibility checks. |
| `VLLM_METAL_QWEN4_PLE_ASYNC_ROWS` | `1` | Gather the next decode token's PLE rows on one host worker for a single quantized mmap table with `cache_rows=0`. Other readers keep their existing behavior. |
| `VLLM_METAL_NGRAM_INTERLEAVE` | `0` | [Interleave long prefills with streaming decode](speculative_decoding.md#interleaving-long-prefills) on eligible async dense N-gram servers. Smaller mixed steps can reduce streaming pauses at the cost of extra forwards. |
| `VLLM_METAL_COMPILED_MLP` | `0` | Opt-in compiled stateless-MLP dispatch: decode-shaped MLP/MoE block calls run through an `mx.compile` trace, fusing the per-layer elementwise glue and cutting the per-step op count. Outputs are bitwise identical to the eager dispatch for quantized checkpoints (unquantized fp16 fusion may differ at the ulp level). LoRA serves keep the eager path. Off by default while the dispatch gathers serve mileage; set to `1` to enable. |
| `VLLM_METAL_NATIVE_SAMPLING` | `1` | Sample non-greedy requests (temperature, top-k, top-p, min-p) with MLX instead of torch, including prefill first tokens, mixed steps, and deferred decode; greedy output is unchanged, and random outputs can differ from torch for the same seed when a request changes sampling paths, including with logit bias or a pending minimum length. Unseeded key derivation is stateless, but the runner keeps a global zero-based counter: random rows share a key hashed from the engine seed and counter in a separate domain from seeded requests. Unseeded draws depend on scheduling, sub-batch order, and batch composition, reproducible only for a fixed request schedule. Each native random sub-batch advances the counter once (decode and prefill separately), while greedy-only, seeded-only, and torch-fallback calls do not. Deferred decode advances it at graph construction, not resolution. Unseeded sequences change from the previous split-chain scheme; seeded request keys are unchanged. A seeded request draws from its own MLX key derived from the seed and its output position, so draws are reproducible given identical logits, sampling parameters, seed, and position. End-to-end token reproducibility also requires a compatible execution environment and batching conditions: batch shape can change logits numerics, and native and torch-fallback paths use different random streams. Seeded deferred decode uses the pre-submit generated-token count as its output position. Eligible synchronous greedy and random sampling apply allowed-token and bad-word masks before repetition, frequency and presence penalties on MLX. Repetition uses prompt or output membership. Frequency and presence use committed output counts. Eligible deferred steps also apply `allowed_token_ids`. Bad-word masks and penalties use synchronous decode. A sub-batch uses the torch fallback when a mask leaves a row without candidates, a needed history is unresolved, or the request combines these controls with structured output. Eligible synchronous batches also gather sample logprobs and logits on MLX. Raw modes score the input logits. Processed modes use the scores after masks, penalties, temperature and candidate filters. All four sample score modes can use deferred decode on eligible steps. Prompt scores are gathered separately on MLX from the logits that predict each prompt token. Eligible synchronous MLX batches also apply `logit_bias` and the stop-token mask for pending `min_tokens` before penalties. Eligible deferred steps also apply `logit_bias`. A pending `min_tokens` mask uses synchronous decode. Structured output with either active control uses the existing torch path. Native logit bias requires in-vocabulary token IDs and bias values within the finite FP32 range. Steps with structured output disable native random sampling. With speculation configured, plain decode rows and completed prefills can still use native random sampling. Qwen MTP verifies eligible random requests with the target sampler, once per active verification depth. The shared Metal draw changes the random stream, so seeded token sequences can change on upgrade. The PyTorch MPS backend rejects `logit_bias` and `min_tokens`. Set to `0` for torch random sampling on ordinary steps and deterministic draft verification. Explicit [Qwen4 probabilistic drafting](speculative_decoding.md#sampling-and-request-admission) keeps proposal and rejection sampling on MLX. |
| `VLLM_METAL_MLA_KERNEL` | `0` | Enable the experimental absorbed-MLA single-pass Metal decode kernel ([RFC #360](https://github.com/vllm-project/vllm-metal/issues/360)). Off by default; the MLA wrapper falls back to the MLX SDPA per-request slow path. Set to `1` to route absorbed-MLA decode through the kernel when the workload matches the instantiated specialization (`kv_lora_rank=512`, `qk_rope_head_dim=64`, `block_size ∈ {16, 32}`, fp16/bf16, decode-only). At startup the engine logs whether decode-only batches take the kernel and, if not, why. |
| `VLLM_METAL_BUILD_FROM_SOURCE` | `0` | Compile the native `_paged_ops` Metal extension from source at runtime instead of loading the prebuilt artifact shipped in the wheel. For kernel developers / source installs; requires the Xcode command-line tools (`clang++`). Off by default — release wheels ship the `.so` prebuilt. See [Contributing](CONTRIBUTING.md). |
| `VLLM_METAL_SPEC_VERIFY_WINDOW` | `0` | Enable spec-decode verification window mode ([issue #465](https://github.com/vllm-project/vllm-metal/issues/465)): the K+1 verification rows share each KV block load instead of re-reading the context per row. Off by default; non-hybrid verify windows keep the expanded per-token layout. Outputs are bitwise identical either way; the win is chip- and shape-dependent (measured up to +40% e2e at concurrency 16-32 with 8k contexts on M2/M3 Ultra, and regressions single-stream on M4 Pro and at concurrency 32 on M2 Max). Non-hybrid MLA models and head sizes above 256 use the expanded layout. Hybrid GDN targets force window mode when speculative decoding is configured (their state scan needs one segment per request); hybrid speculation with head sizes above 256 or non-GDN state families is rejected. The same opt-in also merges the `draft_model` proposer's small committed-token ingest into one window per request (head sizes above 256 keep the expanded layout there too); single-stream TPOT is within run-to-run noise of the expanded ingest (0.6B pair, 8k prefix, M4 Pro), and generated tokens are identical. With speculative decoding on, the engine logs at startup which layout the verify windows and the draft model's committed-token ingest use, and why. |
| `VLLM_METAL_SPEC_INGEST_CHUNK` | `1024` | Maximum number of cold draft-model KV-ingest tokens processed per forward ([issue #482](https://github.com/vllm-project/vllm-metal/issues/482)). Chunking bounds each dispatch stall and the peak logits allocation; a multiple of the KV block size is recommended. Set to `0` to restore single-forward ingest; a non-integer or negative value fails the startup. |
| `VLLM_METAL_VISIBLE_DEVICES` | — | Set automatically by the Ray executor per worker (the device-control var); not user-configurable. See [Distributed](distributed.md). |
| `VLLM_METAL_RING_BASE_PORT` | `32323` | Base TCP port for the MLX ring data plane under pipeline or tensor parallelism, in the user-port range `[1024, 65535]`; group rank *r* binds `base + r` (so the default is `32323`/`32324` for two ranks). Set the **same** value on every node to move the ring off a busy port — e.g. when an `mlx.launch` job, a restart still in `TIME_WAIT`, or another PP job holds the default. See [Distributed](distributed.md#tensor-parallel-group-bootstrap). |
| `VLLM_METAL_TP_INIT_TIMEOUT` | `300` | Seconds to wait for native MLX tensor-parallel init (JACCL/ring `mx.distributed.init` plus `mx.eval` of the membership all-gather). Only native init holds the GIL and cannot be interrupted from Python; `mx.eval` releases it while the collective runs. The worker logs the backend, rank, peer IPs and coordinator when the watchdog is armed; on expiry a C watchdog dumps all thread stacks to stderr and `_exit(1)` so Ray fails fast instead of hanging on "Waiting for core engine". `_exit(1)` skips Python `finally` handlers and can leave `mlx_group_*.json` behind; cleanup is guaranteed for normal completion and exceptions only. `0` disables the watchdog. See [Distributed](distributed.md#troubleshooting). |
| `VLLM_METAL_TP_RPC_BIND_IP` | unset | Experimental IPv4 address for the Ray TP driver's TCP broadcast queue. Set it on the serving process to a local interface address reachable by the remote workers. When unset, the queue uses Ray's node address. |
| `MLX_METAL_FAST_SYNCH` | `1` for TP > 1; otherwise unchanged | Faster Metal CPU/GPU synchronization. Set `0` on the driver to opt out (warns about slow TP collectives). Platform discovery does not import `mlx.core`, so the driver can default this before MLX caches the first Metal fence. Passed to Ray actors before MLX imports; explicit actor runtime env values take precedence. Restart to change a cached setting. Experimental: see [timing and reliability limits](distributed.md#fast-cpugpu-synchronization). |

See [sampling and request admission](speculative_decoding.md#sampling-and-request-admission)
for the API limits that apply when speculative decoding is configured.

## Qwen4 one-row HC decode

`VLLM_METAL_QWEN4_HC_DECODE_DOWN`, `VLLM_METAL_QWEN4_HC_DECODE_UP_MIX`
and `VLLM_METAL_QWEN4_HC_FINAL` default to `1`. Together they use two HC
dispatches per eligible block for single-request, single-token BF16 text
decode with MTP disabled. On first use of each shape, each fusion checks
its outputs bitwise against mlx-vlm and falls back to the stock path for
that shape on mismatch. Set any switch to `0` before loading the model to
disable that fusion independently. The down kernel takes precedence over
`VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION`. The final mixer uses
`VLLM_METAL_QWEN4_HC_FINAL` for writeback and down projection and
`VLLM_METAL_QWEN4_HC_DECODE_UP_MIX` for its up projection and stream mix.

## Adaptive prefill chunks

Set `VLLM_METAL_ADAPTIVE_PREFILL_CHUNK=1` to limit how long a prompt can
delay streaming tokens. Smaller chunks and extra decode steps can increase
time to first token for the arriving prompt. Prefill-only and decode-only
batches keep vLLM's usual scheduling.

With `D` ready decodes, the shared prefill budget is
`min(base, max(min_chunk, base // (1 + D)))`. The base is
`--long-prefill-token-threshold` when positive, otherwise
`--max-num-batched-tokens`. Decode tokens take priority. Up to two prompts
share the budget equally. If more were already prefilling, they share it
before new prompts enter. A small tail can add fewer than 64 tokens in total
within the base and the remaining step capacity.

By default, scheduling at least 1,024 new prefill tokens alongside decode
reserves the next step for decode while contention continues. With a 2,048-token
base and one stream, this alternates 1,024-token chunks with decode-only steps.
Prefix cache hits do not count toward the trigger.

Both sync and async MLX generation support this option with chunked prefill.
Explicit schedulers, pooling, diffusion, speech-to-text and speculative decoding
keep their own policies. Speculative verification needs extra token slots.
Use [N-gram interleaving](speculative_decoding.md#interleaving-long-prefills)
for eligible N-gram servers. vLLM handles unsplittable multimodal inputs
and retains control of KV admission and preemption.

### Short requests during a long Qwen4 prefill

For single-process Qwen4 MoE text generation on MLX, use the following
options together to prioritize short arrivals during long chunked prefills.

```bash
--async-scheduling --enable-chunked-prefill \
  --scheduler-cls vllm_metal.v1.adaptive_chunk_scheduler.AsyncMTPChunkScheduler
```

Keep the default FCFS policy, allow multiple sequences and leave the long
prefill threshold unset. The scheduler also works without a draft model.
It lets short prompts finish and gives active decodes a bounded turn before
resuming a long prefill. When only a final plain sample is pending, it lets
the engine deliver that sample before submitting the next large chunk.

After the first chunked prefill, the single-process plain decoder starts
a lone cold prompt with a page-aligned share of the asynchronous queue budget.
This lets vLLM check for new arrivals earlier. Cache hits keep their usual first
chunk. Different chunk boundaries can change floating-point results.

This trades long-request latency and potentially aggregate throughput for
shorter waits. Requests that would have decoded together may now run in
separate batches. The default plain scheduler is unchanged.

## MLX Command-Buffer Defaults

Staged submits and MLX's automatic commits are independent. MLX 0.33.0
commits when either the dispatch count or the total size of distinct input
buffers in MiB exceeds its limit. A large MoE weight buffer can trigger the
size limit even with few dispatches. Set both MLX limits before startup when
comparing submit schedules.

On macOS the plugin defaults `MLX_MAX_OPS_PER_BUFFER` to `2000` via
`setdefault`, so a value you export yourself always wins. MLX's own default is
sized for small generate loops; a vLLM decode step on a large MoE model builds
thousands of lazy ops per step, and the resulting per-buffer commit overhead
slows the step submit. `2000` sits on the measured plateau.

`MLX_MAX_MB_PER_BUFFER` trades transient profile memory for per-step commit
overhead. The plugin defaults it to `2000` when the usable budget (total
memory times the effective memory fraction) is at least 90 GiB, and leaves it
unset below that, on Ray executors, or when `max_num_batched_tokens` exceeds
4096 (the #585 startup-failure shape). A value you export yourself always
wins. When the variable is unset, Qwen4 MTP can use a thread-local limit
of `2000` for a forward with one scheduled draft per request and no
prefill work. For pure verification with a pending Qwen4 MTP or DFlash2 tree, the
runner also accounts for the shared cache backing. A lane with only its
root can participate. When the tree budget is active, small continuation
batches can use the cache-based limit too, including alongside decode.
All prompts must have an existing prefix and their routed projections must
fit the sparse dispatch range. A fresh prompt keeps the ordinary limit.
This changes command-buffer boundaries without reserving more memory.
The previous limit is restored on leaving the forward.

## PyTorch MPS Allocator Watermark

On the PyTorch MPS backend each worker process defaults
`PYTORCH_MPS_LOW_WATERMARK_RATIO` to its effective memory fraction
(`--gpu-memory-utilization`), so PyTorch starts returning cached heaps once
the pool passes the configured budget. Colocated Omni stages each use their
own stage's fraction. PyTorch's own default is 1.4 times the recommended
working set, which an 8 GB Mac cannot reach before Metal runs out of memory.
Exporting either `PYTORCH_MPS_LOW_WATERMARK_RATIO` or
`PYTORCH_MPS_HIGH_WATERMARK_RATIO` yourself leaves both untouched.

## Multimodal Serve Modes

- `auto`: use the native multimodal path where it is supported. Qwen3.5/Qwen3.6
  **FP8** wrappers use the text backbone because mlx-vlm does not sanitize their
  `*_weight_scale_inv` tensors. Architectures without a matching adapter,
  compatible Mistral 3, and Muse Glimmer also use the text backbone. Non-FP8
  Qwen3.5 dense and MoE architectures, including those used by Qwen3.6
  checkpoints, keep the native path. GGUF checkpoints use the text-only path
  because they contain no vision tower. Gemma 4 checkpoints serve images
  through the vision sidecar when they have vision weights, a loadable HF
  processor, and no speculative decoding; otherwise they stay text-only with a
  logged reason. See [Supported Models](supported_models.md).
- `multimodal-native`: disable the compatibility fallback and keep the native multimodal path active when validating or developing real multimodal support.
- `text-only`: force the text-only backbone for every multimodal checkpoint, including Gemma 4 (the pre-sidecar behaviour).

The Gemma 4 vision sidecar sets `disable_chunked_mm_input` on the scheduler config so an image block stays inside one prefill step wherever the scheduler allows (the image-block rows need their whole block in the batch). A block that still ends up split falls back to causal attention for that request, with a `falling back to causal attention` warning; see [Supported Models](supported_models.md).

## Speculative Decoding

Pass `--speculative-config` with a JSON object to enable speculative decoding.
MLX supports async scheduling for dense text-only N-gram and deterministic
Qwen4 MTP, including dynamic budgets and prompt copies, on the
single-process executor without a KV connector. Use
`--no-async-scheduling` to select synchronous scheduling.
See [Speculative Decoding](speculative_decoding.md) for supported methods,
model pairing, and memory considerations.

## LoRA embedding modules

MLX follows vLLM's opt-in behavior for `embed_tokens` and `lm_head` adapters.
Pass `--enable-lora-embedding-modules`, or explicitly include these modules in
`--lora-target-modules`, to apply their LoRA weights. Other supported linear
modules retain their existing defaults.

## Sleep Mode

Start with `--enable-sleep-mode` (or `LLM(..., enable_sleep_mode=True)`) to
give the KV cache's memory back while the engine is idle, for example when a
model server stays open in the background on a laptop, or when the same Mac
runs another memory-hungry job between requests. The API is vLLM's
[sleep mode](https://docs.vllm.ai/en/latest/features/sleep_mode.html); the
`/sleep`, `/wake_up` and `/is_sleeping` endpoints and `LLM.sleep()` work the
same way.

Sleep levels mean something different on unified memory than on a GPU:

| Level | vLLM on a GPU | vllm-metal |
|---|---|---|
| 1 | Copies weights to CPU memory, discards the KV cache | Discards the KV cache. Weights stay in place: unified memory has nowhere cheaper to copy them to. |
| 2 | Discards weights and the KV cache | Not supported yet. The call fails after vLLM has paused the engine and, with the default `mode="abort"`, aborted running requests. `wake_up()` resumes the engine. |

- `llm.sleep(level=1)` frees the KV cache. `llm.wake_up()` re-creates it in
  well under a second, and the prefix cache starts empty.
- `llm.sleep(level=0)` followed by `llm.release_kv_cache_memory()` also frees
  the KV cache. Restore it with `llm.wake_up(tags=["kv_cache"])`.
- Either way the whole KV pool is freed. The pool takes that memory again at
  wake or with the first request after wake.
- With [KV offloading](kv_offloading.md), sleep also frees the host pool. It
  comes back empty at wake, even with `reset_connector=False`. This differs
  from vLLM on a GPU, where `False` keeps the offloaded blocks for requests
  after wake. On a Mac the host pool sits in the unified memory that sleep
  gives back. Prompts already on the disk tier still restore.

Sleep mode supports dense, hybrid and MLA models on the MLX backend.
Supported speculative decoding methods are `ngram`, `draft_model`, `dflash` and
`dspark`.

## Qwen4 Prefix Caching

Prefix caching is enabled by default for Qwen4 text, image, and video prompts.
Use `--no-enable-prefix-caching` to disable it.
Chunked prefill restores aligned GDN and PLE checkpoints and reuses the QSA KV
and compressed index pages at the same boundary. vLLM includes media identity
and placeholder offsets in the cache keys. A request can reuse the common
prefix through the last retained aligned checkpoint before a changed image or
video. For Qwen4 in aligned mode, Metal maps vLLM's default retention value
of zero to one aligned prefill chunk. vLLM retains periodic checkpoints in
addition to the replay checkpoint and detected shared-prefix junctions.
This can reduce recomputation on the first branch but uses more evictable
state pages. A positive `--prefix-cache-retention-interval` overrides this
interval. It must be a multiple of the final scheduler block size.
An explicit zero has the same effect as the default. Dense retention
(`None`) is unchanged. KV transfer and offload configurations keep their
own policy because their storage chunks can require different alignment.
Use a new media UUID when the content changes.
[Native Qwen4 MTP](speculative_decoding.md#qwen4-moe) can reuse these target
checkpoints for text requests. A request may seed its private draft cache
from a [complete MTP checkpoint](kv_offloading.md#asynchronous-qwen4-mtp).
MTP is off by default. Enable it through vLLM’s speculative configuration.
Local aligned Qwen4 caches with default retention can match inside a
physical page. Metal selects a prefix unit aligned to both a pair of attention
tiles and the QSA compression ratio when the page is divisible by that
unit and KV events are off. vLLM retains the corresponding recurrent
checkpoint and forks a partial page before appending. This trades extra
hashing and page copies for less prompt recomputation. The physical page
size and the periodic retention interval stay unchanged.
An explicit `--prefix-match-unit` takes precedence and must be a multiple
of the QSA compression ratio.

## KV Cache Memory Settings

The paged KV cache budget follows vLLM's standard `--gpu-memory-utilization`
flag (`gpu_memory_utilization=` for `LLM()`), a fraction in `(0, 1]`. The
former `VLLM_METAL_MEMORY_FRACTION` override has been removed.

Set `--kv-cache-memory-bytes` (`kv_cache_memory_bytes=` for `LLM()`) to a
positive byte count to **override** automatic sizing, for example
`--kv-cache-memory-bytes 2147483648` for 2 GiB. This budgets paged cache storage;
weights, activations, runtime workspace, and the
[offload host pool](kv_offloading.md) need additional memory.

Sizes round down to whole blocks. Startup profiling and the memory probe still
run; an explicit budget that would need shrinking is rejected. The separate
`--num-gpu-blocks-override` takes precedence over byte-derived block counts.

Models with full and sliding-window attention use grouped KV cache, allowing
sliding layers to release old blocks. This can improve long-context capacity,
but not necessarily generation speed. Use `--disable-hybrid-kv-cache-manager`
for dense allocation.

Plan for the KV pool as RAM the server holds at its full size, even when
requests use little of it. On supported GPUs the MLX backend requests Metal
residency for the shared pool at startup and on wake. Expect the whole pool
in memory at startup or after the first request
([#1198](https://github.com/vllm-project/vllm-metal/issues/1198)). The memory
reported for the process (RSS) can show less than this.

With automatic sizing, the pool and the model weights together take about the
`--gpu-memory-utilization` fraction (default 0.92) of the memory macOS
recommends for GPU use (Metal's recommended working set). To leave room for
other applications, lower the fraction or set a smaller pool with
`--kv-cache-memory-bytes`. Each server sizes itself as if it were alone, so two
servers at the same fraction each plan for that full fraction.

By default, vllm-metal tests a sample of the planned pool, up to 512 MiB,
against the machine at startup:

- If macOS has to compress or swap memory to hold the sample, the pool can be
  sized down, with a warning. Where a pool set with `--kv-cache-memory-bytes`
  would be sized down, startup stops with an error instead.
- If the log says the pool is larger than this machine's free memory, the pool
  keeps its size. Make the pool smaller or close other applications.
- If memory statistics cannot be read, startup stops with an error.

The test covers a sample, so leave headroom even when no warning appears. Set
`VLLM_METAL_KV_COMMIT_PROBE=0` to skip the test and keep the planned pool
size.
