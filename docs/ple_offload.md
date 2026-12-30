# PLE SSD Offloading

Qwen4 (`qwen4_exp` in mlx-vlm) can read PLE rows from SSD, keeping other weights resident.

Configure with `--additional-config '{"ple_offload": {...}}'`.

| Option | Default | Meaning |
|--------|---------|---------|
| `mode` | `auto` when absent | `auto` uses the threshold below; `on` always offloads quantized PLE; `off` keeps it resident. Empty options or `cache_rows` without a mode imply `on`; lookup/reader tuning alone retains `auto`. |
| `cache_rows` | `0` | Non-negative integer; decoded-row LRU capacity per layer. Zero disables it; an explicit value overrides an external view's cache. |
| `row_cache_mb` | `128` | Non-negative integer MiB budget per offloaded table for the packed hot-row L1 below; zero disables it. |
| `io` | `parallel` | Parallel reader below, or `mmap` for mlx-vlm's original reader. |
| `io_threads` | `32` | I/O pool limit per table, an integer from 1 through 256. |
| `prefetch` | `true` | Gather the predicted next prefill chunk on a host worker; only offloaded quantized tables with `io=parallel` participate. |
| `windowed_lookup` | `true` | Enable GPU windowed lookup for supported resident sharded PLE tables. Boolean; does not force SSD offload. |

Auto reads safetensors headers and offloads when `weights + kv_reserve > budget`:

- `budget = resolved_gpu_memory_utilization * max_recommended_working_set_size`,
  matching the KV allocator's ceiling (fraction defaults to 0.9 when unavailable).
- `weights` includes PLE weights, scales and biases, excluding dropped `mtp.*` tensors.
  When expert offload is enabled, routed experts become `min(expert_bytes, cache_bytes)`;
  shared experts and routers stay resident. The existing mlx-vlm/MoE offload restriction remains.
- `kv_reserve = request_kv + max(0.10 * working_set, 1 GiB)`.
  `request_kv = 4 * kv_layers * num_key_value_heads * head_dim * max_model_len`
  estimates full-length 16-bit K/V. `kv_layers` counts entries in `layer_types` other
  than `linear_attention`, falling back to `num_hidden_layers` when absent. Head dimension
  falls back to `hidden_size / num_attention_heads`; absent geometry uses only the floor.
  The extra room covers fixed-size linear/GDN state and prompt workspace.

One INFO line starts `PLE auto: offload enabled` or `PLE auto: load resident` and reports
working-set, fraction, budget, resident, PLE, experts, expert-cache-cap, expert-resident,
weights, request-KV and KV-reserve (byte quantities in GiB). Non-PLE models are unchanged.
Temporary `safetensors_ranges` manifests reference checkpoint bytes without copying;
the config override and manifest are removed after construction or failure.

## Float tables and external views

All modes preserve mlx-vlm's native mmap for float PLE (BF16/F16/F32 without
companion scales); `off` logs a warning. Existing `text_config.ple_storage` views
retain their `safetensors_ranges` or `interleaved_q4` manifest in every mode,
including `off`. Their `cache_rows` stays unchanged unless explicitly overridden.

### Prepare interleaved rows for SSD access

For an indexed checkpoint with quantized PLE, prepare a separate model directory
on the same volume. Run this once in the serving environment from the repository root.

```sh
python tools/prepare_ple_rows.py "$SOURCE_MODEL" "$NEW_MODEL"
vllm serve "$NEW_MODEL" --trust-remote-code
```

Use a new destination and keep the source weights immutable. The tool uses
mlx-vlm's external model format, hard-links the remaining weight files, and
writes a packed copy of the PLE table. It publishes the directory when the
conversion finishes. Allow disk space for the full table plus model metadata.
For example, the Qwen4 oQ4e affine table contains 160,003,584 rows of 80 bytes
each (11.92 GiB). Each record places the quantized weights, scales and biases
together. A cold lookup usually faults in one page per record. Rows crossing a
page boundary can touch two pages. No weights are requantized.

Use the prepared directory in place of the original model path with the same
server options. Check for `layout=interleaved_q4` in the startup log. The
original model still supports automatic placement. The prepared view always
uses SSD storage. Rebuild the view after changing the checkpoint.

## Resident windowed lookup

Resident sharded tables use one Metal gather per n-gram head, followed by one
dequantization for affine weights. Head ranges and aliasing shard views are bound
once after loading weights; lookups do not evaluate or copy indices to the host.
The n-gram hash guarantees each column stays within its validated head range.
The kernels rely on that contract and do not validate arbitrary row IDs.

Uniform affine `QuantizedEmbedding` shards and BF16/F16/F32 `Embedding` shards
are supported, with at most nine shards per head window. Other layouts (including
uint8/FP8), single-shard tables, empty or mismatched inputs, and CPU execution keep
mlx-vlm's original lookup. SSD readers are unchanged. An INFO line reports the
number of converted resident tables.

Disable the optimization with
`--additional-config '{"ple_offload": {"windowed_lookup": false}}'`.
This option alone retains automatic storage selection.

## Parallel reader

Following [oMLX's Qwen4 PLE reader](https://github.com/jundot/omlx/blob/main/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py),
each file uses a read-only mmap with `MADV_RANDOM` and a seen-page bitmap.
With the native reader, both sharded and interleaved tables use parallel
mmap gathers when mlx-vlm's ordered row cache is disabled. Initial bulk reads
sample page residency and issue bounded read-ahead hints on cold mappings.
The reader uses up to `io_threads` workers. The packed hot-row L1 below works
with either layout.

The fallback uses mmap when the packed output for missing IDs fits in one OS
page, counting all quantization columns of the widest shard. The source rows
can span many pages. The NumPy path advises unseen pages with `MADV_WILLNEED`.
Larger fallback gathers coalesce cold rows into `os.pread` runs in a lazy
thread pool. Warm pages use mmap. Cache reporting keeps the 64-ID cutoff described below.
Fully seen gathers use `mincore` on up to eight evenly spaced pages including endpoints,
once per mapping per minute. Eviction clears the bitmap and restores prefetch immediately,
logging a re-arm counter at INFO. Unavailable or failing `mincore` disables probing silently.
Synchronous reads retain mlx-vlm's dequantization, row caching and statistics, including
external interleaved views. Close or fork restores the base reader; logs report the
decision, layout, cache and reader.

PLE batches all scheduled requests into one table lookup per layer and step. Quantized
mmap tables (including the parallel reader) use NumPy int64 n-gram hashing, with hash
constants cached per wrapper; resident tables keep hashing on MLX without an added
host sync. Each request supplies its own EOS-padded token history and convolution
state prefix, preventing cross-request leakage through either operation. Projections
and convolution run once over the packed batch.

During text-only MTP verification, mapped tables can reuse the resolved host
token IDs bound to the current input tensor. With prefetch enabled, each PLE
layer hashes those IDs once and starts reading before the target forward.
Replacing the input tensor invalidates the staged hashes. Deferred inputs
without resolved host IDs use the existing lookup path.

### Gather-ahead

After graph construction, gather-ahead starts before GPU submission so background
reads overlap GPU work even when `async_eval` blocks waiting for scheduler capacity.
FCFS prediction shares `max_num_batched_tokens` across continuing prompts in step
order, taking `min(remaining_prompt_tokens, budget_left)` and skipping zero allocations.
The first prediction covers smaller chunks; other scheduler work may reduce allocations.
A lazy `ple-prefetch` worker stages at most two batches of unique packed rows.
Lookups reuse overlapping rows even if scheduling changes, wait for overlapping
pending reads, and read only missing rows synchronously. Failed jobs fall back to
synchronous reads; close drains the worker. Read statistics include speculative reads
once, and consumed staged rows count as hits. Startup logs `PLE gather-ahead active`.
Decode-only steps, final chunks, pooling, multimodal requests and PP/TP skip gather-ahead.
Hashing stays on the engine thread; no extra within-layer GPU submission is added.

### Hot-row L1 cache

Packed quantized rows are retained in memory with a default budget of 128 MiB per
offloaded table. Set `--additional-config '{"ple_offload": {"row_cache_mb": 0}}'`
or `VLLM_METAL_PLE_ROW_CACHE_MB=0` to disable the cache. The explicit config key takes
precedence over the environment variable. This tuning alone keeps mode `auto` and
does not force offload. It applies only to offloaded quantized tables with
`io=parallel`; resident, float and `mmap` paths allocate no L1 cache.
The existing mlx-vlm `cache_rows` cache remains independent. For heavy 128K+
multi-turn workloads, increase `row_cache_mb` to 256 MiB.

The eight-way set-associative LRU stores row bytes, an int64 tag and an eight-byte
recency stamp: its array footprint is `rows * (row_bytes + 16)`, with capacity
rounded down to a multiple of eight. Qwen4 oQ4e's 80-byte rows cost 96 bytes each,
so the default 128 MiB holds about 1.4 million rows. Untouched data pages are not
committed until used. Prefetch skips cached rows; only lookup misses reach the I/O path.

The one-line INFO report `PLE row cache: capacity=...` gives capacity, array MiB,
packed bytes per row, resident rows, cumulative decode/prefill hits and misses
with hit percentages, inserts and evictions. Gathers with at most 64 unique IDs
count as decode; larger gathers count as prefill. Counters count requested rows,
including duplicates, separately from mlx-vlm's I/O and staged-read statistics.
Changed counters are logged at most every ten seconds and once more at close.

On a Metal host, run `pytest tests/test_ple_batched.py` for CPU packing/hash checks,
native-layer output, saved-state and exact embedding-row parity across resident,
mmap and parallel tables. These short synthetic inputs are correctness diagnostics.

For example, force offload with a decoded-row cache and 16 I/O threads:

```bash
vllm serve <checkpoint> --trust-remote-code \
  --additional-config '{"ple_offload": {"mode": "on", "cache_rows": 65536, "io_threads": 16}}'
```

Explicit offload supports only mlx-vlm; `auto` and `off` leave other loaders unchanged.
The reserve is an estimate; KV admission still uses the runtime allocator. First-touch
reads may be slower; probes can miss eviction, and row caching uses additional memory.
As in resident loading, mlx-vlm drops pre-sharded `ngram_embedding.weight_scale`,
which is `1.0` in oQ4e.
