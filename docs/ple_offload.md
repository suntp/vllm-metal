# PLE SSD Offloading

Qwen4 (`mlx-vlm`'s `qwen4_exp`) checkpoints can contain a large PLE
(n-gram embedding) table. Offloading keeps the table on SSD and reads only
the rows needed for each token. The rest of the model stays resident in
unified memory.

## Modes

Configure PLE storage through `--additional-config '{"ple_offload": {...}}'`.

| Mode | Quantized PLE without a prebuilt external view |
|------|---------------------------------------------|
| `auto` (default when `ple_offload` is absent or contains only reader options) | Offload when estimated resident weights exceed 90% of the device's recommended working set. Otherwise load resident. |
| `on` | Offload regardless of model size. An empty object (`"ple_offload": {}`) also selects `on`. |
| `off` | Load quantized PLE resident. |

Auto estimates resident weight bytes from safetensors headers, including PLE
weights, scales and biases, and excluding keys containing `mtp.` because
mlx-vlm drops those tensors at load. It enables offloading only when:

```text
resident_bytes > 0.9 * mx.device_info()["max_recommended_working_set_size"]
```

This mirrors mlx-vlm's `wired_limit` warning threshold. It is a weight-size
heuristic, not a guarantee that weights, KV cache and runtime allocations will
fit together. The decision log reports resident GiB, PLE GiB, working-set GiB
and the threshold. Models without PLE are unaffected. `auto` and `off` leave
GGUF, mlx-lm, AWQ and TP loading paths unchanged; explicit `on` or `store_dir`
requires the mlx-vlm loading path.

## Float and quantized tables

mlx-vlm always mmaps float PLE (BF16/F16/F32 without a `.scales` companion)
from the checkpoint. `on` and `auto` retain that native behavior. `off` also
retains it and logs a warning: this option cannot keep float PLE resident.

Quantized PLE uses mlx-vlm's `QuantizedMMapNGramEmbedding`. mlx-vlm itself
requires users to call the Python API `prepare_external_ple_model()` manually
to create an external view; it has no automatic offload mode. vllm-metal adds
the automatic decision and scoped config override without modifying the
checkpoint. Supported quantization layouts follow the installed mlx-vlm
version.

For pre-sharded quantized PLE, mlx-vlm drops the checkpoint tensor
`ngram_embedding.weight_scale`, matching its resident path. This tensor is
`1.0` in the oQ4e checkpoint.

Prebuilt external views with `text_config.ple_storage` always use their
existing storage in every mode, including `off`. Their cache size is preserved
unless `cache_rows` is explicitly supplied. `store_dir` does not rebuild an
existing external view or copy a float table.

## Cache and disk storage

| Option | Default | Behavior |
|--------|---------|----------|
| `cache_rows` | `0` for newly offloaded tables | Non-negative integer limiting the LRU cache of decoded rows per PLE layer. `0` disables this explicit row cache. An explicit value overrides a prebuilt view's cache size. |
| `store_dir` | Unset | Persistent interleaved row store. Implies `on`, even with `mode: "auto"`; cannot be combined with `off`. Must be a non-empty string path. |

Without `store_dir`, a temporary `safetensors_ranges` manifest points into the
original checkpoint files. No weights are copied or hard-linked, and the
manifest is removed after construction, including when loading fails.

With `store_dir`, mlx-vlm writes one contiguous record per row instead of
reading separate weight, scale and bias ranges. This keeps **an extra full
copy of the PLE table** on disk (about 12.8 GB for oQ4e). The first load checks
free disk space and builds the store; later loads reuse it:

```text
<store_dir>/<stable-key>/ple-store.json
<store_dir>/<stable-key>/ple-q4.rows
```

The key includes the resolved checkpoint path and PLE shard filenames, sizes
and modification times. A changed shard gets a new store. Reuse requires a
valid interleaved manifest and the expected data-file size. Stores are built
in temporary sibling directories and renamed into place after validation;
failed builds clean up their temporary files. Old stores remain on disk and
can be removed when no running model uses them. The requested `cache_rows`
applies on each load, including reuse.

Rows use mmap and the OS page cache, so first-touch prefill can be slower than
subsequent requests. The explicit row cache consumes additional memory.
After loading, one info line reports the number of quantized mmap PLE layers,
layout (`safetensors_ranges` or `interleaved_q4`), cache rows and PLE bytes on
SSD.

## Parallel SSD reader

Quantized offloaded tables default to vllm-metal's parallel reader. It adopts
the already constructed mlx-vlm table, including prebuilt external views and
the `store_dir` interleaved layout, without reopening the manifest. The row
cache, lookup accounting and dequantization retain mlx-vlm's behavior.

| Option | Default | Behavior |
|--------|---------|----------|
| `io` | `"parallel"` | `"parallel"` uses the reader below; `"mmap"` keeps mlx-vlm's original numpy memmap gathers. |
| `io_threads` | `32` | Positive integer, at most `256`, limiting the lazily created parallel I/O pool per table. |

Both options are allowed with every mode and do not imply `on`. Supplying
only reader options retains `auto`; they have no effect when no quantized
table is offloaded. For example, `{"ple_offload": {"io_threads": 16}}` tunes
automatic offloading, while `{"ple_offload": {"mode": "on", "io": "mmap"}}`
forces offloading with the original reader. The load log reports the parallel
reader's thread count and number of tables when installed.

Each backing file has one read-only mmap with `MADV_RANDOM`, numpy views of
its tensor regions, and a bytearray recording pages touched by this reader.
For decode-sized gathers (at most 64 unique cache misses), the reader issues
`MADV_WILLNEED` only for covering pages not yet seen, deduplicated per file,
before gathering rows with numpy and marking their pages seen. For larger
prefill-sized gathers, rows whose pages have already been seen use mmap
directly. Other rows are sorted and coalesced into
`pread` runs, allowing gaps of up to 64 KiB and at most 256 selected rows per
run. Contiguous groups of runs execute in a thread pool, then their pages
are marked seen. Interleaved stores read one record per row and split the
packed weight, scales and biases as mlx-vlm does.

This follows the SSD I/O design of
[oMLX's Qwen4 PLE reader](https://github.com/jundot/omlx/blob/main/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py).
The seen-page bitmap records past reads; it does not guarantee that those
pages remain in the OS cache. This port intentionally omits scheduler-bound
gather-ahead/prefetch, host-side hashing, custom Metal shard-gather kernels for
resident tables, mincore-based eviction re-arming, and MoE expert-offload
coupled residency. It makes no scheduler or resident-table changes.

## Examples

Use the default automatic decision:

```bash
vllm serve <path-to>/Qwen4-35B-A3B-oQ4e-mtp --trust-remote-code
```

Always offload, with a decoded-row cache:

```bash
vllm serve <path-to>/Qwen4-35B-A3B-oQ4e-mtp \
  --trust-remote-code \
  --additional-config '{"ple_offload": {"mode": "on", "cache_rows": 65536}}'
```

Build or reuse a persistent interleaved store:

```bash
vllm serve <path-to>/Qwen4-35B-A3B-oQ4e-mtp \
  --trust-remote-code \
  --additional-config '{"ple_offload": {"store_dir": "/Volumes/SSD/ple", "cache_rows": 65536}}'
```

Keep an ordinary quantized checkpoint resident:

```bash
vllm serve <path-to>/Qwen4-35B-A3B-oQ4e-mtp \
  --trust-remote-code \
  --additional-config '{"ple_offload": {"mode": "off"}}'
```
