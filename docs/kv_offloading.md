# KV Cache Offloading

Metal automatically keeps reusable KV blocks in a host memory pool and on
disk for eligible servers. A returning prefix can be restored after eviction
from the Metal KV cache or after a server restart.

## Default-on

With prefix caching enabled, `vllm serve Qwen/Qwen3-8B` needs no offloading
flags. Automatic offloading applies when all of the following hold.

- The MLX backend runs a generation model with a decoder KV cache. Pooling,
  speech-to-text, encoder-only, encoder-decoder and attention-free models are
  excluded.
- Prefix caching uses `sha256` or `sha256_cbor`. There are no sliding-window
  groups. Hybrid models also require `mamba_cache_mode=align`.
- The executor is `uni`, with pipeline, data and tensor parallel sizes all 1.
  Speculative decoding, including MTP and ngram, is off.
- The offloading backend is `native`, `VLLM_USE_SIMPLE_KV_OFFLOAD` is off,
  and neither `--kv-offloading-size` nor `--kv-transfer-config` is set.

The default store is `$VLLM_CACHE_ROOT/metal_kv_offload`. Set
`VLLM_METAL_KV_OFFLOAD_DIR` to move it. Metal creates the directory with
mode `0700` and checks that it can write and sync a file before loading
weights. The disk cap is the smallest of **32 GiB, 10% of the volume and
50% of free space** at startup. The probe uses free space alone to avoid
scanning existing blocks twice.

The automatic host pool comes out of the KV budget. With an explicit
`--kv-cache-memory-bytes` budget the pool uses additional RAM. See
[pool sizing](#options) below.

To disable automatic offloading, set `VLLM_METAL_KV_OFFLOAD=0` or pass
`--kv-offloading-size 0`. A positive size alone selects a host pool only.
To choose a disk cap or other tier settings, supply an explicit `fs` tier
as shown below. Explicit settings still work with `VLLM_METAL_KV_OFFLOAD=0`.

If a configuration is ineligible, the directory probe fails, or either free
space or the calculated cap is below 2 GiB, Metal logs the reason and starts
without automatic offloading. Explicit requests retain strict validation.
The final KV page layout and available memory are checked after loading
weights and can still prevent startup.

## Quick start

```bash
# Host pool only
vllm serve Qwen/Qwen3-8B --kv-offloading-size 8

# Host pool plus a 50 GiB disk tier
vllm serve Qwen/Qwen3-8B \
  --kv-offloading-size 8 \
  --kv-transfer-config '{"kv_connector_extra_config": {"secondary_tiers":
    [{"type": "fs", "root_dir": "/path/to/kv-store", "max_size_gib": 50}]}}'
```

### Hybrid models (Qwen4)

Requires prefix caching, `mamba_cache_mode=align`, executor `uni`, TP=1,
and no DFlash/DSpark. Hybrid loads force `sync_load_budget_bytes=0` (vLLM #72696)
and `kv_load_failure_policy="fail"`; explicit `"recompute"` is refused.
The automatic pool defaults to two prefixes across offloaded groups (one chunk per
Mamba group), with a minimum of one prefill step, including when budget-capped.

```bash
vllm serve /path/to/Qwen4 --enable-prefix-caching --mamba-cache-mode align \
  --distributed-executor-backend uni --tensor-parallel-size 1 \
  --kv-offloading-size 8 \
  --kv-transfer-config '{"kv_connector_extra_config":{"secondary_tiers":
    [{"type":"fs","root_dir":"/path/to/kv-store"}]}}'
```

## Options

| Option | Description |
|---|---|
| `VLLM_METAL_KV_OFFLOAD` | Defaults to `1`. Set to `0` to disable automatic offloading. |
| `VLLM_METAL_KV_OFFLOAD_DIR` | Overrides the automatic store directory. |
| `--kv-offloading-size N` | A positive size sets the host pool in GiB. Add an explicit tier for disk storage. `0` disables offloading and conflicts with an explicit offloading connector. |
| `--kv-offloading-backend` | Automatic offloading requires `native` (default). Metal refuses `lmcache` with a positive size. |
| `--kv-transfer-config` | Any supplied config suppresses automatic offloading. To use the default pool size explicitly, set `kv_connector` to `OffloadingConnector` or `MetalOffloadingConnector` and `kv_role` to `kv_both`. Only `fs` secondary tiers are supported. |

### Host pool and disk

With a disk tier, the host pool defaults to **staging mode**. Once every
configured tier has stored a chunk and the last reader finishes, Metal
returns its host pages to macOS. A disk restore holds the chunk until the
worker has copied it back into the Metal KV cache. This avoids keeping a
second copy in unified memory between requests. Repeated restores within
the same server process read the block files again, usually from the
reclaimable OS file cache.

If a tier skips a store under backpressure, fails to write it, or evicts the
file before the last read finishes, the host copy stays eligible for normal
cache eviction. With multiple tiers, a restore from just one tier confirms
only that tier's copy.

Set `"keep_host_cache": true` in `kv_connector_extra_config`, alongside
`secondary_tiers`, to keep a RAM cache for faster repeated hits at the cost
of higher resident memory. A host-only pool always caches blocks in RAM.

### Filesystem tier

Explicit `fs` tiers accept the following keys.

| Key | Default | Description |
|---|---|---|
| `type` | required | `fs` |
| `root_dir` | required | Where block files are stored. |
| `max_size_gib` | 10% of the volume | Disk cap in GiB. `0` means no cap. If unset and the disk has less free space than 10% of the volume, startup fails. |
| `io_tasks_per_job` | `8` | Maximum parallel tasks per load or store job. Must be a positive integer. Each split task handles at least 16 blocks. Set to `1` to process each job serially. |

### Pool sizing

Staging leaves the default size and KV budget accounting unchanged. The
pool's virtual size bounds temporary host memory use, the longest prefix
that can be restored, and how many disk restores can run concurrently.

Without `--kv-offloading-size`, the pool defaults to the KV of two
`--max-model-len` requests, rounded up to whole blocks. A store that does not fit
is retried on the next step; two requests is the smallest pool with no retries
at concurrency 4 in the #1037 measurements. The default is capped at a quarter
of the KV budget (after weights and activations), or one host chunk if that is
larger, and leaves room for one `--max-model-len` request. With `--max-model-len -1`,
`--num-gpu-blocks-override` or `--kv-cache-memory-bytes` no request is
reserved. The startup log says when the pool is changed. Pass the flag to size
it yourself.

A pool smaller than one `--max-model-len` request logs a warning at startup
with the size to use. The default pool can be that small when the KV budget
caps it. Prompts longer than the pool may not be stored, and with a disk tier
a request that restores a longer prompt can stall. Related:
[vllm#62931](https://github.com/vllm-project/vllm/issues/62931).

By default the host pool comes out of `--gpu-memory-utilization` (see
[Configuration](configuration.md#kv-cache-memory-settings)), which is the total
Metal budget including weights. A larger pool means a smaller KV cache, not
extra memory. The startup memory breakdown shows it as `kv_offload_pool=`. A
pool set with `--kv-offloading-size` that is larger than the budget fails at
startup, after the weights load, with the breakdown and the fix. 8 GiB was
enough for the Qwen3-32B benchmark in #737.

With `--kv-cache-memory-bytes` the KV cache keeps that size and the pool is
extra memory on top of it. With Qwen MTP enabled, the explicit KV budget
covers both the target and the request-local draft cache. The default pool is at most a quarter of the KV
cache, or one host chunk if that is larger. For example, an 8 GiB KV cache with
the default chunk size gets a pool of up to 2 GiB, so the two need up to 10 GiB
plus weights and activations.

The pool takes memory as chunks are stored or restored. Level 1 sleep frees it (see
[Sleep mode](configuration.md#sleep-mode)).

## Limits

Supports full-attention models (GQA, MHA, MQA, MLA) and hybrids meeting the
requirements above, with uniform page and block sizes. Refused at startup:

- Prefix-cacheable sliding-window groups and non-align Mamba state.
- Draft-model speculative decoding.
- Pooling and speech-to-text models.
- Pipeline and data parallelism, and any executor other than `uni`.
- A positive `--kv-offloading-size` combined with a different KV connector.
- `canonical_layout` in `kv_connector_extra_config`. Metal does not write the
  canonical layout.

## Reuse across restarts

Block files are named by content hash. With the default
`--prefix-caching-hash-algo sha256` (or `sha256_cbor`) the hash seed is fixed,
so a restarted server finds the blocks written before. Stores are not shared
with vLLM on other platforms.

Each block file starts with a 32-byte fixed header containing a CRC32 checksum
of the payload. Full-attention blocks also record the preceding block's hash
when known, so the disk tier can rebuild prefix chains on restart.
The disk tier deletes corrupt or truncated files on load
and the server recomputes those blocks. Headerless files from earlier
releases are never reused. You can delete them or leave them for eviction
under the disk cap.

Hybrid block files omit trailing padding. Files from the older padded layout
live in a separate directory outside the current store's cap.

When restarting with a different GGUF quantization, you can keep the same
tokenizer and disk directory. Each weight file has its own KV blocks.

With `xxhash` or `xxhash_cbor` the seed is random per process, so a restarted
server cannot find earlier blocks unless `PYTHONHASHSEED` is set; the server
warns at startup. Every server sharing a store must use the same value.

## KV events for routing

A KV-aware router can track which blocks each server holds, including blocks
on disk. Turn on KV cache events with `--kv-events-config`
(`"enable_kv_cache_events": true` plus a publisher). The disk tier then also
publishes its stores and evictions. `enable_kv_events` on the tier is set for
you. Setting it on the tier without the global switch logs a warning, because
the tier would publish nothing.

## Operational notes

- **Disk cap.** The tier evicts the least recently stored or restored blocks
  first. It trims full-attention prefix chains from the tail and removes
  blocks that a prefix lookup can no longer reach. Eviction skips files with
  a load or store in flight. The cap is per process, so give each server its own
  `root_dir`. A Time Machine local snapshot can hold deleted block files until
  macOS reclaims the space, which it does when the disk runs low.
- **Changed weights.** GGUF cache identity uses the resolved file path and
  filesystem metadata, including the change time. For other checkpoints, use
  a fresh `root_dir` when replacing weights under the same model name.
- **Permissions.** The store directory is created `0700`, which keeps other
  users out of the block files. Prompt content can be recovered from them.
- **Backups.** Blocks go under a `.noindex` directory so Spotlight skips them.
  Time Machine is not excluded for you, because `tmutil addexclusion` can block
  startup for several seconds. Run it yourself if needed:
  `tmutil addexclusion /path/to/kv-store`.
