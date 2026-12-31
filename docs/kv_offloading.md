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
  groups. Hybrid models require prefix caching.
- The executor is `uni`, with pipeline, data and tensor parallel sizes all 1.
  Speculative decoding is off or the server uses
  [asynchronous Qwen4 MTP](#asynchronous-qwen4-mtp).
- The offloading backend is `native`, `VLLM_USE_SIMPLE_KV_OFFLOAD` is off,
  and neither `--kv-offloading-size` nor `--kv-transfer-config` is set.

The default store is `$VLLM_CACHE_ROOT/metal_kv_offload`. Set
`VLLM_METAL_KV_OFFLOAD_DIR` to move it. Metal creates the directory with
mode `0700` and checks that it can write and sync a file before loading
weights. The disk cap is the smallest of **32 GiB, 10% of the volume and
50% of free space** at startup. The probe uses free space alone to avoid
scanning existing blocks twice.

The default host pool uses additional RAM during disk transfers. The Metal
KV cache keeps its full budget. See [pool sizing](#pool-sizing) below.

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

Requires prefix caching, executor `uni`, TP=1 and default prefix retention.
Qwen4 DFlash2 uses private draft state. Other DFlash and DSpark paths with
paged draft KV are unsupported. Hybrid loads force `sync_load_budget_bytes=0` (vLLM #72696)
and `kv_load_failure_policy="fail"`; explicit `"recompute"` is refused.
Each prefix needs chunks for all full-attention groups and one boundary chunk
per Mamba group. The automatic pool targets at least one prefill step.

```bash
vllm serve /path/to/Qwen4 --enable-prefix-caching \
  --distributed-executor-backend uni --tensor-parallel-size 1 \
  --kv-offloading-size 8 \
  --kv-transfer-config '{"kv_connector_extra_config":{"secondary_tiers":
    [{"type":"fs","root_dir":"/path/to/kv-store"}]}}'
```

### Asynchronous Qwen4 MTP

Eligible text-only servers use automatic KV offloading by default.
For the single-page hybrid layout, a completed request leaves a bounded
list of prefix hashes. The automatic Qwen4 connector also uses this policy
for independent DFlash2. At admission it checks the free queue for pages
the new request could displace, excluding its shared prefix.

If at least one page of prompt tokens remains after local reuse, the
connector looks ahead by the estimated page count of the oldest retained
prefix. This lets longer SSD writes start before the allocator reaches
those pages. A prefix may be saved even if the next request never arrives.
Shorter continuations check only the immediate allocation demand. A
continuation can retire a recurrent checkpoint while its attention pages
stay resident, so the connector can save that checkpoint separately.

The disk tier resolves the hashes against live cache pages and writes
immutable rows directly. The allocator waits if it must reuse a page while
the writer is still reading it. Existing and pending files are skipped.
On orderly shutdown, the engine also tries to publish complete resident
prefixes. This uses vLLM's worker cleanup grace period and respects an
explicit `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS`. This does not change the
request drain timeout. Stop the API server normally. A forced shutdown,
an unavailable page or the disk cap can prevent a restart hit.

Explicit offload configurations keep their own store policy. See the
[quickstart](fork-quickstart.md#ple-context-length-and-memory) for PLE and
KV placement.

A disk hit requires complete target KV, compressed QSA index pages and
aligned GDN state at the same boundary. QSA resumes at a compression group
boundary and rebuilds its local raw ring. In-memory matching can still use
a finer prefix. Replaying a different tail can change floating-point
rounding and generated text.

When the BF16 geometry fits, two compressed QSA page tails hold committed
draft keys, values, raw index keys and the boundary hidden row. These bytes
share the target's page lifetime, checksum, eviction and a versioned file
namespace. Each request rebuilds private positions and pooled index keys.
Partial hits, incomplete histories or insufficient draft memory start a
fresh draft cache at the target hit. Pending proposals and sampler state
are never restored. A prefix cache does not resume an in-flight request.

For a single attention-only draft layer, complete intermediate prompt
chunks can append their projections without reading older draft rows.
After publishing an aligned chunk, the next aligned chunk can reuse its
private buffer budget. The first partial or final chunk rebuilds the
private history from the published pages. This can produce a history
restore log even when all pages are still in memory.

Check `vllm:external_prefix_cache_hits_total` and
`vllm:kv_offload_tiering_read_bytes_total` for a filesystem restore.
The worker logs `Restored MTP history` separately. A high cached-token
count alone can mean a memory hit.

### Streaming restores

For a single-page hybrid layout with one file tier and transient
staging, the file tier verifies
frames using per-thread scratch space. It pins file references until the
last reader finishes. Workers read bounded batches directly into the
destination pages after pending zeroing and copies. Each frame is checked
again before the model runs. This trades an extra read for lower peak
memory. The transfer counters report logical bytes. Other layouts retain
the staged transfer path.

Before sleep, Metal waits for archive readers to finish. If the device
cache cannot be released, the host pool stays available. After wake, the
next transfer uses the new KV address.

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

Metal sizes the host pool automatically unless you set `--kv-offloading-size`
or `cpu_bytes_to_use` in `kv_connector_extra_config`. The minimum target is one
aligned host chunk, or one prefill step for hybrids.

- **Staging** (the default with a disk tier) targets one `--max-model-len`
  request across all offloaded groups, rounded up to whole aligned chunks.
  The cap is the final KV budget rounded up to a whole chunk.
  Except for [streaming restores](#streaming-restores), a full-length
  restore can briefly hold the entire prefix in host memory.
  Metal releases each persisted chunk's pages after its last reader finishes.
- **RAM cache** (host only or `"keep_host_cache": true`) targets two
  full-length requests. The cap is a quarter of the KV budget or the minimum
  pool size, whichever is larger. In #1037, a two-request cache was the
  smallest that avoided store retries at concurrency 4.

With `--gpu-memory-utilization`, automatic staging uses **additional
transient memory**. Metal sizes the KV cache as it would with offloading
disabled, then sizes the staging pool from that budget. If the startup
probe reduces the KV budget because of paging, the staging cap follows
the reduced budget. Leave enough free RAM for transfers.

A RAM cache or a pool you size yourself comes out of the automatic KV
budget, even if you use a disk tier. For an automatic RAM cache, Metal
reserves room for one full-length KV request first. If the request fits
only without the minimum pool, startup fails with guidance on adjusting
the budget or context length.

With `--kv-cache-memory-bytes`, the cache keeps its full budget and the host
pool uses **additional memory**. The startup probe checks whether both
fit and rejects an explicit KV budget that would need shrinking. With
Qwen MTP enabled, the explicit KV budget covers both the target and the
request-local draft cache.

With `--max-model-len -1` or `--num-gpu-blocks-override`, both modes keep
the two-request default and quarter-budget cap without reserving a request.

A pool smaller than one `--max-model-len` request logs a warning at startup
with the size to use. The default pool can be that small when the KV budget
caps it. Prompts longer than the pool may not be stored, and with a disk tier
a request that restores a longer prompt can stall. Related:
[vllm#62931](https://github.com/vllm-project/vllm/issues/62931).

The [startup memory breakdown](configuration.md#kv-cache-memory-settings)
shows the pool as `kv_offload_pool=`. With automatic KV sizing,
`(transient)` marks the additional staging limit. If a user-set pool leaves
no room in the shared budget, startup fails after loading the weights. Level 1
[sleep](configuration.md#sleep-mode) frees the pool.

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
