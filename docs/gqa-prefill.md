# Grouped NAX prefill

MLX enables grouped NAX prefill by default. Set `VLLM_METAL_NAX_GQA_PREFILL=0`
and restart workers to disable it.

Unpartitioned grouped prefill supports a single causal BF16 sequence with
query/key and value head dimensions of 256. The width counts query heads
sharing one KV head per threadgroup.

| Query heads per KV head | Kernel page size | Grouped widths |
| --- | --- | --- |
| 4 | 16 or 32 tokens | 2, 4 |
| 6 | 16 tokens | 2, 3, 6 |
| 8 | 32 tokens | 2, 4, 8 |

For compact and interleaved caches, the grouped kernel must be predicted more
than 10% cheaper than ordinary NAX. The selector first checks the longest
grouped KV scan against this margin. If it qualifies, h2 wins when it reaches
the scan-time floor. Otherwise the selector compares the throughput costs of
half and full width, keeping half width on a tie.

Larger physical pages must be multiples of the kernel page size. Sliding
windows, softcap, sinks, and unsupported geometries use the existing fallback.
An unknown GPU core count or an insufficient pipeline thread limit selects
ordinary NAX.

## KV partitioning

On a NAX-capable device with a detected GPU core count, eligible BF16 GQA6
and GQA8 prefills can distribute their KV scan across grouped h2
threadgroups. This applies to single-sequence and packed prefills. A mixed
batch can qualify after the dispatcher separates ordinary decode rows. The
partition span uses the longest KV length within the prefill subset.

The selector compares the incumbent with up to eight tile-aligned partitions.
It uses five producer threadgroups per GPU core as its target and includes
the cost of reducing the prefill rows. It takes the smallest count reaching
85% of the best predicted throughput, with up to 16 MiB of scratch per
attention call. The incumbent runs when one partition qualifies. Wider
grouped kernels and the full-tile NAX pipeline retain precedence. The
selector evaluates each prefill chunk using the KV length available to
that chunk.
