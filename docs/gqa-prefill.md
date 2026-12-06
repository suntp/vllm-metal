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

## KV partitioning for short continuations

On M5 Pro and M5 Max, eligible BF16 GQA6 and GQA8 continuations can distribute
a long KV scan across grouped h2 threadgroups by default. An existing wider
grouped kernel retains precedence.
The policy requires at least 4,096 computed KV tokens per prefill sequence, at most
256 new prefill rows in the batch, and a context bound of at most 131,072. A
mixed batch can use it after the existing dispatcher separates ordinary decode
rows and when the longest context belongs to a prefill sequence.

The selector compares the incumbent with up to eight tile-aligned partitions.
The producer's target is five threadgroups per GPU core, capped at the
320-threadgroup budget from MLX Metal SDPA. The selector takes the smallest
count reaching at least 85% of the best predicted throughput and admits at most
16 MiB of partition scratch per attention call. The one-partition
choice runs the incumbent. The producer writes partial outputs and softmax
statistics for the reducer. The full-tile NAX pipeline retains precedence.
A cold request starts on the existing prefill route. A later chunk can qualify
once its KV prefix has been computed.
