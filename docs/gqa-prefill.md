# Grouped NAX prefill

MLX enables grouped NAX prefill by default. Set `VLLM_METAL_NAX_GQA_PREFILL=0`
and restart workers to disable it.

Grouped kernels support a single causal BF16 sequence with equal query/key and
value head dimensions. The width counts query heads sharing one KV head per
threadgroup.

| Head dimension | Query heads per KV head | Kernel page size | Grouped widths |
| --- | --- | --- | --- |
| 128 | 2 | 16 or 32 tokens | 2 |
| 128 or 256 | 4 | 16 or 32 tokens | 2, 4 |
| 256 | 6 | 16 tokens | 2, 3, 6 |
| 256 | 8 | 32 tokens | 2, 4, 8 |

For compact and interleaved caches, the grouped kernel must be predicted more
than 10% cheaper than ordinary NAX. The selector first checks the longest
grouped KV scan against this margin. For GQA2, keep ordinary NAX when its full-tile split
pipeline is selected. Otherwise h2
is the only grouped candidate. For the other ratios, h2 wins when it reaches
the scan-time floor. Otherwise the selector compares the throughput costs of
half and full width, keeping half width on a tie.

Larger physical pages must be multiples of the kernel page size. Mixed batches,
nonzero query-block offsets, sliding windows, softcap, sinks, and unsupported
geometries follow their existing paths. An unknown GPU core count or an
insufficient pipeline thread limit selects ordinary NAX. A loose KV length
bound in a direct native call can change the width estimate. The shader uses
the actual sequence length.
