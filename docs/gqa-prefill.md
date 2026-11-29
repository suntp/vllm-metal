# Grouped NAX prefill

MLX enables grouped NAX prefill by default. Set `VLLM_METAL_NAX_GQA_PREFILL=0`
and restart workers to disable it.

Grouped kernels support causal BF16 prefill with query/key and value head
dimensions of 256. A pure prefill batch can contain several requests with
different query and cached-prefix lengths. The dispatch chooses one width
for all requests. The width counts query heads sharing one KV head per threadgroup.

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

For a prefill dispatch, the scheduler supplies cumulative query offsets and
each request's KV length after the append. The selector sums per-request
causal tile visits and active query blocks, and uses the longest per-request KV
scan. Every request retains its own causal offset and block-table row. Native
callers pass the prefill rows with `nax_prefill_batch`. In a pure prefill call,
`num_decode_requests=0`. In an ordinary mixed batch, the plan covers the one
or more prefill sequences following the decode prefix. The existing mixed
router decides whether to split off decode. Only the separate NAX prefill
dispatch uses the suffix plan. Its query-block offset uses the selected
kernel's block height, including after a pipeline fallback.

Larger physical pages must be multiples of the kernel page size. Whole-batch mixed
fallbacks, verification windows, sliding windows, softcap, sinks, and unsupported
geometries follow their existing paths. An unknown GPU core count or an
insufficient pipeline thread limit selects ordinary NAX. A loose KV length
bound in a direct single-sequence call can change the width estimate. The
shader always uses the actual per-request sequence lengths.
