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

The same cost model covers compact and interleaved caches at all three ratios.
It estimates ordinary NAX with query tiles of 64 and grouped NAX with tiles
of 16. Count visits to 32-token KV tiles per 16 query rows and per query head.
Weight guarded visits by 1.5 and add the work across prefill sequences. The longest KV scan supplies a serial floor for each tile
height. A partial query tile incurs the guard cost on its scan. Ordinary
unsplit NAX incurs it on every scan.

1. Use the larger of the ordinary scan and ordinary bulk cost. Retain
   ordinary NAX if the grouped scan reaches 95% of this cost.
2. For each supported grouped width, take the larger of its scan and bulk
   costs. The number of active groups is
   `active_query_blocks × (query_heads / width)`, using 16-row blocks.
   The bulk penalty is `((width − 1) / 2) × cores / groups`.
3. Choose the cheapest grouped width only when it costs strictly less than
   95% of ordinary NAX. Keep the narrower grouped width on a tie.

Bulk cost is `weighted_visits × (1 + 2 / width) × (1 + penalty) / (16 × cores)`.
Ordinary NAX uses width 1 and zero penalty.

The model was fit jointly on 10- and 40-core M5-family GPUs over single,
ragged pure-prefill and mixed-prefill suffixes. Model selection used grouped
cross-validation. The 20-core GPU and separate shape families were held out.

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
