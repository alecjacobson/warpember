# Exact CUDA mesh differences

The [single-pass benchmark](../distinct/) sustained **224.75 million input triangles per second**, about **15.0×** the historical CPU rate. Each accepted pair ran once per timing window. For one indexed pair at a time the geometric mean was **0.220 ms**, or **7.28×** the historical CPU speed. A call that rebuilds the hierarchy and consumes new device arrays every time took **0.468 ms**, including the copy.

![Cumulative latency distributions and throughput for the CUDA plans](comparison.svg)

| Measurement | Geometric mean | Median | 95th percentile | Million input triangles/s |
| --- | ---: | ---: | ---: | ---: |
| Historical CPU, [EMBER Fig. 13](https://www.graphics.rwth-aachen.de/publication/03339/) | 1.600 ms | — | — | ~15 |
| [First Warp CUDA graph](../resident-time/) | 0.729 ms | 0.689 ms | 1.569 ms | 32.25 |
| Rebuild hierarchy and solve | 0.429 ms | 0.394 ms | 1.055 ms | 52.95 |
| Replace inputs, rebuild and solve | 0.468 ms | 0.424 ms | 1.135 ms | 48.77 |
| [Indexed, isolated](../prepared/) | 0.220 ms | 0.207 ms | 0.454 ms | 106.67 |
| [Indexed, one launch per distinct pair](../distinct/) | — | — | — | 224.75 |
| [Indexed, six launches per stream](../prepared/) | — | — | — | 215.23 |

Isolated timings are medians over seven trials after two warmups, aggregated over 988 accepted pairs. The [case table](pairs.csv) includes all 12 strict rejections. The isolated geometric mean remains 0.060 ms above the 0.160 ms target.

Throughput divides total triangle count by total measured time. In the single-pass run the median group took **5.888 ms** to finish. Dividing the sum of group medians by 988 gives **0.1170 ms per completion**. Both concurrent measurements include stream fork and join.

## Changes since the previous solver

The [paired comparison](progress.json) uses the same rows and exact subdivisions as the [previous CUDA run](https://github.com/alecjacobson/warpember/tree/bf704c8/evidence/accelerated). The intervals resample pairs with replacement 2,000 times.

| Isolated operation | Previous | Current | Speedup (95% interval) | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Rebuild | 0.537 ms | 0.429 ms | 1.251× (1.246–1.256×) | 988 / 988 |
| Replace and rebuild | 0.576 ms | 0.468 ms | 1.231× (1.226–1.236×) | 988 / 988 |
| Indexed | 0.241 ms | 0.220 ms | 1.095× (1.094–1.097×) | 987 / 988 |

- The dynamic solver tests neighboring groups in Morton order before checking individual triangles. When a fine queue fills, it reprocesses every surviving coarse group. Four parallel walks share a ray on smaller query batches.
- Each clipped cell proposes an interior point from three adjacent vertices in local coordinates. Every edge must accept the candidate in integer arithmetic. This reduced exact refinements from 25,564 to 8,855. All 43 symbolic rescues remain covered.
- Early subdivision rounds process four segments per warp. Reserving child space before the sign tests allows those operations to overlap. A single scan produces plane, ring and edge offsets.
- The previous single-pass run sustained 213.03 million triangles/s. A [trial with two segments per warp](https://github.com/alecjacobson/warpember/commit/df118ab) took 0.216 ms for isolated pairs but reduced throughput to 208.80 million/s. Restoring four and adjusting the number of blocks gave 224.75 million/s. All [20 matched groups](scheduling.csv) improved over the prior solver.

The one isolated slowdown was pair 582, from 1.002 to 1.017 ms (+1.5%). It needed 15,244 splits over 38 levels. [Eight additional comparisons](dense.csv) on this pair held the solver fixed and varied the subdivision grid. The previous grid took 0.982 ms geometrically and the new one 1.032 ms. Both use four segments per warp in the first four rounds. We kept the new schedule for the gains across the full workload. Each row gives median event times over nine trials after four warmups. To repeat the comparison, change the first 16 rounds in [partition](../../ember_warp/forest.py) from 1,024 blocks for eight rounds and 384 for eight to 768 for four, 1,536 for four and 512 for eight. Leave the later rounds unchanged.

See the [stage measurements](../stages/) for the cost of each part of an isolated launch and a controlled test of empty subdivision queues.

## Setup and reuse

Both paths construct cross contacts, subdivide, classify, select, transfer attributes and compact on the GPU. Each dynamic call rebuilds the entire tree. The replacement test runs an untimed B − A before each timed restoration of A − B. Three dynamic plans required larger arenas.

The indexed path prepares two immutable operands and captures one graph per pair. Measured separately after import, building both indexes took 2.238 ms and plan setup took 1.789 ms as geometric means. The [reuse estimate](reuse.json) spreads those costs over synchronized launches on each pair before taking the geometric mean. Upload, output downloads and verification are excluded.

| Calls on one indexed pair | Estimated wall time per call |
| ---: | ---: |
| 1 | 4.305 ms |
| 4 | 1.264 ms |
| 16 | 0.499 ms |
| 64 | 0.303 ms |

See [device usage and lifetimes](../../README.md#keep-repeated-cuda-calls-on-the-device).

## Correctness and scope

All 17,784 dynamic outputs, including warmups and replacements, matched the [validated resident graph](../resident-check/) byte for byte. The indexed series matched all 988 digests and passed its [concurrency checks](../prepared/). Twelve pairs failed the same strict import checks for quantization collapse. No repaired geometry entered a timing average. Both plans also matched on [1,000 small scenes](../accelerated-oracle/) spanning ten families and five indicators, checked with an independent rational oracle.

The integrated suite passed 234 tests with one CUDA-only case skipped on CPU. Compute Sanitizer memcheck with ordinary allocations reported zero errors in the 13 plan integration tests. With pooled allocations, all 13 passed address checking with stream-order tracking disabled. The production memory pool passed 10,010 alternating sliver launches with output checks every 1,001 calls. The [pooled stream-order investigation](https://github.com/alecjacobson/warpember/issues/41) remains open.

The [historical comparison](../../ember-paper-targets.json) uses the published parallel CPU aggregate on an eight-core Core i9-9900K. We used the authors’ ordered pair IDs and transforms, pinned indexed geometry, an inferred A − B operation and a joint 26-bit grid. The authors' executable, exact input conversion and timing boundaries were unavailable. The aggregate ratios compare different hardware and implementations.

All 60 final timing batches used the same [solver revision](https://github.com/alecjacobson/warpember/commit/9fba88c), Warp 1.20.1 and the cooperative exclusive GPU lock on a 94-SM RTX PRO 6000 Blackwell MIG slice. No unrelated GPU process was visible on admission. MIG restrictions prevent confirming hardware-wide isolation. The four-core cgroup recorded no throttling across 783 periods for the dynamic campaign, one throttled period out of 596 (74,554 μs) for repeated launches and no throttling across 479 periods for single-pass groups.

[Dynamic summary](summary.json) · [Raw trials](b00/timings.jsonl) · [Indexed summary](../prepared/summary.json) · [Reproduction commands](../../docs/experiments.md#dynamic-and-indexed-cuda-comparison) · [Algorithm](../../docs/algorithm.md#cuda-pair-solver)
