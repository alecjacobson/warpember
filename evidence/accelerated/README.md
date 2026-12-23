# Exact CUDA mesh differences

The [single-pass benchmark](../distinct/) sustained **213.03 million input triangles per second**, about **14.2×** the published CPU rate. Every pair ran once per timing window. For one indexed pair at a time the geometric mean was **0.241 ms**, or **6.65×** the historical CPU speed. A call that rebuilds the hierarchy and consumes new device arrays every time took **0.576 ms**, including the copy.

![Cumulative latency distributions and throughput for the CUDA plans](comparison.svg)

| Measurement | Geometric mean | Median | 95th percentile | Million input triangles/s |
| --- | ---: | ---: | ---: | ---: |
| Historical CPU, [EMBER Fig. 13](https://www.graphics.rwth-aachen.de/publication/03339/) | 1.600 ms | — | — | ~15 |
| [Earlier Warp CUDA graph](../resident-time/) | 0.729 ms | 0.689 ms | 1.569 ms | 32.25 |
| Rebuild hierarchy and solve | 0.537 ms | 0.489 ms | 1.264 ms | 42.93 |
| Replace inputs, rebuild and solve | 0.576 ms | 0.520 ms | 1.346 ms | 40.13 |
| [Indexed, isolated](../prepared/) | 0.241 ms | 0.229 ms | 0.498 ms | 98.08 |
| [Indexed, one launch per distinct pair](../distinct/) | — | — | — | 213.03 |
| [Indexed, six launches per stream](../prepared/) | — | — | — | 203.79 |

The isolated figures are medians per input over seven trials after two warmups, then aggregated over 988 accepted pairs. Rates divide total input triangles by total measured time. Single-pass throughput averaged one completion per **0.1235 ms**, including the fork and the wait for all workers. The median group finished in 6.205 ms. With up to ten streams and six launches per worker, average time per completion was **0.1291 ms**. The separate isolated measurement remains 0.081 ms above the 0.160 ms target.

### What improved

A confirmed transverse intersection gives the two chord endpoints directly from the original grid triangles. A mesh without self-cuts also has constant one-sided winding on each open triangle. Its index can reuse that contribution when another operand splits the face. Both optimizations preserve exact endpoint ties and signed labels. See [the previous measurements](https://github.com/alecjacobson/warpember/tree/250b200/evidence/accelerated).

- Dynamic graph replay was 1.357× faster than [the previous resident solver](../resident-time/), with a paired 95% bootstrap interval of 1.352–1.363×. The device replacement series improved by 1.335× (1.330–1.341×). Both improved on all 988 matched pairs. The [case table](pairs.csv) includes every rejection and setup time for the indexed comparison.
- Each dynamic solve rebuilds a tree and finds all contacts. In the replacement series, an untimed B − A precedes each timed restoration of A − B, including the device copy. Both series compute the complete exact Boolean. Three dynamic plans required larger arenas.
- For reusable inputs, [independent mesh indexes](../prepared/) move self contacts and ray bins to per-operand preparation. Every launch recomputes cross contacts, partitioning, winding labels, output selection, attributes and compaction. One-time indexing and plan creation took 2.219 and 1.839 ms respectively as separate geometric means. A new pair or a one-off host call pays setup costs.
- No host reads are needed in the solve. The caller can consume the device result directly. Upload, capture, downloading the result, and verification are excluded. See [usage and lifetime](../../README.md#keep-repeated-cuda-calls-on-the-device).

### Correctness and scope

All 17,784 dynamic outputs, including warmups and replacements, matched the [validated resident graph](../resident-check/) byte for byte. The indexed series matched all 988 digests and passed its [concurrency checks](../prepared/). Twelve pairs failed the same strict import checks for quantization collapse. No repaired geometry entered a timing average. Both plans also matched on [1,000 small scenes](../accelerated-oracle/) spanning ten families and five indicators, checked with an independent rational oracle.

The integrated suite passed 229 tests. Compute Sanitizer memcheck with ordinary allocations reported zero errors in the 12 plan integration tests. With pooled allocations, all 12 passed address checking with stream-order tracking disabled. The production memory pool passed 10,010 alternating sliver launches with output checks every 1,001 calls. The [pooled stream-order investigation](https://github.com/alecjacobson/warpember/issues/41) remains open.

The [historical comparison](../../ember-paper-targets.json) uses the published parallel CPU aggregate on an eight-core Core i9-9900K. We used the authors’ ordered pair IDs and transforms, pinned indexed geometry, an inferred A − B operation and a joint 26-bit grid. The authors' executable, exact input conversion and timing boundaries were unavailable. The aggregate ratios compare different hardware and implementations.

All 60 timing batches ran under a cooperative exclusive GPU lock on a 94-SM RTX PRO 6000 Blackwell MIG slice, Warp 1.20.1. No unrelated workload was visible at admission. Restricted process visibility prevents confirming hardware-wide isolation. The four-core cgroup recorded one throttled period out of 818 in the dynamic campaign (78,785 μs), one out of 608 in the repeated campaign (69,688 μs) and none across 484 single-pass periods. All batches used the same [solver](https://github.com/alecjacobson/warpember/commit/4aad223). The [single-pass option](https://github.com/alecjacobson/warpember/commit/61024f9), tests, reports and evidence were added during the campaign. The report verifies source hashes from every batch.

[Dynamic summary](summary.json) · [Raw trials](b00/timings.jsonl) · [Indexed summary](../prepared/summary.json) · [Reproduction commands](../../docs/experiments.md#dynamic-and-indexed-cuda-comparison) · [Algorithm](../../docs/algorithm.md#cuda-pair-solver)
