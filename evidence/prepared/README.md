# Reusable mesh indexes on CUDA

[An isolated indexed solve](summary.json) took **0.220 ms** geometrically, with a 95% bootstrap interval of 0.214–0.226 ms. Launching independent pairs concurrently sustained **215.23 million input triangles/s**. Both figures cover the 988 strict successes. The other 12 inputs failed at the same quantization checks as before.

| Measurement | Device events | Host wall clock |
| --- | ---: | ---: |
| Isolated solve, geometric mean | 0.220 ms | 0.232 ms |
| Isolated throughput, million triangles/s | 106.67 | 101.87 |
| Concurrent throughput, million triangles/s | 215.23 | 214.65 |
| Concurrent time per operation, total time / total calls | 0.1222 ms | 0.1226 ms |

The historical reference in [Figure 13 of EMBER](https://www.graphics.rwth-aachen.de/publication/03339/) is 1.6 ms and about 15 million triangles/s. The ratio is **7.28× for isolated latency** and **14.35× for concurrent throughput**. Measured on different machines, these ratios describe the scale of the difference. The isolated call remains above the 0.160 ms stretch target. The [single-pass experiment](../distinct/) submits each pair once per timing window and verifies every output before reuse.

## What was prepared

Each immutable operand has a local tree, self contacts, axis projection bins, and a table of its own contributions at its own triangle centroids. No entry depends on the other operand. Indexing both operands took a geometric mean of 2.238 ms per pair, after import on a common grid. Binding the two indexes, allocating buffers and capturing the plan took another separately measured 1.789 ms geometrically, including retries. These are synchronized wall-clock measurements. They include module loading on initial calls. Use this approach when an application can reuse meshes and plans.

Every measured call searches for cross contacts and performs the complete exact subdivision, classification, selection, attribute transfer and compaction. It consumes and publishes device buffers without any host read. Input transfers, index preparation, graph capture, status reads and validation downloads are outside the measurement. See the [dynamic graph and changing-input measurements](../accelerated/) when the input geometry itself changes.

## Concurrency and verification

- Within each of 20 shuffled 50-pair batches, consecutive successful rows filled 89 groups of ten, ten groups of nine and one group of eight across the campaign. Each group member ran a different pair on a separate stream. Each stream submitted six complete solves. Two warmup submissions preceded seven timed submissions. Events bracketed the fork, launches and join. Wall times included waiting for completion.
- Each submission took a median of 6.589 ms across groups. Summing group medians and dividing by 5,928 calls gives 0.1222 ms of amortized device time. Throughput uses the same total time and six passes over 25,989,970 triangles. Resampling whole groups 2,000 times gives a 95% interval of 203.08–226.75 million triangles/s. The ten-stream groups alone sustained 214.99 million/s.
- All 988 first outputs matched the [exactly checked resident results](../resident-check/) byte for byte. The harness checked 8,892 individual results and 8,892 group finals including warmups. Intermediate results are overwritten during a timed submission. A separate untimed pass checked all 5,928 slots before reuse. Three plans needed larger capacity, and no partial results were accepted.
- [All 1,000 small scenes](../accelerated-oracle/) agreed with an independent rational oracle on the dynamic graph and matched byte for byte on the indexed graph. They cover ten scene families and five indicators.
- All batches used the cooperative exclusive GPU lock on an RTX PRO 6000 Blackwell MIG slice with 94 SMs. No unrelated process was visible on admission. MIG limited visibility, so hardware-wide isolation could not be confirmed. The four-core cgroup recorded one throttled period out of 596 (74,554 μs).

[Raw group example](b00/groups.jsonl) · [Isolated and setup samples](b00/timings.jsonl) · [Reproduction](../../docs/experiments.md#dynamic-and-indexed-cuda-comparison) · [API](../../README.md#reuse-an-operand-across-pairings)
