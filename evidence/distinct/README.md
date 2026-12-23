# One launch per distinct pair

The 20 batch medians sum to **122.0 ms for 988 exact differences**. This is **213.03 million input triangles/s** on 25,989,970 triangles, about **14.2×** the historical CPU rate of roughly 15 million/s in [EMBER Figure 13](https://www.graphics.rwth-aachen.de/publication/03339/). The workloads use the authors' pair list and transforms on different hardware, with reconstructed inputs and timing boundaries.

| Measurement | CUDA events | Synchronized wall clock |
| --- | ---: | ---: |
| Throughput in millions of input triangles/s | 213.03 | 212.25 |
| Total measured time divided by completed operations | 0.1235 ms | 0.1239 ms |
| Median time for a whole group | 6.205 ms | 6.228 ms |
| One isolated solve, geometric mean in this run | 0.240 ms | 0.252 ms |

The amortized times measure throughput. An application waiting on the entire group will see the group time. The geometric mean for one pair at a time is still above 0.160 ms.

## How the measurement works

- Shuffle the 1,000 ordered pairs with seed 3530181 and split into 20 groups of 50. Apply the original strict input checks. Twelve pairs had a triangle collapse on the grid. The remaining groups had 50 (nine groups), 49 (ten groups) or 48 calls (one group).
- Build two independent mesh indexes per successful row and capture a plan. Separate synchronized geometric means were 2.200 ms for both indexes together and 1.889 ms for plan setup including retries. Three plans needed a larger allocation. These setup costs, input conversion and validation downloads are excluded from solve measurements.
- Record a start event, fork to one stream per accepted row, submit **one** complete A − B graph per stream, join the streams and record the end. Every call constructs fresh cross contacts, partitions, classifies, selects and writes an exact mesh on the GPU. No worker overwrites an intermediate result.
- Verify every output before the next submission. After two warmups, take the median of seven trials per group. The rate uses total triangles divided by summed group medians. Across groups the median cost divided by group size ranged from 0.1040 to 0.1390 ms. Resampling whole groups 2,000 times gave a 95% interval of 204.98–220.50 million triangles/s.
- All 988 digests matched the [verified resident outputs](../resident-check/). The harness checked 8,892 isolated launches, 8,892 grouped outputs and another 988 untimed outputs. A second [throughput experiment](../prepared/) uses fewer streams and repeated launches.
- An RTX PRO 6000 Blackwell MIG slice with 94 SMs ran under the cooperative exclusive lock. No unrelated GPU process was visible on admission. Restricted process visibility prevents confirming hardware-wide isolation. The four-core cgroup reported no throttling across 484 periods.

[Summary](summary.json) · [Example group](b00/groups.jsonl) · [Raw timings and setup](b00/timings.jsonl) · [Reproduction](../../docs/experiments.md#dynamic-and-indexed-cuda-comparison) · [Usage](../../README.md#run-distinct-pairs-concurrently)
