# Resident CUDA mesh differences

**0.729 ms geometric mean and 32.25 million input triangles per second** across 988 valid pairs. The 95% bootstrap interval for the geometric mean is 0.709–0.749 ms. All 1,000 inputs are in the [case table](pairs.csv), including the 12 strict input rejections. The solver processed 25,989,970 input triangles on the successful rows.

![Latency distributions on the successful inputs](latency.svg)

| Timed interval | Geometric mean | p50 | p95 | Input Mtri/s |
| --- | ---: | ---: | ---: | ---: |
| CUDA graph, device events | 0.729 ms | 0.689 ms | 1.569 ms | 32.25 |
| [Device-side replacement and graph replay](../resident-replace/summary.json) | 0.769 ms | 0.724 ms | 1.678 ms | 30.61 |
| Graph submission through synchronization, wall clock | 0.740 ms | 0.699 ms | 1.593 ms | 31.82 |
| Fresh host arrays through full output download | 5.652 ms | 5.062 ms | 10.655 ms | 4.36 |
| [Earlier Warp CUDA solver](../latency/README.md), resident | 227.966 ms | 225.143 ms | 763.884 ms | 0.087 |

The separate replacement series alternated B − A with A − B on the same graph. The measured interval includes the device copy of the restored A and B and the entire A − B computation. All 8,892 restored outputs matched their verified digest. The ten additional exclusive timing windows recorded no CPU throttling in 814 periods.

All 988 resident medians improved over the previous CUDA solver. The paired geometric-mean speedup was **312.8×** (95% bootstrap interval 304.8–321.3×). The fresh call improved by 41.0× (39.6–42.4×). The slowest resident median was 5.912 ms on pair 13. The [summary](summary.json) and [comparison](comparison.json) preserve the full precision and the five slowest cases.

## Historical reference

Figure 13 of the [SIGGRAPH 2022 EMBER paper](https://www.graphics.rwth-aachen.de/publication/03339/) reports a [1.6 ms geometric mean and about 15 million input triangles/s](../../ember-paper-targets.json) for parallel C++ on an eight-core Intel Core i9-9900K. The historical mean is 2.20 times the new resident time, and the new throughput is about 2.15 times the published rate. The 939 resident medians below 1.6 ms compare individual observations with an aggregate reference. They cannot establish a count of head-to-head wins.

These are different machines and builds. We used the authors’ ordered pair IDs and transforms, pinned indexed geometry, the inferred operation A − B and a joint 26-bit frame. Strict failures remain in the ledger and never enter a time average. The original executable, input conversion and precise timing boundaries were unavailable. A fresh host call, including upload and download, remains above the paper's 1.6 ms number.

In a separate diagnostic, substituting the [twelve repaired inputs](quarantine.json) into the population yields 0.729 ms and 32.13 million triangles/s over 1,000 calls. This changes the geometry by explicitly quarantining collapsed triangles. See [verification](../resident-check/README.md) for details.

## Timing protocol

- Each job evaluated one pair at a time in a fixed shuffle (seed 3530181). Each interval uses two warm-ups and seven individual repetitions. Compute a median per case, then take the geometric mean of medians. Throughput divides total successful input faces by summed medians. Confidence intervals resample cases 2,000 times with replacement.
- The CUDA event interval starts with exact inputs in a reusable workspace. Every launch resets the solver, builds its acceleration hierarchy, detects contacts, clips and classifies patches, selects the result, emits attributes and labels, compacts live planes, and writes device status. It excludes graph construction, allocation, status download and validation. No geometry or acceleration state is reused. The wall-clock interval adds submission and synchronization.
- Synchronized workspace setup on the already bound scene took 1.450 ms geometrically, including input staging and graph capture. Three extra capacity attempts occurred during setup. Each attempt and failed warm-up is recorded separately. A fresh call includes the actual retries, frame, transforms, upload, strict validation, binding, setup, solver and exact array download. File decoding and output hashing are outside every timed interval.
- All 17,784 replay and fresh outputs including warm-ups matched the corresponding verified packed digest. The [verification campaign](../resident-check/README.md) compared the complete oriented boundary and ordered winding labels of every successful case against the established solver.
- Timings used Warp 1.20.1 on an RTX PRO 6000 Blackwell Server Edition MIG slice with 94 SMs. Each timing batch held the cooperative exclusive GPU lock through setup and teardown. No unrelated activity was visible at admission. MIG restricted process visibility, so hardware-wide isolation could not be established. The CPU quota was four cores. The 20 timing windows recorded one throttled period out of 1,345, totaling 44.7 ms of throttled time. Cgroup counters include concurrent CPU users.
- Measurements used [the merged solver](https://github.com/alecjacobson/warpember/commit/1c1b82d) with the experiment harness and evidence being prepared in the worktree. Each manifest records source hashes. Validation began before the solver PR merged and used identical solver file content throughout.

[Reproduction commands](../../docs/experiments.md#resident-cuda-pair-campaign) · [Solver design](../../docs/algorithm.md#cuda-pair-solver) · [Warm-up and raw timing example](b00/timings.jsonl)
