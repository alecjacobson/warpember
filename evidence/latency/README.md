# CUDA latency on the ordered pair list

The [manifest](../../cases/pairs.jsonl) fixes 1,000 cases. We evaluated A − B, with the operation inferred from the secondary runner. Of 26,178,246 input triangles in the original list, 25,989,970 belong to the 988 successful cases. All 12 failures were INVALID_INPUT due to triangle collapse during 26-bit snapping. The [separate diagnostic](../verification.md#survey-geometry-checks) tested explicitly modified inputs without changing this denominator.

| Interval | Geometric mean | p50 | p95 | Input triangles/s |
| --- | ---: | ---: | ---: | ---: |
| Resident | 227.97 ms | 225.14 ms | 763.88 ms | 87,098 |
| End to end | 231.75 ms | 228.13 ms | 775.73 ms | 85,955 |

These are per-case medians over seven calls following two warm-ups. Each job records the first successful call separately, potentially with a warm compilation cache. Resident times are CUDA event intervals. End-to-end times start from decoded host arrays and include the final exact download. [Batch timing](../../bench/README.md#resident-batch-throughput) is separate.

All **6,916 measured calls** agreed with the [independent single-sample survey](../survey/) on native output digests for each case. Per distinct result, checks included device ring and oriented-chain verification plus two independent winding probes. Across the 988 outputs we counted 64,164,002 native polygons and 1,976 winding probes. The aggregate work included 3,452,021 leaves, 678,617,371 directed pair attempts and 3,875,277 local splits. The largest observed live-buffer count at a solver phase boundary was 685,209,080 bytes. Instantaneous memory use can be higher.

The [23 profiled cases](../policy/README.md) took 1.015× the resident time of their uninstrumented counterparts, with 95% paired bootstrap interval 1.013–1.017. Both comparisons use seven repetitions. The timing includes the synchronization needed to isolate stages on this implementation.

## Integrity and machine conditions

Run the [campaign checks](../../docs/experiments.md#verify-the-archived-campaign) to verify raw hashes, manifest identity, protocols, ordering, warm-ups, repetitions and digests. The 125 directories here supply 997 rows. The default series in the policy experiments on [34](../policy/ablations-34/raw.jsonl), [346](../policy/ablations-346/raw.jsonl) and [350](../policy/ablations-350/raw.jsonl) supply the other three.

Measurements used the cooperative exclusive GPU lock, with preflight checks at admission. A restricted process query on this MIG slice prevents proving hardware-wide isolation. The CPU quota was four cores. Cgroup throttling occurred in 358 of 29,823 periods across the 128 job windows, totaling 8.35 seconds of throttled time. These counters include other CPU activity and nondefault trials inside the three matched-policy jobs.

Revision manifests were captured during development, so many record a dirty worktree. We audited the loaded Warp module identifiers across the repeated CUDA jobs and reran earlier survey and policy batches with different module builds. All 273 superseded case and variant outcomes were unchanged. The published default CUDA jobs used the following modules.

| Module | Warp identifier |
| --- | --- |
| model | dc4e8b2 |
| frontier | f9a36ba |
| bsp | 23fc0bf |
| trace | 2c178d6 |
| select | e5a8337 |
| exact_io | 36c15c9 |

The results measure this Warp implementation and the available hardware. The CPU numbers from the original paper refer to a different machine and executable.

After the study, the final frame extent reduction moved to a Warp kernel and numeric descriptor validation was tightened. Replaying all 1,000 indexed imports on each backend reproduced the preflight files byte for byte. The time series above uses the measured revision, including its original frame setup in the end-to-end interval.
