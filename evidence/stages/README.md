# Where isolated CUDA time goes

Subdivision took **50.5% of the instrumented time** across 988 accepted pairs. The next largest cost was classification at 24.4%. Removing the initial empty-queue test saved about 8 μs on typical intersecting pairs but slowed all 38 cases with no cuts. We retained the test in the solver.

## Full solves with identical geometry

Both schedules run the same contact, subdivision, classification and output kernels. The control skips the first 16 rounds when there are no segments. The trial always issues them. Both retain queue bounds checks and continue beyond level 16 for as many rounds as needed. The conditional runs on the device.

| Subdivision depth | Pairs | Control | Unconditional | Faster without the test |
| --- | ---: | ---: | ---: | ---: |
| No cuts | 38 | 74.3 μs | 95.5 μs | 0 |
| 1–16 levels | 510 | 191.0 μs | 182.3 μs | 510 |
| Over 16 levels | 440 | 281.9 μs | 274.0 μs | 440 |
| All accepted | 988 | 219.1 μs | 213.2 μs | 950 |

Each time is the geometric mean of per-pair medians. The paired speedup was 1.027× (95% bootstrap interval 1.024–1.031×). The trial cost 28.5% more on the zero-cut group. This tradeoff depends on the workload mix. The [release timings](../accelerated/) use the control schedule in a separate campaign.

## Stage measurements

| Stage measured separately | Geometric mean | Share of summed time |
| --- | ---: | ---: |
| Find cross contacts | 23.6 μs | 15.4% |
| Partition faces | 114.3 μs | 50.5% |
| Classify, select and resolve | 56.0 μs | 24.4% |
| Scan and publish output | 22.2 μs | 9.7% |

The shares divide the sum of stage medians by the total across all stages and pairs. Geometric means do not add. Separate captures and boundary events raised total time by 1.74% relative to the intact control.

**What would it take to reach 160 μs?** In a [cost model](summary.json) that scales each pair's intact latency by the fraction spent in each stage, doubling subdivision speed alone gives an estimated 161.2 μs. Tripling it gives 141.6 μs. Doubling both subdivision and classification gives 133.5 μs. These hypothetical times assume unchanged costs everywhere else. The measured control was 219.1 μs.

## Validation and reproduction

All 26,676 instrumented and intact outputs matched the verified control byte for byte across both schedules and the four-stage sequence. All 12 strict rejections retained their diagnostic. The [reproduction instructions](../../docs/experiments.md#isolated-cuda-stage-costs) cover input preparation, alternating trial order, warmups, sampling and the offline audit.

All 20 batches ran the same [measurement code](https://github.com/alecjacobson/warpember/tree/93acab2) with Warp 1.20.1 on the 94-SM Blackwell MIG slice. The last 16 manifests mark a working-tree change while the offline report and tests were being written. Every solver and measurement source hash matched the recorded revision. Each batch used the cooperative exclusive lock. No unrelated GPU activity was visible on admission. MIG visibility limitations prevent confirming hardware-wide isolation. The four-core cgroup recorded throttling in 4 of 757 periods (192,195 μs).

[Summary](summary.json) · [Example trials](b00/timings.jsonl) · [Capture code](../../bench/stages.py) · [Offline checks](../../bench/stage_report.py)
