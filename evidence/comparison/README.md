# CPU and CUDA on 1,000 matched pairs

**988 successful cases and 12 strict input rejections on each device.** All 988 successful results agree in oriented surface coverage and the winding numbers on both sides. The [case table](paired.csv) keeps every original row. A failed measurement has blank timings.

![Pair-by-pair resident timing and speed ratios for the two single-sample runs](paired.png)

Of 988 paired successes, 986 had identical packed output hashes. For the remaining two, we replayed both devices, required the same input and output hashes as in the original runs, and compared every polygon by [exact labelled overlay](../../tests/overlay.py).

| Case | CPU polygons | CUDA polygons | Result |
| --- | ---: | ---: | --- |
| [1](../differences/pair-1/overlay.jsonl) | 31,554 | 31,554 | Only 53 axis-plane offsets changed, by at most two grid units. All non-plane buffers matched. |
| [285](../differences/pair-285/overlay.jsonl) | 506,305 | 505,907 | Different tessellations. The exact comparison covered 2,015,019 CPU edges and 2,013,427 CUDA edges. |

Both overlays had zero residual edge events. Partition choices use floating-point estimates and can change the cut locations. Predicates and surface checks use exact signs. The CPU and GPU comparisons establish cross-backend agreement. A shared error could still affect both devices. Independent winding checks on the large pairs covered two interior points per result. The [small-scene tests](../verification.md) use a separate full rational oracle.

## Timing scope

The [CPU](../cpu/) and [CUDA](../survey/) surveys each contribute one measured call per successful case. CPU used a monotonic wall clock at nice level 10. CUDA used events on one stream. CPU time divided by CUDA time has geometric mean **4.99×** with 95% paired bootstrap interval **4.82–5.17×**. CUDA was faster on 984 cases. CPU was faster on rows 130, 669, 675 and 698. Row 698 took 1,275 ms on CPU and 5,750 ms on CUDA, with [most GPU time in the local BSP](../policy/README.md).

The [separate CUDA latency campaign](../latency/README.md) used two warm-ups and seven measurements per case. Its per-case medians divided by the single GPU samples have geometric mean 0.995 (0.993–0.997). The CSV columns prefixed with `repeated_` refer to that campaign. Columns ending in `_n` are the number of native output polygons. Times are milliseconds.

The CPU and GPU jobs overlapped on the same four-core machine. CPU cgroup throttling occurred in 111 of 42,290 periods during the CPU jobs (2.805 s) and 44 of 4,028 during the single-sample GPU jobs (1.198 s). These overlapping cgroup counts are not additive. GPU benchmarks held the cooperative exclusive lock and checked visible activity. Process queries were permission-limited on the MIG slice, so hardware-wide isolation could not be established. These ratios compare the two Warp backends on this host. They do not compare the port with the original EMBER implementation.

## Rebuild

[Campaign checks](../../docs/experiments.md#verify-the-archived-campaign) validate the logged input and output hashes, repetitions and status ledger. Rebuild the CSV, plot and [summary](consistency.json) with `uv run python -m bench.consistency --out runs/paired`.

To rerun an individual exact comparison, configure the [indexed files](../../docs/experiments.md#inputs-and-historical-scope) and use a fresh output directory.

```bash
uv run python -m bench.overlay --rows 285 --stage cpu --out runs/pair285
uv run python -m bench.overlay --rows 285 --stage cuda:0 --out runs/pair285
uv run python -m bench.overlay --rows 285 --stage compare --out runs/pair285
```
