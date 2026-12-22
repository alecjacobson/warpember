# What costs time in this port

The CUDA tests in this directory measured A − B on the same snapped inputs as the [pair survey](../survey/). The ordinary policy uses the class split, an inclusive threshold of 25, symbolic references, local axis witnesses with global corner rescue, pruning and 128 threads per block. The [experiment guide](../../docs/experiments.md) gives the timing intervals, provenance and commands.

## Figure 16 · Work by stage

Three initial policy cases and 20 additional cases have seven profiled measurements after two warm-ups. To reproduce the latter selection, exclude the strict input rejections and the three initial cases. Sort by combined input face count with the original zero-based row as tie-break. Pick ranks floor((i + 0.5) × 985 / 20) for i from 0 to 19. The [first](stratum-0/config.json), [second](stratum-1/config.json), [third](stratum-2/config.json), [fourth](stratum-3/config.json) and [fifth](stratum-4/config.json) jobs preserve these rows.

The table uses the median fraction across repetitions for each case and then the median across cases. Separate medians need not add to 100%. The solver synchronizes at phase boundaries for these profiles. The signed residual is the difference between the CUDA interval and the sum of disjoint wall-clock ranges.

| Phase | Median share | Range across cases |
| --- | ---: | ---: |
| Update references | 0.80% | 0.45–2.16% |
| Node management and split selection | 25.43% | 4.34–73.93% |
| Split rings | 5.46% | 2.91–15.01% |
| All subdivision | 35.96% | 7.69–79.41% |
| All leaf work | 63.88% | 20.49–92.25% |
| Classification | 9.75% | 5.11–40.51% |
| Local BSP | 49.93% | 11.35–78.15% |
| Emission | 1.31% | 0.73–4.19% |
| Residual | 0.10% | 0.05–0.31% |

Leaf work took longer than subdivision on 19 of 23 cases. The median ratio was 1.78×. The local BSP took longer than classification on 21 cases. All 23 packed outputs matched the uninstrumented survey. Choosing splits and managing nodes dominated the much larger [lamp example](../../bench/README.md#figure-1-and-figure-15).

We also [profiled the two slowest survey rows separately](outliers/probes.jsonl) with a single trial. Row 698 spent 5,672.8 of 5,749.0 ms in the local BSP. It had 16 scratch retries despite only 221,180 candidate pairs. Row 582 spent 3,708.9 of 3,933.3 ms there. Its 16,206 input faces grew to 202,281 leaf faces, with 12,077,489 candidate pairs and five retries. Neither required a global corner rescue. These counts identify expensive work. Quantifying register spills or device memory traffic requires a hardware profiler.

## Figure 17 · One change at a time

We selected rows [34](ablations-34/raw.jsonl), [346](ablations-346/raw.jsonl) and [350](ablations-350/raw.jsonl) for tractability. These three examples do not establish a general ranking. Each row uses the geometric mean of the three seven-sample medians. The ratio divides by the baseline on the same cases. Intervals are percentiles of 2,000 paired bootstrap draws on the log scale with seed 3530181. With three cases the intervals describe sensitivity to resampling these examples.

| Configuration | Resident ms | Ratio | 95% interval | Pruned nodes |
| --- | ---: | ---: | ---: | ---: |
| Default | 90.92 | 1 | — | 172 |
| Variance axis and centroid mean | 67.89 | 0.747 | 0.610–0.844 | 173 |
| Literal median | 101.62 | 1.118 | 0.519–2.281 | 228 |
| Extent midpoint | 269.92 | 2.969 | 1.263–4.561 | 355 |
| Disable direct emission on uncertified inputs | 90.88 | 0.999 | 0.999–1.000 | 172 |
| Always use the global symbolic ray | 558.76 | 6.145 | 2.354–14.634 | 172 |
| Disable indicator pruning | 141.21 | 1.553 | 1.168–2.489 | 0 |
| Finite classification | 262.21 | 2.884 | 1.152–4.955 | 172 |

The separate bounded-path experiment disables the fast integer proposals while holding finite classification fixed. Shifted-plane-only classification took 1,941.92 ms, or 7.406× the finite baseline (95% interval 2.254–41.415). See [34](finite-34/raw.jsonl), [346](finite-346/raw.jsonl) and [350](finite-350/raw.jsonl). Both finite paths yielded the same native buffers as the default solver in all three cases.

The raw imports do not carry a unit-winding certificate, so the direct-emission switch alone is a negative control. We separately ran both self-arrangements, timed with and without direct emission, and verified that the shortcut actually ran. Times below use synchronized resident wall clocks. Certification is a separate one-time cost. It exceeds the saving for a single Boolean on these inputs.

| Row | Certification ms | Ordinary ms | Direct ms | Direct faces | Distinct outputs checked |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [34](check-34.json) | 197.14 | 213.33 | 206.31 | 2,202 | 5 |
| [346](check-346.json) | 63.18 | 79.15 | 66.77 | 1,795 | 30 |
| [350](check-350.json) | 118.03 | 44.98 | 34.72 | 3,054 | 30 |

All 65 distinct outputs had zero residual edge events in a labelled, oriented overlay against their default result. The [offline check](../../bench/test_consistency.py) joins the raw digests to these overlays, including identical surfaces from later finite-path trials.

## Threshold and CUDA block size

The [346](threshold-346/raw.jsonl) and [350](threshold-350/raw.jsonl) jobs sweep the even thresholds 10–50 and every integer from 20 through 30. T = 32 minimized the geometric mean for this pair of cases, 3.79% below T = 25. T = 24 was 1.15% below 25. T = 10 was 54.90% above 25. The narrow sample does not justify changing the default.

The [64, 128, 256 block-size sweep](blocks-34/config.json) used the three policy cases. Relative to 128, the time ratios were 0.977 (0.972–0.988) and 1.072 (1.034–1.098) for 64 and 256. All block sizes matched the default digests. The generated ledger includes each frontier, recorded work, peak buffer estimates and individual threshold ratios.

GPU jobs held the cooperative exclusive lock. Preflight found no visible unrelated activity. Restricted process visibility on this MIG slice prevents establishing hardware-wide isolation. Cgroup quota was four CPU cores. Each job includes before and after CPU statistics including throttling. GPU exclusivity leaves CPU scheduling shared.
