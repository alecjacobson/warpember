# Checking exact CUDA pair results

The [summary](summary.json) accounts for all 1,000 ordered inputs. The graph reproduced 988 successful differences and all 12 strict quantization rejections. For every success the harness regenerated the earlier subdivision result and matched its archived digest. The graph also reproduced its own packed output byte for byte on replay.

| Check | Outcome |
| --- | ---: |
| Successful oriented overlays with zero residual events | 988 of 988 |
| Native rings in the CUDA pair results | 14,919,745 |
| Native rings in the earlier subdivision results | 64,164,002 |
| Independent winding samples | 1,976 |
| Cells requiring a symbolic corner ray | 43 |
| Capacity increases before a successful graph | 3 |

The [comparison kernel](../../bench/resident_check.py) compares compact polygon unions without requiring the same subdivisions. Each incoming and outgoing edge contributes a signed endpoint event. For each oriented support, ordered pair of winding labels and supporting line, equal endpoint charges imply equal signed interval coverage. Finite planar polygon chains with equal oriented boundaries have equal multiplicity because both vanish outside their bounded supports. The modular hashes only shortlist candidates. Exact determinants confirm orientation, incidence and line membership. Three cases (71, 183 and 374) also passed the separate [Python integer overlay](../../tests/overlay.py).

Each CUDA result passed exact device verification of ring geometry and chain closure. The selected labels have material on the back and empty space on the front under the difference rule. The checks also verify source operand, face indices and original corners. Independent point probes cover two patches per result. Agreement with the archived solver would not expose an error common to both implementations.

For an independent check, the [small-scene oracle](../../bench/resident_oracle.py) compares exact winding-labelled coverage with unbounded rational arithmetic. [All 1,000 results](../resident-oracle/) passed across ten families and five selection rules. The seed was 3530181. Integration tests cover UVs, artificial capacity exhaustion, symbolic slivers, cancellation, changing inputs, downstream device consumption and quadratic growth. The package and experiment suite passed 201 tests across CPU and CUDA.

Strict snapping rejected 12 inputs. The [separate control](../resident-time/quarantine.json) removed exactly the 298 previously recorded zero-area face instances. The two residual inputs and output were verified for each case. All twelve labelled results matched the archived diagnostic. The control does not change the strict failure count.

## Instrumentation

On the RTX PRO 6000 Blackwell MIG slice, Compute Sanitizer 13.2.23 reported zero errors in all six pair integration tests using ordinary allocations. The same tests passed pooled address checking with stream-order tracking explicitly disabled. The uninstrumented pooled stress test alternated 10,010 thin intersections on one graph, including a cell requiring symbolic classification, and verified the packed output at every 1,001-launch barrier.

**Pooled stream-order diagnostics remain unresolved.** The default instrumentation reported potential use before allocation in the conditional graph body. The same diagnostic occurs in a four-byte, single-stream Warp loop with no geometry code. A pre-launch device synchronization clears the one-counter reproducer. In the full tests, a setup-stream synchronization still produced potential use-after-free reports. A diagnostic run adding device barriers on both sides of replay reported CUDA error 716 on a symbolic sliver. These controls do not prove a false positive or a production memory error. The production graph uses the same stream for allocation and execution and holds its buffers through consumption. No per-launch device barrier was added to the solver.

See [the diagnostic commands](../../docs/experiments.md#conditional-graph-diagnostics) and [the open investigation](https://github.com/alecjacobson/warpember/issues/41).
