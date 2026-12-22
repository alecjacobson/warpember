# Exact verification and reconstructed examples

The tests use arbitrary-precision integers offline. The [reference solver](../tests/oracle.py) overlays every transverse support and coplanar edge on the original triangles. It casts rational rays from interior points, trying new directions whenever a ray touches an edge. Verification rejects duplicate interiors and subtracts matching convex polygons in both directions, grouped by support and winding pair. Opposite arrangement normals require swapped counts. A selected boundary must also match orientation and balance the signed incidences on each exact supporting line.

## Seeded scenes

Seed 3530181 produces 1,000 distinct ordered integer inputs, with 200 scenes per operand count from one through five. The ten families include nested shells, coincident and inverted copies, face, point and edge contacts, oblique tetrahedra, sub-grid slivers, self-crossing soups, full-grid coordinates and translations. The generator also combines jump vectors into signed scalar counts. Each run compares every arrangement cell and selected union patch to the independent reference. The [input hash manifest](../cases/index.jsonl) separately covers 25 frozen fixtures.

| Campaign | Passed | Arrangement patches | Selected patches |
| --- | ---: | ---: | ---: |
| [Single leaf, CPU](random-cpu.jsonl) | 1,000 | 44,796 | 32,599 |
| [Single leaf, CUDA](random-cuda.jsonl) | 1,000 | 44,796 | 32,599 |
| [Mixed policy, CPU](random-subdivision-cpu.jsonl) | 1,000 | 63,252 | 43,863 |
| [Mixed policy, CUDA](random-subdivision-cuda.jsonl) | 1,000 | 63,246 | 43,857 |

All single-leaf patch digests agreed. Mixed policy cycles through a single leaf, a forced midpoint split with threshold 4 and maximum depth 3, and the default policy. In the first mixed-policy runs 17 ordered patch digests differed, all in the default group. Case 587 had 110 CPU and 104 CUDA patches. Both covered the exact same oriented surface. Source manifests differ across these runs, including the plane predicate implementation. The original records alone cannot establish the cause.

The [refined trace CPU run](refined/cpu.jsonl) and [ten CUDA batches](refined/) repeated the mixed-policy campaign. All 2,000 results passed, and the per-device JSONL records were byte-for-byte identical to the earlier mixed-policy results. Each manifest identifies the source snapshot and the SHA-256 digest of its records. Several files, including the trace implementation, changed during the campaign. These independent checks establish agreement with the oracle for each run.

A [CPU replay](../tests/replay_splits.py) reproduced [both ordered digests](refined/splits.jsonl) for all 17 differences by varying just the rounding of two multiply-adds in the split variance heuristic. Separate binary64 products and additions matched CPU. Rounding once per multiply-add matched CUDA. In case 587 the two largest variances differed by about 10⁻¹⁴. This changed the first split from z = 8 to y = 6, accounting for the 110 versus 104 arrangement cells. The exact clipping and classification kernels were unchanged.

The [identity tests](../tests/test_identities.py) verify commutativity for union and intersection, preserving the corresponding winding labels under permutation. Both De Morgan laws hold in the enclosing cube. These comparisons operate on oriented surfaces after repeated exact Boolean operations.

## Construction checks

| Figure | Evidence |
| ---: | --- |
| [2](concepts/fig02.md) | Finite point, line, face, ray and segment bounds |
| [3](concepts/fig03.md) | Doubled winding and cavity after shell reversal |
| [4](concepts/fig04.md) | All 127 node references checked against box membership |
| [5](concepts/fig05.md) | Exact corners, cuts, decisions and replayed paths for B − A |
| [6](concepts/fig06.md) | Vertex counts and signed edge cycles |
| [7](concepts/fig07.md) | Finite cuts and repeated subsegments |
| [8](concepts/fig08.md) | Triple coverage under face priority permutations |
| [9](concepts/fig09.md) | Finite path clipping, same-wall reconnection and rejected contacts |
| [10](concepts/fig10.md) | Sliver area and volume with shifted planes and forced global corner rays |
| [11](concepts/fig11.md) | Certified shortcut and three controls |
| [12](concepts/fig12.md) | Pruning with fixed stock counts zero and one |

The [event records](concepts/path-events.json) include both signs of endpoint contact, a singular plane swap, an unsafe wall and an in-plane miss. For Figure 10 the finite solver used 21 shifted-plane witnesses after subdivision. The symbolic variant classified all 18 cells of the unsplit scene with global corner rays when the local path was disabled.

## Survey geometry checks

The [paired comparison](overlay/overlay.jsonl) uses three measured successes near the 10th, 50th and 90th percentiles of the combined input triangle count. The sample was frozen when 275 successful measurements were available. Both devices produced identical snapped inputs, packed output digests and labelled, oriented coverage. The [CPU](overlay/cpu.jsonl) and [CUDA](overlay/cuda.jsonl) runs used the indexed NPZ assets.

| Pair | Input triangles | Selected polygons per device | Unmatched endpoint events |
| --- | ---: | ---: | ---: |
| 374 | 4,512 | 41,113 | 0 |
| 183 | 15,722 | 16,479 | 0 |
| 71 | 69,046 | 58,422 | 0 |

The [exact comparator](../tests/overlay.py) groups polygons by oriented support and ordered side counts. It subtracts directed edges by cancelling signed endpoint events on exact lines. Shared cuts and T-junctions vanish even when tessellations differ. Equality of the resulting boundaries implies equality of compact planar multiplicities. Each run also checked structural validity, edge balance and two sampled side labels per pair. Cross-device agreement alone cannot detect a shared labelling error.

In a separate [CPU quarantine diagnostic](diagnostic/diagnostic.jsonl), all 12 strict import failures reproduced. Explicit quarantine removed 298 zero-area triangles across those pairs, recording the original face indices. The residual inputs and all 344,667 output polygons passed structural and closure checks. Independent winding checks covered 24 sampled patches using the retained operand sizes. The [CUDA diagnostic](diagnostic-cuda/diagnostic.jsonl) agreed with the CPU run on every retained triangle hash, native output digest and sampled patch ID. These results apply to the changed inputs. The original survey still counts every strict rejection, and the diagnostic contributes no timings.

The [completed 1,000-row study](comparison/README.md) matched the original import ledger on both devices. The two differing native digests both passed exact labelled overlays. [All repeated latency samples](latency/README.md) matched the survey.

## CPU process experiments for Figure 18

The [queued subtree scheduler](subtrees/README.md) retains the left child and shares the right. All 432 one-Boolean trials matched the serial packed outputs, including at sixteen workers. The geometric mean speedups against its own one-worker run were 3.06× at four, 4.41× at eight, and 5.11× at sixteen. The four-core cgroup throttled 38 of 250 accounting periods. Short trials can use more than four logical CPUs before a quota window expires. The measurements include dispatch and merging. They do not imply sustained execution on sixteen dedicated cores.

### Parallel leaf control

[Speedup](scaling/speedup.png) · [Worker timeline](scaling/timeline.png) · [Raw trials](scaling/raw.jsonl) · [Event stream](scaling/events.jsonl) · [Manifest](scaling/manifest.json)

The [Linux process scheduler](../bench/scaling.py) times one Boolean per trial. One coordinator subdivides the soup, shares each immutable frontier with the persistent workers and publishes the result in stable order. Each worker executes the usual Warp CPU kernels for a complete leaf. The clock includes dispatch, shared-memory copies, pipe transfers and the serial merge. Startup and validation are excluded. The paper's workers also perform subdivision and queue sibling subtrees. This experiment isolates parallel leaf work in the Warp port.

All 432 executions matched the exact-checked serial output byte for byte. Each worker count from 1 to 16 ran beams with n = 8, 10 and 16, with two warm-ups and seven measured trials per case. The geometric mean of per-case median-time ratios was 2.29× at four workers, 2.86× at eight and 3.18× at sixteen. The timeline uses the median final speedup case and its median repetition. At n = 10 the 16 workers filled after 5.67 ms, with 85.8% of worker time outside leaf work over the 19.02 ms trial. The long serial merge is visible at the end.

The cgroup allowed four CPU cores and throttled 10 of 172 accounting periods during the experiment. Aggregate throttled time was 0.368 s. Each worker used one logical CPU with physical cores assigned first. This virtual machine, scheduler and scene set differ from the published i9-9900K benchmark.

## Figures 23–25

[CPU samples](degeneracies/raw.jsonl) · [CUDA samples](degeneracies-cuda/raw.jsonl) · [CPU settings](degeneracies/manifest.json) · [CUDA settings](degeneracies-cuda/manifest.json)

All 21 reconstructed scenes passed on both devices. Each distinct output received a full oriented check. Every repetition on the same device matched its first digest. The n = 10 beam digests differed between devices, with the same exact coverage, volume and native face count. The [analytic checks](../tests/analytic.py) verify every unit cube with both side labels and compare the twenty cubes against an exact extruded footprint intersection. The two [matching](degeneracies/fig23-0.png) and [alternate](degeneracies/fig23-1.png) diagonal patterns in Figure 23 both produced volumes 208, 212, 208, 144, 432 and 360.

| Scene | Native polygons | CPU ms | CUDA ms |
| --- | ---: | ---: | ---: |
| Beams, 2 | 68 | 1.812 | 4.236 |
| Beams, 4 | 276 | 5.446 | 9.458 |
| Beams, 8 | 1,076 | 21.948 | 14.689 |
| [Beams, 10](degeneracies/fig24-10.png) | 1,668 | 37.380 | 19.613 |
| Beams, 16 | 4,212 | 125.589 | 28.285 |
| Beams, 20 | 6,548 | 224.910 | 28.422 |
| Beams, 32 | 16,628 | 863.245 | 39.510 |
| Beams, 64 | 66,036 | 7,230.224 | 71.875 |
| [Twenty coincident caps](degeneracies/fig25.png) | 856 | 2,851.222 | 718.902 |

These are resident medians after two warm-ups and seven measured repetitions, with CPU wall-clock and CUDA event timing. The measurements precede the refined fractional-axis path and parallel pair kernel. At n = 64 there were 139,363 global corner-ray rescues among 164,328 cells, each scanning the original soup. The early records' zero peak-byte field is unavailable data. File hashes in the manifests identify the tested sources.

The CUDA job held the cooperative exclusive GPU lock. No unrelated workload was visible at admission. MIG process-query permissions prevent establishing hardware-wide isolation. CPU resources were shared with a four-core quota. Cgroup throttling occurred in 115 of 1,083 accounting periods during the CPU campaign and 22 of 143 during the CUDA campaign. The campaigns overlapped, so these counters include concurrent activity.

## Reproduction

Use a development environment from the repository root. Each command creates a fresh output. To compare devices, repeat the device-aware commands with `--device cuda:0` on an available CUDA device. Run GPU measurements with an idle device.

```bash
uv run python -m tests.random_scenes --device cpu --one-leaf --out runs/one.jsonl
uv run python -m tests.random_scenes --device cpu --out runs/mixed.jsonl
uv run python -m tests.replay_splits --out runs/splits.jsonl
uv run python -m tests.concepts --device cpu --out runs/concepts
uv run python -m bench.scaling --out runs/scaling
uv run python -m tests.degeneracies --device cpu --out runs/fixtures
```

To reproduce the separate survey checks, set `THINGI10K_NPZ` to the indexed asset directory. See the [recovery code](../bench/recover.py) for input identification. The comparison uses temporary packed buffers in `runs/overlay-buffers`.

```bash
uv run python -m bench.diagnostic --out runs/diagnostic
uv run python -m bench.overlay --stage cpu --out runs/overlay
uv run python -m bench.overlay --stage cuda:0 --out runs/overlay
uv run python -m bench.overlay --stage compare --out runs/overlay
```
