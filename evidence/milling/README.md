# Figure 14 · Triangular insert reconstruction

The original drill, feed and placements are unavailable. This experiment
uses a single rotating triangular insert. Each operation subtracts the
convex hull of the insert at two consecutive poses. A Warp kernel
enumerates the supporting triples of all six vertices and requires eight
outward triangular facets. Horizontal caps are shared by
consecutive poses. No static tool replaces a sweep.

Start with a cube of side 2,400 centered at the origin. Rotate the stock
30° about x and snap each coordinate with floor(x + 0.5). Rotate the
equilateral insert of circumradius 210 in steps of 4° and advance 12
grid units along z, from −1,620 to 1,620. The insert center stays on
the z axis. All 271 poses and 270 tools use the same integer grid.

The workpiece remains in exact form. Every step rebinds the surviving
boundary to a unit jump, rebuilds the tree and compacts the live support,
edge and attribute planes. One root split just below the incoming tool
isolates the already selected boundary for certified reuse. This schedule
can subdivide broad stock faces away from the hole. The number of native
polygons therefore reflects both cutting and partitioning.

## What was checked

Consecutive convex hulls occupy disjoint open z slabs. A separate
unbounded-integer oracle clips the original stock triangles against each
hull and the hull triangles against the stock. Intersection volumes add
exactly. Adjacent caps cancel, leaving only the latest cap. For each step
the oracle compares the full oriented boundary with the cumulative
subtraction, checks closure at all T-junctions and verifies rational
volume. It rejects any volume increase.

To compare differently subdivided surfaces the oracle groups edges by
oriented support and exact supporting line. It sums signed starts and
ends at each rational vertex. Equal endpoint balances imply equal edge
multiplicity along the whole line because the intervals are bounded.
Equal boundary multiplicity in a plane implies equal polygon coverage
because the exterior has zero multiplicity. This check includes duplicate
coverage and orientation.

Checkpoints at steps 1, 71, 90, 180 and 270 are reloaded and verified. All
exact fields must match the live workpiece before its certification is
reused. Each nonterminal restart also runs the next operation and compares
its digest with the uninterrupted chain.

## Timing and replay

Prepare all swept tools before timing. After two first-step warm-ups, record
one resident latency per step, including rebind, solver and compaction.
Download, geometric checks and checkpoint I/O are outside the interval.
Use the recorded configuration and source hashes to identify the exact
implementation. This is a reconstructed sequence with different geometry
and scheduling from the historical measurements.

```bash
uv run python -m bench.milling --device cpu --out runs/milling --save-checkpoints
uv run python -m bench.milling --device cuda:0 --out runs/milling-cuda --reference runs/milling/raw.jsonl
```

The second command requires all input and exact output hashes to match
the audited CPU run. Omitting `--reference` repeats the independent
geometry checks instead. Only the native checkpoint archives are needed
to reload the workpiece. They can be regenerated with the first command.

## Measured results

The [independent audit](raw.jsonl) passed all 270 operations. The
[CPU replay](../milling-cpu/raw.jsonl) and [CUDA replay](../milling-cuda/raw.jsonl)
matched every exact buffer hash and each other. The replays use matching
solver sources. The earlier audit used a different BSP revision. Each run
records per-file hashes and CPU accounting with its measurements.

| Step | Workpiece polygons | Edge references | Live planes | CPU ms | CUDA ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 20 | 68 | 49 | 1.515 | 4.564 |
| 71 | 2,348 | 9,066 | 1,539 | 2.699 | 7.612 |
| 90 | 2,815 | 10,820 | 2,014 | 2.666 | 8.159 |
| 180 | 4,620 | 17,500 | 4,264 | 3.168 | 7.034 |
| 270 | 6,945 | 26,374 | 6,222 | 6.139 | 12.400 |

The first material removal occurred at step 10 and the last at 261.
Workpiece volume decreased from 13,819,401,600 to approximately
13,654,247,393.878 cubic grid units. The outgoing insert leaves many
small cuts on the stock surface. Latency peaked near exit at 8.468 ms
on CPU and 22.725 ms on CUDA. Median latency across all steps was 3.084 ms
on CPU and 8.231 ms on CUDA. Neither run required a scratch replay.
Peak tracked live buffers reached 5,706,488 bytes at a phase boundary.
Transient and runtime allocator use may be larger.

The CUDA run used stream events and a cooperative exclusive GPU lock.
Preflight reported no visible local GPU process or activity in pmon.
Compute process queries lacked permission, limiting visibility across
the hardware. The CPU timer used a monotonic wall clock. The container
had a four-core quota. Neither replay reported CPU throttling. The
independent audit recorded 93 throttle events totaling 1,643,103 μs
across the whole run, including offline geometry verification.
