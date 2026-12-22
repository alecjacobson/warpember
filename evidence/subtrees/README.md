# Figure 18 · CPU subtree scheduling

Each trial computes **one intersection**. Every active process can subdivide a node and classify a leaf. The best geometric mean was **5.11× with 16 workers**. The baseline is one worker in this scheduler. This process experiment uses integer crossed beams reconstructed from Figure 24 and answers a different hardware question from the paper's i9-9900K run.

![Speedup across process counts](speedup.png)

| Workers | n = 8 | n = 10 | n = 16 | Geometric mean |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.00× | 1.00× | 1.00× | 1.00× |
| 2 | 1.82× | 1.83× | 1.84× | 1.83× |
| 3 | 2.46× | 2.51× | 2.54× | 2.50× |
| 4 | 2.99× | 3.06× | 3.13× | 3.06× |
| 5 | 3.27× | 3.42× | 3.54× | 3.40× |
| 6 | 3.48× | 3.81× | 4.10× | 3.79× |
| 7 | 4.04× | 4.12× | 4.28× | 4.15× |
| 8 | 4.20× | 4.41× | 4.64× | 4.41× |
| 9 | 4.35× | 4.63× | 4.56× | 4.51× |
| 10 | 4.49× | 4.79× | 5.08× | 4.78× |
| 11 | 4.55× | 5.04× | 5.35× | 4.97× |
| 12 | 4.72× | 5.04× | 3.97× | 4.55× |
| 13 | 4.77× | 5.14× | 5.00× | 4.97× |
| 14 | 4.91× | 5.29× | 4.54× | 4.91× |
| 15 | 4.87× | 5.32× | 4.44× | 4.86× |
| 16 | 4.98× | 5.54× | 4.83× | 5.11× |

Each entry divides the one-worker median by the median for that worker count. There were 2 warmups and 7 measured trials per cell. The shaded range spans the individual cases. [Quartiles and medians](summary.json) give repetition dispersion. Each input contains 24n triangles and produces n² unit cubes.

## Worker activity

![Subdivision and leaf activity across workers](timeline.png)

The timeline shows n = 8, repetition 2, chosen by proximity to the median speedup across cases at 16 workers and then to the median elapsed time for that case. Smaller beam counts and earlier repetitions break ties. The last worker's first task was 2.86 ms. The merge took 5.81 ms. Workers spent 71.5% of available time outside recorded tasks, including messaging, waits and publication. Intervals are wall times and include preemption. The coordinator row shows the final merge only.

The [scheduler](../../bench/subtrees.py) gives the root to one worker. Each split reserves shared space for immutable children. The worker continues with the left child and queues the right child through the coordinator. A split adds one outstanding task and completion removes one. Stable binary tree IDs index each split plane. A Warp kernel remaps signed edge references to those IDs, then publication in breadth-first order retires unused slots. The depth cap is 12 and the frontier replication bound is 4096. At that depth the bound cannot change the tree. Exhaustion of the 32 MiB shared arena aborts the trial.

All 432 executions matched the complete packed buffers of the serial Warp solver by SHA-256. The [independent rational check](../../tests/analytic.py) tested each reference against all unit cubes, including orientation, winding pairs, closure, area and volume. Every trial separately checked structural validity, closure, task ancestry and left-child retention.

## Timing and reproduction

The clock includes root creation, shared-memory copies, queueing, subdivision, leaf work, transfer of leaf results through pipes and deterministic publication. Initialization, process startup, input binding, verification and plotting are outside the clock. Workers used AMD EPYC 9B45 with logical CPUs assigned in physical-core-first order. The coordinator was separate. The CPU quota was 4 cores. The shared cgroup was throttled in 38 of 250 accounting periods, for 4.128 s of aggregate throttling. This includes concurrent activity. The [manifest](manifest.json) records affinity, clock snapshots, source hashes and settings.

[Raw trials](raw.jsonl) · [Compressed events](events.jsonl.gz) · [Summary](summary.json)

From the repository root on Linux, use a fresh output directory for the sweep. The second command regenerates the report and both plots from the recorded trials.

```bash
CUDA_VISIBLE_DEVICES='' uv run python -m bench.subtrees --out runs/subtrees --workers 16 --counts 8 10 16 --warmups 2 --reps 7
CUDA_VISIBLE_DEVICES='' uv run python -m bench.subtrees --out runs/subtrees --render
```
