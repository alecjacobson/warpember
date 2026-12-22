# EMBER evidence ledger

The [machine-readable ledger](ledger.json) includes source hashes, timing intervals and every failed attempt. Historical marks are CPU reference values. The Warp trials use reconstructed inputs or conventions.

Counts include repeated trials. Geometry fixtures have no timed samples. Each input that fails on multiple runs contributes a failure in each series.

| Figure | Topic | Input | Geometry | Measured samples | Failures | Artifact |
| --- | --- | --- | --- | ---: | ---: | --- |
| 1 | Pipeline | reconstructed | device verification, device verification, sampled labels and all leaf origins | 1 | 0 | [fig01-1 GPU](../../bench/evidence/gallery-cuda1-1/fig01-1.png), [traversal](../../bench/evidence/gallery-pipeline/traversal.png) |
| 2 | Homogeneous queries | reconstructed | passed | 0 | 0 | [fig02](../../evidence/concepts/fig02.md) |
| 3 | Nested shells | reconstructed | passed | 0 | 0 | [fig03](../../evidence/concepts/fig03.md) |
| 4 | Reference propagation | reconstructed | passed | 0 | 0 | [fig04](../../evidence/concepts/fig04.md) |
| 5 | One leaf | reconstructed | passed | 0 | 0 | [fig05](../../evidence/concepts/fig05.md) |
| 6 | Splitter | reconstructed | passed | 0 | 0 | [fig06](../../evidence/concepts/fig06.md) |
| 7 | Finite cuts | reconstructed | passed | 0 | 0 | [fig07](../../evidence/concepts/fig07.md) |
| 8 | Coplanar priority | reconstructed | passed | 0 | 0 | [fig08](../../evidence/concepts/fig08.md) |
| 9 | Plane exchange | reconstructed | passed | 0 | 0 | [fig09](../../evidence/concepts/fig09.md) |
| 10 | Slivers | reconstructed | passed | 0 | 0 | [fig10](../../evidence/concepts/fig10.md) |
| 11 | Certified shortcuts | reconstructed | passed | 0 | 0 | [fig11](../../evidence/concepts/fig11.md) |
| 12 | Pruning | reconstructed | passed | 0 | 0 | [fig12](../../evidence/concepts/fig12.md) |
| 13 | Pair latency | reconstructed | device verification and sampled side labels | 8892 | 36 (12 cases) | [13](13.png), [comparison report](../../evidence/comparison/README.md) |
| 14 | Iterated milling | reconstructed | matched audited buffers | 3780 | 0 | [14](14.png), [medians](../../evidence/milling-repeated/medians.png), [milling report](../../evidence/milling/README.md) |
| 15 | Representative pair | reconstructed | device verification | 2 | 0 | [gallery-15-21](../../bench/evidence/gallery-15-21/raw.jsonl), [gallery-cuda15](../../bench/evidence/gallery-cuda15/raw.jsonl), [gallery-inputs](../../bench/evidence/gallery-inputs/raw.jsonl) |
| 16 | Cost by stage | reconstructed | device verification and sampled side labels | 161 | 0 | [16](16.png), [policy report](../../evidence/policy/README.md) |
| 17 | Ablations | reconstructed | device verification and sampled side labels | 189 | 0 | [17](17.png), [17-crop](17-crop.png), [policy report](../../evidence/policy/README.md) |
| 18 | Parallel scaling | reconstructed | device verification and sampled side labels, passed | 735 | 0 | [18](18.png), [speedup (scaling)](../../evidence/scaling/speedup.png), [timeline (scaling)](../../evidence/scaling/timeline.png), [speedup (subtrees)](../../evidence/subtrees/speedup.png), [timeline (subtrees)](../../evidence/subtrees/timeline.png), [subtrees report](../../evidence/subtrees/README.md), [18-cuda](18-cuda.png) |
| 19 | Ten models | reconstructed | device verification | 10 | 0 | [fig19-1 GPU](../../bench/evidence/gallery-cuda19-1/fig19-1.png), [fig19-10 GPU](../../bench/evidence/gallery-cuda19-10/fig19-10.png), [fig19-2 GPU](../../bench/evidence/gallery-cuda19-2/fig19-2.png), [fig19-3 GPU](../../bench/evidence/gallery-cuda19-3/fig19-3.png), [fig19-4 GPU](../../bench/evidence/gallery-cuda19-4/fig19-4.png), [fig19-5 GPU](../../bench/evidence/gallery-cuda19-5/fig19-5.png), [gallery-cuda19-6](../../bench/evidence/gallery-cuda19-6/raw.jsonl), [fig19-7 GPU](../../bench/evidence/gallery-cuda19-7/fig19-7.png), [fig19-8 GPU](../../bench/evidence/gallery-cuda19-8/fig19-8.png), [fig19-9 GPU](../../bench/evidence/gallery-cuda19-9/fig19-9.png), [gallery-inputs](../../bench/evidence/gallery-inputs/raw.jsonl) |
| 20 | Textures | reconstructed | device verification and UV transfer | 3 | 1 | [fig20-1-closed-parts](../../bench/evidence/gallery-chair/fig20-1-closed-parts.png), [fig20-1-closed-parts GPU](../../bench/evidence/gallery-cuda-chair/fig20-1-closed-parts.png), [fig20-1-small](../../bench/evidence/gallery-small/fig20-1-small.png) |
| 21 | Four layers | reconstructed | device verification and separate selections and nesting | 4 | 0 | [fig21-1](../../bench/evidence/gallery-15-21/fig21-1.png), [fig21-1 GPU fused](../../bench/evidence/gallery-cuda21-fused/fig21-1.png), [fig21-1 GPU](../../bench/evidence/gallery-cuda21/fig21-1.png), [fig21-1-small](../../bench/evidence/gallery-small/fig21-1-small.png) |
| 22 | Dense grid | reconstructed | device verification, device verification and individual cube overlay | 3 | 0 | [fig22-1 GPU](../../bench/evidence/gallery-cuda22-1/fig22-1.png), [fig22-1](../../bench/evidence/gallery-grid/fig22-1.png), [fig22-1-small](../../bench/evidence/gallery-small/fig22-1-small.png) |
| 23 | Degeneracies | reconstructed | passed | 168 | 0 | [fig23-0 GPU](../../evidence/degeneracies-cuda/fig23-0.png), [fig23-1 GPU](../../evidence/degeneracies-cuda/fig23-1.png), [fig23-0](../../evidence/degeneracies/fig23-0.png), [fig23-1](../../evidence/degeneracies/fig23-1.png) |
| 24 | Beam intersections | reconstructed | passed | 112 | 0 | [fig24-10 GPU](../../evidence/degeneracies-cuda/fig24-10.png), [fig24-10](../../evidence/degeneracies/fig24-10.png) |
| 25 | Coincident caps | reconstructed | passed | 14 | 0 | [fig25 GPU](../../evidence/degeneracies-cuda/fig25.png), [fig25](../../evidence/degeneracies/fig25.png) |
| 26 | Native tessellation | reconstructed | device verification | 4 | 0 | [fig26-1 GPU](../../bench/evidence/gallery-cuda26-1/fig26-1.png), [fig26-1-small](../../bench/evidence/gallery-small/fig26-1-small.png), [gallery-tessellation](../../bench/evidence/gallery-tessellation/raw.jsonl), [fig26-1](../../bench/evidence/gallery26/fig26-1.png) |
| threshold | Threshold sweep | reconstructed | device verification and sampled side labels | 364 | 0 | [threshold](threshold.png), [policy report](../../evidence/policy/README.md) |

## Pair latency

Each series uses the per-case median over the indicated repetitions. Only successful cases with complete timings enter these statistics.

| Device, input and reps | Cases | Scope | Geometric mean ms | p50 ms | p95 ms | Input triangles/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| cpu/npz ×1 | 988/1000 | Resident | 1144.03 | 1075.04 | 7197.17 | 12,803 |
| cpu/npz ×1 | 988/1000 | End to end | 1152.10 | 1082.20 | 7213.28 | 12,751 |
| cuda:0/npz ×1 | 988/1000 | Resident | 229.06 | 224.08 | 778.35 | 86,786 |
| cuda:0/npz ×1 | 988/1000 | End to end | 233.20 | 227.44 | 786.05 | 85,507 |
| cuda:0/npz ×7 | 988/1000 | Resident | 227.97 | 225.14 | 763.88 | 87,098 |
| cuda:0/npz ×7 | 988/1000 | End to end | 231.75 | 228.13 | 775.73 | 85,955 |

## Resident batch throughput

Each sample solves the same ordered rows in serial batches. Inputs and outputs stay resident for each batch. Timings exclude transfer and verification. The latency distributions above exclude these samples.

| Device | Pair rows | Batch | Reps | Median ms | Input triangles/s | Observed live bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cpu | 34, 346, 350, 374 | 1 | 7 | 2614.70 | 5,988 | 64,512,316 |
| cpu | 34, 346, 350, 374 | 2 | 7 | 2420.88 | 6,467 | 68,231,836 |
| cpu | 34, 346, 350, 374 | 4 | 7 | 2420.13 | 6,469 | 73,137,020 |
| cuda:0 | 34, 346, 350, 374 | 1 | 7 | 609.04 | 25,706 | 64,512,316 |
| cuda:0 | 34, 346, 350, 374 | 2 | 7 | 608.38 | 25,734 | 68,231,836 |
| cuda:0 | 34, 346, 350, 374 | 4 | 7 | 608.79 | 25,717 | 73,137,020 |
