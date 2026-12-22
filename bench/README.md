# Benchmark sources, gallery and measurements

The [experiment guide](../docs/experiments.md) covers installation, measurement boundaries and the pair campaign. The [figure builder](../figures/reproduce.py) reads saved JSONL files without downloading geometry or running a Boolean. For the complete report, run the following from the checkout.

```bash
uv run python -m ember_warp reproduce --figures 1-26 --include-threshold --out runs/report
```

The output includes a Markdown index, comparison plots, raw log hashes, geometry statuses, failed records and a machine-readable ledger. Historical points come from [published and digitized references](../ember-paper-targets.json). The new results measure reconstructed scenes. No timings were obtained from the authors' executable or the external comparison programs.

## Original pair inputs

The [authors' supplement](https://graphics.rwth-aachen.de/media/papers/339/ember-supplemental-material.zip) from the [EMBER project](https://www.graphics.rwth-aachen.de/publication/03339/) includes a pair catalog and high-resolution figures. It contains no README, operation field, drill sweeps or camera parameters.

| File | SHA-256 |
| --- | --- |
| Supplement ZIP | `fe78c142d73e33fa142abdec04cd762e6915acfa3a55d26abc06164c3af4f18a` |
| Embedded `benchmark-cases.json` | `73e67fa510187fbaebc15936825cb79e8b09459b6edfcd1cd216dc841408cfb2` |

The embedded JSON matches [Manifold's catalog](https://github.com/elalish/manifold/blob/066e54d5d06844b96e407edd1bbcd6c8201e1348/extras/ember_tests/testfiles/ember-benchmark-cases.json) byte for byte. We infer A − B from its [runner](https://github.com/elalish/manifold/blob/066e54d5d06844b96e407edd1bbcd6c8201e1348/extras/ember_tests/man_bench.cpp). The [ordered manifest](../cases/pairs.jsonl) stores a 3×4 matrix for each instance, transcribed from the four homogeneous columns. The [file inventory](../cases/pairs-assets.jsonl) keeps separate file and Thing IDs, raw and indexed byte hashes, orientation and manifold metadata. It records the original source units without conversion.

The 1,000 rows contain 26,178,246 input triangles across 1,499 unique files. Thingi10K marks all these files oriented, PWN and free of self-intersections. Twelve lack the solid and edge-manifold flags and sixteen lack the vertex-manifold flag. These metadata do not certify the snapped inputs. No files or rows were replaced.

For an independent rebuild, set `THINGI10K_NPZ` to the extracted `npz` directory and `THINGI10K_METADATA` to the CSV directory from the [pinned dataset](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/2d5d3b2f3cd3711028ad75b12788c13b25559ec6). The following commands use network access. Recovery accepts a downloaded ZIP via `--archive`. It always checks both catalogs and the raw file index.

```bash
uv run python -m bench.recover --metadata "$THINGI10K_METADATA" --npz "$THINGI10K_NPZ" --output runs/recovered
uv run python -m bench.audit --npz "$THINGI10K_NPZ" --out runs/audit.jsonl
uv run python -m bench.preflight --npz "$THINGI10K_NPZ" --output runs/indexed
uv run python -m bench.preflight --npz "$THINGI10K_NPZ" --audited-raw runs/audit.jsonl --output runs/raw
```

The [streaming audit](evidence/raw-vs-npz.jsonl) compares all original STL triangle corners in order, including orientation. In 953 files every decoded coordinate agrees. The other 546 have at least one unequal coordinate. The audited raw preflight reuses each identical stream and decodes the remaining original files again. All 988 successful snapped corner hashes and 12 strict input rejections agree between the [raw CPU](evidence/preflight-raw/imports.jsonl), [indexed CPU](evidence/preflight-cpu/imports.jsonl) and [indexed CUDA](evidence/preflight-cuda/imports.jsonl) imports. Raw and indexed floating frame values differ for 219 successful rows. The [regression tests](test_measurements.py) verify catalog order, origin and basis transformation, input checks and gallery digests.

## Resident batch throughput

```bash
uv run python -m bench.batch --device cpu --batch-size 2 --out runs/batch-cpu-2
uv run python -m bench.batch --device cuda:0 --batch-size 2 --out runs/batch-cuda-2
```

Run sizes 1, 2 and 4 in fresh processes with distinct output directories. Each sample covers the same four ordered rows 34, 346, 350 and 374, totaling 15,656 input triangles. Each group uploads, transforms, snaps and binds every input before timing. Results remain resident until the group finishes. Solver calls execute serially on one stream, with the usual host-dependent scheduling and synchronization. We time groups with CUDA events or a CPU monotonic wall clock, sum group times per sample and report the median of seven samples following an initial call and two warm-ups. Downloads and checks occur after timing. The ledger excludes batches from the individual case distributions.

| Batch | CPU triangles/s | CUDA triangles/s | Live bytes observed at solver phase boundaries | CUDA process pool high-water bytes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | [5,988](evidence/batch-cpu-1/raw.jsonl) | [25,706](evidence/batch-cuda-1/raw.jsonl) | 64,512,316 | 95,404,968 |
| 2 | [6,467](evidence/batch-cpu-2/raw.jsonl) | [25,734](evidence/batch-cuda-2/raw.jsonl) | 68,231,836 | 99,124,488 |
| 4 | [6,469](evidence/batch-cpu-4/raw.jsonl) | [25,717](evidence/batch-cuda-4/raw.jsonl) | 73,137,020 | 104,029,672 |

The process high-water figure includes work outside the timed region. The live buffer count can miss transient allocations. On these four cases larger batches raised memory use and changed CUDA throughput by less than 0.2%. The CPU runs shared a four-core quota with other processes and used nice level 10. CPU throttling, launch configuration, device information and source hashes are in each job's configuration and summary.

## Gallery recipes

The [gallery runner](gallery.py) checks hashes before import. Set `THINGI10K_NPZ` as above to match the indexed files. For raw STL decoding instead, unset it and optionally set `THINGI10K_RAW` to a directory of original files. Set `EMBER_GALLERY` to a directory of the separate non-Thingi10K assets named in [the source list](evidence/gallery-chair/config.json) for offline runs. With this variable unset the runner fetches those assets as needed. Check the original sources' terms when downloading or redistributing material.

```bash
uv run python -m bench.gallery --figures 20 21 22 26 --small --out runs/small
uv run python -m bench.gallery --figures 1 --device cuda:0 --out runs/plate
uv run python -m bench.pipeline --device cuda:0 --out runs/traversal
uv run python -m bench.gallery --figures 15 --out runs/land
uv run python -m bench.gallery --figures 19 --panels 1 --device cuda:0 --out runs/models-1
uv run python -m bench.gallery --figures 20 --preflight --out runs/chair-input
uv run python -m bench.gallery --figures 20 --closed-parts --out runs/chair-closed
uv run python -m bench.gallery --figures 21 22 --device cuda:0 --out runs/layers-grid
uv run python -m bench.gallery --figures 26 --panels 1 2 --out runs/tessellation
```

For Figure 19 omit `--panels` to run all ten or select one per job. The unmodified chair preflight exits nonzero and records its open chain. [Input checks](evidence/gallery-inputs/raw.jsonl) cover the original gallery candidates and generated fixtures. The logs record the actual transform, frame, snapped corner hash, source array hashes, display view, topology sizes and solver statistics. Some early configurations list the pair driver's default CUDA event timer. Every gallery row uses its explicit scope, a **single synchronized resident wall measurement** including any compilation during the call. Input preparation, validation and rendering are separate. The `indexed` flag on generated fixtures in early logs records the configured asset mode. Those fixtures have no external files.

### Figure 1 and Figure 15

[Figure 1](evidence/gallery-cuda1-1/fig01-1.png) subtracts a 1,194,952-triangle Voronoi lamp from a tilted 12-triangle plate centered at the origin. Its half-axes are (0.39, 0, 0), (0, 0.23, −0.4) and (0, 0.025, 0.014), giving a thickness of about 0.0573. The [uninstrumented job](evidence/gallery-cuda1-1/raw.jsonl) took 4,143.8 ms on CUDA. In a [separate profile](evidence/gallery-pipeline/raw.jsonl), node management and split selection took 3,479.7 of 4,229.3 ms. Of 14,006 terminal nodes, 11,829 survived pruning and 3,305 contained both operands. The [traversal plot](evidence/gallery-pipeline/traversal.png) uses the gallery camera for the split boxes, mixed leaves and a sample of 40,790 accepted integer winding paths.

The [output index](evidence/gallery-pipeline/leaves.jsonl) stores one run per line as `[depth, node_at_depth, first_output_index, source_face_ids]`. IDs 0–11 address the plate. Subtract 12 from larger IDs to recover lamp face indices. Replay checks each of the 191,854 origins, the full packed output hash and two independent winding labels. The sampled labels do not prove complete independent coverage of this large input.

[Figure 15](evidence/gallery-cuda15/raw.jsonl) uses Land and AxelsAndLocks, which match the 29,472 and 2,568 triangle counts and silhouettes. Neither count occurs anywhere in the 1,000-pair JSON. We reconstructed both placements. CPU and CUDA agree on 99,112 native output rings, compared with 48,750 in the paper. The poses, placement of subdivision cuts and local splits can all affect that count. The historical surface and ordered source planes are unavailable for an exact overlay.

### Figure 19

Every panel uses the published face counts and operation order. Centers, scales and relative translations are reconstructed. Inputs appear as an equal blend of the two projected surfaces. Outputs are opaque and share the input camera. Times are milliseconds and memory is the process-level Warp CUDA pool high-water mark.

| Panel | A | Operation | B | Output rings | ms | Peak bytes |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| [1](evidence/gallery-cuda19-1/fig19-1.png) | Bunny | ∩ | Armadillo | 283,792 | 1,445.8 | 1,132,203,868 |
| [2](evidence/gallery-cuda19-2/fig19-2.png) | 1717684 | ∩ | 940414 | 1,984,156 | 8,826.2 | 5,002,612,188 |
| [3](evidence/gallery-cuda19-3/fig19-3.png) | 313444 | − | Bunny | 312,937 | 1,317.1 | 892,585,296 |
| [4](evidence/gallery-cuda19-4/fig19-4.png) | Armadillo | ∩ | 472173 | 146,227 | 2,200.7 | 1,905,078,528 |
| [5](evidence/gallery-cuda19-5/fig19-5.png) | 135730 | − | 313444 | 876,808 | 5,508.3 | 2,803,936,960 |
| [6](evidence/gallery-cuda19-6/raw.jsonl) | 54725 | ∩ | 472173 | 77,721 | 1,075.8 | 802,729,552 |
| [7](evidence/gallery-cuda19-7/fig19-7.png) | 132432 | − | 65904 | 432,770 | 3,540.9 | 1,978,841,260 |
| [8](evidence/gallery-cuda19-8/fig19-8.png) | 551021 | ∩ | 313444 | 395,078 | 3,303.4 | 1,719,537,316 |
| [9](evidence/gallery-cuda19-9/fig19-9.png) | Bunny | − | 132432 | 562,234 | 3,117.4 | 1,558,131,524 |
| [10](evidence/gallery-cuda19-10/fig19-10.png) | 551075 | − | 56630 | 152,195 | 1,583.0 | 1,261,158,924 |

### Figures 20–22 and 26

- **Textures.** D. Sanchez's [Bar Chair Round 01](https://polyhaven.com/a/bar_chair_round_01) has 14,373 glTF triangles and fails the closed-chain test. The explicit [closed component selection](chair.py) excludes the disconnected 6,603-triangle trim containing glTF triangle 176 and keeps 7,770 source triangles with their original UVs. The [render](evidence/gallery-cuda-chair/fig20-1-closed-parts.png) uses the model's diffuse map and a reconstructed checkerboard cutter. The [result](evidence/gallery-cuda-chair/raw.jsonl) has 184 reversed cut walls and 28 reversed chair patches with negative inside winding. Checks cover the original corners, source UVs including seams, weight sums, material IDs and reversal by oriented barycentric determinants.
- **Layers.** Seed 3530181 fixes the 100 level-two icospheres. Four central placements guarantee overlap. One arrangement of 32,000 faces and a single pass over both counts for thresholds 1–4 took [213.0 ms on CUDA](evidence/gallery-cuda21-fused/raw.jsonl). The [earlier four-pass selection](evidence/gallery-cuda21/raw.jsonl) produced identical packed outputs. Each timing is one sample. [The four layers](evidence/gallery-cuda21/fig21-1.png) have 51,107, 55,480, 34,866 and 13,758 rings. Separate selections agree. The exact difference of each higher layer and its predecessor is empty on CPU and CUDA.
- **Dense grid.** [The intersection](evidence/gallery-cuda22-1/fig22-1.png) uses a rippled 26,000-triangle ellipsoid and 30³ cubes in [−1,1]³. Each cube spans four fifths of its pitch. The [CUDA job](evidence/gallery-cuda22-1/raw.jsonl) processed 32,815 leaves and yielded 584,997 rings in 2,038.3 ms. The [smaller fixture](evidence/gallery-small/raw.jsonl) compares against an independent oriented overlay of eight separately computed cube intersections.
- **Tessellation.** The silhouette and placement of [supplement row 14](evidence/gallery-tessellation/raw.jsonl) match the button and clawed cutter shown in the authors' comparison. We treat this as a candidate. Its 2,450-face button minus the 51,674-face Maltese Falcon gives 50,380 rings and 7,392 exact T-junction vertices. Of 1,967 input button triangles with boxes disjoint from every cutter triangle box, 1,073 survive and 946 of those split. The [generated proxy](evidence/gallery26/fig26-1.png) provides a fully synthetic example. Both scenes use native polygon outlines. The measurements include side counts, edge lengths and valence after splitting at every collinear endpoint. We did not rerun the other tessellators.

## Asset attribution

The [Thingiverse inventory](../cases/gallery.json) lists candidates joined by Thing ID. ID 787623 has no entry in this snapshot. Numbers in the table above are **file** IDs. Attribution and license families below follow [Thingi10K](https://github.com/Thingi10K/Thingi10K) metadata. Rendered inputs are transformed, and outputs show cuts and intersections. The underlying models retain their individual terms. The gallery runner generates local views for all scenes. We publish numeric evidence for mixed-source composites in Figure 15, Figure 19 panel 6 and Figure 26 panel 2, leaving those PNGs local.

| File | Creator and source | Recorded terms |
| --- | --- | --- |
| 37266 | m6mafia, [Two Color World](https://www.thingiverse.com/thing:11660) | GPL |
| 54725 | addy, [Metatron by Bathsheba Grossman](https://www.thingiverse.com/thing:16673) | GPL |
| 56630 | bld, [Textured Earth](https://www.thingiverse.com/thing:17336) | CC BY-SA |
| 65904 | chanso1, [Anatomical Heart](https://www.thingiverse.com/thing:21103) | CC BY |
| 121404 | CentaurDesign, [Race Car](https://www.thingiverse.com/thing:43969) | CC BY-SA |
| 126660 | colinfizgig, [Maltese Falcon](https://www.thingiverse.com/thing:46631) | CC BY-NC-SA |
| 132432 | MakerBot, [Lancia Stratos](https://www.thingiverse.com/thing:49865) | CC BY |
| 135730 | CosmoWenman, [Albert Einstein by Jacob Epstein 1933](https://www.thingiverse.com/thing:51501) | CC BY |
| 313444 | bourbon_and_cigars, [Waving Cat](https://www.thingiverse.com/thing:163032) | CC BY |
| 472173 | MakerBot, [Big Boy Locomotive](https://www.thingiverse.com/thing:259005) | CC BY |
| 551021 and 551075 | LeFabShop, [Famous Paris buildings](https://www.thingiverse.com/thing:311002) | CC BY-SA |
| 940414 | Markellov, [Voronoi lamp](https://www.thingiverse.com/thing:584714) | CC BY-SA |
| 1329185 | Adafruit, [Pocket PiGRRL](https://www.thingiverse.com/thing:807591) | CC BY-SA |
| 1717684 | yeg3d, [Frankenstein's Monster with Removable Brain](https://www.thingiverse.com/thing:1081535) | CC BY |

The Stanford Bunny and Armadillo are credited to the **Stanford Computer Graphics Laboratory**. See the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/) for use conditions including restrictions on commercial use. We used the [5,002-triangle Bunny variant](https://github.com/lisyarus/voxelizer/blob/701b4d282c51bebca370fe2497085dfaa9bb6ba9/examples/bunny/bunny.obj) and the [345,944-triangle Armadillo](https://graphics.stanford.edu/pub/3Dscanrep/armadillo/Armadillo.ply.gz).
