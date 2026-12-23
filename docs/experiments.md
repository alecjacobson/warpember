# Running the experiments

The package depends on Warp and NumPy. Run the measurement, plotting and offline oracle commands from the checkout with `uv sync --locked`. The solver wheel can be built separately with `uv build --wheel`. It excludes the repository-only experiment harness, tests and fixture metadata.

The Linux x86-64 warp-lang 1.20.1 wheel has SHA-256 `6b04a0f2bdba5a6ec3dac2339a5ed3b54ee5339daf14713d9a56ca667c2b0d72`. Other platform hashes are recorded in the lock file.

See the [benchmark source guide](../bench/README.md) for original asset credits, raw import checks, gallery panels, placement choices, batch runs and exact replay commands.

## Inputs and historical scope

[The original project](https://www.graphics.rwth-aachen.de/publication/03339/) links the supplemental archive. The ordered [manifest](../cases/pairs.jsonl) preserves all 1,000 rows, including reuse of the same file IDs. The [catalog](../cases/pairs-assets.jsonl) links those rows to 1,499 distinct raw Thingi10K file IDs with asset hashes, face counts and source metadata. The operation is inferred from the [Manifold runner](https://github.com/elalish/manifold/tree/066e54d5d06844b96e407edd1bbcd6c8201e1348/extras/ember_tests). We use A minus B. The two affine transforms act on column vectors. The first three columns give the basis images relative to the translated origin. The fourth gives translation.

[Recovery](../bench/recover.py) verifies the ZIP and embedded case JSON by SHA-256, checks the secondary catalog and reads the raw file index. The historical references in [the targets](../ember-paper-targets.json) include reported numbers and coordinates digitized from plots. The authors' executable, corresponding comparator builds, drill sweep geometry and gallery camera matrices have not been verified. The old Intel i9 timings cannot be divided by these Warp times to establish a speedup.

The pair runner fetches each original STL if no directory is configured. Set `THINGI10K_RAW` for a local directory of the original STL files. To use the same indexed inputs as the saved trials, set `THINGI10K_NPZ` to the `npz` directory of the [pinned Thingi10K snapshot](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/npz). Indexed data take precedence. The harness checks the asset bytes against the recorded hashes.

All [indexed CPU](../bench/evidence/preflight-cpu/imports.jsonl) and [indexed CUDA](../bench/evidence/preflight-cuda/imports.jsonl) import statuses, frames and successful snapped triangle streams agree. The [raw audit](../bench/evidence/preflight-raw/imports.jsonl) found 219 last-bit frame differences between original and indexed inputs. All 988 successful integer streams still agree. Strict import rejects 12 rows because at least one triangle collapses on the grid. The [diagnostic experiment](../evidence/diagnostic/diagnostic.jsonl) records 298 explicitly quarantined face instances, checks residual inputs and verifies the resulting outputs. Keep the strict failures in every denominator.

## Commands

Choose an idle device before timing, including for warm-ups and compilation. A job writes to a fresh directory. Use the commands below separately.

```bash
uv run python -m ember_warp check --suite exact --device cpu --random-scenes 1000
uv run python -m ember_warp check --suite exact --device cuda:0 --force-replay
uv run python -m ember_warp bench --suite pairs --device cuda:0 --rows 34 --out runs/one
uv run python -m ember_warp bench --suite pairs --variant all --device cuda:0 --out runs/all
uv run python -m ember_warp bench --suite milling --save-checkpoints --out runs/tools
uv run python -m ember_warp bench --suite fixtures --device cpu --out runs/fixtures
uv run python -m ember_warp bench --suite gallery --figures 21 22 --small --out runs/layers-grid
uv run python -m ember_warp reproduce --figures 1-26 --include-threshold --out runs/ledger
```

Omit `--rows` to include every pair. Indices start at zero. A strict run exits nonzero if any case fails. It continues recording independent cases. The default plot command consumes the repository evidence directories. Pass `--inputs` followed by individual JSONL paths or run directories to use other measurements. A policy or pair result with missing repetitions stays out of the timing aggregate.

## Measurement intervals

- **Resident.** Start after binding the transformed inputs. Stop after selection and plane compaction. Use a pair of CUDA events on the work stream or a monotonic CPU clock. The pipeline includes the launches, allocation and host waits required by the algorithm.
- **End to end.** Time decoded host arrays through device transformation, import, binding, solve and synchronized exact download. Exclude file reads, postprocessing, plotting and independent validation.
- **Batched.** Submit a declared group of already resident inputs, retaining each result through group completion. Report throughput separately from the per-case median distribution. The host scheduler has data-dependent waits, even in a batch.

The first call for a variant in a job is recorded separately. Compilation can already be cached. Production latency trials use two warm-ups and seven measured calls per case. A separate survey takes one measured sample, without the two warm-ups. The first successful sample of each distinct native output undergoes device structural and closed-chain verification and independent winding checks at up to two deterministic interior points. Repeated exact buffer hashes must match. Three size strata also have [full CPU/CUDA overlays](../evidence/overlay/overlay.jsonl).

Use seed 3530181. To replay the independent survey batches, run `python -m bench.groups --size 20` and pass each row of indices to the pair command with `--warmups 0 --reps 1` in a separate output directory. For the repeated series, the `all` trials on rows 34, 346 and 350 come from the ablation runs. Generate the remaining batches with `python -m bench.groups --size 8 --skip 34 346 350`. The pair driver shuffles inside each batch with the same seed. The CPU survey uses batches of ten at nice level 10, with the same single-sample protocol as the CUDA survey. Every batch records the exact order. A nonzero exit from a complete batch with strict input failures is expected.

The figure builder uses the per-case median, then the geometric mean across successful cases. Throughput is the sum of both input face counts divided by summed median times. Paired ratios use only common successful case IDs with equal integer-stream hashes. Bootstrap intervals resample the matched log ratios with replacement. With only a few policy cases these intervals are descriptive. Hardware counters, launch-level occupancy and device memory traffic require a separate hardware profiler. Buffer sizes, wall-clock stage durations and queue lengths do not estimate those counters.

## Policy checks

The ablation and CUDA block experiments use rows 34, 346 and 350. Stage profiling adds 20 size strata. The threshold sweep uses rows 346 and 350. These small cases were selected for tractability. They are not a random sample of the 1,000 pairs. Run `--variant ablations`, `finite`, `profile`, `blocks` or `threshold` through the same pair command. Compare only one changed option at a time. Variance uses a sampled mean, while median bisects the rounded centroid order. The threshold test is inclusive. The default symbolic classifier's slow-path control forces the global corner scan. The finite control compares the bounded local solver with both proposal types against the same solver using only shifted-plane proposals. For quantitative results see [the policy experiments](../evidence/policy/README.md).

A raw imported mesh lacks a unit-boundary certificate. Toggling the shortcut alone on that mesh is a negative control. The [policy checker](../bench/check_policies.py) separately certifies both operands before timing the same scene with direct emission on and off. This check also regenerates each distinct measured surface by digest and compares ordered labels and exact oriented multiplicity against the baseline. Preprocessing is recorded separately from its synchronized resident wall times.

To repeat the overlay and certificate check, start with the archived policy logs. Use a fresh output directory for the comparison report.

```bash
uv run python -m bench.check_policies replay --index 346 --scratch runs/control
uv run python -m bench.check_policies compare --index 346 --scratch runs/control --policy runs/verified
```

## Verify the archived campaign

Run these commands from the checkout containing the published logs. The first check rejects a missing or duplicated index, a changed raw hash or a mixed configuration. The second reads both surveys and the main repeated series, cross-checks preflight results and writes the per-case comparison. It keeps failed rows in the CSV with empty timing fields.

```bash
uv run python -m bench.groups --verify evidence/latency/b* evidence/policy/ablations-* --reps 7
uv run python -m bench.consistency --out runs/paired
```

## Machine and resource scope

The saved measurements used a four-core CPU quota, an AMD EPYC 9B45 host and an NVIDIA RTX PRO 6000 Blackwell MIG 2g.48gb slice. GPU benchmarks ran under a cooperative exclusive lock with activity checks. Correctness work used a shared lock. No unrelated GPU activity was visible during preflight. Process queries were permission-limited, so hardware-wide isolation could not be established. Exclusive GPU access did not reserve CPU time. Each benchmark family records CPU throttling metadata in its manifests or summaries. Results include the cost of Python scheduling. They describe this hardware and port only.

## Resident CUDA pair campaign

Use the pinned indexed inputs from the [historical scope](#inputs-and-historical-scope). Every batch writes a new directory. The exact solver uses Warp conditional graph nodes, which require CUDA 12.4 or newer. The full comparison also reads the earlier survey, CPU and CUDA comparison, latency and policy logs.

The geometry checks regenerate the established CUDA subdivision result for each strict success, require its saved digest, run the pair plan twice, and compare the oriented coverage and ordered winding labels of every ring. The tests also include an independent rational oracle for 1,000 small pairs. These commands run one bounded job per batch.

```bash
for i in {0..49}; do
    uv run python -m bench.resident_check --batch "$i" --out runs/resident-check || break
done
for i in {0..9}; do
    uv run python -m bench.resident_oracle --batch "$i" --out runs/resident-oracle || break
done
```

Reserve an idle device for each timing batch, including warm-ups. Timing uses the ordered pair list shuffled with seed 3530181. A separate diagnostic explicitly removes zero-area faces on the twelve rejected cases. It requires agreement with the archived exclusions and checks the resulting exact boundaries.

```bash
for i in {0..19}; do
    uv run python -m bench.resident_time --batch "$i" --out runs/resident-time || break
done
uv run python -m bench.resident_quarantine --out runs/resident-time/quarantine.json
```

Recheck the published results offline with the commands below. Replace `evidence` with `runs` for the first three commands to summarize a new run. The report command rebuilds the CSV and SVG from the checked-in evidence.

```bash
uv run python -m bench.resident_check --summary --out evidence/resident-check
uv run python -m bench.resident_oracle --out evidence/resident-oracle
uv run python -m bench.resident_time --summary --out evidence/resident-time --checks evidence/resident-check
uv run python -m bench.resident_report
```

### Conditional graph diagnostics

[The diagnostic runner](../bench/resident_memcheck.py) uses a fresh process for each allocator mode. Keep instrumentation separate from timing. The one-counter reproducer uses only Warp, including one captured while loop with a single write to the condition. `sync-loop` adds a device synchronization before launch.

```bash
compute-sanitizer --tool memcheck --error-exitcode 42 uv run python -m bench.resident_memcheck unpooled
compute-sanitizer --tool memcheck --track-stream-ordered-races no --error-exitcode 42 uv run python -m bench.resident_memcheck pooled
compute-sanitizer --tool memcheck --error-exitcode 42 uv run python -m bench.resident_memcheck sync-loop
uv run python -m bench.resident_memcheck stress
```

The pooled command checks addresses with stream-order diagnostics disabled. It cannot clear a stream-order finding. To investigate the outstanding report, run `loop` and `pooled` with the default stream-order checks in separate processes. See [issue 41](https://github.com/alecjacobson/warpember/issues/41).

### Replace the operands on the device

The additional [replacement pass](../bench/resident_replace.py) uses the verified timing and geometry records to size the workspace and check results. It binds both operand orders, evaluates B − A, then times a device copy of A and B plus a complete A − B graph launch. Each timing batch needs the same idle-device conditions as the main campaign.

```bash
for i in {0..9}; do
    uv run python -m bench.resident_replace --out runs/resident-replace --batch "$i" || break
done
uv run python -m bench.resident_replace --out runs/resident-replace
```

## Dynamic and indexed CUDA comparison

Use the same pinned indexed inputs and GPU coordination as the [resident campaign](#resident-cuda-pair-campaign). Each timing command needs an idle device and its own bounded exclusive reservation. Each batch creates a new output directory. Use fresh roots for new runs. The scripts validate all statuses, input hashes and packed geometry against the archived resident runs. A changed packing triggers full regeneration of the subdivision reference and exact labelled overlay.

```bash
for i in {0..19}; do
    uv run python -m bench.prepared --batch "$i" --out runs/prepared || break
done
for i in {0..19}; do
    uv run python -m bench.prepared --single-pass --batch "$i" --out runs/distinct || break
done
for i in {0..19}; do
    uv run python -m bench.accelerated --batch "$i" --out runs/accelerated || break
done
for i in {0..9}; do
    uv run python -m bench.resident_oracle --both --batch "$i" --out runs/accelerated-oracle || break
done
```

The first two campaigns build two independent mesh indexes and a separate plan for each pair. The first uses up to ten streams with six solves per stream. The second submits each accepted pair just once per timing window, for up to 50 streams. All results in the second campaign are checked before reuse. The third rebuilds the joint tree during every launch, and also alternates the operand order. The oracle runs both paths on exactly the same small inputs. All GPU measurements exclude downloads used for verification.

Recompute the published summaries on CPU from the recorded evidence with the original source revision. The final command joins all successful timings and strict rejections and checks the hashes of the benchmark sources.

```bash
uv run python -m bench.prepared --summary --out evidence/prepared
uv run python -m bench.prepared --single-pass --summary --out evidence/distinct
uv run python -m bench.accelerated --summary --out evidence/accelerated
uv run python -m bench.resident_oracle --both --out evidence/accelerated-oracle
uv run python -m bench.accelerated_report
```

To reproduce the comparison against the preceding release, use its [published case table](https://github.com/alecjacobson/warpember/blob/bf704c8/evidence/accelerated/pairs.csv). From a checkout containing that commit, run the following commands.

```bash
mkdir -p runs
git show bf704c8:evidence/accelerated/pairs.csv > runs/previous.csv
uv run python -m bench.accelerated_report --previous runs/previous.csv
```

The [paired comparison](../evidence/accelerated/progress.json) requires unchanged pair order, sizes, acceptance and split counts. For each series it computes the geometric mean of old time divided by new time. The 95% interval resamples pairs 2,000 times with seed 3530181. This comparison uses our own CUDA runs on the same MIG slice. The paper supplies only its historical aggregate.

The [reuse estimate](../evidence/accelerated/reuse.json) adds the measured time to prepare two indexes and one plan, divided by the number of calls, to each pair's median synchronized solve time. It then takes the geometric mean across accepted pairs. These estimates combine separate measurements and exclude input conversion, output downloads and verification.

The [scheduling experiment](../evidence/accelerated/scheduling.csv) compares the same groups on the [preceding solver](https://github.com/alecjacobson/warpember/tree/bf704c8/evidence/distinct), [two-segment trial](https://github.com/alecjacobson/warpember/commit/df118ab) and [final four-segment implementation](https://github.com/alecjacobson/warpember/tree/9fba88c). Use the single-pass protocol on each revision. The table retains every device time from the trial, with two warmups and seven measured samples per row, and the group medians for the other two revisions. The ordered case IDs, output digests, counts and triangle totals matched in each group. Divide summed triangle counts by the sum of the group medians in milliseconds and then by 1,000 to get millions of triangles per second. The extra 20 trial batches used the same cooperative GPU lock. The four-core quota recorded no throttling across 483 periods.

## Isolated CUDA stage costs

Run each [profiling batch](../bench/stages.py) on an idle GPU in its own exclusive window. Use a new output directory. Supply the same inputs and environment as the indexed timing series above.

```bash
for i in {0..19}; do
    uv run python -m bench.stages --out runs/profile --batch "$i" || break
done
uv run python -m bench.stage_report --out runs/profile
```

Recompute the [committed summary](../evidence/stages/) offline with `uv run python -m bench.stage_report --out evidence/stages`. It checks the source and raw log hashes, ordered rows, import errors, geometry digests, depths, trial counts and event samples. Each accepted row has three schedules.

- The intact indexed graph uses a device condition to skip the first 16 rounds when the queue starts empty.
- An experimental capture on the same plan launches those 16 rounds unconditionally. Each kernel still checks its own queue. Both schedules keep the subsequent device loop for deeper cuts.
- The instrumented graph separates cross contacts, partitioning, classification and publication. Record an event after each stage on the same stream. The complete sequence gets a single output check each trial.

The two intact schedules alternate order by row and repetition. The instrumented run comes last. Each series includes two warmups and seven timed trials. All 27 results must match the control byte for byte. Validation, preparation and host synchronization after the stop event are outside the event intervals. The four separate graph launches can add overhead. Use the intact timings for latency comparisons.

The report takes per-pair medians and resamples pairs 2,000 times with seed 3530181 for the 95% interval on the geometric mean of control time divided by trial time. The cost model assigns each pair's intact time in proportion to its four stage medians, reduces the specified costs, then takes the geometric mean over pairs. It assumes the other stages are unaffected. These scenarios are estimates.
