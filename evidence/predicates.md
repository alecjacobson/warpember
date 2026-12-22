# Plane predicates on CPU and CUDA

The measured kernel evaluates 65,536 independent point-plane signs. Each
query uses a translated triangle with edge vectors (s, −s, 0) and
(0, s, −s). The query point is either the first triangle corner (incident)
or the corner shifted by a random integer in [−s, s) along x (mixed).
The generator uses seed 3530181 and Warp thread IDs. The three evaluation
methods and both backends returned the same sign buffer for every input.
The [predicate tests](../tests/test_predicates.py) separately compare
general matrices, arithmetic and triangle construction to Python integers.

Times are the median of seven launches after two warm-ups, in milliseconds.
CPU uses a monotonic host timer. CUDA uses stream events on a Blackwell MIG
slice. Input generation, compilation, comparison and readback are outside
the measured interval. These measurements cover individual kernels only.

| Device | Span | Query | Wide before → after | Axis meet before → after | Raw integer before → after |
| --- | ---: | --- | ---: | ---: | ---: |
| CPU | 64 | mixed | 29.0784 → 29.8663 | 2.5000 → 1.1725 | 0.1703 → 0.1840 |
| CPU | 64 | incident | 28.4842 → 29.3336 | 29.7739 → 1.1703 | 0.1703 → 0.1832 |
| CPU | 2²⁴ | mixed | 35.3785 → 35.9393 | 2.0892 → 1.2507 | 6.9457 → 0.2757 |
| CPU | 2²⁴ | incident | 34.7256 → 35.3032 | 35.9303 → 7.2428 | 6.1144 → 6.4366 |
| CUDA | 64 | mixed | 0.4505 → 0.4564 | 0.0652 → 0.0156 | 0.0136 → 0.0134 |
| CUDA | 64 | incident | 0.4232 → 0.4228 | 0.4347 → 0.0155 | 0.0145 → 0.0137 |
| CUDA | 2²⁴ | mixed | 0.5223 → 0.5211 | 0.0295 → 0.0187 | 0.1319 → 0.0180 |
| CUDA | 2²⁴ | incident | 0.4883 → 0.4927 | 0.5088 → 0.0956 | 0.0946 → 0.0965 |

The axis specialization detects three ordered positive unit planes and
evaluates the grid point directly. The raw integer path now tries a
certified binary64 sign bound when its int64 bound fails. On incident
large inputs that filter can never certify a nonzero sign, so the wide
evaluation still runs and the extra work increased median latency. The
small integer path also measured slower on CPU, despite unchanged int64
arithmetic. The wide control moved by up to 3% on CPU. A single fixed-order
run does not isolate compilation layout and host contention effects.

Both GPU runs held a cooperative exclusive lock. Device checks before
measurement showed no active local process or pmon entry. The process query
reported insufficient permissions. Hardware-wide isolation could not be
verified. The container had a four-core CPU quota. Cgroup throttling during
the before and after CPU runs totaled 0 and 10,679 μs over 0 and 2 events.
The corresponding CUDA run totals were 20,726 and 0 μs over 1 and 0 events.

Run `uv run python -m bench.predicates --device cpu --output runs/predicates.jsonl`
from the repository root, substituting `cuda:0` and a different output
path for the GPU run. The [driver](../bench/predicates.py) records source
digests because the measurements were made during development. The plane
implementations correspond to commits `415710f` and `b5fd53d`, respectively.

Raw samples and source hashes are recorded separately for
[CPU before](predicates-before-cpu.jsonl), [CPU after](predicates-after-cpu.jsonl),
[CUDA before](predicates-before-cuda.jsonl) and [CUDA after](predicates-after-cuda.jsonl).
