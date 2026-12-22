# How the engine represents a surface

## Grid and plane conventions

Warp computes affine transforms in FP64 with contraction disabled on import. The joint bounds and longest extent are reduced on the requested device. Pass `device` to `make_frame` to compute the extent of explicit corners there. Frame data, transforms and UV coordinates must be real and finite after conversion to FP64. The default joint grid spans 0 through 2²⁶ − 1. Import preserves source order and uses shared indices. Triangle normals are the cross product of edges from the first vertex. The plane offset is the negative normal dot that vertex. On an oriented triangle, project along its largest absolute normal coordinate, breaking ties in x, y, z order. Cross each directed edge with this signed axis to obtain an inward half-space test. Interior points have negative evaluations.

A polygon stores an oriented support and a cycle of signed, one-based boundary plane IDs. Edge i runs from vertex i to the next vertex. Vertex i is the meet of the support with edges i − 1 and i. Each plane packs three signed 64-bit normal components and three unsigned 32-bit offset words. The top offset bit stores the sign. A contiguous array of plane records is shared by the packed rings. Separate arrays hold front and back labels, source face, operand, orientation parity, material and original triangle corners. The Python array view widens the six plane fields to signed 64-bit columns.

Solving three rows requires the right-hand side **−d**. In homogeneous coordinates the common denominator W is the determinant of the three normals. The sign of a plane at the point is the sign of the four-row determinant times the sign of W. A singular triple has no finite vertex. The ring verifier checks incidence, the cyclic orientation and every nonincident strict inequality. Cartesian values are used only to propose witnesses, estimate split quality or render the result.

[Wide arithmetic](../ember_warp/wide.py) uses signed magnitude with eight little-endian 32-bit limbs and a signed live length. A ninth required limb gives a sticky overflow status. The fast integer and floating-point filters in [planes](../ember_warp/planes.py) certify a sign or evaluate the exact determinant. The floating filter accounts for input conversion, products, additions and cancellation. No floating tolerance admits a cut, hit or coincidence.

| Absolute quantity | Strict bound |
| --- | ---: |
| Normal component | 2⁵⁴ |
| Plane offset | 2⁸² |
| Two-normal minor | 2¹⁰⁹ |
| Denominator | 2¹⁶⁵ |
| Numerator | 2¹⁹³ |
| Plane evaluation | 2²⁴⁹ |

The proof uses the six terms of a 3 × 3 determinant and four terms in the final evaluation. Every imported reference must satisfy these plane bounds. A general Cartesian rational difference can exceed 256 bits. The solver orders points along lines using their bounding planes.

## Splitting and classification

1. A padded root starts with exterior winding zero. The [frontier](../ember_warp/frontier.py) tries separating operand box walls, then a centroid split on a high-variance axis. For more than two operands this heuristic compares the first active operand with the remaining group. Other policies use the longest extent midpoint, the variance mean, a literal median, or a moving tool's lower z bound. Estimates only affect scheduling.
2. A strict straddle inserts the cutter as the closing edge on the left and its negative on the right. A face entirely on the split goes left. Exclusive 64-bit scans assign nonoverlapping ranges. A stationary or stalled node, a depth limit or the replication limit routes remaining work to ordinary large leaves. The threshold test is face count ≤ T.
3. Each reference is the lower corner with positive infinitesimals of increasing exponent on x, y and z. The opposite child moves just the split coordinate. Trace every parent face before retiring it. Distinct transverse orders keep the path off all projected edges. No reference inherits a guessed winding.
4. The [leaf solver](../ember_warp/bsp.py) stores two packed active lists per owner, streaming directed finite segments. The CUDA path precomputes pair kinds in parallel for small leaves. CPU and large leaves generate records during traversal. A transverse line must have a positive interval in both rings. Coincident supports contribute finite boundary edges. The cut extends only across cells touched by the segment. Each batch retries from immutable input if any list overflows.
5. The [default classifier](../ember_warp/trace.py) tries the rounded vertex mean, then a dyadic axis line with 24 fractional bits. Both require exact interior membership. Axis bends use consistent coordinate perturbations. An unresolved cell uses a global ray from infinity through the intersection of two adjacent edge planes shifted by positive formal offsets ε and ε². The first nonzero determinant coefficient fixes the sign. The scan includes every original face, even suppressed or pruned faces. This can be expensive. The [finite-path option](../evidence/paper.md) exchanges defining planes and checks bends and wall connections explicitly.
6. A covered cell belongs to the lowest input face ID at its witness. All overlapping faces still contribute winding jumps. The front side is positive. The back count equals the front count plus the net transition. If only the front is selected, emission negates the support, reverses the ring, exchanges labels and toggles parity. Inward edge tests are unchanged.

## Certificates and iteration

A selected material boundary has unit winding inside and zero outside. Rebinding it with implicit identity jumps allows direct emission in nodes containing that operand alone. Other winding components remain at the node reference. An imported solid can opt into `certify(mesh)`, which performs a full self-arrangement, requires no suppressed interiors and tests every patch for the ordered pair (0, 1). Read `stats["unit_boundary"]` on the returned view. Explicit weighted jumps and uncertified solids use ordinary classification. Indicator pruning only treats components untouched by every local jump as fixed.

Triangle import first checks oriented endpoint pairs with collision-checked hashing. If pairs do not balance, verification groups endpoints by exact incidence and tests the signed starts and ends on each supporting line. A bounded interval sum with zero derivative vanishes everywhere, including across T-junctions. The [same verifier](../ember_warp/exact_io.py) checks external exact rings and selected outputs. It checks structure only on arrangements, whose labels are independently audited in the test suite.

A checkpoint retains the frame, all live planes, signed IDs, exact rings, side labels and attributes. Compaction remaps both ring and source references. A reload rechecks geometry and does not trust a fast-path certificate from disk. The [milling test](../bench/milling.py) compares the complete buffers before restoring the known certificate for a continuation check.

## Resource and correctness limits

- This implementation uses checked signed 32-bit pages for live IDs and local offsets, with 64-bit scans. A page too large to address raises `CAPACITY`. The scratch allocator can replay and batch owners, but a single owner must fit the configured arena. Large runs also require sufficient physical memory.
- Winding counts use checked int32 bounds based on the number of input faces and maximum absolute weight. A wider request fails with `RANGE`.
- A bad soup gives `INVALID_INPUT` or `UNVERIFIED_PWN`. Out-of-range coordinates and unsafe arithmetic bounds give `RANGE`. A geometric consistency failure gives `INVARIANT`. Exhausted finite paths give `TRACE_UNRESOLVED`.
- `peak_bytes` samples live Warp buffers at phase boundaries, including successful scratch allocations. This is a lower bound on instantaneous usage. `process_pool_high_bytes` is the CUDA allocator high-water mark over the process lifetime when available. Early records with zero in the former field predate instrumentation.
- Scheduling and counters run in Python. Geometry, clipping, classification, scans and selection use Warp. Offline arbitrary-precision geometry checks never feed computed boundaries back into the solver. Automatic differentiation is disabled for the solver.
