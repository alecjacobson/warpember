# Figure 5 · Construction check

On the notch fixture, B is operand 0 and A is operand 1. The solver split 24 input triangles into 36 cells. The signed volume of B − A is 8.

| Kept | Reversed | Omitted | Refined paths |
| ---: | ---: | ---: | ---: |
| 10 | 2 | 24 | 11 |

[All cells, cuts and path proposals](cells.json) include original source IDs, signed edge references, homogeneous corners and both winding vectors. Each replayed route starts at the padded root, changes two transverse coordinates, then reaches the support. Coordinates are the rational constant terms before formal positive perturbation. All bends were inside the root. Replaying the proposals on the output cells reproduced the aggregate path counters.
