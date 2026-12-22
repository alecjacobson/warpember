# Figure 9 · Construction check

The finite-path solver exchanged one plane at a time in the box [0, 4]³. From (1, 1, 1), the first swap to x + y = 6 would reach (5, 1, 1) outside the node. Clipping produced exit and entry points (4, 1, 1) and (4, 2, 1). The path reconnected along x = 4 when the wall was clear and was rejected after adding a face there.

| Proposal | Detected outcome |
| --- | --- |
| Interior | Accepted |
| Singular intermediate | Rejected |
| Same-wall reconnect | Accepted with one connector |
| Unsafe connector | Rejected |

The [segment event records](path-events.json) retain the signed codes. Open crossings contribute ±1, final endpoint events use ±2, ambiguous contacts return 3 and misses return 0. An edge, a bend on the surface and an in-plane contact were rejected. An in-plane extension outside the face missed.

The [notch paths](cells.json) also illustrate the default symbolic axis variant.
