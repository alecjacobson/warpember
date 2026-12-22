# Figure 9 · Construction check

The port uses symbolic axis paths and an exact ray rescue. This test checks line proposals directly. It does not reproduce a clipped general path or reconnect separated intervals.

| Defining planes on z = 1 | Normal determinant | Accepted interior hit |
| --- | ---: | --- |
| y = 2 and y = 1 | 0 | No |
| x = 5 and y = 1 | 1 | No, outside the square |
| x = 1 and y = 1 | 1 | Yes |

The [notch paths](cells.json) show a connected alternative for regular cells.
