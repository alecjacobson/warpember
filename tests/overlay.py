"""Compare compact labelled surfaces by their exact oriented planar boundaries."""

from math import gcd

from tests.oracle import cross, decode, direction, reduce4


def _accumulate(events, patches, weight):
    for patch in patches:
        key = patch.support, patch.front, patch.back
        vertices = patch.vertices
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            delta = direction(a, b)
            denominator = gcd(*delta) * (1 if delta > (0, 0, 0) else -1)
            axis = tuple(x // denominator for x in delta)
            moment = reduce4((*cross(a, axis), a[3]))
            for vertex, charge in ((a, weight), (b, -weight)):
                event = key, axis, moment, vertex
                updated = events.get(event, 0) + charge
                if updated:
                    events[event] = updated
                else:
                    del events[event]


def compare_packed(a, b):
    """Check exact oriented multiplicity and ordered winding labels in expected linear time.

    Args:
        a: Downloaded packed surface with signed plane IDs and front/back counts.
        b: Another such surface in the same coordinate frame and winding basis.

    Returns:
        The native ring and edge counts in each input, with zero residual events.

    Raises:
        AssertionError: The oriented coverage or ordered winding pairs differ, or a ring is invalid.

    For each oriented support and label pair, subtract the two winding-labelled
    polygon chains. Endpoint charges are derivatives of signed interval
    multiplicities on individual supporting lines. A compact interval sum with
    zero derivative vanishes, including across T-junctions. A compact planar
    multiplicity field with zero boundary likewise vanishes. This compares
    multiplicity, so identical duplicated sheets require an independent check
    for validity. A simultaneous normal reversal and label swap is a mismatch.
    """
    events = {}
    _accumulate(events, decode(a), 1)
    _accumulate(events, decode(b), -1)
    if events:
        first = next(iter(events))
        raise AssertionError(f"Oriented coverage differs at {len(events)} endpoint events, including {first}")
    return {
        "rings": [len(a["support"]), len(b["support"])],
        "edges": [len(a["edges"]), len(b["edges"])],
        "residual_events": 0,
    }
