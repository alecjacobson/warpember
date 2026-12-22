"""Compare direct integer queries and axis-plane meets against full wide evaluation."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import warp as wp

from ember_warp.planes import Plane, axis, exact_h, side, side_int, triangle
from ember_warp.wide import sign

from .pairs import cpu_stats, machine

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _inputs(span: int, incident: bool, points: wp.array[wp.vec3i], planes: wp.array[Plane]):
    i = wp.tid()
    rng = wp.rand_init(3530181, i)
    x = wp.randi(rng, 0, span)
    y = wp.randi(rng, 0, span)
    z = wp.randi(rng, 0, span)
    a = wp.vec3i(x, y, z)
    b = wp.vec3i(x + span, y - span, z)
    c = wp.vec3i(x, y + span, z - span)
    planes[i] = triangle(a, b, c)
    points[i] = a if incident else wp.vec3i(x + wp.randi(rng, -span, span), y, z)


@wp.kernel
def _wide(points: wp.array[wp.vec3i], planes: wp.array[Plane], outputs: wp.array[int]):
    i = wp.tid()
    p = points[i]
    # W is exactly +1 for the three axis planes in this order.
    outputs[i] = sign(exact_h(axis(0, p[0]), axis(1, p[1]), axis(2, p[2]), planes[i]))


@wp.kernel
def _axis(points: wp.array[wp.vec3i], planes: wp.array[Plane], outputs: wp.array[int]):
    i = wp.tid()
    p = points[i]
    outputs[i] = side(axis(0, p[0]), axis(1, p[1]), axis(2, p[2]), planes[i])


@wp.kernel
def _integer(points: wp.array[wp.vec3i], planes: wp.array[Plane], outputs: wp.array[int]):
    i = wp.tid()
    outputs[i] = side_int(planes[i], points[i])


def run(device, output, count=65536, repetitions=7):
    """Time single warmed kernel launches on matching inputs and compare all returned signs."""
    device = wp.get_device(device)
    manifest = machine(device)
    manifest["sha256"] = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in ["ember_warp/planes.py", "ember_warp/wide.py", "bench/predicates.py"]
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with wp.ScopedDevice(device), output.open("x") as stream:
        points = wp.empty(count, dtype=wp.vec3i)
        planes = wp.empty(count, dtype=Plane)
        outputs = wp.empty(count, dtype=int)
        if device.is_cuda:
            start, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
        for span in (64, 1 << 24):
            for incident in (False, True):
                wp.launch(_inputs, count, inputs=[span, incident, points, planes])
                reference = None
                for name, operation in [("wide", _wide), ("axis", _axis), ("integer", _integer)]:
                    args = [points, planes, outputs]
                    for _ in range(2):
                        wp.launch(operation, count, inputs=args)
                    got = outputs.numpy().copy()
                    if reference is None:
                        reference = got
                    np.testing.assert_array_equal(got, reference)
                    if incident:
                        np.testing.assert_array_equal(got, 0)
                    samples = []
                    for _ in range(repetitions):
                        if device.is_cuda:
                            wp.record_event(start)
                            wp.launch(operation, count, inputs=args)
                            wp.record_event(end)
                            samples.append(wp.get_event_elapsed_time(start, end))
                        else:
                            before = time.perf_counter_ns()
                            wp.launch(operation, count, inputs=args)
                            samples.append((time.perf_counter_ns() - before) * 1e-6)
                    print(device, span, incident, name, statistics.median(samples), "ms")
                    record = {
                        "machine": manifest,
                        "cpu_after": cpu_stats(),
                        "span": span,
                        "incident": incident,
                        "variant": name,
                        "count": count,
                        "seed": 3530181,
                        "warmups": 2,
                        "ms": samples,
                        "sha256": hashlib.sha256(got.tobytes()).hexdigest(),
                        "status": "OK",
                    }
                    print(json.dumps(record), file=stream, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--count", type=int, default=65536)
    parser.add_argument("--repetitions", type=int, default=7)
    run(**vars(parser.parse_args()))
