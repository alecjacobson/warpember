"""Isolate allocator diagnostics from exact geometry in a fresh CUDA process."""

import argparse

import numpy as np
import warp as wp


@wp.kernel(enable_backward=False)
def _stop_kernel(condition: wp.array[int]):
    condition[0] = 0


def counter(device, sync):
    """Use a single allocation on one stream and no mesh code."""
    flag = wp.ones(1, dtype=int, device=device)
    wp.load_module(device=device)
    with wp.ScopedCapture(device=device, force_module_load=False) as cap:
        wp.capture_while(flag, lambda: wp.launch(_stop_kernel, 1, [flag], device=device))
    if sync:
        wp.synchronize_device(device)
    wp.capture_launch(cap.graph)
    np.testing.assert_equal(flag.numpy()[0], 0)


def stress(device):
    """Alternate slivers that require different exact classification paths."""
    import ember_warp as ew
    from cases.fixtures import sliver
    from tests.random_scenes import bind_inputs

    a, b = [bind_inputs(sliver(1 << k), None, device) for k in (24, 25)]
    plan = ew.PairPlan(a, ew.INTERSECTION)
    expected = []
    for item in (a, b):
        plan.launch(item)
        result = plan.mesh()
        ew.verify(result)
        expected.append(result.numpy())
    for trial in range(10):
        for step in range(1001):
            plan.launch(a if ((trial + step) % 2) == 0 else b)
        wp.synchronize_device(device)
        result = plan.mesh()
        ew.verify(result)
        test = result.numpy()
        for key, value in expected[trial % 2].items():
            np.testing.assert_array_equal(test[key], value)
    print("10,010 alternating pooled sliver launches with ten verified barriers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["loop", "sync-loop", "stress", "unpooled", "pooled"])
    args = parser.parse_args()
    target = wp.get_device("cuda:0")
    if args.mode in ("loop", "sync-loop"):
        counter(target, args.mode == "sync-loop")
    elif args.mode == "stress":
        stress(target)
    else:
        import pytest

        wp.set_mempool_enabled(target, args.mode == "pooled")
        raise SystemExit(pytest.main(["-q", "tests/test_resident.py", "tests/test_indexed_plan.py"]))
