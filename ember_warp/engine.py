"""Schedule exact clipped arrangements on one Warp device."""

import time
from dataclasses import dataclass

import warp as wp

from .bsp import solve
from .frontier import advance, root, tag
from .select import UNION, code, publish
from .trace import classify


def live_bytes(*objects):
    """Count distinct device buffers reachable from a phase boundary."""
    tracked = {}

    def visit(x):
        if isinstance(x, wp.array):
            tracked[x.ptr] = x.capacity
        elif isinstance(x, (list, tuple)):
            for value in x:
                visit(value)
        elif hasattr(x, "_cls"):
            for field in x._cls.vars:
                visit(getattr(x, field))

    visit(objects)
    return sum(tracked.values())


@dataclass(frozen=True)
class Config:
    threshold: int = 25
    max_replication: int = 12
    max_depth: int = 32
    split: str = "class"
    fast_trace: bool = True
    paper_only: bool = False
    path_attempts: int = 32
    prune: bool = True
    shortcuts: bool = True
    block_dim: int = 128
    profile: bool = False
    force_replay: bool = False
    scratch: int = 64
    arena_words: int = 1 << 25

    def __post_init__(self):
        for key in ("threshold", "max_replication", "max_depth", "block_dim", "scratch", "arena_words"):
            if type(getattr(self, key)) is not int:
                raise TypeError(f"{key} must be an integer")
        for key in ("fast_trace", "prune", "shortcuts", "profile", "force_replay"):
            if type(getattr(self, key)) is not bool:
                raise TypeError(f"{key} must be a boolean")
        if (
            type(self.path_attempts) is not int
            or not 1 <= self.path_attempts < 2**31
            or type(self.paper_only) is not bool
        ):
            raise ValueError("invalid tracing policy or attempt budget")
        if self.split not in ("midpoint", "class", "variance", "median", "feed"):
            raise ValueError("unknown split policy")
        if (
            self.max_replication < 1
            or not 0 <= self.max_depth <= 96
            or not 1 <= self.threshold < 2**31
            or self.scratch < 1
            or not 1 <= self.arena_words < 2**31
        ):
            raise ValueError("invalid subdivision or arena limits")
        if self.block_dim not in (64, 128, 256):
            raise ValueError("expected 64, 128 or 256 threads per block")


def _run(scene, op, cfg):
    if not hasattr(scene, "jumps"):
        raise TypeError("bind operands before solving")
    stats = dict.fromkeys(
        (
            "leaves",
            "leaf_faces",
            "cells",
            "bsp_splits",
            "pair_attempts",
            "rescues",
            "pruned",
            "levels",
            "retries",
            "peak_bytes",
            "scratch_bytes",
        ),
        0,
    )
    classify_cells = classify
    if cfg.paper_only:
        from .paper import classify as classify_cells
    last = time.perf_counter()

    def mark(stage):
        nonlocal last
        if cfg.profile:
            wp.synchronize_device(scene.device)
            now = time.perf_counter()
            stats[stage + "_ms"] = stats.get(stage + "_ms", 0) + (now - last) * 1000
            last = now

    groups = []
    level = root(scene)
    stats["frontiers"] = []
    depth = 0
    permanent = (scene.pool, scene.attrs, scene.jumps, scene.certified)
    stats["peak_bytes"] = live_bytes(permanent, level)
    while scene.n:
        plan, ready = tag(scene, level, op, cfg, stats, depth)
        mark("choose")
        if ready:
            for cells, ids in solve(level, cfg, stats):
                mark("bsp")
                groups.append((cells, *classify_cells(scene, level, cells, ids, cfg, stats)))
                mark("classify")
                stats["peak_bytes"] = max(
                    stats["peak_bytes"], live_bytes(permanent, level, groups, ids) + stats.pop("_active_scratch", 0)
                )
        if plan is None:
            break
        next_level = advance(scene, level, plan, cfg, mark)
        stats["peak_bytes"] = max(stats["peak_bytes"], live_bytes(permanent, groups, level, next_level, plan))
        level = next_level
        depth += 1
    stats["bsp_splits"] = stats["cells"] - stats["leaf_faces"]
    result = publish(scene, level.pool.planes, groups, op, stats)
    mark("emit")
    stats["peak_bytes"] = max(
        stats["peak_bytes"], live_bytes(permanent, groups, level, result.pool, result.attrs, result.front, result.back)
    )
    if scene.device.is_cuda and wp.is_mempool_enabled(scene.device):
        stats["process_pool_high_bytes"] = wp.get_mempool_used_mem_high(scene.device)
    return result


def arrange(scene, config=Config()):
    """Keep every patch including those with zero net transition."""
    return _run(scene, 0, config)


def boolean(scene, indicator=UNION, config=None):
    """Compute a bounded solid directly from the bound inputs."""
    if config is None:
        if getattr(scene, "_pair", False) and scene.n and scene.device.is_cuda:
            from .model import GeometryError, Status
            from .resident import PairPlan

            capacity = None
            retries = 0
            while True:
                plan = PairPlan(scene, indicator, capacity=capacity)
                plan.launch()
                try:
                    result = plan.mesh()
                except GeometryError as error:
                    if error.status != Status.CAPACITY:
                        raise
                    capacity = 2 * plan.capacity
                    del plan
                    retries += 1
                    continue
                result.stats["retries"] = retries
                return result
        config = Config()
    return _run(scene, code(indicator), config)
