"""Schedule exact clipped arrangements on one Warp device."""

import time
from dataclasses import dataclass

import warp as wp

from .bsp import solve
from .frontier import root, tag, advance
from .select import UNION, code, publish
from .trace import classify


@dataclass(frozen=True)
class Config:
    threshold: int = 25
    max_replication: int = 12
    max_depth: int = 32
    split: str = "class"
    fast_trace: bool = True
    prune: bool = True
    shortcuts: bool = True
    block_dim: int = 128
    profile: bool = False
    force_replay: bool = False
    scratch: int = 64
    arena_words: int = 1 << 25

    def __post_init__(self):
        if self.split not in ("midpoint", "class", "variance", "median"):
            raise ValueError("unknown split policy")
        if (
            self.max_replication < 1
            or not 0 <= self.max_depth <= 96
            or self.threshold < 1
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
    while scene.n:
        plan, ready = tag(scene, level, op, cfg, stats, depth)
        mark("choose")
        if ready:
            for cells, ids in solve(level, cfg, stats):
                mark("bsp")
                groups.append((cells, *classify(scene, level, cells, ids, cfg, stats)))
                mark("classify")
        if plan is None:
            break
        level = advance(scene, level, plan, cfg, mark)
        depth += 1
    stats["bsp_splits"] = stats["cells"] - stats["leaf_faces"]
    result = publish(scene, level.pool.planes, groups, op, stats)
    mark("emit")
    return result


def arrange(scene, config=Config()):
    """Keep every patch including those with zero net transition."""
    return _run(scene, 0, config)


def boolean(scene, indicator=UNION, config=Config()):
    """Compute a bounded solid directly from the bound inputs."""
    return _run(scene, code(indicator), config)
