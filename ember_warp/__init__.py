"""Exact mesh Boolean operations in Warp."""

from .attributes import export, interpolate
from .certify import certify
from .engine import Config, arrange, boolean
from .exact_io import compact, import_exact, load, save, verify
from .model import Frame, GeometryError, Mesh, Status, bind, import_triangles, joint_frame, make_frame
from .resident import DeviceResult, IndexedPlan, MeshIndex, PairPlan
from .select import DIFFERENCE, INTERSECTION, UNION, XOR, Indicator, at_least, select, select_layers

__all__ = [
    "DIFFERENCE",
    "INTERSECTION",
    "UNION",
    "XOR",
    "Config",
    "DeviceResult",
    "Frame",
    "GeometryError",
    "IndexedPlan",
    "Indicator",
    "Mesh",
    "MeshIndex",
    "PairPlan",
    "Status",
    "arrange",
    "at_least",
    "bind",
    "boolean",
    "certify",
    "compact",
    "export",
    "import_exact",
    "import_triangles",
    "interpolate",
    "joint_frame",
    "load",
    "make_frame",
    "save",
    "select",
    "select_layers",
    "verify",
]
