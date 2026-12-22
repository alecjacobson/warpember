"""Exact mesh Boolean operations in Warp."""

from .exact_io import compact, import_exact, verify, save, load
from .attributes import interpolate, export
from .engine import Config, arrange, boolean
from .model import Frame, GeometryError, Mesh, Status, bind, import_triangles, joint_frame, make_frame
from .select import DIFFERENCE, INTERSECTION, UNION, XOR, Indicator, at_least, select, select_layers

__all__ = [
    "compact",
    "import_exact",
    "verify",
    "save",
    "load",
    "interpolate",
    "export",
    "DIFFERENCE",
    "INTERSECTION",
    "UNION",
    "XOR",
    "Config",
    "Frame",
    "GeometryError",
    "Indicator",
    "Mesh",
    "Status",
    "arrange",
    "at_least",
    "bind",
    "boolean",
    "import_triangles",
    "joint_frame",
    "make_frame",
    "select",
    "select_layers",
]
