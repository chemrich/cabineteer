"""Pure-Python 3D-to-2D axonometric step-diagram engine for Cabineteer.

Generates Agrawala et al. (2003) action diagrams for carcass and drawer-box
assembly directly from :func:`cabineteer.model.compile_cabinet` geometry and
:func:`cabineteer.cabinet.back_capture_geometry` — with zero CadQuery dependency
and lazy-imported ReportLab so lite-CI / HTML-only environments work cleanly.

Architecture
------------
1. **Fixed canonical 3/4 oblique-above orthographic camera** (front-left-above,
   azimuth 32 deg, elevation 24 deg) held constant across every step of a
   carcass so there are never unannounced camera jumps.  Physical bench
   rotations (side-down on ``side_L``, face-down for rear back install) rotate
   the workpiece explicitly and emit a dedicated empty-part ``reorient`` frame.
2. **Exact depth sorting** via pairwise AABB axis-separation topological sort
   (Kahn's algorithm) rather than centroid sorting, which fails on long thin
   cabinet panels.  Mitered corners (``bevel_ends=True``) are built as true
   6-face 45 deg trapezoidal prisms ordered by their exact diagonal bevel plane
   so corners never z-fight.
3. **B&W-print-legible visual hierarchy (>= 2:1 stroke weight)**:
   - Prior assembled structure: muted light fills + thin ``0.6 pt`` grey lines.
   - Active step panels: warm 3-tone shaded wood + crisp inner creases + bold
     ``1.65 pt`` dark outer silhouettes + non-overlapping callout pills.
   - True principal-axis explosion with contact-face-anchored dashed alignment
     guidelines and bold red directional insertion arrows.
4. **Shared 2D vector IR** (:class:`StepDiagram`) rendered identically to
   inline XML-escaped SVG (:func:`render_diagram_svg`) and ReportLab vector
   flowables (:func:`make_diagram_flowable`).
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape as _xml_escape
import math
from typing import Any, Callable, Optional, Sequence

from .cabinet import back_capture_geometry
from .model import AABB, AssembledCabinet, Mate, Panel3D, compile_cabinet


# ─── Public Frozen API & Shared 2D Vector IR ──────────────────────────────────


@dataclass(frozen=True)
class PolyPrim:
    """Filled and/or stroked 2D polygon in Y-down logical canvas coordinates."""

    points: tuple[tuple[float, float], ...]
    fill: str
    stroke: str = "none"
    stroke_width: float = 0.0
    dash: tuple[float, ...] = ()
    kind: str = "poly"


@dataclass(frozen=True)
class LinePrim:
    """2D line segment (solid or dashed)."""

    x1: float
    y1: float
    x2: float
    y2: float
    stroke: str
    stroke_width: float = 1.0
    dash: tuple[float, ...] = ()
    kind: str = "line"


@dataclass(frozen=True)
class ArrowPrim:
    """Straight directional arrow with solid filled arrowhead."""

    x1: float
    y1: float
    x2: float
    y2: float
    color: str = "#c0392b"
    stroke_width: float = 1.7
    head_size: float = 6.0
    kind: str = "arrow"


@dataclass(frozen=True)
class CurvedArrowPrim:
    """Quadratic Bezier curved arrow with solid arrowhead (flip / miter fold)."""

    x1: float
    y1: float
    cx: float
    cy: float
    x2: float
    y2: float
    color: str = "#2471a3"
    stroke_width: float = 1.8
    head_size: float = 6.5
    kind: str = "curved_arrow"


@dataclass(frozen=True)
class CirclePrim:
    """2D circle (e.g. Blum hook bore in magnified rear-back inset)."""

    cx: float
    cy: float
    r: float
    fill: str = "none"
    stroke: str = "#1f2933"
    stroke_width: float = 1.0
    kind: str = "circle"


@dataclass(frozen=True)
class RectPrim:
    """2D rectangle (frames, magnified insets, cutaway notches, badges)."""

    x: float
    y: float
    w: float
    h: float
    fill: str = "none"
    stroke: str = "#cbd5e1"
    stroke_width: float = 0.75
    rx: float = 0.0
    dash: tuple[float, ...] = ()
    kind: str = "rect"


@dataclass(frozen=True)
class TextPrim:
    """2D text label (WinAnsi/Helvetica-safe, >= 9 pt at target cell size)."""

    x: float
    y: float
    text: str
    font_size: float = 9.5
    color: str = "#1f2933"
    anchor: str = "start"  # "start" | "middle" | "end"
    bold: bool = False
    kind: str = "text"


@dataclass(frozen=True)
class CalloutPrim:
    """Rounded callout pill with optional leader line to target ``(tx, ty)``."""

    x: float  # center X of pill
    y: float  # center Y of pill
    text: str
    tx: Optional[float] = None
    ty: Optional[float] = None
    font_size: float = 9.5
    bg: str = "#ffffff"
    border: str = "#1f2933"
    color: str = "#1f2933"
    bold: bool = True
    kind: str = "callout"


@dataclass(frozen=True)
class StepDiagram:
    """One pure-Python vector assembly diagram ready for SVG or PDF output."""

    step_index: int
    title: str
    caption: str
    kind: str  # "overview" | "action" | "reorient" | "confirm" | "drawer_box" | "miter_fold" | "mortise_edge" | "mortise_face" | "registration"
    width: float
    height: float
    primitives: tuple


# ─── Palette & Visual Constants ───────────────────────────────────────────────

# Logical canvas dimensions matching a 2-up US Letter portrait cell (~88x64 mm)
_CARCASS_W: float = 248.0
_CARCASS_H: float = 180.0
_DRAWER_W: float = 268.0
_DRAWER_INSET_W: float = 356.0
_DRAWER_H: float = 184.0

# Ghosted (already assembled) fills: light, mid, dark
_GHOST_FILLS = ("#f4f2ed", "#ebe8e1", "#e0dcd3")
_GHOST_STROKE = "#8d9299"
_GHOST_STROKE_W = 0.6

# Active (this step) fills: warm 3-tone wood (light top, mid front, dark side)
_ACTIVE_FILLS = ("#f6e8c8", "#e8cf9d", "#d3b273")
_ACTIVE_CREASE = "#4a3b22"
_ACTIVE_CREASE_W = 0.8
_ACTIVE_SILHOUETTE = "#1f2933"
_ACTIVE_SILHOUETTE_W = 1.65

# Active back panel fills (subtle birch-ply contrast)
_BACK_FILLS = ("#ebe6d9", "#d8d0bc", "#c4baa2")

# Clamped wooden batten & DF 500 aluminum fence fills (3-tone cool grey)
_BATTEN_FILLS = ("#cbd5e1", "#94a3b8", "#64748b")
_FENCE_FILLS = ("#dbe2ea", "#94a3b8", "#5b6b80")
_EDGE_MORTISE_COLOR = "#2471a3"
_FACE_MORTISE_COLOR = "#c0392b"
_MITER_MORTISE_COLOR = "#8e44ad"
_FRONT_BAND_COLOR = "#1d4ed8"
_FESTOOL_GREEN = "#16a34a"

# Accent fills for tape hinge & cutaway hatch
_TAPE_FILL = "#3b82f6"
_TAPE_STROKE = "#1d4ed8"
_GUIDE_COLOR = "#2471a3"
_ARROW_COLOR = "#c0392b"
_FOLD_COLOR = "#8e44ad"
_REORIENT_COLOR = "#2471a3"
_DIM_COLOR = "#334155"
_FRONT_COLOR = "#1f2933"

# Helvetica / WinAnsi safe replacements for ReportLab PDF output
_PDF_CHAR_MAP = str.maketrans({
    "\u2192": "->",   # →
    "\u2190": "<-",   # ←
    "\u2191": "^",    # ↑
    "\u2193": "v",    # ↓
    "\u2194": "<->",  # ↔
    "\u2265": ">=",   # ≥
    "\u2264": "<=",   # ≤
    "\u2212": "-",    # −
    "\u2248": "~",    # ≈
    "\u2010": "-",    # ‐
    "\u2011": "-",    # ‑
    "\u2012": "-",    # ‒
    "\u2015": "-",    # ―
    "\u2610": "[ ]",  # ☐
    "\u2611": "[x]",  # ☑
    "\u2713": "[x]",  # ✓
    "\u2717": "x",    # ✗
    "\u25cf": "*",    # ●
    "\u25cb": "o",    # ○
    "\u25a0": "#",    # ■
    "\u25ad": "[]",   # ▭
    "\u25d7": "*",    # ◗
    "\u2022": "*",    # •
    "\u2033": '"',    # ″
    "\u2032": "'",    # ′
    "\u2153": "1/3",  # ⅓
    "\u2154": "2/3",  # ⅔
    "\u215b": "1/8",  # ⅛
    "\u215c": "3/8",  # ⅜
    "\u215d": "5/8",  # ⅝
    "\u215e": "7/8",  # ⅞
})


def _pdf_safe_text(text: str) -> str:
    """Convert any non-WinAnsi character so ReportLab Helvetica never draws boxes."""
    cleaned = text.translate(_PDF_CHAR_MAP)
    return cleaned.encode("cp1252", errors="replace").decode("cp1252")


def _fmt_mm(val: float) -> str:
    """Format millimetres compactly without trailing ``.0``."""
    r = round(float(val), 1)
    if abs(r - round(r)) < 0.05:
        return f"{int(round(r))}"
    return f"{r:.1f}"


# ─── 3D Vector Math & Fixed Canonical Orthographic Camera ─────────────────────

Vec3 = tuple[float, float, float]
Pt2 = tuple[float, float]


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_norm(a: Vec3) -> Vec3:
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / n, a[1] / n, a[2] / n)


class _OrthoCamera:
    """Fixed canonical 3/4 oblique-above orthographic camera (front-left-above).

    ``view_dir`` points FROM the scene TOWARD the camera, so larger
    ``dot(P, view_dir)`` is closer to the viewer.
    """

    def __init__(self, azimuth_deg: float = 32.0, elevation_deg: float = 24.0) -> None:
        az = math.radians(azimuth_deg)
        el = math.radians(elevation_deg)
        self.view_dir: Vec3 = (
            -math.sin(az) * math.cos(el),
            -math.cos(az) * math.cos(el),
            math.sin(el),
        )
        self.right: Vec3 = (math.cos(az), -math.sin(az), 0.0)
        self.up: Vec3 = (
            math.sin(az) * math.sin(el),
            math.cos(az) * math.sin(el),
            math.cos(el),
        )
        # Overhead front-left shop light direction for 3-tone shading
        self.light_dir: Vec3 = _v_norm((-0.32, -0.52, 0.79))

    def project(self, p: Vec3) -> Pt2:
        """Project 3D world point to raw 2D camera plane (u right, v up)."""
        return (_v_dot(p, self.right), _v_dot(p, self.up))

    def depth(self, p: Vec3) -> float:
        """Signed distance toward camera (larger = closer)."""
        return _v_dot(p, self.view_dir)


_CANONICAL_CAM = _OrthoCamera(azimuth_deg=32.0, elevation_deg=24.0)


# ─── Rigid Orientation Transforms (Workpiece Moves, Camera Stays Fixed) ───────


def _make_orient_fn(
    orientation: str, cab_w: float, cab_h: float, cab_d: float
) -> Callable[[Vec3], Vec3]:
    """Return a right-handed 3D rigid transform for a bench orientation.

    - ``"upright"``: canonical cabinet frame (front ``-Y``, left ``-X``, top ``+Z``).
    - ``"side_down"``: tipped 90 deg onto ``side_L`` (``side_L`` flat on ``z'=0``,
      inner face pointing ``+Z'``, ``FRONT`` still facing ``-Y'``).
    - ``"face_down"``: tipped 90 deg onto ``FRONT`` face (``y=0`` flat on bench
      ``z'=0``, rear face ``y=D`` facing straight UP ``+Z'``, left stays left).
    - ``"face_down_under_top"``: front flat on bench ``z'=0``, rear facing UP
      ``+Z'``, ``bottom`` at near edge ``y'=0`` and full-depth ``top`` at far
      edge ``y'=H`` so an under-top back visibly slides under the top cap.
    """
    if orientation == "side_down":
        return lambda p: (cab_h - p[2], p[1], p[0])
    if orientation == "face_down":
        return lambda p: (p[0], cab_h - p[2], p[1])
    if orientation == "face_down_under_top":
        return lambda p: (cab_w - p[0], p[2], p[1])
    return lambda p: p


# ─── 6-Face Prism Geometry (Box + 45° Mitered Trapezoids) ─────────────────────


# Standard 6 faces of a hexahedron with 8 corners:
#   0: (x0, y0, z0)  bottom-front-left
#   1: (x1, y0, z0)  bottom-front-right
#   2: (x1, y1, z0)  bottom-back-right
#   3: (x0, y1, z0)  bottom-back-left
#   4: (x0, y0, z1)  top-front-left
#   5: (x1, y0, z1)  top-front-right
#   6: (x1, y1, z1)  top-back-right
#   7: (x0, y1, z1)  top-back-left
# Each face's 4 vertex indices are ordered CCW when viewed from OUTSIDE.
_HEX_FACES: tuple[tuple[int, int, int, int], ...] = (
    (0, 3, 2, 1),  # bottom (-Z)
    (4, 5, 6, 7),  # top (+Z)
    (0, 1, 5, 4),  # front (-Y)
    (2, 3, 7, 6),  # back (+Y)
    (0, 4, 7, 3),  # left (-X)
    (1, 2, 6, 5),  # right (+X)
)


@dataclass(frozen=True)
class _Solid3D:
    """One renderable 6-face convex prism with sorting box and styling metadata."""

    panel_id: str
    label: str
    verts: tuple[Vec3, ...]  # 8 vertices in scene (post-orientation, post-explode) coords
    sort_bbox: AABB          # axis-aligned box in scene coords for topological sort
    style: str               # "ghost" | "active" | "back_active" | "tape"
    bevel_role: str = ""     # "", "side_L", "side_R", "bottom", "top" (for miter plane sort)


def _box_verts(bb: AABB) -> tuple[Vec3, ...]:
    return (
        (bb.x0, bb.y0, bb.z0),
        (bb.x1, bb.y0, bb.z0),
        (bb.x1, bb.y1, bb.z0),
        (bb.x0, bb.y1, bb.z0),
        (bb.x0, bb.y0, bb.z1),
        (bb.x1, bb.y0, bb.z1),
        (bb.x1, bb.y1, bb.z1),
        (bb.x0, bb.y1, bb.z1),
    )


def _miter_prism_verts(
    panel: Panel3D, side_t: float, bot_t: float, top_t: float
) -> tuple[Vec3, ...]:
    """Build exact 8-vertex 45 deg trapezoidal prism for a mitered perimeter panel."""
    bb = panel.bbox
    y0, y1 = bb.y0, bb.y1
    if panel.id == "bottom":
        return (
            (bb.x0, y0, bb.z0),
            (bb.x1, y0, bb.z0),
            (bb.x1, y1, bb.z0),
            (bb.x0, y1, bb.z0),
            (bb.x0 + side_t, y0, bb.z1),
            (bb.x1 - side_t, y0, bb.z1),
            (bb.x1 - side_t, y1, bb.z1),
            (bb.x0 + side_t, y1, bb.z1),
        )
    if panel.id == "top":
        return (
            (bb.x0 + side_t, y0, bb.z0),
            (bb.x1 - side_t, y0, bb.z0),
            (bb.x1 - side_t, y1, bb.z0),
            (bb.x0 + side_t, y1, bb.z0),
            (bb.x0, y0, bb.z1),
            (bb.x1, y0, bb.z1),
            (bb.x1, y1, bb.z1),
            (bb.x0, y1, bb.z1),
        )
    if panel.id == "side_L":
        return (
            (bb.x0, y0, bb.z0),
            (bb.x1, y0, bb.z0 + bot_t),
            (bb.x1, y1, bb.z0 + bot_t),
            (bb.x0, y1, bb.z0),
            (bb.x0, y0, bb.z1),
            (bb.x1, y0, bb.z1 - top_t),
            (bb.x1, y1, bb.z1 - top_t),
            (bb.x0, y1, bb.z1),
        )
    if panel.id == "side_R":
        return (
            (bb.x0, y0, bb.z0 + bot_t),
            (bb.x1, y0, bb.z0),
            (bb.x1, y1, bb.z0),
            (bb.x0, y1, bb.z0 + bot_t),
            (bb.x0, y0, bb.z1 - top_t),
            (bb.x1, y0, bb.z1),
            (bb.x1, y1, bb.z1),
            (bb.x0, y1, bb.z1 - top_t),
        )
    return _box_verts(bb)


def _verts_bbox(verts: Sequence[Vec3]) -> AABB:
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    return AABB(min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))


def _transform_verts(
    verts: Sequence[Vec3],
    orient_fn: Callable[[Vec3], Vec3],
    offset_scene: Vec3 = (0.0, 0.0, 0.0),
) -> tuple[Vec3, ...]:
    ox, oy, oz = offset_scene
    out: list[Vec3] = []
    for v in verts:
        tv = orient_fn(v)
        out.append((tv[0] + ox, tv[1] + oy, tv[2] + oz))
    return tuple(out)


def _rotate_y_around(
    verts: Sequence[Vec3], pivot_x: float, pivot_z: float, angle_rad: float
) -> tuple[Vec3, ...]:
    """Rotate vertices around a line parallel to the Y axis through (pivot_x, pivot_z)."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    out: list[Vec3] = []
    for x, y, z in verts:
        dx = x - pivot_x
        dz = z - pivot_z
        nx = pivot_x + dx * c + dz * s
        nz = pivot_z - dx * s + dz * c
        out.append((nx, y, nz))
    return tuple(out)


# ─── Pairwise AABB Axis-Separation Topological Depth Sort ─────────────────────


def _miter_pair_order(
    a: _Solid3D, b: _Solid3D, view_dir: Vec3
) -> Optional[int]:
    """Exact draw order for two adjacent mitered perimeter panels.

    Returns ``-1`` if ``a`` must be drawn BEFORE ``b`` (``a -> b``),
    ``+1`` if ``b`` must be drawn BEFORE ``a`` (``b -> a``), or ``None`` if
    they are not a touching miter pair.
    """
    roles = {a.bevel_role, b.bevel_role}
    if not ({"side_L", "side_R"} & roles and {"bottom", "top"} & roles):
        return None
    # Check that their 3D bboxes actually overlap at the corner (not exploded apart)
    ov = a.sort_bbox.overlap_extents(b.sort_bbox)
    if ov[0] <= 0.1 or ov[1] <= 0.1 or ov[2] <= 0.1:
        return None
    # Compute the exact outward normal of the bevel plane separating a from b.
    # Identify which solid is the side and which is bottom/top.
    side = a if a.bevel_role in ("side_L", "side_R") else b
    horiz = b if side is a else a
    # In upright coords:
    #   bottom + side_L: side_L is on (-1, 0, +1) side of the 45 deg plane
    #   top    + side_L: top    is on (+1, 0, +1) side
    #   bottom + side_R: side_R is on (+1, 0, +1) side
    #   top    + side_R: top    is on (-1, 0, +1) side
    # Derive directly from the bevel quad vertices so it works under ANY orientation!
    if side.bevel_role == "side_L":
        # Bottom bevel face is face 0 of side_L: verts (0,3,2,1); top bevel is face 1: (4,5,6,7)
        f_idx = 0 if horiz.bevel_role == "bottom" else 1
    else:
        f_idx = 0 if horiz.bevel_role == "bottom" else 1
    i0, i1, i2, _ = _HEX_FACES[f_idx]
    v0, v1, v2 = side.verts[i0], side.verts[i1], side.verts[i2]
    # Face normal of `side` points OUTWARD from `side` TOWARD `horiz`!
    n_side_to_horiz = _v_cross(_v_sub(v1, v0), _v_sub(v2, v0))
    d = _v_dot(n_side_to_horiz, view_dir)
    if abs(d) < 1e-6:
        return None
    # If d > 0, `horiz` is on the camera side of the bevel plane -> draw `side` BEFORE `horiz`.
    side_before_horiz = d > 0.0
    if side is a:
        return -1 if side_before_horiz else 1
    return 1 if side_before_horiz else -1


def _depth_sort_solids(
    solids: Sequence[_Solid3D], cam: _OrthoCamera
) -> list[_Solid3D]:
    """Sort 3D solids back-to-front using exact pairwise AABB axis-separation.

    For any two non-overlapping AABBs ``A`` and ``B``, if a viewing ray hits
    both, then every separating axis MUST agree on which solid is behind the
    other.  If two separating axes disagree, no viewing ray intersects both
    solids (their 2D projections are disjoint) so no edge is emitted.  The
    resulting DAG is topologically sorted with a deterministic depth tie-break.
    """
    n = len(solids)
    if n <= 1:
        return list(solids)

    vx, vy, vz = cam.view_dir
    eps = 0.05
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n

    for i in range(n):
        bi = solids[i].sort_bbox
        for j in range(i + 1, n):
            bj = solids[j].sort_bbox

            # Check mitered-corner pair first (their AABBs overlap on the 45 deg corner)
            m_ord = _miter_pair_order(solids[i], solids[j], cam.view_dir)
            if m_ord is not None:
                if m_ord < 0:
                    adj[i].append(j)
                    indeg[j] += 1
                else:
                    adj[j].append(i)
                    indeg[i] += 1
                continue

            # Collect separating-axis votes: -1 means i before j, +1 means j before i
            votes: set[int] = set()

            if bi.x1 <= bj.x0 + eps:
                # i is strictly on -X side of j; if vx < 0 then -X is closer -> j before i
                votes.add(1 if vx < 0.0 else -1)
            elif bj.x1 <= bi.x0 + eps:
                votes.add(-1 if vx < 0.0 else 1)

            if bi.y1 <= bj.y0 + eps:
                votes.add(1 if vy < 0.0 else -1)
            elif bj.y1 <= bi.y0 + eps:
                votes.add(-1 if vy < 0.0 else 1)

            if bi.z1 <= bj.z0 + eps:
                votes.add(1 if vz < 0.0 else -1)
            elif bj.z1 <= bi.z0 + eps:
                votes.add(-1 if vz < 0.0 else 1)

            if len(votes) == 1:
                vote = next(iter(votes))
                if vote < 0:
                    adj[i].append(j)
                    indeg[j] += 1
                else:
                    adj[j].append(i)
                    indeg[i] += 1

    # Tie-break score: center depth ascending (further from camera first)
    def _center_depth(idx: int) -> tuple[float, str]:
        bb = solids[idx].sort_bbox
        cx = 0.5 * (bb.x0 + bb.x1)
        cy = 0.5 * (bb.y0 + bb.y1)
        cz = 0.5 * (bb.z0 + bb.z1)
        return (cam.depth((cx, cy, cz)), solids[idx].panel_id)

    remaining = set(range(n))
    order: list[int] = []
    while remaining:
        ready = [idx for idx in remaining if indeg[idx] == 0]
        if ready:
            pick = min(ready, key=_center_depth)
        else:
            # Cycle fallback (only possible if external boxes genuinely interpenetrate)
            pick = min(remaining, key=_center_depth)
        remaining.remove(pick)
        order.append(pick)
        for nxt in adj[pick]:
            if nxt in remaining:
                indeg[nxt] = max(0, indeg[nxt] - 1)

    return [solids[i] for i in order]


# ─── Solid-to-2D Polygon & Silhouette Projection ──────────────────────────────


def _tone_for_normal(normal: Vec3, cam: _OrthoCamera, fills: tuple[str, str, str]) -> str:
    """Map outward unit face normal to 3-tone shading (light / mid / dark)."""
    n = _v_norm(normal)
    # Emphasize upward (+Z) faces as lightest, front (-Y) as mid, side (-X) as darkest
    if n[2] > 0.65:
        return fills[0]
    if n[1] < -0.55:
        return fills[1]
    if n[0] < -0.55:
        return fills[2]
    # Angled faces (e.g., 45 deg miter bevels or folded sides): use light dot product
    lum = _v_dot(n, cam.light_dir)
    if lum > 0.52:
        return fills[0]
    if lum > 0.12:
        return fills[1]
    return fills[2]


def _project_solid_to_prims(
    solid: _Solid3D,
    cam: _OrthoCamera,
    to_canvas: Callable[[Vec3], Pt2],
) -> tuple[list[Any], tuple[float, float, float, float]]:
    """Project one 3D convex prism to 2D polygons + crisp silhouette strokes.

    Returns ``(primitives, screen_bbox)`` where ``screen_bbox`` is
    ``(min_x, min_y, max_x, max_y)``.
    """
    pts2 = [to_canvas(v) for v in solid.verts]
    xs = [p[0] for p in pts2]
    ys = [p[1] for p in pts2]
    sbox = (min(xs), min(ys), max(xs), max(ys))

    if solid.style == "ghost":
        fills = _GHOST_FILLS
        crease_col = _GHOST_STROKE
        crease_w = _GHOST_STROKE_W
        sil_col = _GHOST_STROKE
        sil_w = _GHOST_STROKE_W
    elif solid.style == "tape":
        fills = (_TAPE_FILL, _TAPE_FILL, _TAPE_STROKE)
        crease_col = _TAPE_STROKE
        crease_w = 0.7
        sil_col = _TAPE_STROKE
        sil_w = 1.0
    elif solid.style == "back_active":
        fills = _BACK_FILLS
        crease_col = _ACTIVE_CREASE
        crease_w = _ACTIVE_CREASE_W
        sil_col = _ACTIVE_SILHOUETTE
        sil_w = _ACTIVE_SILHOUETTE_W
    elif solid.style == "batten":
        fills = _BATTEN_FILLS
        crease_col = "#475569"
        crease_w = 0.7
        sil_col = "#1e293b"
        sil_w = 1.25
    elif solid.style == "fence":
        fills = _FENCE_FILLS
        crease_col = "#334155"
        crease_w = 0.75
        sil_col = "#1e293b"
        sil_w = 1.35
    else:
        fills = _ACTIVE_FILLS
        crease_col = _ACTIVE_CREASE
        crease_w = _ACTIVE_CREASE_W
        sil_col = _ACTIVE_SILHOUETTE
        sil_w = _ACTIVE_SILHOUETTE_W

    visible_faces: list[tuple[int, tuple[int, int, int, int], Vec3]] = []
    # Count how many visible faces use each undirected edge (u, v)
    edge_vis_count: dict[tuple[int, int], int] = {}

    for f_idx, quad in enumerate(_HEX_FACES):
        v0, v1, v2 = solid.verts[quad[0]], solid.verts[quad[1]], solid.verts[quad[2]]
        n = _v_cross(_v_sub(v1, v0), _v_sub(v2, v0))
        if _v_dot(n, cam.view_dir) > 1e-5:
            visible_faces.append((f_idx, quad, n))
            for k in range(4):
                a, b = quad[k], quad[(k + 1) % 4]
                ek = (a, b) if a < b else (b, a)
                edge_vis_count[ek] = edge_vis_count.get(ek, 0) + 1

    prims: list[Any] = []
    # 1. Draw visible filled faces with thin interior crease stroke
    for _f_idx, quad, n in visible_faces:
        poly_pts = tuple(pts2[idx] for idx in quad)
        fill = _tone_for_normal(n, cam, fills)
        prims.append(PolyPrim(
            points=poly_pts,
            fill=fill,
            stroke=crease_col,
            stroke_width=crease_w,
        ))

    # 2. Emphasize outer silhouette edges (edges shared by exactly 1 visible face)
    if sil_w > crease_w + 0.05:
        for (a, b), cnt in edge_vis_count.items():
            if cnt == 1:
                p1, p2 = pts2[a], pts2[b]
                if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 0.3:
                    prims.append(LinePrim(
                        x1=p1[0], y1=p1[1], x2=p2[0], y2=p2[1],
                        stroke=sil_col,
                        stroke_width=sil_w,
                    ))

    return prims, sbox


# ─── Non-Overlapping Callout Placer ───────────────────────────────────────────


def _estimate_pill_size(text: str, font_size: float) -> tuple[float, float]:
    """Conservative bounding-box estimate (width, height) for Helvetica pill."""
    # Helvetica bold average char width ~0.58 * font_size; add horizontal padding
    w = max(24.0, len(text) * font_size * 0.57 + 9.0)
    h = font_size + 5.0
    return (w, h)


def _rects_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad: float = 2.0,
) -> bool:
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def _rect_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    dx = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return dx * dy


def _segments_intersect(p1: Pt2, p2: Pt2, p3: Pt2, p4: Pt2) -> bool:
    def _ccw(a: Pt2, b: Pt2, c: Pt2) -> float:
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    d1 = _ccw(p1, p2, p3)
    d2 = _ccw(p1, p2, p4)
    d3 = _ccw(p3, p4, p1)
    d4 = _ccw(p3, p4, p2)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def _place_callouts(
    requests: Sequence[tuple[str, Pt2, Pt2]],
    canvas_w: float,
    canvas_h: float,
    geom_boxes: Sequence[tuple[float, float, float, float]],
    reserved_boxes: Sequence[tuple[float, float, float, float]] = (),
    font_size: float = 9.5,
) -> list[CalloutPrim]:
    """Place callout pills with zero label-label overlap and zero canvas clipping.

    Each request is ``(text, target_pt, preferred_outward_dir)``.
    """
    margin = 4.0
    placed_boxes: list[tuple[float, float, float, float]] = list(reserved_boxes)
    placed_leaders: list[tuple[Pt2, Pt2]] = []
    out: list[CalloutPrim] = []

    for text, (tx, ty), (dx, dy) in requests:
        pw, ph = _estimate_pill_size(text, font_size)
        dlen = math.hypot(dx, dy)
        if dlen < 1e-6:
            ux, uy = (0.0, -1.0)
        else:
            ux, uy = (dx / dlen, dy / dlen)
        base_angle = math.atan2(uy, ux)

        # Generate candidate pill centers around outward direction + perimeter slots
        candidates: list[Pt2] = []
        for dist in (22.0, 32.0, 44.0, 58.0, 74.0):
            for deg in (0, 20, -20, 42, -42, 70, -70, 105, -105, 145, -145, 180):
                ang = base_angle + math.radians(deg)
                cx = tx + math.cos(ang) * dist
                cy = ty + math.sin(ang) * dist
                candidates.append((cx, cy))
        # Perimeter fallback slots along top, bottom, left, right bands
        for fx in (0.18, 0.40, 0.62, 0.84):
            candidates.append((canvas_w * fx, margin + ph * 0.5 + 1.0))
            candidates.append((canvas_w * fx, canvas_h - margin - ph * 0.5 - 1.0))
        for fy in (0.22, 0.45, 0.68, 0.85):
            candidates.append((margin + pw * 0.5 + 1.0, canvas_h * fy))
            candidates.append((canvas_w - margin - pw * 0.5 - 1.0, canvas_h * fy))

        best_pt: Optional[Pt2] = None
        best_cost = float("inf")

        for cx, cy in candidates:
            # Clamp inside canvas bounds
            cx = min(max(cx, margin + pw * 0.5), canvas_w - margin - pw * 0.5)
            cy = min(max(cy, margin + ph * 0.5), canvas_h - margin - ph * 0.5)
            box = (cx - pw * 0.5, cy - ph * 0.5, cx + pw * 0.5, cy + ph * 0.5)

            # Hard rejection on overlap with any placed label or reserved text box
            if any(_rects_overlap(box, rb, pad=2.5) for rb in placed_boxes):
                continue

            # Cost: prefer avoiding geometry overlap, short leader, no crossing leaders
            geom_pen = sum(_rect_intersection_area(box, gb) for gb in geom_boxes) * 1.4
            dist_pen = math.hypot(cx - tx, cy - ty) * 0.9
            # Slight bonus for aligning with preferred outward vector
            vdx, vdy = cx - tx, cy - ty
            vd = math.hypot(vdx, vdy) + 1e-6
            align_pen = (1.0 - (vdx * ux + vdy * uy) / vd) * 14.0
            cross_pen = sum(
                120.0 for lp1, lp2 in placed_leaders
                if _segments_intersect((cx, cy), (tx, ty), lp1, lp2)
            )
            cost = geom_pen + dist_pen + align_pen + cross_pen
            if cost < best_cost:
                best_cost = cost
                best_pt = (cx, cy)

        if best_pt is None:
            # Last resort: scan a fine grid for any non-overlapping slot
            found = False
            for gy in range(int(margin + ph * 0.5), int(canvas_h - margin - ph * 0.5) + 1, 8):
                for gx in range(int(margin + pw * 0.5), int(canvas_w - margin - pw * 0.5) + 1, 10):
                    box = (gx - pw * 0.5, gy - ph * 0.5, gx + pw * 0.5, gy + ph * 0.5)
                    if not any(_rects_overlap(box, rb, pad=1.5) for rb in placed_boxes):
                        best_pt = (float(gx), float(gy))
                        found = True
                        break
                if found:
                    break
            if best_pt is None:
                best_pt = (
                    min(max(tx, margin + pw * 0.5), canvas_w - margin - pw * 0.5),
                    min(max(ty, margin + ph * 0.5), canvas_h - margin - ph * 0.5),
                )

        cx, cy = best_pt
        placed_boxes.append((cx - pw * 0.5, cy - ph * 0.5, cx + pw * 0.5, cy + ph * 0.5))
        placed_leaders.append(((cx, cy), (tx, ty)))
        out.append(CalloutPrim(
            x=cx, y=cy, text=text, tx=tx, ty=ty, font_size=font_size,
        ))

    return out


# ─── Scene Projection & Auto-Fit Helper ───────────────────────────────────────


def _compute_canvas_transform(
    points_3d: Sequence[Vec3],
    cam: _OrthoCamera,
    canvas_w: float,
    canvas_h: float,
    *,
    pad_left: float = 28.0,
    pad_right: float = 28.0,
    pad_top: float = 22.0,
    pad_bottom: float = 26.0,
) -> Callable[[Vec3], Pt2]:
    """Fit projected 3D points cleanly into the target 2D canvas rectangle."""
    if not points_3d:
        return lambda _p: (canvas_w * 0.5, canvas_h * 0.5)
    uv = [cam.project(p) for p in points_3d]
    u_min = min(p[0] for p in uv)
    u_max = max(p[0] for p in uv)
    v_min = min(p[1] for p in uv)
    v_max = max(p[1] for p in uv)

    span_u = max(u_max - u_min, 1.0)
    span_v = max(v_max - v_min, 1.0)
    avail_w = max(canvas_w - pad_left - pad_right, 20.0)
    avail_h = max(canvas_h - pad_top - pad_bottom, 20.0)
    scale = min(avail_w / span_u, avail_h / span_v)

    cx_box = pad_left + avail_w * 0.5
    cy_box = pad_top + avail_h * 0.5
    cu = 0.5 * (u_min + u_max)
    cv = 0.5 * (v_min + v_max)

    def _to_canvas(p: Vec3) -> Pt2:
        u, v = cam.project(p)
        # Flip V because canvas Y grows downward while camera up grows upward
        return (cx_box + (u - cu) * scale, cy_box - (v - cv) * scale)

    return _to_canvas


# ─── Carcass Helpers (IDs, Topology, Guidelines, Arrows) ──────────────────────


def _resolve_part_id(panel: Panel3D, id_map: Optional[dict[str, str]]) -> str:
    if not id_map:
        return ""
    lkey = f"{panel.canonical}@{round(panel.finished_dims[0], 1)}"
    if lkey in id_map:
        return id_map[lkey]
    ckey = f"{panel.canonical}@{round(panel.core_dims[0], 1)}"
    if ckey in id_map:
        return id_map[ckey]
    for k in (panel.canonical, panel.id):
        if k in id_map:
            return id_map[k]
    return ""


def _short_panel_label(panel: Panel3D, id_map: Optional[dict[str, str]]) -> str:
    pid = _resolve_part_id(panel, id_map)
    if panel.id == "side_L":
        base = "Side L"
    elif panel.id == "side_R":
        base = "Side R"
    elif panel.id == "bottom":
        base = "Bottom"
    elif panel.id == "top":
        base = "Top"
    elif panel.id == "back":
        base = "Back"
    elif panel.id.startswith("divider_"):
        idx = int(panel.id.split("_", 1)[1]) + 1
        base = f"Div {idx}"
    elif panel.id.startswith("floor_"):
        base = "Floor"
    elif "shelf" in panel.id:
        base = "Shelf"
    else:
        base = panel.id
    return f"{base} ({pid})" if pid else base


def _classify_carcass_panels(ac: AssembledCabinet) -> dict[str, Any]:
    """Extract carcass panels and classify horizontal interior panels via mates."""
    by_id: dict[str, Panel3D] = {}
    dividers: list[Panel3D] = []
    horizontals: list[Panel3D] = []
    back: Optional[Panel3D] = None

    for p in ac.panels:
        if p.role == "back":
            back = p
            by_id[p.id] = p
        elif p.role == "carcass":
            by_id[p.id] = p
            if p.id.startswith("divider_"):
                dividers.append(p)
            elif p.id not in ("side_L", "side_R", "bottom", "top"):
                horizontals.append(p)

    dividers.sort(key=lambda p: p.bbox.x0)
    horizontals.sort(key=lambda p: (p.bbox.z0, p.bbox.x0))

    # Map each horizontal interior panel to its (left_wall, right_wall) via mates
    walls_of: dict[str, tuple[str, str]] = {}
    for h in horizontals:
        walls: list[str] = []
        for m in ac.mates:
            if m.kind != "butt_contact" or m.contact_plane != "x":
                continue
            if m.panel_a == h.id:
                walls.append(m.panel_b)
            elif m.panel_b == h.id:
                walls.append(m.panel_a)
        # Sort walls left-to-right by their bbox.x0
        walls.sort(key=lambda wid: by_id[wid].bbox.x0 if wid in by_id else 0.0)
        if len(walls) >= 2:
            walls_of[h.id] = (walls[0], walls[-1])
        else:
            walls_of[h.id] = ("side_L", "side_R")

    global_horiz: list[Panel3D] = []
    between_div_horiz: list[Panel3D] = []
    outer_col_horiz: list[Panel3D] = []

    for h in horizontals:
        lw, rw = walls_of[h.id]
        if lw == "side_L" and rw == "side_R":
            global_horiz.append(h)
        elif lw.startswith("divider_") and rw.startswith("divider_"):
            between_div_horiz.append(h)
        else:
            outer_col_horiz.append(h)

    return {
        "by_id": by_id,
        "back": back,
        "dividers": dividers,
        "horizontals": horizontals,
        "walls_of": walls_of,
        "global_horiz": global_horiz,
        "between_div_horiz": between_div_horiz,
        "outer_col_horiz": outer_col_horiz,
    }


def _make_solid(
    panel: Panel3D,
    *,
    orient_fn: Callable[[Vec3], Vec3],
    offset_scene: Vec3,
    style: str,
    side_t: float,
    bot_t: float,
    top_t: float,
    back_shrink_eng: float = 0.0,
    id_map: Optional[dict[str, str]] = None,
) -> _Solid3D:
    """Build a renderable ``_Solid3D`` for one ``Panel3D`` in scene coords."""
    if panel.bevel_ends and panel.id in ("side_L", "side_R", "bottom", "top"):
        raw_verts = _miter_prism_verts(panel, side_t, bot_t, top_t)
        bevel_role = panel.id
    else:
        raw_verts = _box_verts(panel.bbox)
        bevel_role = ""

    verts = _transform_verts(raw_verts, orient_fn, offset_scene)

    # For a seated rabbet/dado/half-lap back panel, shrink ONLY the sorting bbox
    # inward by engagement so it never overlaps the perimeter boxes during sort.
    if panel.role == "back" and back_shrink_eng > 0.0 and offset_scene == (0.0, 0.0, 0.0):
        bb = panel.bbox
        e = min(back_shrink_eng, (bb.x1 - bb.x0) * 0.2, (bb.z1 - bb.z0) * 0.2)
        sb_verts = _transform_verts(
            _box_verts(AABB(bb.x0 + e, bb.y0, bb.z0 + e, bb.x1 - e, bb.y1, bb.z1 - e)),
            orient_fn,
            offset_scene,
        )
        sort_bb = _verts_bbox(sb_verts)
    else:
        sort_bb = _verts_bbox(verts)

    return _Solid3D(
        panel_id=panel.id,
        label=_short_panel_label(panel, id_map),
        verts=verts,
        sort_bbox=sort_bb,
        style=style,
        bevel_role=bevel_role,
    )


def _contact_anchor_points(
    p_active: Panel3D, p_target: Panel3D, count: int = 2
) -> list[Vec3]:
    """Compute Domino guideline anchor points on the contact face between two panels."""
    ba, bt = p_active.bbox, p_target.bbox
    ix0 = max(ba.x0, bt.x0)
    ix1 = min(ba.x1, bt.x1)
    iy0 = max(ba.y0, bt.y0)
    iy1 = min(ba.y1, bt.y1)
    iz0 = max(ba.z0, bt.z0)
    iz1 = min(ba.z1, bt.z1)

    cx = 0.5 * (ix0 + ix1) if ix1 >= ix0 - 1.0 else (
        ba.x1 if ba.x1 <= bt.x0 + 1.0 else ba.x0
    )
    cz = 0.5 * (iz0 + iz1) if iz1 >= iz0 - 1.0 else (
        ba.z1 if ba.z1 <= bt.z0 + 1.0 else ba.z0
    )
    if iy1 > iy0 + 10.0:
        fracs = (0.22, 0.78) if count == 2 else (0.5,)
        return [(cx, iy0 + f * (iy1 - iy0), cz) for f in fracs]
    cy = 0.5 * (ba.y0 + ba.y1)
    return [(cx, cy, cz)]


def _draw_front_badge(
    cab_w: float,
    cab_h: float,
    cab_d: float,
    orient_fn: Callable[[Vec3], Vec3],
    to_canvas: Callable[[Vec3], Pt2],
    orientation: str,
    canvas_w: float,
    canvas_h: float,
) -> tuple[list[Any], tuple[float, float, float, float]]:
    """Draw a crisp FRONT orientation arrow & label so front-face is unmistakable."""
    prims: list[Any] = []
    if orientation == "face_down":
        # Front face rests flat on the bench (z' = 0)
        p_txt = (canvas_w - 64.0, canvas_h - 10.0)
        prims.append(TextPrim(
            x=p_txt[0], y=p_txt[1], text="FRONT DOWN",
            font_size=9.5, color=_FRONT_COLOR, anchor="middle", bold=True,
        ))
        return prims, (p_txt[0] - 40.0, p_txt[1] - 10.0, p_txt[0] + 40.0, p_txt[1] + 4.0)
    if orientation == "face_down_under_top":
        p_txt = (canvas_w - 64.0, canvas_h - 10.0)
        prims.append(TextPrim(
            x=p_txt[0], y=p_txt[1], text="REAR UP",
            font_size=9.5, color=_FRONT_COLOR, anchor="middle", bold=True,
        ))
        return prims, (p_txt[0] - 32.0, p_txt[1] - 10.0, p_txt[0] + 32.0, p_txt[1] + 4.0)

    # Upright or side_down: FRONT face is at y = 0, facing -Y!
    if orientation == "side_down":
        tip_w = orient_fn((cab_w * 0.15, 0.0, cab_h * 0.42))
        tail_w = orient_fn((cab_w * 0.15, -max(cab_d * 0.34, 120.0), cab_h * 0.42))
    else:
        tip_w = orient_fn((cab_w * 0.5, 0.0, 0.0))
        tail_w = orient_fn((cab_w * 0.5, -max(cab_d * 0.28, 105.0), 0.0))

    p_tail = to_canvas(tail_w)
    p_tip = to_canvas(tip_w)
    # Clamp tail nicely within canvas
    dx, dy = p_tip[0] - p_tail[0], p_tip[1] - p_tail[1]
    d = math.hypot(dx, dy)
    if d > 26.0:
        scale = 23.0 / d
        p_tail = (p_tip[0] - dx * scale, p_tip[1] - dy * scale)
    elif d < 12.0:
        p_tail = (p_tip[0] + 16.0, p_tip[1] + 10.0)

    # Keep arrow inside margins and clear of geometry bottom edge
    tx = min(max(p_tail[0], 34.0), canvas_w - 34.0)
    ty = min(max(p_tail[1] + 4.0, 14.0), canvas_h - 15.0)
    # Shorten slightly so arrow tip stops cleanly outside the front edge
    ex = p_tip[0] - (p_tip[0] - tx) * 0.24
    ey = p_tip[1] - (p_tip[1] - ty) * 0.24

    prims.append(ArrowPrim(
        x1=tx, y1=ty, x2=ex, y2=ey,
        color=_FRONT_COLOR, stroke_width=1.4, head_size=5.0,
    ))
    lx = min(max(tx + 4.0, 26.0), canvas_w - 26.0)
    ly = min(max(ty + 11.0, 12.0), canvas_h - 4.0)
    prims.append(TextPrim(
        x=lx, y=ly, text="FRONT",
        font_size=9.5, color=_FRONT_COLOR, anchor="middle", bold=True,
    ))
    return prims, (lx - 24.0, ly - 10.0, lx + 24.0, ly + 4.0)


def _render_carcass_frame(
    *,
    step_index: int,
    title: str,
    caption: str,
    kind: str,
    cab_w: float,
    cab_h: float,
    cab_d: float,
    side_t: float,
    bot_t: float,
    top_t: float,
    back_eng: float,
    orientation: str,
    ghost_panels: Sequence[Panel3D],
    active_specs: Sequence[tuple[Panel3D, Vec3, str]],  # (panel, explode_scene_offset, style)
    guides: Sequence[tuple[Vec3, Vec3]],  # (start_scene, end_scene)
    arrows: Sequence[tuple[Vec3, Vec3]],  # (tail_scene, tip_scene)
    callout_panels: Sequence[tuple[Panel3D, Vec3, str]],  # (panel, explode_scene_offset, custom_label_or_"")
    id_map: Optional[dict[str, str]],
    show_front: bool = True,
    extra_dims: bool = False,
) -> StepDiagram:
    """Assemble one 3D-to-2D carcass step frame with exact sorting and labels."""
    cam = _CANONICAL_CAM
    orient_fn = _make_orient_fn(orientation, cab_w, cab_h, cab_d)

    solids: list[_Solid3D] = []
    for p in ghost_panels:
        solids.append(_make_solid(
            p, orient_fn=orient_fn, offset_scene=(0.0, 0.0, 0.0),
            style="ghost", side_t=side_t, bot_t=bot_t, top_t=top_t,
            back_shrink_eng=back_eng, id_map=id_map,
        ))
    for p, off, sty in active_specs:
        solids.append(_make_solid(
            p, orient_fn=orient_fn, offset_scene=off,
            style=sty, side_t=side_t, bot_t=bot_t, top_t=top_t,
            back_shrink_eng=back_eng, id_map=id_map,
        ))

    # Collect all 3D points so auto-fit frames the whole exploded scene cleanly
    all_pts: list[Vec3] = []
    for s in solids:
        all_pts.extend(s.verts)
    for g0, g1 in guides:
        all_pts.extend((g0, g1))
    for a0, a1 in arrows:
        all_pts.extend((a0, a1))

    pad_b = 35.0 if (show_front or extra_dims) else 20.0
    pad_t = 24.0 if extra_dims else 20.0
    to_canvas = _compute_canvas_transform(
        all_pts, cam, _CARCASS_W, _CARCASS_H,
        pad_left=30.0, pad_right=30.0, pad_top=pad_t, pad_bottom=pad_b,
    )

    prims: list[Any] = [
        RectPrim(0.5, 0.5, _CARCASS_W - 1.0, _CARCASS_H - 1.0,
                 fill="#ffffff", stroke="#e2e8f0", stroke_width=0.7, rx=3.0),
    ]

    # Dashed guidelines (drawn behind active panels when connecting to ghost)
    for g0, g1 in guides:
        p0, p1 = to_canvas(g0), to_canvas(g1)
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 2.0:
            prims.append(LinePrim(
                x1=p0[0], y1=p0[1], x2=p1[0], y2=p1[1],
                stroke=_GUIDE_COLOR, stroke_width=0.8, dash=(3.0, 2.5),
            ))

    # Depth-sorted solids (exact pairwise AABB axis-separation topological sort)
    sorted_solids = _depth_sort_solids(solids, cam)
    geom_boxes: list[tuple[float, float, float, float]] = []
    solid_by_id: dict[str, _Solid3D] = {}
    for s in sorted_solids:
        solid_by_id[s.panel_id] = s
        s_prims, s_box = _project_solid_to_prims(s, cam, to_canvas)
        prims.extend(s_prims)
        geom_boxes.append(s_box)

    # Bold red directional insertion arrows on top so trajectory is unmistakable
    for a0, a1 in arrows:
        p0, p1 = to_canvas(a0), to_canvas(a1)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        d = math.hypot(dx, dy)
        if d >= 5.0:
            # Ensure arrow is clearly legible (at least 16 pt long if exploded)
            if d < 16.0:
                ext = (16.0 - d) / d
                p0 = (p0[0] - dx * ext, p0[1] - dy * ext)
            prims.append(ArrowPrim(
                x1=p0[0], y1=p0[1], x2=p1[0], y2=p1[1],
                color=_ARROW_COLOR, stroke_width=1.8, head_size=6.0,
            ))

    reserved_boxes: list[tuple[float, float, float, float]] = []

    # FRONT arrow badge
    if show_front:
        f_prims, f_box = _draw_front_badge(
            cab_w, cab_h, cab_d, orient_fn, to_canvas, orientation,
            _CARCASS_W, _CARCASS_H,
        )
        prims.extend(f_prims)
        reserved_boxes.append(f_box)

    # Exterior W x H x D dimension annotations on confirmation diagram
    if extra_dims:
        # Width along front-bottom edge (0,0,0) -> (W,0,0)
        p_fl = to_canvas(orient_fn((0.0, 0.0, 0.0)))
        p_fr = to_canvas(orient_fn((cab_w, 0.0, 0.0)))
        p_bl = to_canvas(orient_fn((0.0, cab_d, 0.0)))
        p_tl = to_canvas(orient_fn((0.0, 0.0, cab_h)))
        p_tr = to_canvas(orient_fn((cab_w, 0.0, cab_h)))

        # Compact exterior badge top-left: W x H x D mm
        dim_txt = f"{_fmt_mm(cab_w)} x {_fmt_mm(cab_h)} x {_fmt_mm(cab_d)} mm"
        prims.append(TextPrim(
            x=8.0, y=14.0, text=dim_txt,
            font_size=9.5, color=_DIM_COLOR, anchor="start", bold=True,
        ))
        dw = len(dim_txt) * 5.6 + 6.0
        reserved_boxes.append((6.0, 4.0, 8.0 + dw, 18.0))

        # Height tick on right side (p_fr -> p_tr)
        hx = min(_CARCASS_W - 22.0, max(p_fr[0], p_tr[0]) + 10.0)
        prims.append(LinePrim(hx, p_tr[1], hx, p_fr[1], stroke=_DIM_COLOR, stroke_width=0.75))
        prims.append(LinePrim(hx - 2.5, p_tr[1], hx + 2.5, p_tr[1], stroke=_DIM_COLOR, stroke_width=0.75))
        prims.append(LinePrim(hx - 2.5, p_fr[1], hx + 2.5, p_fr[1], stroke=_DIM_COLOR, stroke_width=0.75))
        h_lbl = f"H {_fmt_mm(cab_h)}"
        hy = 0.5 * (p_tr[1] + p_fr[1]) + 3.0
        h_x = min(hx + 3.0, _CARCASS_W - 2.0)
        h_anchor = "start" if (h_x + len(h_lbl) * 5.3) < _CARCASS_W - 2.0 else "end"
        if h_anchor == "end":
            h_x = _CARCASS_W - 4.0
        prims.append(TextPrim(x=h_x, y=hy, text=h_lbl, font_size=9.2, color=_DIM_COLOR, anchor=h_anchor, bold=False))
        reserved_boxes.append((h_x - 36.0, hy - 10.0, h_x + 36.0, hy + 4.0))

        # Depth tick on bottom-left (p_fl -> p_bl), offset cleanly clear of edge
        d_mid = (0.5 * (p_fl[0] + p_bl[0]) - 18.0, 0.5 * (p_fl[1] + p_bl[1]) + 15.0)
        dx_lbl = max(24.0, min(d_mid[0], _CARCASS_W - 28.0))
        dy_lbl = min(_CARCASS_H - 6.0, max(24.0, d_mid[1]))
        d_lbl = f"D {_fmt_mm(cab_d)}"
        prims.append(TextPrim(x=dx_lbl, y=dy_lbl, text=d_lbl, font_size=9.2, color=_DIM_COLOR, anchor="middle"))
        reserved_boxes.append((dx_lbl - 24.0, dy_lbl - 10.0, dx_lbl + 24.0, dy_lbl + 4.0))

    # Place non-overlapping active callout bubbles
    if callout_panels:
        scene_cx = _CARCASS_W * 0.5
        scene_cy = _CARCASS_H * 0.5
        reqs: list[tuple[str, Pt2, Pt2]] = []
        for p, _off, custom in callout_panels:
            s = solid_by_id.get(p.id)
            if s is None:
                continue
            bb = s.sort_bbox
            center3 = (
                0.5 * (bb.x0 + bb.x1),
                0.5 * (bb.y0 + bb.y1),
                0.5 * (bb.z0 + bb.z1),
            )
            tgt = to_canvas(center3)
            out_dir = (tgt[0] - scene_cx, tgt[1] - scene_cy)
            if math.hypot(out_dir[0], out_dir[1]) < 4.0:
                out_dir = (0.0, -1.0)
            label = custom if custom else s.label
            reqs.append((label, tgt, out_dir))
        prims.extend(_place_callouts(
            reqs, _CARCASS_W, _CARCASS_H, geom_boxes, reserved_boxes, font_size=9.5,
        ))

    return StepDiagram(
        step_index=step_index,
        title=title,
        caption=caption,
        kind=kind,
        width=_CARCASS_W,
        height=_CARCASS_H,
        primitives=tuple(prims),
    )


def _build_reorient_frame(
    *,
    step_index: int,
    title: str,
    caption: str,
    cab_w: float,
    cab_h: float,
    cab_d: float,
    side_t: float,
    bot_t: float,
    top_t: float,
    panels: Sequence[Panel3D],
    from_orientation: str,
    badge_text: str,
) -> StepDiagram:
    """Dedicated empty-part reorientation diagram (Agrawala Fig. 7 step 5)."""
    cam = _CANONICAL_CAM
    orient_fn = _make_orient_fn(from_orientation, cab_w, cab_h, cab_d)
    solids = [
        _make_solid(
            p, orient_fn=orient_fn, offset_scene=(0.0, 0.0, 0.0),
            style="ghost", side_t=side_t, bot_t=bot_t, top_t=top_t,
        )
        for p in panels
    ]
    all_pts = [v for s in solids for v in s.verts]
    to_canvas = _compute_canvas_transform(
        all_pts, cam, _CARCASS_W, _CARCASS_H,
        pad_left=36.0, pad_right=36.0, pad_top=30.0, pad_bottom=30.0,
    )
    prims: list[Any] = [
        RectPrim(0.5, 0.5, _CARCASS_W - 1.0, _CARCASS_H - 1.0,
                 fill="#f8fafc", stroke="#cbd5e1", stroke_width=0.75, rx=3.0),
    ]
    for s in _depth_sort_solids(solids, cam):
        s_prims, _ = _project_solid_to_prims(s, cam, to_canvas)
        prims.extend(s_prims)

    # Large bold curved rotation arrow sweeping forward/down over the carcass
    cx, cy = _CARCASS_W * 0.5, _CARCASS_H * 0.5
    prims.append(CurvedArrowPrim(
        x1=cx - 42.0, y1=cy - 44.0,
        cx=cx + 22.0, cy=cy - 68.0,
        x2=cx + 48.0, y2=cy - 10.0,
        color=_REORIENT_COLOR, stroke_width=2.2, head_size=7.5,
    ))
    prims.append(CurvedArrowPrim(
        x1=cx + 42.0, y1=cy + 36.0,
        cx=cx - 18.0, cy=cy + 58.0,
        x2=cx - 46.0, y2=cy + 6.0,
        color=_REORIENT_COLOR, stroke_width=2.2, head_size=7.5,
    ))
    # Clear center badge with generous horizontal padding for uppercase bold text
    pw = max(110.0, len(badge_text) * 6.8 + 20.0)
    prims.append(RectPrim(
        cx - pw * 0.5, 8.0, pw, 17.0,
        fill="#eff6ff", stroke=_REORIENT_COLOR, stroke_width=1.0, rx=3.0,
    ))
    prims.append(TextPrim(
        x=cx, y=20.0, text=badge_text,
        font_size=9.5, color=_REORIENT_COLOR, anchor="middle", bold=True,
    ))

    return StepDiagram(
        step_index=step_index,
        title=title,
        caption=caption,
        kind="reorient",
        width=_CARCASS_W,
        height=_CARCASS_H,
        primitives=tuple(prims),
    )


def _build_miter_fold_diagram(
    *,
    step_index: int,
    title: str,
    caption: str,
    cab_w: float,
    cab_h: float,
    cab_d: float,
    side_t: float,
    bot_t: float,
    top_t: float,
    by_id: dict[str, Panel3D],
    id_map: Optional[dict[str, str]],
    inner_panels: Sequence[Panel3D] = (),
) -> StepDiagram:
    """Dedicated miter-fold action diagram with tape hinges, fold & clamp arrows."""
    cam = _CANONICAL_CAM
    orient_fn = _make_orient_fn("upright", cab_w, cab_h, cab_d)

    bot = by_id["bottom"]
    top = by_id["top"]
    sl = by_id["side_L"]
    sr = by_id["side_R"]

    # Build true 45 deg mitered prisms and swing sides outward by 38 deg to depict fold
    fold_ang = math.radians(38.0)
    bot_v = _miter_prism_verts(bot, side_t, bot_t, top_t)
    sl_v_folded = _rotate_y_around(
        _miter_prism_verts(sl, side_t, bot_t, top_t),
        pivot_x=0.0, pivot_z=0.0, angle_rad=-fold_ang,
    )
    sr_v_folded = _rotate_y_around(
        _miter_prism_verts(sr, side_t, bot_t, top_t),
        pivot_x=cab_w, pivot_z=0.0, angle_rad=fold_ang,
    )
    top_lift = max(cab_h * 0.16, 70.0)
    top_v = _transform_verts(
        _miter_prism_verts(top, side_t, bot_t, top_t),
        orient_fn, (0.0, 0.0, top_lift),
    )

    # Blue painter's tape strips along the two bottom outside 45 deg apexes
    tape_w = max(side_t * 1.1, 18.0)
    tape_t = max(side_t * 0.28, 4.5)
    tape_l_v = _box_verts(AABB(-tape_w * 0.7, 0.0, -tape_t, tape_w * 0.5, cab_d, 0.0))
    tape_r_v = _box_verts(AABB(cab_w - tape_w * 0.5, 0.0, -tape_t, cab_w + tape_w * 0.7, cab_d, 0.0))

    perim_solids = [
        _Solid3D("tape_L", "Tape hinge", tape_l_v, _verts_bbox(tape_l_v), "tape"),
        _Solid3D("tape_R", "Tape hinge", tape_r_v, _verts_bbox(tape_r_v), "tape"),
        _Solid3D("bottom", _short_panel_label(bot, id_map), bot_v, _verts_bbox(bot_v), "active"),
        _Solid3D("side_L", _short_panel_label(sl, id_map), sl_v_folded, _verts_bbox(sl_v_folded), "active"),
        _Solid3D("side_R", _short_panel_label(sr, id_map), sr_v_folded, _verts_bbox(sr_v_folded), "active"),
        _Solid3D("top", _short_panel_label(top, id_map), top_v, _verts_bbox(top_v), "active"),
    ]
    inner_solids = [
        _Solid3D(
            p.id, _short_panel_label(p, id_map),
            _box_verts(p.bbox), p.bbox, "ghost",
        )
        for p in inner_panels
    ]

    all_pts = [v for s in (perim_solids + inner_solids) for v in s.verts]
    to_canvas = _compute_canvas_transform(
        all_pts, cam, _CARCASS_W, _CARCASS_H,
        pad_left=32.0, pad_right=32.0, pad_top=24.0, pad_bottom=28.0,
    )

    prims: list[Any] = [
        RectPrim(0.5, 0.5, _CARCASS_W - 1.0, _CARCASS_H - 1.0,
                 fill="#ffffff", stroke="#e2e8f0", stroke_width=0.7, rx=3.0),
    ]

    # Sort back-to-front cleanly: tapes -> side_R -> bottom -> depth-sorted inner -> top -> side_L
    by_pid = {s.panel_id: s for s in perim_solids}
    ordered_solids: list[_Solid3D] = [
        by_pid["tape_R"], by_pid["tape_L"], by_pid["side_R"], by_pid["bottom"],
    ]
    if inner_solids:
        ordered_solids.extend(_depth_sort_solids(inner_solids, cam))
    ordered_solids.extend([by_pid["top"], by_pid["side_L"]])

    geom_boxes: list[tuple[float, float, float, float]] = []
    for s in ordered_solids:
        s_prims, s_box = _project_solid_to_prims(s, cam, to_canvas)
        prims.extend(s_prims)
        geom_boxes.append(s_box)

    # Curved purple fold arrows swinging side_L & side_R up to 90 deg
    sl_mid_open = to_canvas(sl_v_folded[4])  # top-front-outer of open side_L
    sl_mid_shut = to_canvas((0.0, 0.0, cab_h * 0.92))
    prims.append(CurvedArrowPrim(
        x1=sl_mid_open[0] + 4.0, y1=sl_mid_open[1] - 4.0,
        cx=0.5 * (sl_mid_open[0] + sl_mid_shut[0]) - 2.0,
        cy=min(sl_mid_open[1], sl_mid_shut[1]) - 15.0,
        x2=sl_mid_shut[0] - 4.0, y2=sl_mid_shut[1] - 2.0,
        color=_FOLD_COLOR, stroke_width=1.9, head_size=6.5,
    ))

    sr_mid_open = to_canvas(sr_v_folded[5])  # top-front-outer of open side_R
    sr_mid_shut = to_canvas((cab_w, 0.0, cab_h * 0.92))
    prims.append(CurvedArrowPrim(
        x1=sr_mid_open[0] - 2.0, y1=sr_mid_open[1] - 8.0,
        cx=0.5 * (sr_mid_open[0] + sr_mid_shut[0]) + 4.0,
        cy=min(sr_mid_open[1], sr_mid_shut[1]) - 18.0,
        x2=sr_mid_shut[0] + 2.0, y2=sr_mid_shut[1] - 6.0,
        color=_FOLD_COLOR, stroke_width=1.9, head_size=6.5,
    ))

    # Top lowering arrow
    t_top = to_canvas((cab_w * 0.5, 0.0, cab_h + top_lift))
    t_dst = to_canvas((cab_w * 0.5, 0.0, cab_h + 6.0))
    prims.append(ArrowPrim(
        x1=t_top[0], y1=t_top[1] - 8.0, x2=t_dst[0], y2=t_dst[1],
        color=_ARROW_COLOR, stroke_width=1.7, head_size=6.0,
    ))

    # Band-clamp inward red arrows placed cleanly outboard of the open sides
    sl_outer_mid = to_canvas((
        0.5 * (sl_v_folded[0][0] + sl_v_folded[4][0]),
        0.0,
        0.5 * (sl_v_folded[0][2] + sl_v_folded[4][2]),
    ))
    sr_outer_mid = to_canvas((
        0.5 * (sr_v_folded[1][0] + sr_v_folded[5][0]),
        0.0,
        0.5 * (sr_v_folded[1][2] + sr_v_folded[5][2]),
    ))
    cl_tip = (max(26.0, sl_outer_mid[0] - 4.0), sl_outer_mid[1] + 6.0)
    cl_tail = (max(6.0, cl_tip[0] - 20.0), cl_tip[1])
    prims.append(ArrowPrim(
        x1=cl_tail[0], y1=cl_tail[1], x2=cl_tip[0], y2=cl_tip[1],
        color=_ARROW_COLOR, stroke_width=1.7, head_size=5.5,
    ))
    cr_tip = (min(_CARCASS_W - 26.0, sr_outer_mid[0] + 6.0), sr_outer_mid[1] + 4.0)
    cr_tail = (min(_CARCASS_W - 6.0, cr_tip[0] + 20.0), cr_tip[1])
    prims.append(ArrowPrim(
        x1=cr_tail[0], y1=cr_tail[1], x2=cr_tip[0], y2=cr_tip[1],
        color=_ARROW_COLOR, stroke_width=1.7, head_size=5.5,
    ))

    # Callout labels: Tape hinge, 45 deg fold, Band clamps
    tape_tgt = to_canvas((0.0, cab_d * 0.25, -tape_t))
    clamp_tgt = (0.5 * (cr_tail[0] + cr_tip[0]), cr_tip[1])
    fold_tgt = (0.5 * (sl_mid_open[0] + sl_mid_shut[0]), min(sl_mid_open[1], sl_mid_shut[1]) - 10.0)
    reqs = [
        ("Tape hinge", tape_tgt, (-0.7, 0.9)),
        ("45° fold", fold_tgt, (-0.8, -0.8)),
        ("Band clamps", clamp_tgt, (0.5, 0.9)),
    ]
    prims.extend(_place_callouts(reqs, _CARCASS_W, _CARCASS_H, geom_boxes, (), font_size=9.5))

    return StepDiagram(
        step_index=step_index,
        title=title,
        caption=caption,
        kind="miter_fold",
        width=_CARCASS_W,
        height=_CARCASS_H,
        primitives=tuple(prims),
    )


# ─── Public Carcass Step-Diagram Builder ──────────────────────────────────────


def build_carcass_step_diagrams(
    cab_cfg,
    id_map: Optional[dict[str, str]] = None,
    *,
    cabinet_name: str = "",
    assembled: Optional[AssembledCabinet] = None,
) -> list[StepDiagram]:
    """Build topology-correct Agrawala step diagrams for one carcass.

    Handles all 5 butt-joint carcass topologies, mitered corners, and all 4
    back-capture geometries (``pocket`` full-height, ``pocket`` under-top,
    ``rabbet`` / ``half_lap``, and captive ``dado``).
    """
    ac = assembled if assembled is not None else compile_cabinet(cab_cfg)
    geo = back_capture_geometry(cab_cfg)
    info = _classify_carcass_panels(ac)

    by_id: dict[str, Panel3D] = info["by_id"]
    back: Optional[Panel3D] = info["back"]
    dividers: list[Panel3D] = info["dividers"]
    global_horiz: list[Panel3D] = info["global_horiz"]
    between_div_horiz: list[Panel3D] = info["between_div_horiz"]
    outer_col_horiz: list[Panel3D] = info["outer_col_horiz"]
    walls_of: dict[str, tuple[str, str]] = info["walls_of"]

    cab_w = float(cab_cfg.width)
    cab_h = float(cab_cfg.height)
    cab_d = float(cab_cfg.depth)
    side_t = float(cab_cfg.side_thickness)
    bot_t = float(cab_cfg.bottom_thickness)
    top_t = float(cab_cfg.top_thickness)
    back_eng = float(geo.engagement) if geo.machined else 0.0

    miter = getattr(cab_cfg, "carcass_corner_style", "butt") == "miter"
    dado_captive = geo.capture == "dado"
    under_top_pocket = (
        geo.capture == "pocket"
        and getattr(cab_cfg, "back_style", "full_height") == "under_top"
        and not miter
    )
    rear_mounted = back is not None and not dado_captive and not under_top_pocket

    side_L = by_id["side_L"]
    side_R = by_id["side_R"]
    bottom = by_id["bottom"]
    top = by_id["top"]

    # Scale explosion distance proportionally to cabinet size so gaps stay crisp
    exp_x = max(cab_w * 0.17, 95.0)
    exp_z = max(cab_h * 0.16, 85.0)
    exp_back = max(cab_d * 0.22, 100.0)

    diagrams: list[StepDiagram] = []

    def _next_idx() -> int:
        return len(diagrams) + 1

    def _add_rear_back_steps(
        assembled_no_back: list[Panel3D],
        from_orientation: str,
    ) -> None:
        """Append explicit reorient frame + back-install action frame."""
        if back is None:
            return
        if rear_mounted:
            k = _next_idx()
            diagrams.append(_build_reorient_frame(
                step_index=k,
                title=f"{k} · Flip face-down",
                caption="Flip carcass onto front edge on flat bench to expose rear.",
                cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
                side_t=side_t, bot_t=bot_t, top_t=top_t,
                panels=assembled_no_back,
                from_orientation=from_orientation,
                badge_text="FLIP FACE-DOWN",
            ))
            k = _next_idx()
            orient_fd = _make_orient_fn("face_down", cab_w, cab_h, cab_d)
            back_off = (0.0, 0.0, exp_back)
            # Guidelines from back corners to rear perimeter
            b_bb = back.bbox
            g_pts = [
                (b_bb.x0 + 18.0, b_bb.y0, b_bb.z0 + 18.0),
                (b_bb.x1 - 18.0, b_bb.y0, b_bb.z1 - 18.0),
            ]
            guides = [
                (_v_add(orient_fd(gp), back_off), orient_fd(gp))
                for gp in g_pts
            ]
            b_mid = orient_fd((0.5 * (b_bb.x0 + b_bb.x1), b_bb.y1, 0.5 * (b_bb.z0 + b_bb.z1)))
            arrows = [(_v_add(b_mid, (0.0, 0.0, exp_back * 0.9)), _v_add(b_mid, (0.0, 0.0, 8.0)))]
            cap_noun = (
                "half-lap rabbet" if geo.capture == "half_lap"
                else "rear rabbet" if geo.capture == "rabbet"
                else "rear pocket"
            )
            diagrams.append(_render_carcass_frame(
                step_index=k,
                title=f"{k} · Fit back panel",
                caption=f"Drop back into {cap_noun} and pin square while clamps hold.",
                kind="action",
                cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
                side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
                orientation="face_down",
                ghost_panels=assembled_no_back,
                active_specs=[(back, back_off, "back_active")],
                guides=guides,
                arrows=arrows,
                callout_panels=[(back, back_off, "")],
                id_map=id_map,
            ))
        elif under_top_pocket:
            k = _next_idx()
            diagrams.append(_build_reorient_frame(
                step_index=k,
                title=f"{k} · Flip face-down",
                caption="Lay carcass face-down with bottom edge toward you for back.",
                cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
                side_t=side_t, bot_t=bot_t, top_t=top_t,
                panels=assembled_no_back,
                from_orientation=from_orientation,
                badge_text="FLIP REAR UP",
            ))
            k = _next_idx()
            orient_ut = _make_orient_fn("face_down_under_top", cab_w, cab_h, cab_d)
            # In face_down_under_top, bottom is at y'=0, top is at y'=H.
            # Back starts exploded toward -Y' (out past bottom) and slides +Y' under top!
            slide_d = max(cab_h * 0.28, 140.0)
            back_off = (0.0, -slide_d, 0.0)
            b_bb = back.bbox
            g_pts = [
                (b_bb.x0 + 20.0, b_bb.y1, b_bb.z0),
                (b_bb.x1 - 20.0, b_bb.y1, b_bb.z0),
            ]
            guides = [
                (_v_add(orient_ut(gp), back_off), orient_ut(gp))
                for gp in g_pts
            ]
            b_mid = orient_ut((0.5 * (b_bb.x0 + b_bb.x1), b_bb.y1, b_bb.z0))
            arrows = [(_v_add(b_mid, (0.0, -slide_d * 0.9, 0.0)), _v_add(b_mid, (0.0, -8.0, 0.0)))]
            diagrams.append(_render_carcass_frame(
                step_index=k,
                title=f"{k} · Slide back under top",
                caption="Slide back up from bottom against top underside; pin rear edges.",
                kind="action",
                cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
                side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
                orientation="face_down_under_top",
                ghost_panels=assembled_no_back,
                active_specs=[(back, back_off, "back_active")],
                guides=guides,
                arrows=arrows,
                callout_panels=[(back, back_off, ""), (top, (0.0, 0.0, 0.0), "Full-depth top")],
                id_map=id_map,
            ))

    def _add_confirm_step(all_panels: list[Panel3D]) -> None:
        k = _next_idx()
        name_tag = f" ({cabinet_name})" if cabinet_name else ""
        diagrams.append(_render_carcass_frame(
            step_index=k,
            title=f"{k} · Final check",
            caption=(
                f"Verify diagonals within 1 mm and "
                f"{_fmt_mm(cab_w)} x {_fmt_mm(cab_h)} x {_fmt_mm(cab_d)} mm{name_tag}."
            ),
            kind="confirm",
            cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
            side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
            orientation="upright",
            ghost_panels=[],
            active_specs=[
                (p, (0.0, 0.0, 0.0), "back_active" if p.role == "back" else "active")
                for p in all_panels
            ],
            guides=[],
            arrows=[],
            callout_panels=[],
            id_map=id_map,
            show_front=True,
            extra_dims=True,
        ))

    all_final_panels = [
        p for p in ac.panels if p.role in ("carcass", "back")
    ]
    all_no_back = [p for p in all_final_panels if p.role != "back"]

    # ── Topology 0: Mitered Corners ──────────────────────────────────────────
    if miter:
        miter_inner: list[Panel3D] = []
        if dividers or between_div_horiz or outer_col_horiz:
            k = _next_idx()
            orient_up = _make_orient_fn("upright", cab_w, cab_h, cab_d)
            inner = list(dividers) + list(between_div_horiz) + list(outer_col_horiz) + list(global_horiz)
            miter_inner = inner
            active_specs = [(p, (0.0, 0.0, exp_z), "active") for p in inner]
            guides = []
            arrows = []
            for d in dividers:
                for gp in _contact_anchor_points(d, bottom):
                    guides.append((_v_add(orient_up(gp), (0.0, 0.0, exp_z)), orient_up(gp)))
                dm = orient_up((0.5 * (d.bbox.x0 + d.bbox.x1), 0.0, d.bbox.z1))
                arrows.append((_v_add(dm, (0.0, 0.0, exp_z * 1.15)), _v_add(dm, (0.0, 0.0, exp_z * 0.2))))
            diagrams.append(_render_carcass_frame(
                step_index=k,
                title=f"{k} · Inner structure",
                caption="Glue dividers and interior shelves onto bottom before folding miters.",
                kind="action",
                cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
                side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
                orientation="upright",
                ghost_panels=[bottom],
                active_specs=active_specs,
                guides=guides,
                arrows=arrows,
                callout_panels=[(p, (0.0, 0.0, exp_z), "") for p in inner[:3]],
                id_map=id_map,
            ))
        elif global_horiz:
            # Single-column mitered carcass with global shelf(ves) and/or door floor:
            # seat horizontals onto side_L laid flat before folding the mitered perimeter!
            k = _next_idx()
            orient_sd = _make_orient_fn("side_down", cab_w, cab_h, cab_d)
            lift_z = max(cab_w * 0.22, 105.0)
            miter_inner = list(global_horiz)
            active_specs = [(hp, (0.0, 0.0, lift_z), "active") for hp in global_horiz]
            guides = []
            arrows = []
            for hp in global_horiz:
                for gp in _contact_anchor_points(hp, side_L):
                    guides.append((_v_add(orient_sd(gp), (0.0, 0.0, lift_z)), orient_sd(gp)))
                hm = orient_sd((hp.bbox.x1, 0.0, 0.5 * (hp.bbox.z0 + hp.bbox.z1)))
                arrows.append((_v_add(hm, (0.0, 0.0, lift_z * 1.05)), _v_add(hm, (0.0, 0.0, lift_z * 0.22))))
            callouts_m: list[tuple[Panel3D, Vec3, str]] = [(side_L, (0.0, 0.0, 0.0), "")]
            if len(global_horiz) == 1:
                callouts_m.append((global_horiz[0], (0.0, 0.0, lift_z), ""))
            else:
                mid_sh = global_horiz[len(global_horiz) // 2]
                if all(p.id.startswith("floor_") for p in global_horiz):
                    mlbl = f"Floors (x{len(global_horiz)})"
                elif any(p.id.startswith("floor_") for p in global_horiz):
                    mlbl = f"Horizontals (x{len(global_horiz)})"
                else:
                    mlbl = f"Shelves (x{len(global_horiz)})"
                callouts_m.append((mid_sh, (0.0, 0.0, lift_z), mlbl))
            m_noun = (
                "floor" if all(p.id.startswith("floor_") for p in global_horiz)
                else "shelves and floor" if any(p.id.startswith("floor_") for p in global_horiz)
                else ("shelf" if len(global_horiz) == 1 else "shelves")
            )
            diagrams.append(_render_carcass_frame(
                step_index=k,
                title=f"{k} · Seat {m_noun} on left side",
                caption=f"Seat {m_noun} into left side inner face before folding miters.",
                kind="action",
                cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
                side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
                orientation="side_down",
                ghost_panels=[side_L],
                active_specs=active_specs,
                guides=guides,
                arrows=arrows,
                callout_panels=callouts_m,
                id_map=id_map,
            ))

        k = _next_idx()
        miter_cap = (
            "Tape outside 45° corners, insert dado back, fold sides up, band-clamp."
            if dado_captive
            else "Tape outside 45° corners flat, glue miters, fold sides, apply band clamps."
        )
        diagrams.append(_build_miter_fold_diagram(
            step_index=k,
            title=f"{k} · Tape & fold miters",
            caption=miter_cap,
            cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
            side_t=side_t, bot_t=bot_t, top_t=top_t,
            by_id=by_id, id_map=id_map,
            inner_panels=miter_inner,
        ))
        if not dado_captive:
            _add_rear_back_steps(all_no_back, from_orientation="upright")
        _add_confirm_step(all_final_panels)
        return diagrams

    # ── Topology 1: Plain Box (no dividers, no shelves/floors) ───────────────
    if not dividers and not global_horiz and not between_div_horiz and not outer_col_horiz:
        orient_up = _make_orient_fn("upright", cab_w, cab_h, cab_d)
        if dado_captive and back is not None:
            # Step 1: seat bottom & top into left side
            k = _next_idx()
            off_bt = (exp_x, 0.0, 0.0)
            guides: list[tuple[Vec3, Vec3]] = []
            arrows: list[tuple[Vec3, Vec3]] = []
            for hp in (bottom, top):
                for gp in _contact_anchor_points(hp, side_L):
                    guides.append((_v_add(orient_up(gp), off_bt), orient_up(gp)))
                hm = orient_up((hp.bbox.x0 + 20.0, 0.0, 0.5 * (hp.bbox.z0 + hp.bbox.z1)))
                arrows.append((_v_add(hm, (exp_x * 0.9, 0.0, 0.0)), _v_add(hm, (10.0, 0.0, 0.0))))
            diagrams.append(_render_carcass_frame(
                step_index=k,
                title=f"{k} · Bottom & top to left side",
                caption="Glue bottom and top into left side; leave right side off.",
                kind="action",
                cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
                side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
                orientation="upright",
                ghost_panels=[side_L],
                active_specs=[(bottom, off_bt, "active"), (top, off_bt, "active")],
                guides=guides,
                arrows=arrows,
                callout_panels=[
                    (side_L, (0.0, 0.0, 0.0), ""),
                    (bottom, off_bt, ""),
                    (top, off_bt, ""),
                ],
                id_map=id_map,
            ))

            # Step 2: slide captive dado back in BEFORE side_R closes!
            k = _next_idx()
            off_bk = (exp_x * 1.6, 0.0, 0.0)
            b_bb = back.bbox
            g_pts = [
                (b_bb.x1, b_bb.y0, b_bb.z0 + 18.0),
                (b_bb.x1, b_bb.y0, b_bb.z1 - 18.0),
            ]
            guides = [(_v_add(orient_up(gp), off_bk), orient_up(gp)) for gp in g_pts]
            bm = orient_up((b_bb.x1, 0.5 * (b_bb.y0 + b_bb.y1), 0.5 * (b_bb.z0 + b_bb.z1)))
            arrows = [(_v_add(bm, (exp_x * 1.55, 0.0, 0.0)), _v_add(bm, (16.0, 0.0, 0.0)))]
            diagrams.append(_render_carcass_frame(
                step_index=k,
                title=f"{k} · Slide dado back in",
                caption="Slide back into 3-sided grooves now; it cannot go in after.",
                kind="action",
                cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
                side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
                orientation="upright",
                ghost_panels=[side_L, bottom, top],
                active_specs=[(back, off_bk, "back_active")],
                guides=guides,
                arrows=arrows,
                callout_panels=[(back, off_bk, "")],
                id_map=id_map,
            ))

            # Step 3: close with right side
            k = _next_idx()
            off_sr = (exp_x, 0.0, 0.0)
            guides = []
            for hp in (bottom, top):
                for gp in _contact_anchor_points(hp, side_R):
                    guides.append((_v_add(orient_up(gp), off_sr), orient_up(gp)))
            sm = orient_up((side_R.bbox.x1, 0.0, cab_h * 0.5))
            arrows = [(_v_add(sm, (exp_x * 1.1, 0.0, 0.0)), _v_add(sm, (14.0, 0.0, 0.0)))]
            diagrams.append(_render_carcass_frame(
                step_index=k,
                title=f"{k} · Close right side",
                caption="Slide right side onto bottom, top tenons, and back groove; clamp.",
                kind="action",
                cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
                side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
                orientation="upright",
                ghost_panels=[side_L, bottom, top, back],
                active_specs=[(side_R, off_sr, "active")],
                guides=guides,
                arrows=arrows,
                callout_panels=[(side_R, off_sr, "")],
                id_map=id_map,
            ))
            _add_confirm_step(all_final_panels)
            return diagrams

        # Non-dado plain box: 1-stage perimeter + back + confirm
        k = _next_idx()
        off_sl = (-exp_x, 0.0, 0.0)
        off_sr = (exp_x, 0.0, 0.0)
        guides = []
        for hp in (bottom, top):
            for gp in _contact_anchor_points(hp, side_L):
                guides.append((_v_add(orient_up(gp), off_sl), orient_up(gp)))
            for gp in _contact_anchor_points(hp, side_R):
                guides.append((_v_add(orient_up(gp), off_sr), orient_up(gp)))
        sl_m = orient_up((side_L.bbox.x0, 0.0, cab_h * 0.5))
        sr_m = orient_up((side_R.bbox.x1, 0.0, cab_h * 0.5))
        arrows = [
            (_v_add(sl_m, (-exp_x * 1.1, 0.0, 0.0)), _v_add(sl_m, (-12.0, 0.0, 0.0))),
            (_v_add(sr_m, (exp_x * 1.1, 0.0, 0.0)), _v_add(sr_m, (12.0, 0.0, 0.0))),
        ]
        diagrams.append(_render_carcass_frame(
            step_index=k,
            title=f"{k} · Glue perimeter box",
            caption="Seat bottom and top between both sides; clamp square and check diagonals.",
            kind="action",
            cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
            side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
            orientation="upright",
            ghost_panels=[bottom, top],
            active_specs=[(side_L, off_sl, "active"), (side_R, off_sr, "active")],
            guides=guides,
            arrows=arrows,
            callout_panels=[
                (side_L, off_sl, ""),
                (side_R, off_sr, ""),
                (top, (0.0, 0.0, 0.0), ""),
                (bottom, (0.0, 0.0, 0.0), ""),
            ],
            id_map=id_map,
        ))
        _add_rear_back_steps(all_no_back, from_orientation="upright")
        _add_confirm_step(all_final_panels)
        return diagrams

    # ── Topology 2: Side-to-Side Global Shelves / Single-Col Door Floor Only ─
    if not dividers and global_horiz:
        orient_sd = _make_orient_fn("side_down", cab_w, cab_h, cab_d)
        horiz_all = [bottom] + list(global_horiz) + [top]
        lift_z = max(cab_w * 0.22, 105.0)

        # Step 1: side-down on side_L — drop bottom, shelf(ves)/floor, top vertically
        k = _next_idx()
        active_specs = [(hp, (0.0, 0.0, lift_z), "active") for hp in horiz_all]
        guides = []
        arrows = []
        for hp in horiz_all:
            for gp in _contact_anchor_points(hp, side_L):
                guides.append((_v_add(orient_sd(gp), (0.0, 0.0, lift_z)), orient_sd(gp)))
            # Arrow above front edge of each horizontal panel
            hm = orient_sd((hp.bbox.x1, 0.0, 0.5 * (hp.bbox.z0 + hp.bbox.z1)))
            arrows.append((_v_add(hm, (0.0, 0.0, lift_z * 1.05)), _v_add(hm, (0.0, 0.0, lift_z * 0.22))))

        # Keep callouts clean when there are many shelves (e.g. step-tall with 3 shelves)
        callouts: list[tuple[Panel3D, Vec3, str]] = [
            (side_L, (0.0, 0.0, 0.0), ""),
            (bottom, (0.0, 0.0, lift_z), ""),
            (top, (0.0, 0.0, lift_z), ""),
        ]
        if len(global_horiz) == 1:
            callouts.append((global_horiz[0], (0.0, 0.0, lift_z), ""))
        else:
            mid_sh = global_horiz[len(global_horiz) // 2]
            if all(p.id.startswith("floor_") for p in global_horiz):
                lbl = f"Floors (x{len(global_horiz)})"
            elif any(p.id.startswith("floor_") for p in global_horiz):
                lbl = f"Horizontals (x{len(global_horiz)})"
            else:
                lbl = f"Shelves (x{len(global_horiz)})"
            callouts.append((mid_sh, (0.0, 0.0, lift_z), lbl))

        sh_noun = (
            "floor" if all(p.id.startswith("floor_") for p in global_horiz)
            else "shelves and floor" if any(p.id.startswith("floor_") for p in global_horiz)
            else ("shelf" if len(global_horiz) == 1 else "shelves")
        )
        diagrams.append(_render_carcass_frame(
            step_index=k,
            title=f"{k} · Seat horizontals on left side",
            caption=f"Lay left side flat; seat bottom, {sh_noun}, and top vertically.",
            kind="action",
            cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
            side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
            orientation="side_down",
            ghost_panels=[side_L],
            active_specs=active_specs,
            guides=guides,
            arrows=arrows,
            callout_panels=callouts,
            id_map=id_map,
        ))

        # Captive dado back slides down into grooves BEFORE side_R closes!
        ghost_before_sr = [side_L] + horiz_all
        if dado_captive and back is not None:
            k = _next_idx()
            off_bk = (0.0, 0.0, lift_z * 1.15)
            b_bb = back.bbox
            g_pts = [
                (b_bb.x0, b_bb.y0, b_bb.z0 + 20.0),
                (b_bb.x0, b_bb.y0, b_bb.z1 - 20.0),
            ]
            guides = [(_v_add(orient_sd(gp), off_bk), orient_sd(gp)) for gp in g_pts]
            bm = orient_sd((b_bb.x1, 0.5 * (b_bb.y0 + b_bb.y1), 0.5 * (b_bb.z0 + b_bb.z1)))
            arrows = [(_v_add(bm, (0.0, 0.0, lift_z * 1.05)), _v_add(bm, (0.0, 0.0, 12.0)))]
            diagrams.append(_render_carcass_frame(
                step_index=k,
                title=f"{k} · Slide dado back in",
                caption="Slide back down into 3-sided grooves before closing right side.",
                kind="action",
                cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
                side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
                orientation="side_down",
                ghost_panels=ghost_before_sr,
                active_specs=[(back, off_bk, "back_active")],
                guides=guides,
                arrows=arrows,
                callout_panels=[(back, off_bk, "")],
                id_map=id_map,
            ))
            ghost_before_sr = ghost_before_sr + [back]

        # Step 2 (or 3): lower side_R onto all horizontal ends at once
        k = _next_idx()
        off_sr = (0.0, 0.0, lift_z)
        guides = []
        for hp in horiz_all:
            for gp in _contact_anchor_points(hp, side_R):
                guides.append((_v_add(orient_sd(gp), off_sr), orient_sd(gp)))
        srm = orient_sd((side_R.bbox.x1, 0.0, cab_h * 0.5))
        arrows = [(_v_add(srm, (0.0, 0.0, lift_z * 1.1)), _v_add(srm, (0.0, 0.0, 14.0)))]
        diagrams.append(_render_carcass_frame(
            step_index=k,
            title=f"{k} · Lower right side",
            caption="Lower right side onto all horizontal tenon ends at once; clamp.",
            kind="action",
            cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
            side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
            orientation="side_down",
            ghost_panels=ghost_before_sr,
            active_specs=[(side_R, off_sr, "active")],
            guides=guides,
            arrows=arrows,
            callout_panels=[(side_R, off_sr, "")],
            id_map=id_map,
        ))

        if not dado_captive:
            _add_rear_back_steps(all_no_back, from_orientation="side_down")
        _add_confirm_step(all_final_panels)
        return diagrams

    # ── Topologies 3, 4, 5: Dividers (alone, + between-div, + outer-col) ─────
    orient_up = _make_orient_fn("upright", cab_w, cab_h, cab_d)

    # Step 1: Inner subassembly onto bottom
    k = _next_idx()
    if between_div_horiz:
        # Topology 4 (and combined): join between-divider shelf between its
        # bounding dividers FIRST (horizontal separation), lifted above bottom!
        # Spread bounding dividers slightly outward in X to show horizontal shelf join
        sub_dx = max(cab_w * 0.06, 48.0)
        div_offsets: dict[str, Vec3] = {}
        # Compute left/right spread relative to the middle of the between-divider shelf
        for d in dividers:
            dx = 0.0
            for h in between_div_horiz:
                lw, rw = walls_of[h.id]
                if d.id == lw:
                    dx = -sub_dx
                elif d.id == rw:
                    dx = sub_dx
            div_offsets[d.id] = (dx, 0.0, exp_z)

        active_specs: list[tuple[Panel3D, Vec3, str]] = []
        guides: list[tuple[Vec3, Vec3]] = []
        arrows: list[tuple[Vec3, Vec3]] = []
        callouts: list[tuple[Panel3D, Vec3, str]] = [(bottom, (0.0, 0.0, 0.0), "")]

        for d in dividers:
            doff = div_offsets[d.id]
            active_specs.append((d, doff, "active"))
            for gp in _contact_anchor_points(d, bottom):
                guides.append((_v_add(orient_up(gp), doff), orient_up(gp)))
            dm = orient_up((0.5 * (d.bbox.x0 + d.bbox.x1), 0.0, d.bbox.z0))
            arrows.append((_v_add(dm, (doff[0], 0.0, exp_z * 0.92)), _v_add(dm, (doff[0], 0.0, 10.0))))
            callouts.append((d, doff, ""))

        for h in between_div_horiz:
            hoff = (0.0, 0.0, exp_z)
            active_specs.append((h, hoff, "active"))
            lw, rw = walls_of[h.id]
            for wid in (lw, rw):
                wp = by_id[wid]
                woff = div_offsets[wid]
                for gp in _contact_anchor_points(h, wp, count=1):
                    guides.append((_v_add(orient_up(gp), woff), _v_add(orient_up(gp), hoff)))
                hm = orient_up((
                    h.bbox.x0 if wid == lw else h.bbox.x1,
                    0.0,
                    0.5 * (h.bbox.z0 + h.bbox.z1),
                ))
                arrows.append((_v_add(hm, woff), _v_add(hm, hoff)))
            callouts.append((h, hoff, ""))

        for h in outer_col_horiz:
            lw, rw = walls_of[h.id]
            div_w = lw if lw.startswith("divider_") else rw
            sign = 1.0 if div_w == lw else -1.0
            hoff = (sign * sub_dx * 1.4, 0.0, exp_z)
            active_specs.append((h, hoff, "active"))
            wp = by_id[div_w]
            woff = div_offsets[div_w]
            for gp in _contact_anchor_points(h, wp, count=1):
                guides.append((_v_add(orient_up(gp), hoff), _v_add(orient_up(gp), woff)))
            hm = orient_up((
                h.bbox.x0 if div_w == lw else h.bbox.x1,
                0.0,
                0.5 * (h.bbox.z0 + h.bbox.z1),
            ))
            arrows.append((_v_add(hm, hoff), _v_add(hm, woff)))
            callouts.append((h, hoff, ""))

        # Limit callouts to at most 4 so labels stay spacious
        diagrams.append(_render_carcass_frame(
            step_index=k,
            title=f"{k} · Inner subassembly",
            caption="Join shelf between bounding dividers first, then seat onto bottom.",
            kind="action",
            cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
            side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
            orientation="upright",
            ghost_panels=[bottom],
            active_specs=active_specs,
            guides=guides,
            arrows=arrows,
            callout_panels=callouts[:4],
            id_map=id_map,
        ))
    elif outer_col_horiz:
        # Topology 5: dividers into bottom + outer-col shelf/floor into divider face
        out_dx = max(cab_w * 0.10, 65.0)
        active_specs = []
        guides = []
        arrows = []
        callouts = [(bottom, (0.0, 0.0, 0.0), "")]

        for d in dividers:
            doff = (0.0, 0.0, exp_z)
            active_specs.append((d, doff, "active"))
            for gp in _contact_anchor_points(d, bottom):
                guides.append((_v_add(orient_up(gp), doff), orient_up(gp)))
            dm = orient_up((0.5 * (d.bbox.x0 + d.bbox.x1), 0.0, d.bbox.z0))
            arrows.append((_v_add(dm, (0.0, 0.0, exp_z * 0.92)), _v_add(dm, (0.0, 0.0, 10.0))))
            callouts.append((d, doff, ""))

        for h in outer_col_horiz:
            lw, rw = walls_of[h.id]
            div_w = lw if lw.startswith("divider_") else rw
            sign = 1.0 if div_w == lw else -1.0
            hoff = (sign * out_dx, 0.0, exp_z)
            active_specs.append((h, hoff, "active"))
            wp = by_id[div_w]
            for gp in _contact_anchor_points(h, wp):
                guides.append((_v_add(orient_up(gp), hoff), _v_add(orient_up(gp), (0.0, 0.0, exp_z))))
            hm = orient_up((
                h.bbox.x0 if div_w == lw else h.bbox.x1,
                0.0,
                0.5 * (h.bbox.z0 + h.bbox.z1),
            ))
            arrows.append((_v_add(hm, hoff), _v_add(hm, (0.0, 0.0, exp_z))))
            callouts.append((h, hoff, ""))

        diagrams.append(_render_carcass_frame(
            step_index=k,
            title=f"{k} · Dividers & outer shelf",
            caption="Seat dividers into bottom and outer shelf into divider face.",
            kind="action",
            cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
            side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
            orientation="upright",
            ghost_panels=[bottom],
            active_specs=active_specs,
            guides=guides,
            arrows=arrows,
            callout_panels=callouts[:4],
            id_map=id_map,
        ))
    else:
        # Topology 3: dividers only onto bottom
        active_specs = [(d, (0.0, 0.0, exp_z), "active") for d in dividers]
        guides = []
        arrows = []
        for d in dividers:
            for gp in _contact_anchor_points(d, bottom):
                guides.append((_v_add(orient_up(gp), (0.0, 0.0, exp_z)), orient_up(gp)))
            dm = orient_up((0.5 * (d.bbox.x0 + d.bbox.x1), 0.0, d.bbox.z0))
            arrows.append((_v_add(dm, (0.0, 0.0, exp_z * 0.92)), _v_add(dm, (0.0, 0.0, 10.0))))
        callouts = [(bottom, (0.0, 0.0, 0.0), "")] + [
            (d, (0.0, 0.0, exp_z), "") for d in dividers[:3]
        ]
        diagrams.append(_render_carcass_frame(
            step_index=k,
            title=f"{k} · Seat dividers on bottom",
            caption="Seat dividers into bottom mortises; check square front and back.",
            kind="action",
            cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
            side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
            orientation="upright",
            ghost_panels=[bottom],
            active_specs=active_specs,
            guides=guides,
            arrows=arrows,
            callout_panels=callouts,
            id_map=id_map,
        ))

    # Step 2: Lower top cap onto dividers
    inner_assembled = [bottom] + list(dividers) + list(between_div_horiz) + list(outer_col_horiz)
    k = _next_idx()
    off_top = (0.0, 0.0, exp_z)
    guides = []
    arrows = []
    for d in dividers:
        for gp in _contact_anchor_points(d, top):
            guides.append((_v_add(orient_up(gp), off_top), orient_up(gp)))
    tm = orient_up((cab_w * 0.5, 0.0, top.bbox.z0))
    arrows.append((_v_add(tm, (0.0, 0.0, exp_z * 0.95)), _v_add(tm, (0.0, 0.0, 10.0))))
    diagrams.append(_render_carcass_frame(
        step_index=k,
        title=f"{k} · Cap with top",
        caption="Lower top cap onto all divider tenons; align front edges flush.",
        kind="action",
        cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
        side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
        orientation="upright",
        ghost_panels=inner_assembled,
        active_specs=[(top, off_top, "active")],
        guides=guides,
        arrows=arrows,
        callout_panels=[(top, off_top, "")],
        id_map=id_map,
    ))

    core_assembled = inner_assembled + [top]

    # Step 3+: Attach sides (handling captive dado back BEFORE closing side_R!)
    if dado_captive and back is not None:
        # 3a. Slide side_L onto left ends
        k = _next_idx()
        off_sl = (-exp_x, 0.0, 0.0)
        guides = []
        for hp in [bottom, top] + [h for h in outer_col_horiz if walls_of[h.id][0] == "side_L"]:
            for gp in _contact_anchor_points(hp, side_L):
                guides.append((_v_add(orient_up(gp), off_sl), orient_up(gp)))
        slm = orient_up((side_L.bbox.x0, 0.0, cab_h * 0.5))
        arrows = [(_v_add(slm, (-exp_x * 1.1, 0.0, 0.0)), _v_add(slm, (-12.0, 0.0, 0.0)))]
        diagrams.append(_render_carcass_frame(
            step_index=k,
            title=f"{k} · Attach left side",
            caption="Slide left side onto bottom, top, and shelf tenons.",
            kind="action",
            cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
            side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
            orientation="upright",
            ghost_panels=core_assembled,
            active_specs=[(side_L, off_sl, "active")],
            guides=guides,
            arrows=arrows,
            callout_panels=[(side_L, off_sl, "")],
            id_map=id_map,
        ))

        # 3b. Slide dado back in BEFORE closing side_R!
        k = _next_idx()
        off_bk = (exp_x * 1.6, 0.0, 0.0)
        b_bb = back.bbox
        g_pts = [
            (b_bb.x1, b_bb.y0, b_bb.z0 + 18.0),
            (b_bb.x1, b_bb.y0, b_bb.z1 - 18.0),
        ]
        guides = [(_v_add(orient_up(gp), off_bk), orient_up(gp)) for gp in g_pts]
        bm = orient_up((b_bb.x1, 0.5 * (b_bb.y0 + b_bb.y1), 0.5 * (b_bb.z0 + b_bb.z1)))
        arrows = [(_v_add(bm, (exp_x * 1.55, 0.0, 0.0)), _v_add(bm, (16.0, 0.0, 0.0)))]
        diagrams.append(_render_carcass_frame(
            step_index=k,
            title=f"{k} · Slide dado back in",
            caption="Slide back into 3-sided grooves now; it cannot go in after.",
            kind="action",
            cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
            side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
            orientation="upright",
            ghost_panels=core_assembled + [side_L],
            active_specs=[(back, off_bk, "back_active")],
            guides=guides,
            arrows=arrows,
            callout_panels=[(back, off_bk, "")],
            id_map=id_map,
        ))

        # 3c. Close side_R
        k = _next_idx()
        off_sr = (exp_x, 0.0, 0.0)
        guides = []
        for hp in [bottom, top] + [h for h in outer_col_horiz if walls_of[h.id][1] == "side_R"]:
            for gp in _contact_anchor_points(hp, side_R):
                guides.append((_v_add(orient_up(gp), off_sr), orient_up(gp)))
        srm = orient_up((side_R.bbox.x1, 0.0, cab_h * 0.5))
        arrows = [(_v_add(srm, (exp_x * 1.1, 0.0, 0.0)), _v_add(srm, (12.0, 0.0, 0.0)))]
        diagrams.append(_render_carcass_frame(
            step_index=k,
            title=f"{k} · Close right side",
            caption="Slide right side onto tenons and back groove; clamp square.",
            kind="action",
            cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
            side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
            orientation="upright",
            ghost_panels=core_assembled + [side_L, back],
            active_specs=[(side_R, off_sr, "active")],
            guides=guides,
            arrows=arrows,
            callout_panels=[(side_R, off_sr, "")],
            id_map=id_map,
        ))
        _add_confirm_step(all_final_panels)
        return diagrams

    # Standard (non-dado): slide both outer sides onto frame
    k = _next_idx()
    off_sl = (-exp_x, 0.0, 0.0)
    off_sr = (exp_x, 0.0, 0.0)
    guides = []
    for hp in [bottom, top] + [h for h in outer_col_horiz if walls_of[h.id][0] == "side_L"]:
        for gp in _contact_anchor_points(hp, side_L):
            guides.append((_v_add(orient_up(gp), off_sl), orient_up(gp)))
    for hp in [bottom, top] + [h for h in outer_col_horiz if walls_of[h.id][1] == "side_R"]:
        for gp in _contact_anchor_points(hp, side_R):
            guides.append((_v_add(orient_up(gp), off_sr), orient_up(gp)))
    slm = orient_up((side_L.bbox.x0, 0.0, cab_h * 0.5))
    srm = orient_up((side_R.bbox.x1, 0.0, cab_h * 0.5))
    arrows = [
        (_v_add(slm, (-exp_x * 1.1, 0.0, 0.0)), _v_add(slm, (-12.0, 0.0, 0.0))),
        (_v_add(srm, (exp_x * 1.1, 0.0, 0.0)), _v_add(srm, (12.0, 0.0, 0.0))),
    ]
    sides_cap = (
        "Slide outer sides onto bottom, top, and shelf tenons; clamp square."
        if outer_col_horiz
        else "Slide left and right sides onto bottom and top tenons; clamp."
    )
    diagrams.append(_render_carcass_frame(
        step_index=k,
        title=f"{k} · Slide outer sides",
        caption=sides_cap,
        kind="action",
        cab_w=cab_w, cab_h=cab_h, cab_d=cab_d,
        side_t=side_t, bot_t=bot_t, top_t=top_t, back_eng=back_eng,
        orientation="upright",
        ghost_panels=core_assembled,
        active_specs=[(side_L, off_sl, "active"), (side_R, off_sr, "active")],
        guides=guides,
        arrows=arrows,
        callout_panels=[(side_L, off_sl, ""), (side_R, off_sr, "")],
        id_map=id_map,
    ))

    _add_rear_back_steps(all_no_back, from_orientation="upright")
    _add_confirm_step(all_final_panels)
    return diagrams


# ─── Public Exploded Drawer-Box Diagram Builder ───────────────────────────────


def build_drawer_box_diagram(
    boxes: list,
    *,
    title: str = "Drawer box — exploded assembly",
) -> Optional[StepDiagram]:
    """Build ONE canonical exploded isometric diagram for a batch of drawer boxes.

    Order-invariant across ``boxes``: inspects every box in the batch to detect
    corner wrap convention (``laps_front``), mixed bottom thicknesses, and
    whether any box requires undermount rear-back machining (e.g. Blum notch +
    hook bore + template ``T65.1600.01``), emitting a magnified rear-back inset
    when present.
    """
    if not boxes:
        return None

    # Order-invariant aggregation across all boxes in the batch
    laps_votes = {bool(getattr(b, "laps_front", False)) for b in boxes}
    mixed_laps = len(laps_votes) > 1
    # If all agree, use it; if mixed, prefer front-lapping if majority else False
    if not mixed_laps:
        laps_front = next(iter(laps_votes))
    else:
        laps_front = sum(1 for b in boxes if getattr(b, "laps_front", False)) >= len(boxes) / 2.0

    joineries = sorted({str(getattr(b, "joinery", "drawer-lock")).replace("_", "-") for b in boxes})
    joinery_name = joineries[0] if len(joineries) == 1 else " / ".join(joineries[:2])

    bottom_ts = sorted({round(float(getattr(b, "bottom_thickness", 6.0)), 1) for b in boxes})
    dado_depths = sorted({round(float(getattr(b, "dado_depth", 6.0)), 1) for b in boxes})
    dado_insets = sorted({round(float(getattr(b, "dado_inset", 13.0)), 1) for b in boxes})
    lips = sorted({
        round(float(getattr(b, "lip", 0.0)), 1)
        for b in boxes
        if getattr(b, "laps_front", False) and getattr(b, "lip", 0.0)
    })
    engs = sorted({
        round(float(getattr(b, "engagement", 0.0)), 1)
        for b in boxes
        if not getattr(b, "laps_front", False) and getattr(b, "engagement", 0.0)
    })

    def _mach_sort_key(m) -> tuple:
        return (
            round(float(getattr(m, "notch_min_width_mm", 0.0)), 2),
            round(float(getattr(m, "notch_height_mm", 0.0)), 2),
            round(float(getattr(m, "hook_bore_diameter_mm", 0.0)), 2),
            round(float(getattr(m, "hook_bore_depth_mm", 0.0)), 2),
            str(getattr(m, "template_part", "") or ""),
        )

    mach_boxes = [b for b in boxes if getattr(b, "back_machining", None) is not None]
    has_inset = bool(mach_boxes)
    sorted_machs = sorted((b.back_machining for b in mach_boxes), key=_mach_sort_key)
    distinct_machs = {_mach_sort_key(m) for m in sorted_machs}
    mach = sorted_machs[0] if sorted_machs else None

    canvas_w = _DRAWER_INSET_W if has_inset else _DRAWER_W
    canvas_h = _DRAWER_H
    box_area_w = 228.0 if has_inset else canvas_w

    # Canonical clean visual box proportions (mm) so grooves & laps read clearly
    bw = 360.0
    bd = 400.0
    bh = 135.0
    st = 16.0
    bt = 8.0
    g_inset = 22.0
    g_depth = 7.0
    lip = 8.0

    # Build the 5 exploded drawer box parts matching laps_front geometry
    exp_x = 58.0
    exp_y = 68.0
    exp_bot_z = 54.0

    if laps_front:
        # Front & back run FULL box width and wrap the ends of the sides
        side_y0, side_y1 = lip, bd - lip
        fb_x0, fb_x1 = 0.0, bw
    else:
        # Sides run FULL box depth; front & back fit between them (with engagement)
        side_y0, side_y1 = 0.0, bd
        fb_x0, fb_x1 = st - 5.0, bw - st + 5.0

    bb_sl = AABB(0.0, side_y0, 0.0, st, side_y1, bh)
    bb_sr = AABB(bw - st, side_y0, 0.0, bw, side_y1, bh)
    bb_fr = AABB(fb_x0, 0.0, 0.0, fb_x1, st, bh)
    bb_bk = AABB(fb_x0, bd - st, 0.0, fb_x1, bd, bh)
    bb_bt = AABB(
        st - g_depth, st - g_depth, g_inset,
        bw - st + g_depth, bd - st + g_depth, g_inset + bt,
    )

    cam = _CANONICAL_CAM
    orient_id = _make_orient_fn("upright", bw, bh, bd)

    off_sl = (-exp_x, 0.0, 0.0)
    off_sr = (exp_x, 0.0, 0.0)
    off_fr = (0.0, -exp_y, 0.0)
    off_bk = (0.0, exp_y, 0.0)
    off_bt = (0.0, 0.0, exp_bot_z)

    def _mk(pid: str, lbl: str, bb: AABB, off: Vec3, sty: str) -> _Solid3D:
        vs = _transform_verts(_box_verts(bb), orient_id, off)
        return _Solid3D(pid, lbl, vs, _verts_bbox(vs), sty)

    solids = [
        _mk("side_L", "Side L", bb_sl, off_sl, "active"),
        _mk("side_R", "Side R", bb_sr, off_sr, "active"),
        _mk("front", "Front", bb_fr, off_fr, "active"),
        _mk("back", "Back", bb_bk, off_bk, "active"),
        _mk("bottom", "Bottom (floats)", bb_bt, off_bt, "back_active"),
    ]

    all_pts = [v for s in solids for v in s.verts]
    to_canvas = _compute_canvas_transform(
        all_pts, cam, box_area_w, canvas_h,
        pad_left=22.0, pad_right=18.0, pad_top=28.0, pad_bottom=40.0,
    )

    prims: list[Any] = [
        RectPrim(0.5, 0.5, canvas_w - 1.0, canvas_h - 1.0,
                 fill="#ffffff", stroke="#e2e8f0", stroke_width=0.75, rx=3.0),
    ]

    # Dashed corner alignment guidelines (4 corners)
    corner_pairs = [
        ((st * 0.5, side_y0, bh * 0.5), off_sl, off_fr),
        ((bw - st * 0.5, side_y0, bh * 0.5), off_sr, off_fr),
        ((st * 0.5, side_y1, bh * 0.5), off_sl, off_bk),
        ((bw - st * 0.5, side_y1, bh * 0.5), off_sr, off_bk),
    ]
    for pt, o1, o2 in corner_pairs:
        p1, p2 = to_canvas(_v_add(pt, o1)), to_canvas(_v_add(pt, o2))
        prims.append(LinePrim(p1[0], p1[1], p2[0], p2[1],
                              stroke=_GUIDE_COLOR, stroke_width=0.75, dash=(3.0, 2.2)))

    # Dashed drop guidelines for floating bottom into inside groove
    for gx, gy in ((st + 25.0, st + 25.0), (bw - st - 25.0, bd - st - 25.0)):
        p1 = to_canvas((gx, gy, g_inset + exp_bot_z))
        p2 = to_canvas((gx, gy, g_inset))
        prims.append(LinePrim(p1[0], p1[1], p2[0], p2[1],
                              stroke=_GUIDE_COLOR, stroke_width=0.75, dash=(3.0, 2.2)))

    # Draw depth-sorted box panels
    geom_boxes: list[tuple[float, float, float, float]] = []
    solid_map: dict[str, _Solid3D] = {}
    for s in _depth_sort_solids(solids, cam):
        solid_map[s.panel_id] = s
        s_prims, s_box = _project_solid_to_prims(s, cam, to_canvas)
        prims.extend(s_prims)
        geom_boxes.append(s_box)

        # Draw visible inside-face groove line on side_R (inner -X face is visible!)
        if s.panel_id == "side_R":
            g0 = to_canvas(_v_add((bw - st, side_y0 + 3.0, g_inset + bt * 0.5), off_sr))
            g1 = to_canvas(_v_add((bw - st, side_y1 - 3.0, g_inset + bt * 0.5), off_sr))
            prims.append(LinePrim(
                g0[0], g0[1], g1[0], g1[1],
                stroke="#1f2933", stroke_width=1.4, dash=(4.0, 2.0),
            ))
        # Draw visible inside-face groove line on back (front -Y face is visible!)
        if s.panel_id == "back":
            g0 = to_canvas(_v_add((fb_x0 + 4.0, bd - st, g_inset + bt * 0.5), off_bk))
            g1 = to_canvas(_v_add((fb_x1 - 4.0, bd - st, g_inset + bt * 0.5), off_bk))
            prims.append(LinePrim(
                g0[0], g0[1], g1[0], g1[1],
                stroke="#1f2933", stroke_width=1.4, dash=(4.0, 2.0),
            ))

    # Red directional assembly arrows (front, back, bottom)
    arr_specs = [
        (_v_add((bw * 0.5, 0.0, bh * 0.5), off_fr), (bw * 0.5, -10.0, bh * 0.5)),
        (_v_add((bw * 0.5, bd, bh * 0.5), off_bk), (bw * 0.5, bd + 10.0, bh * 0.5)),
        ((bw * 0.5, bd * 0.5, g_inset + exp_bot_z + 18.0), (bw * 0.5, bd * 0.5, g_inset + 14.0)),
    ]
    for a0, a1 in arr_specs:
        p0, p1 = to_canvas(a0), to_canvas(a1)
        prims.append(ArrowPrim(p0[0], p0[1], p1[0], p1[1],
                               color=_ARROW_COLOR, stroke_width=1.7, head_size=5.8))

    # Footer annotations directly on the diagram (groove + corner wrap + mixed thickness)
    if mixed_laps:
        corner_note = f"MIXED corner lap ({joinery_name}) - check box table"
    elif laps_front:
        lip_str = "/".join(_fmt_mm(v) for v in lips)
        lip_txt = f" ({lip_str} mm lip)" if lips else ""
        corner_note = f"Corners: {joinery_name} - front/back wrap sides{lip_txt}"
    else:
        eng_str = "/".join(_fmt_mm(v) for v in engs)
        eng_txt = f" ({eng_str} mm seat)" if engs else ""
        corner_note = f"Corners: {joinery_name} - sides full depth{eng_txt}"

    gd = _fmt_mm(dado_depths[0]) if len(dado_depths) == 1 else f"{_fmt_mm(dado_depths[0])}-{_fmt_mm(dado_depths[-1])}"
    gi = _fmt_mm(dado_insets[0]) if len(dado_insets) == 1 else f"{_fmt_mm(dado_insets[0])}-{_fmt_mm(dado_insets[-1])}"
    if len(bottom_ts) == 1:
        groove_note = f"Inside groove: {gd} deep, {gi} up · {_fmt_mm(bottom_ts[0])} mm bottom (floats)"
    else:
        bt_list = "/".join(_fmt_mm(t) for t in bottom_ts)
        groove_note = f"Inside groove: {gd} deep, {gi} up · Mixed bottoms: {bt_list} mm"

    prims.append(TextPrim(x=8.0, y=canvas_h - 19.0, text=corner_note,
                          font_size=9.2, color="#1f2933", anchor="start", bold=True))
    prims.append(TextPrim(x=8.0, y=canvas_h - 7.0, text=groove_note,
                          font_size=9.2, color="#334155", anchor="start", bold=False))

    reserved = [
        (4.0, canvas_h - 29.0, box_area_w - 2.0, canvas_h - 1.0),
    ]

    # Magnified Rear-Back Inset (Blum undermount notches + hook bores + template)
    if has_inset and mach is not None:
        ix = box_area_w + 6.0
        iy = 8.0
        iw = canvas_w - ix - 8.0
        ih = canvas_h - 40.0

        # Dashed zoom leader from top-right edge of exploded drawer back to inset box
        bk_corner = to_canvas(_v_add((fb_x1, bd, bh), off_bk))
        prims.append(LinePrim(
            bk_corner[0], bk_corner[1], ix, iy + 26.0,
            stroke=_GUIDE_COLOR, stroke_width=0.85, dash=(3.0, 2.0),
        ))

        prims.append(RectPrim(
            ix, iy, iw, ih,
            fill="#f8fafc", stroke="#334155", stroke_width=1.0, rx=3.0,
        ))
        n_m = len(mach_boxes)
        if len(distinct_machs) > 1:
            hdr = f"Rear back ({n_m}/{len(boxes)}, mixed)"
        elif n_m == len(boxes):
            hdr = "Rear back (Blum)"
        else:
            hdr = f"Rear back ({n_m}/{len(boxes)})"
        prims.append(TextPrim(
            x=ix + iw * 0.5, y=iy + 13.0, text=hdr,
            font_size=9.5, color="#1f2933", anchor="middle", bold=True,
        ))

        # 2D rear elevation of drawer back panel with bottom-corner notches & hook bores
        px0 = ix + 14.0
        pw = iw - 28.0
        py0 = iy + 24.0
        ph = 56.0
        nw = pw * 0.24  # visual notch width
        nh = 16.0       # visual notch height

        # Stepped T-profile of notched rear back panel
        back_poly = (
            (px0, py0),
            (px0 + pw, py0),
            (px0 + pw, py0 + ph - nh),
            (px0 + pw - nw, py0 + ph - nh),
            (px0 + pw - nw, py0 + ph),
            (px0 + nw, py0 + ph),
            (px0 + nw, py0 + ph - nh),
            (px0, py0 + ph - nh),
        )
        prims.append(PolyPrim(
            points=back_poly, fill=_ACTIVE_FILLS[1],
            stroke=_ACTIVE_SILHOUETTE, stroke_width=1.4,
        ))
        # Dashed cutaway boxes showing removed rear notches
        prims.append(RectPrim(
            px0, py0 + ph - nh, nw, nh,
            fill="#fee2e2", stroke=_ARROW_COLOR, stroke_width=0.9, dash=(2.5, 2.0),
        ))
        prims.append(RectPrim(
            px0 + pw - nw, py0 + ph - nh, nw, nh,
            fill="#fee2e2", stroke=_ARROW_COLOR, stroke_width=0.9, dash=(2.5, 2.0),
        ))

        # Two angled hook bores (Ø 6 x 10 mm) above the notch shoulders
        bore_y = py0 + ph - nh - 12.0
        for bx in (px0 + nw * 0.55, px0 + pw - nw * 0.55):
            prims.append(CirclePrim(bx, bore_y, 3.6, fill="#ffffff", stroke=_ARROW_COLOR, stroke_width=1.3))
            prims.append(LinePrim(bx - 5.5, bore_y, bx + 5.5, bore_y, stroke=_ARROW_COLOR, stroke_width=0.6))
            prims.append(LinePrim(bx, bore_y - 5.5, bx, bore_y + 5.5, stroke=_ARROW_COLOR, stroke_width=0.6))

        # Crisp dimensions directly below the elevation inside the inset
        nw_mm = _fmt_mm(mach.notch_min_width_mm)
        nh_mm = _fmt_mm(mach.notch_height_mm)
        bd_mm = _fmt_mm(mach.hook_bore_diameter_mm)
        bdp_mm = _fmt_mm(mach.hook_bore_depth_mm)
        tpl = str(getattr(mach, "template_part", "") or "")

        ty1 = py0 + ph + 14.0
        prims.append(TextPrim(
            x=ix + iw * 0.5, y=ty1, text=f"Notch >= {nw_mm} x {nh_mm} mm",
            font_size=9.2, color=_ARROW_COLOR, anchor="middle", bold=True,
        ))
        prims.append(TextPrim(
            x=ix + iw * 0.5, y=ty1 + 13.0, text=f"Bore Ø {bd_mm} x {bdp_mm} mm",
            font_size=9.2, color="#1f2933", anchor="middle", bold=True,
        ))
        if tpl:
            prims.append(TextPrim(
                x=ix + iw * 0.5, y=ty1 + 26.0, text=f"Jig {tpl}",
                font_size=9.2, color="#2471a3", anchor="middle", bold=True,
            ))

        reserved.append((ix - 2.0, 0.0, canvas_w, canvas_h))

    # Place non-overlapping part callout pills in the box area with explicit non-crossing directions
    reqs: list[tuple[str, Pt2, Pt2]] = []
    pref_dirs: dict[str, Pt2] = {
        "side_L": (-1.0, -0.5),
        "back": (-0.3, -1.0),
        "bottom": (0.2, -1.0),
        "side_R": (0.9, -0.7),
        "front": (0.8, 0.9),
    }
    for pid, custom in (
        ("side_L", "Side L"),
        ("back", "Back"),
        ("bottom", "Bottom"),
        ("side_R", "Side R"),
        ("front", "Front"),
    ):
        s = solid_map[pid]
        bb = s.sort_bbox
        tgt = to_canvas((0.5 * (bb.x0 + bb.x1), 0.5 * (bb.y0 + bb.y1), 0.5 * (bb.z0 + bb.z1)))
        reqs.append((custom, tgt, pref_dirs[pid]))
    prims.extend(_place_callouts(reqs, box_area_w, canvas_h, geom_boxes, reserved, font_size=9.5))

    n_boxes = len(boxes)
    cap = (
        f"Glue {joinery_name} corners only; slide bottom dry into inside groove "
        f"(x{n_boxes} {'box' if n_boxes == 1 else 'boxes'})."
    )

    return StepDiagram(
        step_index=1,
        title=title,
        caption=cap,
        kind="drawer_box",
        width=canvas_w,
        height=canvas_h,
        primitives=tuple(prims),
    )


# ─── Domino Mortising & Registration Action Cards ─────────────────────────────


def _fmt_inch(mm: float) -> str:
    """Format mm as fractional inches to the nearest 1/32\" (pure Python)."""
    sixteenths_x2 = round(float(mm) / 25.4 * 32.0)
    whole, rem = divmod(abs(sixteenths_x2), 32)
    sign = "-" if sixteenths_x2 < 0 else ""
    if rem == 0:
        return f'{sign}{whole}"'
    g = math.gcd(rem, 32)
    num, den = rem // g, 32 // g
    if whole == 0:
        return f'{sign}{num}/{den}"'
    return f'{sign}{whole} {num}/{den}"'


def _iso_oval_poly(
    center: Vec3,
    axis_u: Vec3,
    axis_v: Vec3,
    ru: float,
    rv: float,
    to_canvas: Callable[[Vec3], Pt2],
    n: int = 16,
) -> tuple[Pt2, ...]:
    """Project a 3D ellipse lying on plane ``(axis_u, axis_v)`` into 2D polygon points."""
    pts: list[Pt2] = []
    for k in range(n):
        ang = 2.0 * math.pi * k / n
        ca = math.cos(ang) * ru
        sa = math.sin(ang) * rv
        p3 = (
            center[0] + axis_u[0] * ca + axis_v[0] * sa,
            center[1] + axis_u[1] * ca + axis_v[1] * sa,
            center[2] + axis_u[2] * ca + axis_v[2] * sa,
        )
        pts.append(to_canvas(p3))
    return tuple(pts)


def _add_double_arrow_dim(
    prims: list[Any],
    p1: Pt2,
    p2: Pt2,
    color: str = _DIM_COLOR,
    stroke_width: float = 0.95,
    head_size: float = 4.6,
) -> None:
    """Append a crisp double-ended engineering dimension line from ``p1`` to ``p2``."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    d = math.hypot(dx, dy)
    if d < 2.0:
        return
    ux, uy = dx / d, dy / d
    inset = min(head_size * 0.65, d * 0.25)
    prims.append(LinePrim(
        p1[0] + ux * inset, p1[1] + uy * inset,
        p2[0] - ux * inset, p2[1] - uy * inset,
        stroke=color, stroke_width=stroke_width,
    ))
    h1 = _arrow_head_polygon(p2[0], p2[1], p1[0], p1[1], head_size)
    h2 = _arrow_head_polygon(p1[0], p1[1], p2[0], p2[1], head_size)
    prims.append(PolyPrim(points=h1, fill=color, stroke="none", stroke_width=0.0))
    prims.append(PolyPrim(points=h2, fill=color, stroke="none", stroke_width=0.0))


def _short_mortise_row_tag(label: str, *, include_side_only: bool = True) -> str:
    """Compact bench tag for a mortise row label (preserves [L ONLY] / [R ONLY])."""
    low = label.lower().strip()
    if not low:
        return ""
    suffix = ""
    if include_side_only:
        if "left side only" in low:
            suffix = " [L ONLY]"
        elif "right side only" in low:
            suffix = " [R ONLY]"
    if "divider" in low:
        parts = low.split()
        for idx, tok in enumerate(parts):
            if tok == "divider" and idx + 1 < len(parts):
                num = parts[idx + 1].strip("(),")
                if num.isdigit():
                    return f"Div {num}{suffix}"
        return f"Divider{suffix}"
    if "door floor" in low:
        if "col " in low:
            idx = low.find("col ")
            rest = low[idx + 4:].split()
            if rest and rest[0].isdigit():
                return f"Col {rest[0]} Floor{suffix}"
        return f"Door Floor{suffix}"
    if "shelf" in low:
        col_tag = ""
        if "col " in low:
            idx = low.find("col ")
            rest = low[idx + 4:].split()
            if rest and rest[0].isdigit():
                col_tag = f"C{rest[0]} "
        sh_num = ""
        parts = low.split()
        for idx, tok in enumerate(parts):
            if tok == "shelf" and idx + 1 < len(parts):
                cand = parts[idx + 1].strip("(),")
                if cand.isdigit():
                    sh_num = f" {cand}"
        return f"{col_tag}Shelf{sh_num}".strip() + suffix
    if low.startswith("bottom"):
        return f"Bottom{suffix}"
    if low.startswith("top"):
        return f"Top{suffix}"
    clean = label.split("(")[0].strip()
    return clean[:16] + suffix


def _draw_ply_end_grain(
    prims: list[Any],
    x_val: float,
    y0: float,
    y1: float,
    z_max: float,
    to_canvas: Callable[[Vec3], Pt2],
    *,
    n_plies: int = 3,
    stroke: str = "#b59663",
) -> None:
    """Draw subtle horizontal plywood lamination lines on the ``x = x_val`` end face."""
    for k in range(1, n_plies + 1):
        zf = z_max * k / (n_plies + 1)
        p0 = to_canvas((x_val, y0 + 2.0, zf))
        p1 = to_canvas((x_val, y1 - 2.0, zf))
        prims.append(LinePrim(p0[0], p0[1], p1[0], p1[1], stroke=stroke, stroke_width=0.55))


def build_edge_mortise_card(
    *,
    positions: tuple[float, ...],
    span: float,
    ref_offset_mm: float = 10.0,
    domino_size: str = "5x30",
    thin_stock: bool = False,
    miter: bool = False,
    miter_from_heel: Optional[float] = None,
    miter_show_wall: Optional[float] = None,
) -> StepDiagram:
    """Build ONE crisp 3D isometric Edge-Plunge Action Card for Pass 1 mortising.

    Visually distinguishes end-grain plunges (horizontal blue arrows into the
    panel end, or perpendicular purple arrows into a 45 deg miter bevel) from
    face plunges, showing the 3D wood slab lying flat with ``REF FACE UP``,
    a 3D grey DF 500 fence / 0-offset Domiplate, ``FRONT`` registration datum,
    and TIGHT vs SLOTTED pockets.
    """
    canvas_w = 272.0
    canvas_h = 206.0
    cam = _OrthoCamera(azimuth_deg=34.0, elevation_deg=26.0)
    pos_list = tuple(float(p) for p in positions) if positions else (24.0, 160.0, 296.0)
    span_safe = max(float(span), max(pos_list) + 12.0, 100.0)

    # Canonical visual slab extents so the end-grain plunges and 10 mm registration read boldly
    slab_w = 172.0
    slab_d = 236.0
    slab_t = 36.0
    # Mortises span [16, 174] along Y (proportional to positions/span), leaving [184, 234] clear for the 3D fence
    y_m0 = 16.0
    y_m_span = 158.0

    def _pos_to_y(p_mm: float) -> float:
        frac = max(0.0, min(1.0, p_mm / span_safe))
        return y_m0 + frac * y_m_span

    solids: list[_Solid3D] = []
    if miter:
        # 45 deg beveled end at -X: top (z = slab_t) starts at x = slab_t (HEEL),
        # bottom (z = 0) extends to x = 0 (LONG POINT). Bevel normal (-0.707, 0, +0.707) faces camera!
        bevel = slab_t
        slab_verts: tuple[Vec3, ...] = (
            (0.0, 0.0, 0.0),
            (slab_w, 0.0, 0.0),
            (slab_w, slab_d, 0.0),
            (0.0, slab_d, 0.0),
            (bevel, 0.0, slab_t),
            (slab_w, 0.0, slab_t),
            (slab_w, slab_d, slab_t),
            (bevel, slab_d, slab_t),
        )
        solids.append(_Solid3D(
            panel_id="panel", label="Panel", verts=slab_verts,
            sort_bbox=_verts_bbox(slab_verts), style="active",
        ))
        # Tilted 45 deg grey fence resting on top (inside) face + angled cheek on bevel
        fy0, fy1 = 186.0, 232.0
        fence_top_bb = AABB(bevel, fy0, slab_t, bevel + 64.0, fy1, slab_t + 10.0)
        solids.append(_Solid3D(
            panel_id="fence_top", label="45 deg fence",
            verts=_box_verts(fence_top_bb), sort_bbox=fence_top_bb, style="fence",
        ))
        # Angled 45 deg fence flange hugging the top half of the bevel face
        fl = 17.0
        ft = 6.5
        inv_s2 = 0.70710678
        nx_f, nz_f = -ft * inv_s2, ft * inv_s2
        bx_lo, bz_lo = bevel - fl, slab_t - fl
        flange_verts: tuple[Vec3, ...] = (
            (bx_lo, fy0, bz_lo),
            (bevel, fy0, slab_t),
            (bevel, fy1, slab_t),
            (bx_lo, fy1, bz_lo),
            (bx_lo + nx_f, fy0, bz_lo + nz_f),
            (bevel + nx_f, fy0, slab_t + nz_f),
            (bevel + nx_f, fy1, slab_t + nz_f),
            (bx_lo + nx_f, fy1, bz_lo + nz_f),
        )
        solids.append(_Solid3D(
            panel_id="fence_cheek", label="45 deg cheek",
            verts=flange_verts, sort_bbox=_verts_bbox(flange_verts), style="fence",
        ))
    else:
        slab_bb = AABB(0.0, 0.0, 0.0, slab_w, slab_d, slab_t)
        solids.append(_Solid3D(
            panel_id="panel", label="Panel",
            verts=_box_verts(slab_bb), sort_bbox=slab_bb, style="active",
        ))
        # 3D grey DF 500 fence / 0-offset Domiplate resting on REF FACE UP at rear end
        fy0, fy1 = 184.0, 232.0
        fence_plate = AABB(0.0, fy0, slab_t, 78.0, fy1, slab_t + 10.0)
        solids.append(_Solid3D(
            panel_id="fence_plate", label="Fence plate",
            verts=_box_verts(fence_plate), sort_bbox=fence_plate, style="fence",
        ))
        # Vertical 90 deg reference lip hooking down over the -X end face
        fence_lip = AABB(-8.5, fy0, slab_t - 12.0, 0.0, fy1, slab_t + 10.0)
        solids.append(_Solid3D(
            panel_id="fence_lip", label="Fence lip",
            verts=_box_verts(fence_lip), sort_bbox=fence_lip, style="fence",
        ))

    # Gather 3D extent points including arrows so uniform auto-fit frames everything generously
    fit_pts: list[Vec3] = []
    for s in solids:
        fit_pts.extend(s.verts)
    if miter:
        fit_pts.extend([(-24.0, 0.0, slab_t + 24.0), (-24.0, slab_d * 0.75, slab_t + 24.0)])
    else:
        fit_pts.extend([(-50.0, 0.0, 16.0), (-50.0, y_m0 + y_m_span, 16.0)])

    to_canvas = _compute_canvas_transform(
        fit_pts, cam, canvas_w, canvas_h,
        pad_left=16.0, pad_right=16.0, pad_top=32.0, pad_bottom=44.0,
    )

    prims: list[Any] = []
    # Subtle card backdrop & header
    prims.append(RectPrim(
        0.5, 0.5, canvas_w - 1.0, canvas_h - 1.0,
        fill="#ffffff", stroke="#cbd5e1", stroke_width=0.8, rx=4.0,
    ))
    accent_col = _MITER_MORTISE_COLOR if miter else _EDGE_MORTISE_COLOR
    prims.append(RectPrim(
        0.5, 0.5, canvas_w - 1.0, 21.0,
        fill="#f5f0fb" if miter else "#eff6ff", stroke="none", stroke_width=0.0, rx=3.5,
    ))
    prims.append(LinePrim(0.5, 21.5, canvas_w - 0.5, 21.5, stroke="#cbd5e1", stroke_width=0.7))

    hdr_title = (
        f"PASS 1: 45 deg Miter Plunges ({domino_size})"
        if miter else f"PASS 1: End-Grain Plunges ({domino_size})"
    )
    prims.append(TextPrim(
        x=8.0, y=14.3, text=hdr_title,
        font_size=9.5, color="#1f2933", anchor="start", bold=True,
    ))

    # Subtle bench shadow under the panel slab
    shadow_pts = tuple(
        (to_canvas(v)[0] + 3.5, to_canvas(v)[1] + 4.5)
        for v in ((0.0, 0.0, 0.0), (slab_w, 0.0, 0.0), (slab_w, slab_d, 0.0), (0.0, slab_d, 0.0))
    )
    prims.append(PolyPrim(points=shadow_pts, fill="#e2e8f0", stroke="none", stroke_width=0.0))

    # Draw sorted 3D solids (panel slab + 3D fence)
    geom_boxes: list[tuple[float, float, float, float]] = []
    for s in _depth_sort_solids(solids, cam):
        s_prims, sbox = _project_solid_to_prims(s, cam, to_canvas)
        prims.extend(s_prims)
        geom_boxes.append(sbox)

    # Subtle Festool-green accent strip on top of fence so it reads unmistakably as DF 500 fence
    fx_g0 = (slab_t + 16.0) if miter else 18.0
    g_poly = (
        to_canvas((fx_g0, 194.0, slab_t + 10.2)),
        to_canvas((fx_g0 + 24.0, 194.0, slab_t + 10.2)),
        to_canvas((fx_g0 + 24.0, 210.0, slab_t + 10.2)),
        to_canvas((fx_g0, 210.0, slab_t + 10.2)),
    )
    prims.append(PolyPrim(points=g_poly, fill=_FESTOOL_GREEN, stroke="#15803d", stroke_width=0.6))

    if miter:
        # Highlight FRONT edge on top
        f0 = to_canvas((slab_t, 0.0, slab_t))
        f1 = to_canvas((slab_w, 0.0, slab_t))
        prims.append(LinePrim(f0[0], f0[1], f1[0], f1[1], stroke=_FRONT_BAND_COLOR, stroke_width=2.3))
        # Highlight HEEL line along top of 45 deg bevel
        h0 = to_canvas((slab_t, 0.0, slab_t))
        h1 = to_canvas((slab_t, slab_d, slab_t))
        prims.append(LinePrim(h0[0], h0[1], h1[0], h1[1], stroke=_MITER_MORTISE_COLOR, stroke_width=1.7))

        # Label INSIDE / HEEL UP on top face
        top_lbl_pt = to_canvas((slab_t + (slab_w - slab_t) * 0.56, slab_d * 0.40, slab_t))
        prims.append(TextPrim(
            x=top_lbl_pt[0], y=top_lbl_pt[1], text="HEEL UP",
            font_size=9.2, color="#4a3b22", anchor="middle", bold=True,
        ))

        # Mortise slots embedded ON the 45 deg bevel face + perpendicular purple arrows
        frac_heel = 0.46
        if miter_from_heel is not None and miter_from_heel > 0:
            frac_heel = max(0.28, min(0.68, float(miter_from_heel) / 25.5))
        sx = slab_t * (1.0 - frac_heel)
        sz = slab_t * (1.0 - frac_heel)
        inv_s2 = 0.70710678
        u_bevel: Vec3 = (0.0, 1.0, 0.0)
        v_bevel: Vec3 = (inv_s2, 0.0, inv_s2)

        for idx, pos in enumerate(pos_list):
            ym = _pos_to_y(pos)
            ctr = (sx, ym, sz)
            is_tight = idx == 0
            if is_tight:
                ring = _iso_oval_poly(ctr, u_bevel, v_bevel, 8.8, 5.2, to_canvas)
                prims.append(PolyPrim(
                    points=ring, fill="none", stroke=_MITER_MORTISE_COLOR, stroke_width=1.0,
                ))
            oval = _iso_oval_poly(ctr, u_bevel, v_bevel, 6.4, 3.3, to_canvas)
            prims.append(PolyPrim(
                points=oval,
                fill=_MITER_MORTISE_COLOR if is_tight else "#ffffff",
                stroke=_MITER_MORTISE_COLOR,
                stroke_width=1.35,
            ))
            tail = (sx - 34.0 * inv_s2, ym, sz + 34.0 * inv_s2)
            tip = (sx - 5.0 * inv_s2, ym, sz + 5.0 * inv_s2)
            p_tail, p_tip = to_canvas(tail), to_canvas(tip)
            prims.append(ArrowPrim(
                p_tail[0], p_tail[1], p_tip[0], p_tip[1],
                color=_MITER_MORTISE_COLOR, stroke_width=1.7, head_size=5.2,
            ))

        heel_txt = (
            f"HEEL: {miter_from_heel:.1f} mm" if miter_from_heel is not None else "HEEL"
        )
        wall_txt = (
            f"Wall: {miter_show_wall:.1f} mm"
            if miter_show_wall is not None else "LONG PT"
        )
        req_callouts = [
            ("45 deg fence", to_canvas((slab_t + 36.0, 210.0, slab_t + 10.0)), (0.3, -1.0)),
            (heel_txt, to_canvas((slab_t, 128.0, slab_t)), (-1.0, -0.35)),
            (wall_txt, to_canvas((0.0, 24.0, 0.0)), (-0.5, 1.0)),
            ("FRONT (0)", to_canvas((slab_t + 68.0, 0.0, 12.0)), (0.5, 1.0)),
        ]
    else:
        # Ply lamination hints on visible -X end grain
        _draw_ply_end_grain(prims, 0.0, 0.0, slab_d, slab_t, to_canvas)

        # Bold FRONT edge highlight along top-front edge
        f0 = to_canvas((0.0, 0.0, slab_t))
        f1 = to_canvas((slab_w, 0.0, slab_t))
        prims.append(LinePrim(f0[0], f0[1], f1[0], f1[1], stroke=_FRONT_BAND_COLOR, stroke_width=2.4))
        # Crisp red REF FACE top-left reference edge highlight
        r0 = to_canvas((0.0, 0.0, slab_t))
        r1 = to_canvas((0.0, slab_d, slab_t))
        prims.append(LinePrim(r0[0], r0[1], r1[0], r1[1], stroke=_FACE_MORTISE_COLOR, stroke_width=1.6))

        # REF FACE UP label cleanly on the lit top face
        top_lbl_pt = to_canvas((slab_w * 0.56, slab_d * 0.36, slab_t))
        prims.append(TextPrim(
            x=top_lbl_pt[0], y=top_lbl_pt[1], text="REF FACE UP",
            font_size=9.3, color="#4a3b22", anchor="middle", bold=True,
        ))

        # Vertical registration drop line on front-left end corner: REF FACE down to slot centerline
        z_slot = slab_t * 0.50 if thin_stock else slab_t * 0.44
        p_ref_top = to_canvas((0.0, 2.0, slab_t))
        p_ref_slot = to_canvas((0.0, 2.0, z_slot))
        prims.append(LinePrim(
            p_ref_top[0], p_ref_top[1], p_ref_slot[0], p_ref_slot[1],
            stroke=_FACE_MORTISE_COLOR, stroke_width=1.8,
        ))
        cl0 = to_canvas((0.0, 2.0, z_slot))
        cl1 = to_canvas((0.0, y_m0 + y_m_span + 8.0, z_slot))
        prims.append(LinePrim(
            cl0[0], cl0[1], cl1[0], cl1[1],
            stroke=_EDGE_MORTISE_COLOR, stroke_width=0.75, dash=(3.0, 2.5),
        ))

        # Blue horizontal arrows plunging INTO the -X end grain + end-grain mortise ovals
        u_end: Vec3 = (0.0, 1.0, 0.0)
        v_end: Vec3 = (0.0, 0.0, 1.0)
        for idx, pos in enumerate(pos_list):
            ym = _pos_to_y(pos)
            ctr = (0.0, ym, z_slot)
            is_tight = idx == 0
            if is_tight:
                ring = _iso_oval_poly(ctr, u_end, v_end, 8.8, 5.2, to_canvas)
                prims.append(PolyPrim(
                    points=ring, fill="none", stroke=_EDGE_MORTISE_COLOR, stroke_width=1.0,
                ))
            oval = _iso_oval_poly(ctr, u_end, v_end, 6.4, 3.4, to_canvas)
            prims.append(PolyPrim(
                points=oval,
                fill=_EDGE_MORTISE_COLOR if is_tight else "#ffffff",
                stroke=_EDGE_MORTISE_COLOR,
                stroke_width=1.35,
            ))
            p_tail = to_canvas((-42.0, ym, z_slot))
            p_tip = to_canvas((-4.5, ym, z_slot))
            prims.append(ArrowPrim(
                p_tail[0], p_tail[1], p_tip[0], p_tip[1],
                color=_EDGE_MORTISE_COLOR, stroke_width=1.7, head_size=5.2,
            ))

        ref_pill = "t/2 centred" if thin_stock else f"{_fmt_mm(ref_offset_mm)} mm from REF"
        fence_pill = "Fence @ t/2" if thin_stock else f"Fence {_fmt_mm(ref_offset_mm)} / 0-plate"
        req_callouts = [
            (fence_pill, to_canvas((36.0, 208.0, slab_t + 10.0)), (0.2, -1.0)),
            (ref_pill, to_canvas((0.0, 2.0, 0.5 * (slab_t + z_slot))), (-0.95, 0.65)),
            ("FRONT (0)", to_canvas((64.0, 0.0, 12.0)), (0.5, 1.0)),
        ]

    # Reserve top header and bottom position footer so callout pills never touch them
    reserved = [
        (0.0, 0.0, canvas_w, 24.0),
        (0.0, canvas_h - 35.0, canvas_w, canvas_h),
    ]
    prims.extend(_place_callouts(req_callouts, canvas_w, canvas_h, geom_boxes, reserved, font_size=9.1))

    # Crisp footer strip sized comfortably within 272 pt width (zero overflow at 2-up PDF scale)
    prims.append(LinePrim(8.0, canvas_h - 32.0, canvas_w - 8.0, canvas_h - 32.0,
                          stroke="#e2e8f0", stroke_width=0.75))
    pos_tokens = [
        f"{_fmt_mm(p)}*" if i == 0 else _fmt_mm(p)
        for i, p in enumerate(pos_list)
    ]
    pos_str = " · ".join(pos_tokens) + " mm"
    if len(pos_str) > 36:
        pos_tokens = [f"{int(round(p))}*" if i == 0 else f"{int(round(p))}" for i, p in enumerate(pos_list)]
        pos_str = " · ".join(pos_tokens) + " mm"
    prims.append(TextPrim(
        x=8.0, y=canvas_h - 19.5, text=f"FRONT: {pos_str}",
        font_size=9.0, color="#1f2933", anchor="start", bold=True,
    ))
    legend_txt = (
        "*1st TIGHT (solid) · rest SLOTTED · Test on scrap"
        if miter else
        "*1st TIGHT (solid) · rest SLOTTED · End grain"
    )
    prims.append(TextPrim(
        x=8.0, y=canvas_h - 7.0, text=legend_txt,
        font_size=9.0, color=accent_col, anchor="start", bold=False,
    ))

    title = (
        f"Pass 1: 45 deg Miter Edge Plunges ({domino_size})"
        if miter else f"Pass 1: Edge-Grain Plunges ({domino_size})"
    )
    caption = (
        f"Tilt fence 45 deg; plunge {len(pos_list)} miter slots per end from FRONT."
        if miter else
        f"Ride fence on REF FACE UP; plunge {len(pos_list)} slots into each end."
    )
    return StepDiagram(
        step_index=1,
        title=title,
        caption=caption,
        kind="mortise_edge",
        width=canvas_w,
        height=canvas_h,
        primitives=tuple(prims),
    )


def build_face_mortise_card(
    pm,
    *,
    paired_panel=None,
    ref_offset_mm: float = 10.0,
    stock_thickness: float = 18.0,
    mirror_pair: bool = False,
    bench_face_label: str = "",
    side_hand: str = "",
    only_face_side: str = "",
    back_capture_stop_margin: float = 0.0,
) -> StepDiagram:
    """Build a TRUE-PROPORTION 3D isometric workbench Face-Mortise Action Card.

    Uses a single uniform orthographic scale across X, Y, and Z (never squishing
    X vs Y independently). Renders the panel lying flat machined-face UP with
    visible plywood thickness, bold FRONT datum band, rear rabbet/dado cutaway
    if present, 3D grey clamped battens on the exact bench side, red downward
    face-plunge arrows, staggered non-overlapping tape-measure dimension tiers,
    and physically exact handed orientation:

    - ``top`` (UNDERSIDE UP, FRONT toward viewer): ``flip_x=True`` (cabinet-LEFT
      ``0`` on bench-RIGHT).
    - ``side`` with ``side_hand="right"`` (INNER UP): ``flip_x=False`` (BOTTOM
      ``0`` on bench-LEFT); ``side_hand="left"``: ``flip_x=True`` (BOTTOM ``0``
      on bench-RIGHT).
    - ``column_divider`` with ``only_face_side="left face"``: ``flip_x=False``;
      ``"right face"``: ``flip_x=True``.
    """
    panel_name = str(getattr(pm, "panel", "panel"))
    part_id = str(getattr(pm, "part_id", "") or "")
    draw_w = float(getattr(pm, "draw_width", 600.0))
    draw_h = float(getattr(pm, "draw_height", 500.0))
    canonical = str(getattr(pm, "canonical", "") or "")
    rows = tuple(getattr(pm, "rows", ()) or ())
    front_edge = str(getattr(pm, "front_edge", "bottom") or "bottom")
    back_capture_tag = str(getattr(pm, "back_capture_tag", "") or "")
    t_mm = float(getattr(pm, "stock_thickness", 0.0) or stock_thickness or 18.0)

    side_hand_norm = str(side_hand or "").strip().lower()
    if side_hand_norm not in ("left", "right"):
        side_hand_norm = ""
    only_face_norm = str(only_face_side or "").strip().lower()

    face_rows = [r for r in rows if getattr(r, "kind", "") == "face"]
    if canonical == "side" and side_hand_norm == "right":
        face_rows = [
            r for r in face_rows
            if "left side only" not in str(getattr(r, "label", "")).lower()
        ]
    elif canonical == "side" and side_hand_norm == "left":
        face_rows = [
            r for r in face_rows
            if "right side only" not in str(getattr(r, "label", "")).lower()
        ]
    if only_face_norm:
        face_rows = [
            r for r in face_rows
            if str(getattr(r, "face_side", "") or "").strip().lower() == only_face_norm
        ]

    end_rows = [r for r in rows if getattr(r, "kind", "") in ("edge", "miter")]
    mid_rows = [
        r for r in face_rows
        if getattr(r, "batten_offset", None) is not None
        and getattr(r, "batten_side", "") != "end"
    ]
    end_flush_rows = [
        r for r in face_rows
        if getattr(r, "batten_side", "") == "end"
    ]

    def _end_row_spacer_mm(r) -> float:
        rb = getattr(r, "batten_offset", None)
        if rb is None:
            return 0.0
        rl = getattr(r, "layout_line", None)
        ll_v = float(rl) if rl is not None else 0.0
        diff = abs(float(rb) - ll_v)
        return diff if diff > 0.05 else 0.0

    has_thin_end_spacer = any(_end_row_spacer_mm(r) > 0.05 for r in end_flush_rows)

    # Map panel dimensions to workbench slab: X = left->right (length/height), Y = front->back (depth)
    is_vertical_panel = front_edge == "left"
    if is_vertical_panel:
        L = max(draw_h, 60.0)   # height along X
        D = max(draw_w, 60.0)   # depth along Y (0 = FRONT, D = BACK)
    else:
        L = max(draw_w, 60.0)   # length along X
        D = max(draw_h, 60.0)   # depth along Y (0 = FRONT, D = BACK)

    # Right-handed rigid-body bench orientation keeping FRONT facing viewer (y=0):
    # - bottom (TOP FACE UP)               -> flip_x=False (CABINET LEFT 0 on bench-LEFT)
    # - top    (UNDERSIDE UP, 180° around Y)-> flip_x=True  (CABINET LEFT 0 on bench-RIGHT)
    # - side   (right, INNER UP)           -> flip_x=False (BOTTOM 0 on bench-LEFT)
    # - side   (left,  INNER UP)           -> flip_x=True  (BOTTOM 0 on bench-RIGHT)
    # - column_divider (LEFT FACE UP)      -> flip_x=False (BOTTOM 0 on bench-LEFT)
    # - column_divider (RIGHT FACE UP)     -> flip_x=True  (BOTTOM 0 on bench-RIGHT)
    face_sides = {
        str(getattr(r, "face_side", "") or "").lower().strip()
        for r in face_rows
    } - {""}
    flip_x = False
    has_opposite_face_rows = False
    primary_face_side = ""

    if not is_vertical_panel and canonical == "top" and paired_panel is None:
        flip_x = True
    elif is_vertical_panel and canonical == "side":
        if side_hand_norm == "left":
            flip_x = True
        elif side_hand_norm == "right":
            flip_x = False
    elif is_vertical_panel and canonical == "column_divider":
        if only_face_norm == "right face":
            flip_x = True
            primary_face_side = "right face"
        elif only_face_norm == "left face":
            flip_x = False
            primary_face_side = "left face"
        elif face_sides == {"right face"}:
            flip_x = True
            primary_face_side = "right face"
        elif face_sides == {"left face"}:
            flip_x = False
            primary_face_side = "left face"
        elif "right face" in face_sides and "left face" in face_sides:
            flip_x = False
            primary_face_side = "left face"
            has_opposite_face_rows = True

    def _coord_to_x(v: float) -> float:
        return (L - v) if flip_x else v

    def _is_opp_row(r) -> bool:
        if not (has_opposite_face_rows and primary_face_side):
            return False
        r_fs = str(getattr(r, "face_side", "") or "").lower().strip()
        return bool(r_fs and r_fs != primary_face_side)

    datum_x = L if flip_x else 0.0

    # Gently emphasize thickness ONLY so the slab reads unmistakably as 3D plywood
    # while keeping L x D strictly true-proportion via one uniform orthographic scale.
    t_vis = max(t_mm, min(32.0, max(L, D) * 0.028))
    batten_w = max(24.0, min(42.0, L * 0.042))
    batten_h = max(18.0, min(28.0, t_vis * 0.92))
    arrow_h = max(36.0, min(64.0, max(L, D) * 0.070))

    mid_sorted = sorted(
        mid_rows,
        key=lambda r: float(getattr(r, "batten_offset", getattr(r, "offset", 0.0))),
    )
    dim_rows = [r for r in mid_sorted if not _is_opp_row(r)]
    opp_mid_rows = [r for r in mid_sorted if _is_opp_row(r)]
    n_tiers = len(dim_rows)

    has_side_only_tags = (
        canonical == "side"
        and not side_hand_norm
        and any(
            "left side only" in str(getattr(r, "label", "")).lower()
            or "right side only" in str(getattr(r, "label", "")).lower()
            for r in mid_rows
        )
    )

    # Calibrate logical canvas width to PDF print target so font scaling stays ~1:1 (zero clamping bloat!)
    wide_card = (
        paired_panel is not None
        or (L / D) >= 1.55
        or len(dim_rows) >= 2
        or has_thin_end_spacer
        or has_opposite_face_rows
        or has_side_only_tags
    )
    canvas_w = 500.0 if wide_card else 276.0

    cam = _OrthoCamera(azimuth_deg=20.0, elevation_deg=34.0)

    # Frame ONLY the 3D slab + battens + downward plunge arrows; horizontal
    # dimension tiers live in their own clean band strictly BELOW the 3D slab!
    fit_pts: list[Vec3] = [
        (0.0, 0.0, 0.0), (L, 0.0, 0.0), (L, D, 0.0), (0.0, D, 0.0),
        (0.0, 0.0, t_vis + arrow_h), (L, D, t_vis + arrow_h + 16.0),
    ]
    if mid_sorted:
        fit_pts.append((0.0, -D * 0.04, 0.0))
        fit_pts.append((L, D + 22.0, t_vis + batten_h + 12.0))

    pad_left = 68.0 if wide_card else 60.0   # spacious margin for front-to-back ruler ticks
    pad_right = 20.0 if wide_card else 14.0
    header_h = 37.0
    footer_h = 24.0
    pad_top_extra = 30.0 if (has_opposite_face_rows or has_side_only_tags or has_thin_end_spacer) else 20.0

    # Dedicated horizontal dimension band below the lowest front corner of the 3D slab
    tier_step_px = 21.5
    opp_note_h = 15.0 if opp_mid_rows else 0.0
    if n_tiers == 0:
        dim_band_h = 24.0 + opp_note_h
    elif wide_card:
        dim_band_h = 16.0 + n_tiers * tier_step_px + opp_note_h
    else:
        # Compact card: arrow row + centered pill row cleanly beneath arrow (zero stray stubs!)
        dim_band_h = 14.0 + n_tiers * 28.0 + 6.0 + opp_note_h

    uv_all = [cam.project(p) for p in fit_pts]
    u_min = min(p[0] for p in uv_all)
    u_max = max(p[0] for p in uv_all)
    v_min = min(p[1] for p in uv_all)
    v_max = max(p[1] for p in uv_all)
    span_u = max(u_max - u_min, 1.0)
    span_v = max(v_max - v_min, 1.0)

    avail_w = canvas_w - pad_left - pad_right
    natural_scale = avail_w / span_u
    natural_geom_h = span_v * natural_scale
    max_geom_h = 228.0 if wide_card else 172.0
    min_geom_h = 122.0 if wide_card else 112.0
    geom_h = max(min_geom_h, min(max_geom_h, natural_geom_h))
    canvas_h = round(header_h + pad_top_extra + geom_h + dim_band_h + footer_h, 1)

    # Strictly uniform orthographic transform (ONE scalar scale for both U and V!)
    scale = min(avail_w / span_u, geom_h / span_v)
    cx_box = pad_left + avail_w * 0.5
    cy_box = header_h + pad_top_extra + geom_h * 0.5
    cu = 0.5 * (u_min + u_max)
    cv = 0.5 * (v_min + v_max)

    def to_canvas(p: Vec3) -> Pt2:
        u, v = cam.project(p)
        return (cx_box + (u - cu) * scale, cy_box - (v - cv) * scale)

    prims: list[Any] = []
    # Card border & crisp header band
    prims.append(RectPrim(
        0.5, 0.5, canvas_w - 1.0, canvas_h - 1.0,
        fill="#ffffff", stroke="#cbd5e1", stroke_width=0.85, rx=4.0,
    ))
    prims.append(RectPrim(
        0.5, 0.5, canvas_w - 1.0, header_h - 3.5,
        fill="#f8fafc", stroke="none", stroke_width=0.0, rx=3.5,
    ))
    prims.append(LinePrim(0.5, header_h - 3.0, canvas_w - 0.5, header_h - 3.0,
                          stroke="#cbd5e1", stroke_width=0.75))

    # Build clean card title, subtitle, and handedness badge
    if paired_panel is not None:
        p2_id = str(getattr(paired_panel, "part_id", "") or "")
        p2_name = str(getattr(paired_panel, "panel", "top"))
        p1_lbl = f"{panel_name.title()} ({part_id})" if part_id else panel_name.title()
        p2_lbl = f"{p2_name.title()} ({p2_id})" if p2_id else p2_name.title()
        card_title = f"{p1_lbl} + {p2_lbl}"
        if bench_face_label:
            sub_txt = f"{bench_face_label}  |  {_fmt_mm(L)} x {_fmt_mm(D)} x {_fmt_mm(t_mm)} mm"
        else:
            sub_txt = f"Bottom: TOP FACE UP · Top: UNDERSIDE UP  |  {_fmt_mm(L)} x {_fmt_mm(D)} x {_fmt_mm(t_mm)} mm"
        badge_txt = "PAIRED x2"
        badge_bg, badge_bd, badge_fg = "#eef2ff", "#3730a3", "#312e81"
    else:
        clean_name = panel_name[:1].upper() + panel_name[1:] if panel_name else "Panel"
        if canonical == "side" and side_hand_norm in ("left", "right"):
            hand_title = "Left side" if side_hand_norm == "left" else "Right side"
            if panel_name.lower().startswith("side"):
                clean_name = hand_title
            else:
                clean_name = f"{clean_name} ({hand_title})"
        elif not wide_card and len(clean_name) > 22:
            clean_name = clean_name.replace(" (make 2, mirror-image)", " (x2, L&R)")
        card_title = f"{clean_name} ({part_id})" if part_id else clean_name
        if mirror_pair:
            card_title += " [MIRROR]"
        dims_str = f"{_fmt_mm(L)} x {_fmt_mm(D)} x {_fmt_mm(t_mm)} mm"
        if is_vertical_panel and canonical == "column_divider":
            if only_face_norm == "right face":
                badge_txt = "RIGHT FACE UP"
                badge_bg, badge_bd, badge_fg = "#fef3c7", "#b45309", "#92400e"
            elif only_face_norm == "left face":
                badge_txt = "LEFT FACE UP"
                badge_bg, badge_bd, badge_fg = "#e0f2fe", "#0369a1", "#075985"
            elif flip_x:
                badge_txt = "RIGHT FACE UP"
                badge_bg, badge_bd, badge_fg = "#fef3c7", "#b45309", "#92400e"
            elif primary_face_side == "left face":
                badge_txt = "FLIP: LEFT UP"
                badge_bg, badge_bd, badge_fg = "#e0f2fe", "#0369a1", "#075985"
            else:
                badge_txt = "FACE UP"
                badge_bg, badge_bd, badge_fg = "#f1f5f9", "#334155", "#1e293b"
        elif is_vertical_panel and canonical == "side" and side_hand_norm == "left":
            badge_txt = "LEFT SIDE · INNER UP"
            badge_bg, badge_bd, badge_fg = "#fef3c7", "#b45309", "#92400e"
        elif is_vertical_panel and canonical == "side" and side_hand_norm == "right":
            badge_txt = "RIGHT SIDE · INNER UP"
            badge_bg, badge_bd, badge_fg = "#e0f2fe", "#0369a1", "#075985"
        elif is_vertical_panel:
            badge_txt = "INNER FACE UP"
            badge_bg, badge_bd, badge_fg = "#f1f5f9", "#334155", "#1e293b"
        elif canonical == "top":
            badge_txt = "UNDERSIDE UP (FLIPPED)"
            badge_bg, badge_bd, badge_fg = "#eef2ff", "#3730a3", "#312e81"
        else:
            badge_txt = "TOP FACE UP"
            badge_bg, badge_bd, badge_fg = "#f0fdf4", "#15803d", "#166534"

        if not wide_card:
            # Compact 2-up cards: top-right badge already states the bench orientation;
            # keep subtitle to dims_str so it never collides with the badge pill.
            sub_txt = dims_str
        elif bench_face_label:
            if bench_face_label.strip().lower() == badge_txt.strip().lower():
                sub_txt = dims_str
            else:
                sub_txt = f"{bench_face_label} | {dims_str}"
        elif canonical == "top" and flip_x:
            sub_txt = f"UNDERSIDE UP · Cabinet-LEFT on bench-RIGHT | {dims_str}"
        elif canonical == "side" and side_hand_norm:
            hand_sub = "LEFT SIDE · BOTTOM on RIGHT" if side_hand_norm == "left" else "RIGHT SIDE · BOTTOM on LEFT"
            sub_txt = f"{hand_sub} | {dims_str}"
        elif canonical == "column_divider" and only_face_norm:
            sub_txt = f"{only_face_norm.upper()} UP | {dims_str}"
        else:
            sub_txt = dims_str

    # Top-right orientation badge pill (generously padded so bold Helvetica never kisses border)
    bw = max(32.0, len(badge_txt) * 9.0 * 0.62 + 12.0)
    bh = 15.0
    bx = canvas_w - 7.0 - bw
    by = 6.0
    # Final guard: if subtitle would still reach under the badge pill, fall back to dims only
    if paired_panel is None and (9.0 + len(sub_txt) * 4.9 > bx - 6.0):
        sub_txt = f"{_fmt_mm(L)} x {_fmt_mm(D)} x {_fmt_mm(t_mm)} mm"

    prims.append(TextPrim(
        x=9.0, y=14.0, text=card_title,
        font_size=9.8 if wide_card else 9.3, color="#1f2933", anchor="start", bold=True,
    ))
    prims.append(TextPrim(
        x=9.0, y=26.8, text=sub_txt,
        font_size=9.0, color="#475569", anchor="start", bold=False,
    ))
    prims.append(RectPrim(
        bx, by, bw, bh,
        fill=badge_bg, stroke=badge_bd, stroke_width=1.0, rx=3.5,
    ))
    prims.append(TextPrim(
        x=bx + bw * 0.5, y=by + bh * 0.5 + 3.1, text=badge_txt,
        font_size=9.0, color=badge_fg, anchor="middle", bold=True,
    ))

    # ── 1. Workbench drop shadow ──────────────────────────────────────────
    shadow_pts = tuple(
        (to_canvas(v)[0] + 3.5, to_canvas(v)[1] + 4.5)
        for v in ((0.0, 0.0, 0.0), (L, 0.0, 0.0), (L, D, 0.0), (0.0, D, 0.0))
    )
    prims.append(PolyPrim(points=shadow_pts, fill="#e2e8f0", stroke="none", stroke_width=0.0))

    # ── 2. Main 3D plywood panel slab ─────────────────────────────────────
    slab_bb = AABB(0.0, 0.0, 0.0, L, D, t_vis)
    slab_solid = _Solid3D(
        panel_id="slab", label=card_title,
        verts=_box_verts(slab_bb), sort_bbox=slab_bb, style="active",
    )
    slab_prims, _ = _project_solid_to_prims(slab_solid, cam, to_canvas)
    prims.extend(slab_prims)

    # Subtle ply lines on visible -X end grain
    _draw_ply_end_grain(prims, 0.0, 0.0, D, t_vis, to_canvas, n_plies=2)

    # Bold FRONT edge highlight along top-front edge (y = 0)
    fe0 = to_canvas((0.0, 0.0, t_vis))
    fe1 = to_canvas((L, 0.0, t_vis))
    prims.append(LinePrim(fe0[0], fe0[1], fe1[0], fe1[1], stroke=_FRONT_BAND_COLOR, stroke_width=2.6))

    # ── 3. Rear rabbet / dado / half-lap cutaway along BACK edge (y = D) ──
    rabbet_gy0: Optional[float] = None
    if back_capture_tag:
        tag_low = back_capture_tag.lower()
        groove_vis = max(16.0, min(30.0, D * 0.062))
        setback_vis = max(18.0, min(28.0, D * 0.052)) if "dado" in tag_low else 0.0
        gy0 = max(D * 0.5, D - setback_vis - groove_vis)
        gy1 = D - setback_vis
        rabbet_gy0 = gy0
        gx0 = 0.0
        gx1 = L
        if canonical == "side" and back_capture_stop_margin > 0.0:
            stop_inset = min(float(back_capture_stop_margin), L * 0.25)
            gx0 = stop_inset
            gx1 = L - stop_inset
        g_poly = (
            to_canvas((gx0, gy0, t_vis)),
            to_canvas((gx1, gy0, t_vis)),
            to_canvas((gx1, gy1, t_vis)),
            to_canvas((gx0, gy1, t_vis)),
        )
        prims.append(PolyPrim(
            points=g_poly, fill="#dfd2b5", stroke="#7c6340", stroke_width=1.0,
        ))
        span_g = max(gx1 - gx0, 1.0)
        n_hatch = max(6, min(18, int(span_g / 72.0)))
        for k in range(1, n_hatch):
            hx = gx0 + span_g * k / n_hatch
            hp0 = to_canvas((hx, gy0, t_vis))
            hp1 = to_canvas((min(gx1, hx + groove_vis * 0.85), gy1, t_vis))
            prims.append(LinePrim(hp0[0], hp0[1], hp1[0], hp1[1], stroke="#9a7d52", stroke_width=0.6))

    # ── 4. Pass 1 End-Grain / Miter Markers on visible -X end ─────────────
    is_miter_end = any(getattr(r, "kind", "") == "miter" for r in end_rows)
    if end_rows:
        end_col = _MITER_MORTISE_COLOR if is_miter_end else _EDGE_MORTISE_COLOR
        end_pos = tuple(getattr(end_rows[0], "positions", ()) or ())
        if is_miter_end:
            # Crisp purple accent along the beveled -X end edge so miter ends read unmistakably
            me0 = to_canvas((0.0, 0.0, t_vis))
            me1 = to_canvas((0.0, D, t_vis))
            prims.append(LinePrim(me0[0], me0[1], me1[0], me1[1], stroke=end_col, stroke_width=2.2))
        u_end: Vec3 = (0.0, 1.0, 0.0)
        v_end: Vec3 = (0.0, 0.0, 1.0)
        for idx, pos in enumerate(end_pos):
            oval = _iso_oval_poly(
                (0.0, float(pos), t_vis * 0.5), u_end, v_end,
                max(11.0, D * 0.028), max(4.4, t_vis * 0.25), to_canvas, n=12,
            )
            prims.append(PolyPrim(
                points=oval,
                fill=end_col if idx == 0 else "#ffffff",
                stroke=end_col, stroke_width=1.25,
            ))

    # ── 5. End-Flush Face Rows (side panel bottom & top; thin-stock spacer aware) ─
    left_end_info: Optional[tuple[float, float]] = None   # (slot_mm, spacer_mm)
    right_end_info: Optional[tuple[float, float]] = None
    for r in end_flush_rows:
        r_off = float(getattr(r, "offset", 10.0))
        r_sp = _end_row_spacer_mm(r)
        r_pos = tuple(float(p) for p in (getattr(r, "positions", ()) or ()))
        near_zero = r_off < L * 0.5
        x_slot = _coord_to_x(r_off)
        if x_slot < L * 0.5:
            left_end_info = (r_off, r_sp)
        else:
            right_end_info = (r_off, r_sp)
        x_f0 = _coord_to_x(0.0) if near_zero else _coord_to_x(L - t_mm)
        x_f1 = _coord_to_x(t_mm) if near_zero else _coord_to_x(L)
        fx0, fx1 = min(x_f0, x_f1), max(x_f0, x_f1)
        span_end = min(D, (max(r_pos) + 24.0) if r_pos else D)

        # Subtle dashed mating-panel footprint
        fp_poly = (
            to_canvas((fx0, 0.0, t_vis)),
            to_canvas((fx1, 0.0, t_vis)),
            to_canvas((fx1, span_end, t_vis)),
            to_canvas((fx0, span_end, t_vis)),
        )
        prims.append(PolyPrim(
            points=fp_poly, fill="#fdecea", stroke=_FACE_MORTISE_COLOR,
            stroke_width=0.75, dash=(3.0, 2.5),
        ))
        # Red mortise ovals + downward plunge arrows
        for idx, yp in enumerate(r_pos):
            is_tight = idx == 0
            ctr = (x_slot, yp, t_vis)
            if is_tight:
                ring = _iso_oval_poly(
                    ctr, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                    max(4.5, L * 0.009), max(9.5, D * 0.025), to_canvas,
                )
                prims.append(PolyPrim(
                    points=ring, fill="none", stroke=_FACE_MORTISE_COLOR, stroke_width=0.95,
                ))
            oval = _iso_oval_poly(
                ctr, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                max(3.2, L * 0.006), max(6.8, D * 0.017), to_canvas,
            )
            prims.append(PolyPrim(
                points=oval,
                fill=_FACE_MORTISE_COLOR if is_tight else "#ffffff",
                stroke=_FACE_MORTISE_COLOR, stroke_width=1.25,
            ))
            if len(r_pos) <= 4 or idx in (0, len(r_pos) // 2, len(r_pos) - 1):
                a_top = to_canvas((x_slot, yp, t_vis + arrow_h * 0.80))
                a_bot = to_canvas((x_slot, yp, t_vis + 2.5))
                prims.append(ArrowPrim(
                    a_top[0], a_top[1], a_bot[0], a_bot[1],
                    color=_FACE_MORTISE_COLOR, stroke_width=1.45, head_size=4.5,
                ))

    # ── 6. Unified Datum & Opposite End Labels (Zero Collisions!) ─────────
    if is_vertical_panel:
        zero_lbl = "BOTTOM (0)"
        far_lbl = "TOP END"
    elif canonical == "top" and flip_x:
        zero_lbl = "CABINET LEFT (0)"
        far_lbl = "CABINET RIGHT"
    else:
        zero_lbl = "LEFT END (0)"
        far_lbl = "RIGHT END"

    left_end_lbl = far_lbl if flip_x else zero_lbl
    right_end_lbl = zero_lbl if flip_x else far_lbl

    has_near_left_batten = any(
        _coord_to_x(float(getattr(r, "batten_offset", getattr(r, "offset", 0.0)))) < L * 0.55
        for r in dim_rows
    )
    has_near_right_batten = any(
        _coord_to_x(float(getattr(r, "batten_offset", getattr(r, "offset", 0.0)))) > L * 0.45
        for r in dim_rows
    )

    if left_end_info is not None:
        l_off, l_sp = left_end_info
        if l_sp > 0.05:
            left_end_lbl = f"{left_end_lbl} · spacer {_fmt_mm(l_sp)} mm PAST end · slot {_fmt_mm(l_off)}"
        elif not wide_card and has_near_left_batten:
            left_end_lbl = (
                f"BTM (0) · {_fmt_mm(l_off)}"
                if (is_vertical_panel and not flip_x)
                else f"TOP · {_fmt_mm(l_off)}" if is_vertical_panel
                else f"0 · {_fmt_mm(l_off)}"
            )
        else:
            left_end_lbl = f"{left_end_lbl} · flush {_fmt_mm(l_off)}"

    if right_end_info is not None:
        r_off, r_sp = right_end_info
        if r_sp > 0.05:
            right_end_lbl = f"{right_end_lbl} · spacer {_fmt_mm(r_sp)} mm PAST end · slot {_fmt_mm(r_off)}"
        elif not wide_card and has_near_right_batten:
            right_end_lbl = (
                f"BTM (0) · {_fmt_mm(r_off)}"
                if (is_vertical_panel and flip_x)
                else f"TOP · {_fmt_mm(r_off)}" if is_vertical_panel
                else f"{right_end_lbl} · {_fmt_mm(r_off)}"
            )
        else:
            right_end_lbl = f"{right_end_lbl} · flush {_fmt_mm(r_off)}"

    p_end_l = to_canvas((0.0, D, t_vis))
    p_end_r = to_canvas((L, D, t_vis))
    # Clear headroom cleanly above the rear-left and rear-right wood corners.
    end_l_x = (
        10.0 if (left_end_info is not None and (has_near_left_batten or left_end_info[1] > 0.05))
        else max(8.0, p_end_l[0] - 4.0)
    )
    end_l_y = p_end_l[1] - (13.0 if left_end_info is None else 18.0)
    # Because the rear wood edge rises up-and-right in isometric view, ensure the
    # right end of left_end_lbl clears the sloping rear edge cleanly.
    if p_end_r[0] > p_end_l[0] + 1.0:
        lbl_r_x = end_l_x + len(left_end_lbl) * 5.2
        t_edge = max(0.0, min(1.0, (lbl_r_x - p_end_l[0]) / (p_end_r[0] - p_end_l[0])))
        edge_y_at_lbl_r = p_end_l[1] + t_edge * (p_end_r[1] - p_end_l[1])
        end_l_y = min(end_l_y, edge_y_at_lbl_r - 7.5)
    end_l_y = max(header_h + 11.0, end_l_y)

    end_r_x = (
        canvas_w - 10.0 if (right_end_info is not None and (has_near_right_batten or right_end_info[1] > 0.05))
        else min(canvas_w - 8.0, p_end_r[0] + 4.0)
    )
    end_r_y = max(header_h + 11.0, p_end_r[1] - (13.0 if right_end_info is None else 18.0))

    # Prevent horizontal collision between wide left & right end labels (e.g. dual thin-stock spacers)
    end_l_box = (end_l_x - 2.0, end_l_y - 10.0, end_l_x + len(left_end_lbl) * 5.5 + 4.0, end_l_y + 3.0)
    end_r_box = (end_r_x - len(right_end_lbl) * 5.5 - 4.0, end_r_y - 10.0, end_r_x + 2.0, end_r_y + 3.0)
    if _rects_overlap(end_l_box, end_r_box, pad=4.0):
        end_r_y = max(header_h + 11.0, end_l_y - 11.5)
        if abs(end_r_y - end_l_y) < 10.0:
            end_l_y = end_r_y + 11.5
        end_l_box = (end_l_x - 2.0, end_l_y - 10.0, end_l_x + len(left_end_lbl) * 5.5 + 4.0, end_l_y + 3.0)
        end_r_box = (end_r_x - len(right_end_lbl) * 5.5 - 4.0, end_r_y - 10.0, end_r_x + 2.0, end_r_y + 3.0)

    prims.append(TextPrim(
        x=end_l_x, y=end_l_y,
        text=left_end_lbl,
        font_size=9.0,
        color=_FACE_MORTISE_COLOR if (not flip_x or left_end_info is not None) else "#475569",
        anchor="start", bold=(not flip_x or left_end_info is not None),
    ))
    prims.append(TextPrim(
        x=end_r_x, y=end_r_y,
        text=right_end_lbl,
        font_size=9.0,
        color=_FACE_MORTISE_COLOR if (flip_x or right_end_info is not None) else "#475569",
        anchor="end", bold=(flip_x or right_end_info is not None),
    ))

    # Track placed top/rear label boxes so row tags & BACK: rabbet/dado NEVER collide
    rear_label_boxes: list[tuple[float, float, float, float]] = [end_l_box, end_r_box]

    def _leader_hits_boxes(p1: Pt2, p2: Pt2, boxes: Sequence[tuple[float, float, float, float]]) -> bool:
        for k in range(1, 7):
            t = k / 7.0
            px = p1[0] + (p2[0] - p1[0]) * t
            py = p1[1] + (p2[1] - p1[1]) * t
            for b in boxes:
                if b[0] - 1.5 <= px <= b[2] + 1.5 and b[1] - 1.5 <= py <= b[3] + 1.5:
                    return True
        return False

    def _place_rear_tag(
        anchor_x: float,
        anchor_y: float,
        text: str,
        font_size: float,
        leader_target: Optional[Pt2] = None,
    ) -> tuple[float, float, bool]:
        tw = len(text) * font_size * 0.58 + 6.0
        min_x = 8.0 + tw * 0.5
        max_x = max(min_x, canvas_w - 8.0 - tw * 0.5)
        base_x = min(max(anchor_x, min_x), max_x)
        base_y = max(header_h + 10.5, anchor_y)
        tgt = leader_target if leader_target is not None else (anchor_x, anchor_y)
        # Try clean upward & horizontal nudges, rejecting any placement whose leader line
        # cuts across an existing label box (e.g. Div 1 leader crossing CABINET LEFT (0)).
        offsets = [
            (0.0, 0.0),
            (0.0, -14.5),
            (-24.0, 0.0),
            (24.0, 0.0),
            (-24.0, -14.5),
            (24.0, -14.5),
            (0.0, -29.0),
            (-44.0, 0.0),
            (44.0, 0.0),
            (-44.0, -14.5),
            (44.0, -14.5),
            (-24.0, -29.0),
            (24.0, -29.0),
            (0.0, -43.5),
            (-68.0, -14.5),
            (68.0, -14.5),
            (0.0, 14.5),
            (-28.0, 14.5),
            (28.0, 14.5),
        ]
        # Pass 1: zero box overlap AND leader line clear of all existing label boxes
        for pass_check_leader in (True, False):
            for idx_o, (dx, dy) in enumerate(offsets):
                cx = min(max(base_x + dx, min_x), max_x)
                cy = base_y + dy
                if cy < header_h + 10.0:
                    continue
                box = (cx - tw * 0.5, cy - 9.5, cx + tw * 0.5, cy + 2.5)
                if any(_rects_overlap(box, rb, pad=2.0) for rb in rear_label_boxes):
                    continue
                moved = idx_o > 0 and math.hypot(cx - anchor_x, cy - anchor_y) > 10.0
                if pass_check_leader and moved and _leader_hits_boxes((cx, cy + 2.0), tgt, rear_label_boxes):
                    continue
                rear_label_boxes.append(box)
                return cx, cy, moved
        box = (base_x - tw * 0.5, base_y - 9.5, base_x + tw * 0.5, base_y + 2.5)
        rear_label_boxes.append(box)
        return base_x, base_y, False

    # ── 7. Mid-Panel Face Rows (3D Clamped Batten + Footprint + Downward Arrows) ─
    mid_draw_order = sorted(
        mid_sorted,
        key=lambda r: (
            _coord_to_x(float(getattr(r, "batten_offset", getattr(r, "offset", 0.0)))),
            1 if _is_opp_row(r) else 0,
        ),
        reverse=True,
    )
    batten_overhang = max(12.0, D * 0.032)
    include_side_only_tag = not bool(side_hand_norm)
    pending_opp_tags: list[tuple[float, float, float, float, str]] = []
    batten_rear_boxes: list[tuple[float, float, float, float]] = []

    for r in mid_draw_order:
        r_off = float(getattr(r, "offset", 0.0))
        r_ll = float(getattr(r, "layout_line", r_off - ref_offset_mm))
        r_bat = float(getattr(r, "batten_offset", r_ll))
        r_pos = tuple(float(p) for p in (getattr(r, "positions", ()) or ()))
        r_fside = str(getattr(r, "face_side", "") or "").lower().strip()
        is_opp_face = _is_opp_row(r)

        x_ll = _coord_to_x(r_ll)
        x_bat = _coord_to_x(r_bat)
        x_slot = _coord_to_x(r_off)
        x_dir_slot = 1.0 if x_slot >= x_bat else -1.0

        span_row = min(D, (max(r_pos) + 24.0) if r_pos else D)

        # Standing divider/shelf dashed footprint on the slot side of layout line
        fx0 = x_ll
        fx1 = x_ll + x_dir_slot * t_mm
        fp_lo, fp_hi = min(fx0, fx1), max(fx0, fx1)
        fp_poly = (
            to_canvas((fp_lo, 0.0, t_vis)),
            to_canvas((fp_hi, 0.0, t_vis)),
            to_canvas((fp_hi, span_row, t_vis)),
            to_canvas((fp_lo, span_row, t_vis)),
        )
        prims.append(PolyPrim(
            points=fp_poly,
            fill="#fef3c7" if is_opp_face else "#fdecea",
            stroke="#b45309" if is_opp_face else _FACE_MORTISE_COLOR,
            stroke_width=0.85, dash=(3.5, 2.5),
        ))

        # Crisp red layout line struck across the panel face
        l0 = to_canvas((x_ll, -batten_overhang * 0.6, t_vis))
        l1 = to_canvas((x_ll, D + batten_overhang * 0.6, t_vis))
        prims.append(LinePrim(
            l0[0], l0[1], l1[0], l1[1],
            stroke="#b45309" if is_opp_face else _FACE_MORTISE_COLOR,
            stroke_width=1.25, dash=(4.0, 2.5) if is_opp_face else (),
        ))

        if not is_opp_face:
            if x_dir_slot > 0:
                bx0, bx1 = x_bat - batten_w, x_bat
            else:
                bx0, bx1 = x_bat, x_bat + batten_w
            bat_bb = AABB(bx0, -batten_overhang, t_vis, bx1, D + batten_overhang, t_vis + batten_h)
            bat_solid = _Solid3D(
                panel_id=f"batten_{r_bat:.1f}", label="Batten",
                verts=_box_verts(bat_bb), sort_bbox=bat_bb, style="batten",
            )

            def _draw_row_ovals() -> None:
                for idx, yp in enumerate(r_pos):
                    is_tight = idx == 0
                    ctr = (x_slot, yp, t_vis)
                    if is_tight:
                        ring = _iso_oval_poly(
                            ctr, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                            max(4.5, L * 0.008), max(9.5, D * 0.024), to_canvas,
                        )
                        prims.append(PolyPrim(
                            points=ring, fill="none", stroke=_FACE_MORTISE_COLOR, stroke_width=0.95,
                        ))
                    oval = _iso_oval_poly(
                        ctr, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                        max(3.2, L * 0.0055), max(6.8, D * 0.017), to_canvas,
                    )
                    prims.append(PolyPrim(
                        points=oval,
                        fill=_FACE_MORTISE_COLOR if is_tight else "#ffffff",
                        stroke=_FACE_MORTISE_COLOR, stroke_width=1.25,
                    ))

            # Exact painter order: view_dir.x < 0 -> smaller X is closer to viewer
            if x_dir_slot > 0:
                _draw_row_ovals()
                b_prims, _ = _project_solid_to_prims(bat_solid, cam, to_canvas)
                prims.extend(b_prims)
            else:
                b_prims, _ = _project_solid_to_prims(bat_solid, cam, to_canvas)
                prims.extend(b_prims)
                _draw_row_ovals()

            # Track tight piecewise screen boxes along the full slanted 3D batten so
            # BACK: rabbet/dado avoids the grey batten accurately without blocking open wood bays.
            n_slices = 5
            y_lo_b = -batten_overhang
            y_hi_b = D + batten_overhang
            for s_idx in range(n_slices):
                sy0 = y_lo_b + (y_hi_b - y_lo_b) * (s_idx / n_slices)
                sy1 = y_lo_b + (y_hi_b - y_lo_b) * ((s_idx + 1) / n_slices)
                br_pts = [
                    to_canvas((px, py, pz))
                    for px in (bx0, bx1)
                    for py in (sy0, sy1)
                    for pz in (t_vis, t_vis + batten_h)
                ]
                batten_rear_boxes.append((
                    min(p[0] for p in br_pts), min(p[1] for p in br_pts),
                    max(p[0] for p in br_pts), max(p[1] for p in br_pts),
                ))

            # Crisp red downward plunge arrows above the face slots
            rear_arrow_top_y = canvas_h
            for idx, yp in enumerate(r_pos):
                a_top = to_canvas((x_slot, yp, t_vis + arrow_h))
                a_bot = to_canvas((x_slot, yp, t_vis + 2.5))
                rear_arrow_top_y = min(rear_arrow_top_y, a_top[1])
                prims.append(ArrowPrim(
                    a_top[0], a_top[1], a_bot[0], a_bot[1],
                    color=_FACE_MORTISE_COLOR, stroke_width=1.5, head_size=4.6,
                ))

            # Clean row tag positioned cleanly ABOVE the rear overhang & rear arrow tip (collision-free!)
            tag = _short_mortise_row_tag(
                str(getattr(r, "label", "")),
                include_side_only=include_side_only_tag,
            )
            if tag:
                tag_pt = to_canvas((0.5 * (bx0 + bx1), D + batten_overhang + 4.0, t_vis + batten_h))
                pref_y = min(tag_pt[1] - 5.0, rear_arrow_top_y - 5.0)
                tag_x, tag_y, moved = _place_rear_tag(tag_pt[0], pref_y, tag, 9.1, leader_target=tag_pt)
                if moved:
                    prims.append(LinePrim(
                        tag_x, tag_y + 2.0, tag_pt[0], tag_pt[1],
                        stroke="#64748b", stroke_width=0.65,
                    ))
                prims.append(TextPrim(
                    x=tag_x, y=tag_y, text=tag,
                    font_size=9.1, color="#1e293b", anchor="middle", bold=True,
                ))
        else:
            tag = _short_mortise_row_tag(
                str(getattr(r, "label", "")),
                include_side_only=include_side_only_tag,
            )
            tag_pt = to_canvas((x_ll, D + batten_overhang + 4.0, t_vis + batten_h))
            line_end = to_canvas((x_ll, D, t_vis))
            opp_txt = f"{tag} (FLIP: {r_fside})"
            pending_opp_tags.append((tag_pt[0], tag_pt[1] - 12.0, line_end[0], line_end[1], opp_txt))

    for ax, ay, lx, ly, opp_txt in pending_opp_tags:
        tag_x, tag_y, moved = _place_rear_tag(ax, ay, opp_txt, 9.0)
        if moved or abs(tag_y - ly) > 12.0:
            prims.append(LinePrim(
                tag_x, tag_y + 2.5, lx, ly,
                stroke="#b45309", stroke_width=0.65, dash=(2.0, 2.0),
            ))
        prims.append(TextPrim(
            x=tag_x, y=tag_y, text=opp_txt,
            font_size=9.0, color="#b45309", anchor="middle", bold=True,
        ))

    # ── 7b. Collision-Free BACK: rabbet / dado Label Placement ────────────
    if back_capture_tag and rabbet_gy0 is not None:
        bk_txt = f"BACK: {back_capture_tag}"
        bk_w = len(bk_txt) * 5.5 + 8.0
        bk_h = 12.0
        # Build candidate points: first in clear gaps above the rear edge, then inside the open rear wood bay
        bat_xs = sorted(
            _coord_to_x(float(getattr(r, "batten_offset", getattr(r, "offset", 0.0))))
            for r in dim_rows
        )
        stops = [L * 0.14] + [bx for bx in bat_xs if L * 0.14 < bx < L * 0.86] + [L * 0.86]
        gap_fracs = sorted(
            ((0.5 * (g0 + g1)) / L for g0, g1 in zip(stops[:-1], stops[1:])),
            key=lambda f: -min(abs(f * L - bx) for bx in bat_xs) if bat_xs else abs(f - 0.55),
        )
        cand_fracs = list(gap_fracs) + [0.58, 0.76, 0.30, 0.68, 0.42, 0.82]

        chosen_bk: Optional[tuple[float, float, Optional[Pt2]]] = None
        bk_avoid_boxes = list(rear_label_boxes) + list(batten_rear_boxes)
        # Pass A: cleanly above the rear edge (zero overlap with end labels / batten tags / grey battens)
        for dy_off in (10.0, 20.0, 29.0):
            for frac in cand_fracs:
                pt_edge = to_canvas((L * frac, D, t_vis))
                cx = min(max(pt_edge[0], 8.0 + bk_w * 0.5), canvas_w - 8.0 - bk_w * 0.5)
                cy = pt_edge[1] - dy_off
                if cy - bk_h * 0.7 < header_h + 2.0:
                    continue
                box = (cx - bk_w * 0.5, cy - 9.5, cx + bk_w * 0.5, cy + 2.5)
                if not any(_rects_overlap(box, rb, pad=2.5) for rb in bk_avoid_boxes):
                    chosen_bk = (cx, cy, None)
                    break
            if chosen_bk is not None:
                break

        # Pass B: inside the open upper-rear wood bay (prefer right bay, well clear of left ruler, edges & battens)
        if chosen_bk is None:
            in_txt = back_capture_tag if not wide_card else bk_txt
            in_w = len(in_txt) * 5.4 + 6.0
            bay_stops = [L * 0.14] + [bx for bx in bat_xs if L * 0.14 < bx < L * 0.86] + [L * 0.86]
            # Prefer wider bays and break ties toward the right bay (away from left ruler ticks!)
            bay_cands = sorted(
                ((0.5 * (g0 + g1), g1 - g0) for g0, g1 in zip(bay_stops[:-1], bay_stops[1:])),
                key=lambda item: (-item[1], -item[0]),
            )
            y_in = max(D * 0.48, rabbet_gy0 - D * 0.22)
            for x_cand, _gap in bay_cands:
                pt_in = to_canvas((x_cand, y_in, t_vis))
                pt_ch = to_canvas((x_cand, 0.5 * (rabbet_gy0 + D), t_vis))
                # Clamp inside the actual wood slab's left/right edges at y_in!
                slab_lx = to_canvas((0.0, y_in, t_vis))[0] + 6.0
                slab_rx = to_canvas((L, y_in, t_vis))[0] - (14.0 if right_end_info is not None else 6.0)
                cx = min(max(pt_in[0], slab_lx + in_w * 0.5), slab_rx - in_w * 0.5)
                cy = pt_in[1] + 4.0
                box = (cx - in_w * 0.5, cy - 9.5, cx + in_w * 0.5, cy + 2.5)
                if not any(_rects_overlap(box, rb, pad=2.0) for rb in bk_avoid_boxes):
                    bk_txt = in_txt
                    chosen_bk = (cx, cy, pt_ch)
                    break

        if chosen_bk is None:
            bk_txt = back_capture_tag if not wide_card else bk_txt
            y_in_fb = max(D * 0.48, rabbet_gy0 - D * 0.22)
            # Pick widest open bay midpoint rather than a hardcoded X that could land on a flipped batten
            bay_stops_fb = [L * 0.14] + [bx for bx in bat_xs if L * 0.14 < bx < L * 0.86] + [L * 0.86]
            best_x = max(
                ((0.5 * (g0 + g1), g1 - g0) for g0, g1 in zip(bay_stops_fb[:-1], bay_stops_fb[1:])),
                key=lambda item: item[1],
            )[0]
            pt_in = to_canvas((best_x, y_in_fb, t_vis))
            chosen_bk = (
                min(max(pt_in[0], 50.0), canvas_w - 36.0),
                pt_in[1] + 4.0,
                to_canvas((best_x, 0.5 * (rabbet_gy0 + D), t_vis)),
            )

        bk_cx, bk_cy, bk_tgt = chosen_bk
        if bk_tgt is not None:
            prims.append(LinePrim(
                bk_cx, bk_cy - 9.0, bk_tgt[0], bk_tgt[1],
                stroke="#7c6340", stroke_width=0.85,
            ))
            prims.append(CirclePrim(bk_tgt[0], bk_tgt[1], 1.6, fill="#7c6340", stroke="none", stroke_width=0.0))
        prims.append(TextPrim(
            x=bk_cx, y=bk_cy, text=bk_txt,
            font_size=9.0, color="#6b4f2a", anchor="middle", bold=True,
        ))

    # ── 8. Horizontal Tape-Measure Dimension Tiers (Zero Diagonal Slash-Throughs!) ─
    placed_dim_boxes: list[tuple[float, float, float, float]] = []
    witness_xs: list[float] = []
    p_fl_bot = to_canvas((0.0, 0.0, 0.0))
    p_fr_bot = to_canvas((L, 0.0, 0.0))
    front_low_y = max(p_fl_bot[1], p_fr_bot[1])
    base_tier_y = front_low_y + (15.0 if wide_card else 12.0)

    if dim_rows:
        p_datum_front = to_canvas((datum_x, 0.0, 0.0))
        datum_sx = p_datum_front[0]
        witness_xs.append(datum_sx)

        tier_specs: list[tuple[float, float, float, str, str, str, float, float]] = []
        for t_idx, r in enumerate(dim_rows):
            r_bat = float(getattr(r, "batten_offset", getattr(r, "offset", 0.0)))
            r_ll = float(getattr(r, "layout_line", r_bat))
            r_off = float(getattr(r, "offset", r_bat + ref_offset_mm))
            x_bat = _coord_to_x(r_bat)
            x_slot = _coord_to_x(r_off)
            bench_bside = "left" if x_slot >= x_bat else "right"

            r_lbl_low = str(getattr(r, "label", "")).lower()
            side_only_sfx = ""
            if canonical == "side" and not side_hand_norm:
                if "left side only" in r_lbl_low:
                    side_only_sfx = " [L ONLY]"
                elif "right side only" in r_lbl_low:
                    side_only_sfx = " [R ONLY]"

            p_bat_front = to_canvas((x_bat, 0.0, 0.0))
            bat_sx = p_bat_front[0]
            witness_xs.append(bat_sx)
            ty_px = base_tier_y + t_idx * (tier_step_px if wide_card else 28.0)

            short_txt = f"{_fmt_mm(r_bat)} mm ({_fmt_inch(r_bat)}) · slot {_fmt_mm(r_off)}{side_only_sfx}"
            if abs(r_bat - r_ll) > 0.05:
                compact_txt = (
                    f"{_fmt_mm(r_bat)} ({_fmt_inch(r_bat)}) · "
                    f"line {_fmt_mm(r_ll)} · slot {_fmt_mm(r_off)}{side_only_sfx}"
                )
                dim_txt = (
                    f"{_fmt_mm(r_bat)} mm ({_fmt_inch(r_bat)}) · "
                    f"line {_fmt_mm(r_ll)} · slot {_fmt_mm(r_off)}{side_only_sfx}"
                    if wide_card else
                    f"{_fmt_mm(r_bat)} ({_fmt_inch(r_bat)}) · slot {_fmt_mm(r_off)}{side_only_sfx}"
                )
            else:
                full_bside_txt = (
                    f"{_fmt_mm(r_bat)} mm ({_fmt_inch(r_bat)}) · "
                    f"batten {bench_bside} · slot {_fmt_mm(r_off)}{side_only_sfx}"
                )
                compact_txt = (
                    f"{_fmt_mm(r_bat)} ({_fmt_inch(r_bat)}) · "
                    f"batten {bench_bside} · slot {_fmt_mm(r_off)}{side_only_sfx}"
                )
                if wide_card:
                    if n_tiers <= 3 and (len(full_bside_txt) * 9.0 * 0.54 + 12.0 <= canvas_w - 18.0):
                        dim_txt = full_bside_txt
                    else:
                        dim_txt = short_txt
                else:
                    if (
                        (side_hand_norm or canonical in ("top", "column_divider"))
                        and (len(compact_txt) * 9.0 * 0.54 + 12.0 <= canvas_w - 16.0)
                    ):
                        dim_txt = compact_txt
                    else:
                        dim_txt = short_txt

            pw = max(44.0, len(dim_txt) * 9.0 * 0.54 + 12.0)
            tier_specs.append((bat_sx, p_bat_front[1], ty_px, dim_txt, compact_txt, short_txt, pw, 14.2))

        # Pass 1: Vertical dashed witness lines + strictly HORIZONTAL dimension arrows (ALL drawn BEFORE pills!)
        last_tier_y = tier_specs[-1][2]
        prims.append(LinePrim(
            datum_sx, p_datum_front[1], datum_sx, last_tier_y + 3.0,
            stroke=_DIM_COLOR, stroke_width=0.8, dash=(2.5, 2.0),
        ))
        for bat_sx, bat_sy, ty_px, _txt, _ctxt, _stxt, _pw, _ph in tier_specs:
            prims.append(LinePrim(
                bat_sx, bat_sy, bat_sx, ty_px + 3.0,
                stroke=_FACE_MORTISE_COLOR, stroke_width=0.85, dash=(2.5, 2.0),
            ))
            _add_double_arrow_dim(
                prims, (datum_sx, ty_px), (bat_sx, ty_px),
                color="#1e293b", stroke_width=1.0, head_size=4.6,
            )

        # Pass 2: White-backed horizontal dimension pills drawn ON TOP (zero slash-throughs, zero tier overlap!)
        max_pill_bottom = canvas_h - footer_h - opp_note_h - 2.0
        for bat_sx, _bat_sy, ty_px, dim_txt, compact_txt, short_txt, pw, ph in tier_specs:
            x_lo, x_hi = min(datum_sx, bat_sx), max(datum_sx, bat_sx)
            span_px = x_hi - x_lo

            def _try_inline(cand_pw: float) -> Optional[tuple[float, float, Optional[tuple[float, float]]]]:
                if span_px >= cand_pw + 12.0:
                    return (0.5 * (x_lo + x_hi), ty_px, None)
                if wide_card and (x_hi + 8.0 + cand_pw <= canvas_w - 7.0):
                    return (x_hi + 8.0 + cand_pw * 0.5, ty_px, (x_hi, x_hi + 8.0))
                if wide_card and (x_lo - 8.0 - cand_pw >= 7.0):
                    return (x_lo - 8.0 - cand_pw * 0.5, ty_px, (x_lo - 8.0, x_lo))
                return None

            placed = _try_inline(pw)
            if placed is None and wide_card and n_tiers > 1:
                # On multi-tier wide cards, try compact_txt (keeps batten left/right or line) then short_txt inline
                for alt_txt in (compact_txt, short_txt):
                    if alt_txt == dim_txt:
                        continue
                    alt_pw = max(44.0, len(alt_txt) * 9.0 * 0.54 + 12.0)
                    placed_alt = _try_inline(alt_pw)
                    if placed_alt is not None:
                        dim_txt = alt_txt
                        pw = alt_pw
                        placed = placed_alt
                        break

            if placed is not None:
                mx, my, leader = placed
                if leader is not None:
                    prims.append(LinePrim(leader[0], ty_px, leader[1], ty_px, stroke="#1e293b", stroke_width=0.9))
            elif wide_card and n_tiers > 1:
                # Multi-tier wide card fallback: keep pill strictly on its own tier Y so it NEVER collides with adjacent tiers!
                if short_txt != dim_txt:
                    dim_txt = short_txt
                    pw = max(44.0, len(dim_txt) * 9.0 * 0.54 + 12.0)
                mx = min(max(0.5 * (x_lo + x_hi), 7.0 + pw * 0.5), canvas_w - 7.0 - pw * 0.5)
                my = ty_px
            else:
                # Single-tier or compact card narrow span: center pill cleanly BELOW the unobstructed arrow
                mx = min(max(0.5 * (x_lo + x_hi), 7.0 + pw * 0.5), canvas_w - 7.0 - pw * 0.5)
                my = min(ty_px + 12.5, max_pill_bottom - ph * 0.5)

            mx = min(max(mx, 7.0 + pw * 0.5), canvas_w - 7.0 - pw * 0.5)
            my = min(max(my, header_h + ph * 0.5 + 4.0), max_pill_bottom - ph * 0.5)
            box = (mx - pw * 0.5, my - ph * 0.5, mx + pw * 0.5, my + ph * 0.5)
            placed_dim_boxes.append(box)
            prims.append(RectPrim(
                box[0], box[1], pw, ph,
                fill="#ffffff", stroke="#334155", stroke_width=0.8, rx=2.5,
            ))
            prims.append(TextPrim(
                x=mx, y=my + 3.0, text=dim_txt,
                font_size=9.0, color="#1f2933", anchor="middle", bold=True,
            ))

    if opp_mid_rows:
        opp_face = str(getattr(opp_mid_rows[0], "face_side", "other face") or "other face")
        opp_items = [
            f"{_short_mortise_row_tag(str(getattr(r, 'label', '')), include_side_only=include_side_only_tag)}"
            f" @ {_fmt_mm(float(getattr(r, 'batten_offset', getattr(r, 'offset', 0.0))))}"
            f" (slot {_fmt_mm(float(getattr(r, 'offset', 0.0)))})"
            for r in opp_mid_rows
        ]
        opp_summary = f"Other face (FLIP to {opp_face}): " + " · ".join(opp_items)
        max_opp_chars = 96 if wide_card else 48
        if len(opp_summary) > max_opp_chars:
            opp_summary = opp_summary[: max_opp_chars - 3] + "..."
        opp_y = canvas_h - footer_h - 4.0
        prims.append(TextPrim(
            x=9.0, y=opp_y, text=opp_summary,
            font_size=9.0, color="#b45309", anchor="start", bold=True,
        ))

    # ── 9. FRONT Edge Badge (Always OUTSIDE the panel face, Zero Overlap!) ─
    if not dim_rows:
        p_fr = to_canvas((L * 0.5, 0.0, 0.0))
        prims.append(ArrowPrim(
            p_fr[0] + 6.0, min(canvas_h - footer_h - opp_note_h - 9.0, p_fr[1] + 20.0),
            p_fr[0] + 1.0, p_fr[1] + 4.0,
            color=_FRONT_BAND_COLOR, stroke_width=1.4, head_size=4.6,
        ))
        prims.append(TextPrim(
            x=p_fr[0] + 12.0, y=min(canvas_h - footer_h - opp_note_h - 4.0, p_fr[1] + 20.0),
            text="FRONT EDGE (0)", font_size=9.0, color=_FRONT_BAND_COLOR,
            anchor="start", bold=True,
        ))
    else:
        # Place FRONT EDGE cleanly OUTSIDE the panel below the clear front edge, avoiding witness lines & pills
        cand_fracs_fr = (0.82, 0.70, 0.56, 0.42, 0.24, 0.14) if flip_x else (0.86, 0.74, 0.60, 0.44, 0.28, 0.16)
        chosen_fr: Optional[tuple[float, float]] = None

        def _front_edge_xy(frac: float) -> tuple[float, float]:
            p_c = to_canvas((L * frac, 0.0, 0.0))
            # Account for left-sloping front edge under the left end of "FRONT EDGE"
            p_l = to_canvas((max(0.0, L * (frac - 0.09)), 0.0, 0.0))
            fx_c = min(max(p_c[0], 38.0), canvas_w - 38.0)
            fy_c = max(p_c[1], p_l[1]) + 10.5
            return fx_c, fy_c

        for frac in cand_fracs_fr:
            fx, fy = _front_edge_xy(frac)
            fr_box = (fx - 31.0, fy - 8.5, fx + 31.0, fy + 2.5)
            hits_dim = any(_rects_overlap(fr_box, db, pad=1.5) for db in placed_dim_boxes)
            hits_arrow = (fy + 2.0 > base_tier_y - 2.5)
            hits_witness = any(abs(fx - wx) < 34.0 for wx in witness_xs)
            if not hits_dim and not hits_arrow and not hits_witness:
                chosen_fr = (fx, fy)
                break
        if chosen_fr is None:
            for frac in cand_fracs_fr:
                fx, fy = _front_edge_xy(frac)
                fr_box = (fx - 31.0, fy - 8.5, fx + 31.0, fy + 2.5)
                if not any(_rects_overlap(fr_box, db, pad=1.5) for db in placed_dim_boxes):
                    chosen_fr = (fx, fy)
                    break
        if chosen_fr is None:
            chosen_fr = _front_edge_xy(0.82 if flip_x else 0.86)
        prims.append(TextPrim(
            x=chosen_fr[0], y=chosen_fr[1], text="FRONT EDGE",
            font_size=9.0, color=_FRONT_BAND_COLOR, anchor="middle", bold=True,
        ))

    # ── 10. Spaced Front-to-Back Position Ruler (Neutral Slate — Never Mimics Pass 1!) ─
    ruler_positions: tuple[float, ...] = ()
    for r in face_rows:
        rp = tuple(float(p) for p in (getattr(r, "positions", ()) or ()))
        if rp:
            ruler_positions = rp
            break
    if ruler_positions:
        ruler_x = -max(16.0, min(32.0, L * 0.030))
        r_start = to_canvas((ruler_x, 0.0, t_vis))
        r_end = to_canvas((ruler_x, max(ruler_positions), t_vis))
        prims.append(LinePrim(
            r_start[0], r_start[1], r_end[0], r_end[1],
            stroke="#64748b", stroke_width=0.9,
        ))
        tick_pts = [to_canvas((ruler_x, yp, t_vis)) for yp in ruler_positions]
        placed_ys: list[float] = []
        min_dy = 11.2
        for idx, (yp, tp) in enumerate(zip(ruler_positions, tick_pts)):
            edge_pt = to_canvas((0.0, yp, t_vis))
            prims.append(LinePrim(
                tp[0] - 2.5, tp[1], edge_pt[0] - 2.0, edge_pt[1],
                stroke="#64748b", stroke_width=0.7,
            ))
            prims.append(CirclePrim(
                tp[0], tp[1], 1.6,
                fill=_FACE_MORTISE_COLOR if idx == 0 else "#64748b",
                stroke=_FACE_MORTISE_COLOR if idx == 0 else "#475569",
                stroke_width=0.7,
            ))
            lbl = f"{_fmt_mm(yp)} TIGHT" if (idx == 0 and wide_card) else (
                f"{_fmt_mm(yp)}*" if idx == 0 else _fmt_mm(yp)
            )
            ly = tp[1] + 3.0
            if placed_ys and (placed_ys[-1] - ly) < min_dy:
                ly = placed_ys[-1] - min_dy
            ly = max(header_h + 10.0, min(canvas_h - footer_h - 6.0, ly))
            placed_ys.append(ly)
            prims.append(TextPrim(
                x=max(26.0, tp[0] - 5.0), y=ly, text=lbl,
                font_size=9.0,
                color=_FACE_MORTISE_COLOR if idx == 0 else "#334155",
                anchor="end", bold=(idx == 0),
            ))

    # ── 11. Clean Bottom Key Strip (Zero Overflow!) ───────────────────────
    prims.append(LinePrim(8.0, canvas_h - 20.0, canvas_w - 8.0, canvas_h - 20.0,
                          stroke="#e2e8f0", stroke_width=0.75))
    end_note = (
        (" · Purple ends: Pass 1" if is_miter_end else " · Blue ends: Pass 1")
        if end_rows else ""
    )
    if wide_card:
        if dim_rows:
            key_txt = f"Solid = TIGHT (front) · Hollow = SLOTTED · Grey bar = clamp batten{end_note}"
        elif has_thin_end_spacer:
            key_txt = f"Solid = TIGHT (front) · Hollow = SLOTTED · Spacer PAST end for thin stock{end_note}"
        else:
            key_txt = f"Solid = TIGHT (front) · Hollow = SLOTTED · Plunge DOWN flush to end{end_note}"
    else:
        if dim_rows:
            key_txt = "*TIGHT · Hollow=SLOTTED · Grey=batten"
        elif has_thin_end_spacer:
            key_txt = "*TIGHT · Hollow=SLOTTED · Spacer PAST end"
        else:
            key_txt = "*TIGHT · Hollow=SLOTTED · Flush to end"
    prims.append(TextPrim(
        x=8.0, y=canvas_h - 6.8, text=key_txt,
        font_size=9.0, color="#475569", anchor="start", bold=False,
    ))

    cap_parts = [f"Machined face up ({_fmt_mm(L)}x{_fmt_mm(D)} mm);"]
    if dim_rows:
        cap_parts.append(f"clamp batten at {', '.join(_fmt_mm(float(r.batten_offset)) for r in dim_rows)} mm.")
    elif has_thin_end_spacer:
        cap_parts.append("use spacer past panel ends from FRONT.")
    else:
        cap_parts.append("plunge flush to panel ends from FRONT.")
    return StepDiagram(
        step_index=1,
        title=card_title,
        caption=" ".join(cap_parts),
        kind="mortise_face",
        width=canvas_w,
        height=canvas_h,
        primitives=tuple(prims),
    )


def _reg_case_labels(case: str) -> dict[str, str]:
    c = (case or "divider").lower().strip()
    if c == "shelf":
        return {
            "case": "shelf",
            "host": "side panel (or divider)",
            "standing": "fixed shelf",
            "ref_line": "shelf's UNDERSIDE layout line",
            "ride_face": "UNDERSIDE",
            "footprint": "shelf lands here",
        }
    if c == "corner":
        return {
            "case": "corner",
            "host": "side panel",
            "standing": "bottom / top panel",
            "ref_line": "panel END (= outside-face line)",
            "ride_face": "OUTSIDE face",
            "footprint": "top/bottom sits here",
        }
    return {
        "case": "divider",
        "host": "bottom (or top) panel",
        "standing": "divider",
        "ref_line": "divider's LEFT-face layout line",
        "ride_face": "LEFT face",
        "footprint": "divider stands here",
    }


def _draw_reg_scene_1_face(
    prims: list[Any],
    ox: float,
    oy: float,
    w: float,
    h: float,
    labels: dict[str, str],
) -> None:
    """Draw Panel 1 (FACE slots — DF 500 standing on its base against clamped batten)."""
    # Card frame & title banner
    prims.append(RectPrim(ox, oy, w, h, fill="#ffffff", stroke="#cbd5e1", stroke_width=0.9, rx=4.0))
    prims.append(RectPrim(ox, oy, w, 22.0, fill="#fef2f2", stroke="none", stroke_width=0.0, rx=3.5))
    prims.append(LinePrim(ox, oy + 22.0, ox + w, oy + 22.0, stroke="#fecaca", stroke_width=0.75))
    prims.append(CirclePrim(ox + 14.0, oy + 11.0, 7.5, fill=_FACE_MORTISE_COLOR, stroke="none", stroke_width=0.0))
    prims.append(TextPrim(ox + 14.0, oy + 14.3, "1", font_size=9.5, color="#ffffff", anchor="middle", bold=True))
    prims.append(TextPrim(
        ox + 28.0, oy + 14.5, "FACE slots - host panel, machine on its base (NO fence)",
        font_size=9.8, color="#1f2933", anchor="start", bold=True,
    ))

    # Cross-section geometry (Y-down inside [oy+26, oy+h-6])
    panel_x0 = ox + 18.0
    panel_w = w - 36.0
    panel_t = 24.0
    panel_y_top = oy + h - 48.0
    panel_y_bot = panel_y_top + panel_t
    lx = ox + 226.0          # layout line X
    ax = lx + 18.0           # 10 mm cutter axis X (scaled 1.8 px/mm for clarity)
    slot_w = 8.0
    slot_d = 18.0

    # Host panel wood cross-section with ply lines
    prims.append(RectPrim(
        panel_x0, panel_y_top, panel_w, panel_t,
        fill=_ACTIVE_FILLS[0], stroke=_ACTIVE_SILHOUETTE, stroke_width=1.45,
    ))
    for k in (1, 2):
        py = panel_y_top + panel_t * k / 3.0
        prims.append(LinePrim(panel_x0 + 2.0, py, panel_x0 + panel_w - 2.0, py, stroke="#dfc99b", stroke_width=0.6))
    prims.append(TextPrim(
        panel_x0 + 8.0, panel_y_top + 15.5, labels["host"],
        font_size=9.5, color="#4a3b22", anchor="start", bold=True,
    ))

    # Dashed footprint of where standing panel will land
    stand_w = 32.0
    stand_h = 74.0
    prims.append(RectPrim(
        lx, panel_y_top - stand_h, stand_w, stand_h,
        fill="none", stroke="#94a3b8", stroke_width=1.0, dash=(4.0, 3.0),
    ))
    prims.append(TextPrim(
        lx + stand_w + 6.0, panel_y_top - stand_h + 11.0, labels["footprint"],
        font_size=9.2, color="#64748b", anchor="start", bold=False,
    ))

    # Clamped grey wooden batten resting LEFT of layout line
    bat_w = 48.0
    bat_h = 26.0
    prims.append(RectPrim(
        lx - bat_w, panel_y_top - bat_h, bat_w, bat_h,
        fill="#cbd5e1", stroke="#1e293b", stroke_width=1.3,
    ))
    prims.append(TextPrim(
        lx - bat_w * 0.5, panel_y_top - bat_h * 0.5 + 3.2, "batten",
        font_size=9.5, color="#1e293b", anchor="middle", bold=True,
    ))

    # Recognizable Festool DF 500 body standing on its base, front plate flush on batten
    df_w = 196.0
    df_h = 52.0
    df_y = panel_y_top - df_h
    prims.append(RectPrim(
        lx, df_y, df_w, df_h,
        fill="#e2e8f0", stroke="#1e293b", stroke_width=1.35, rx=4.0,
    ))
    # Dark base plate strip at left edge (flush against batten)
    prims.append(RectPrim(
        lx, df_y, 7.0, df_h,
        fill="#334155", stroke="#1e293b", stroke_width=0.9,
    ))
    # Festool-green depth-stop / handle accent bar along top of DF 500 body
    prims.append(RectPrim(
        lx + 12.0, df_y, 38.0, 6.0,
        fill=_FESTOOL_GREEN, stroke="#15803d", stroke_width=0.6,
    ))
    prims.append(TextPrim(
        ax + 12.0, df_y + 23.0, "DF 500 standing on its base,",
        font_size=9.5, color="#1f2933", anchor="start", bold=True,
    ))
    prims.append(TextPrim(
        ax + 12.0, df_y + 37.5, "front butted against the batten",
        font_size=9.3, color="#334155", anchor="start", bold=False,
    ))

    # Red layout line extending vertically
    prims.append(LinePrim(
        lx, oy + 28.0, lx, panel_y_bot + 16.0,
        stroke=_FACE_MORTISE_COLOR, stroke_width=1.35, dash=(4.0, 2.5),
    ))
    prims.append(TextPrim(
        lx - 6.0, oy + 38.0, labels["ref_line"] + " - batten HERE",
        font_size=9.2, color=_FACE_MORTISE_COLOR, anchor="end", bold=True,
    ))

    # Red face mortise pocket + downward plunge arrow
    prims.append(RectPrim(
        ax - slot_w * 0.5, panel_y_top, slot_w, slot_d,
        fill="#fee2e2", stroke=_FACE_MORTISE_COLOR, stroke_width=1.4,
    ))
    prims.append(ArrowPrim(
        ax, df_y + 10.0, ax, panel_y_top - 1.5,
        color=_FACE_MORTISE_COLOR, stroke_width=1.6, head_size=5.0,
    ))

    # Bottom 10 mm fixed base height dimension
    dim_y = panel_y_bot + 14.0
    prims.append(LinePrim(ax, panel_y_bot, ax, dim_y + 4.0, stroke=_DIM_COLOR, stroke_width=0.8))
    _add_double_arrow_dim(prims, (lx, dim_y), (ax, dim_y), color=_FACE_MORTISE_COLOR, stroke_width=1.0, head_size=4.0)
    prims.append(TextPrim(
        ax + 7.0, dim_y + 3.2, "10 mm - fixed base height (do NOT adjust)",
        font_size=9.5, color=_FACE_MORTISE_COLOR, anchor="start", bold=True,
    ))


def _draw_reg_scene_2_edge(
    prims: list[Any],
    ox: float,
    oy: float,
    w: float,
    h: float,
    labels: dict[str, str],
) -> None:
    """Draw Panel 2 (EDGE slots — standing panel lying flat, fence on REF FACE)."""
    prims.append(RectPrim(ox, oy, w, h, fill="#ffffff", stroke="#cbd5e1", stroke_width=0.9, rx=4.0))
    prims.append(RectPrim(ox, oy, w, 22.0, fill="#eff6ff", stroke="none", stroke_width=0.0, rx=3.5))
    prims.append(LinePrim(ox, oy + 22.0, ox + w, oy + 22.0, stroke="#bfdbfe", stroke_width=0.75))
    prims.append(CirclePrim(ox + 14.0, oy + 11.0, 7.5, fill=_EDGE_MORTISE_COLOR, stroke="none", stroke_width=0.0))
    prims.append(TextPrim(ox + 14.0, oy + 14.3, "2", font_size=9.5, color="#ffffff", anchor="middle", bold=True))
    prims.append(TextPrim(
        ox + 28.0, oy + 14.5, "EDGE slots - standing panel lying flat, fence on REF FACE",
        font_size=9.8, color="#1f2933", anchor="start", bold=True,
    ))

    panel_x0 = ox + 22.0
    panel_end_x = ox + 318.0
    panel_t = 30.0
    panel_y_top = oy + 60.0
    panel_y_bot = panel_y_top + panel_t
    slot_cy = panel_y_top + 17.5   # 10 mm down from top REF FACE (slightly below center of 18 mm)
    slot_len = 24.0
    slot_h = 8.0

    # Standing panel lying flat on bench
    prims.append(RectPrim(
        panel_x0, panel_y_top, panel_end_x - panel_x0, panel_t,
        fill=_ACTIVE_FILLS[0], stroke=_ACTIVE_SILHOUETTE, stroke_width=1.45,
    ))
    for k in (1, 2):
        py = panel_y_top + panel_t * k / 3.0
        prims.append(LinePrim(panel_x0 + 2.0, py, panel_end_x - 2.0, py, stroke="#dfc99b", stroke_width=0.6))
    prims.append(TextPrim(
        panel_x0 + 10.0, panel_y_top + 18.5, f"{labels['standing']} (lying flat)",
        font_size=9.5, color="#4a3b22", anchor="start", bold=True,
    ))

    # Bold red REF FACE line on TOP surface of the panel
    prims.append(LinePrim(
        panel_x0, panel_y_top, panel_end_x, panel_y_top,
        stroke=_FACE_MORTISE_COLOR, stroke_width=2.4,
    ))

    # Grey fence / 0-offset plate riding on the top REF FACE
    fence_x0 = ox + 112.0
    fence_h = 13.0
    prims.append(RectPrim(
        fence_x0, panel_y_top - fence_h, panel_end_x - fence_x0, fence_h,
        fill="#cbd5e1", stroke="#1e293b", stroke_width=1.3,
    ))
    # Festool-green fence lock tab
    prims.append(RectPrim(
        fence_x0 + 16.0, panel_y_top - fence_h - 4.0, 22.0, 4.0,
        fill=_FESTOOL_GREEN, stroke="#15803d", stroke_width=0.6,
    ))
    prims.append(TextPrim(
        ox + w * 0.5, panel_y_top - fence_h - 8.5,
        f"Fence @ 10 mm (or 0-offset plate) rides {labels['ride_face']} - the REF FACE",
        font_size=9.5, color="#1f2933", anchor="middle", bold=True,
    ))

    # Blue edge mortise pocket + horizontal plunge arrow INTO the end grain
    prims.append(RectPrim(
        panel_end_x - slot_len, slot_cy - slot_h * 0.5, slot_len, slot_h,
        fill="#dbeafe", stroke=_EDGE_MORTISE_COLOR, stroke_width=1.45,
    ))
    prims.append(ArrowPrim(
        panel_end_x + 56.0, slot_cy, panel_end_x + 3.0, slot_cy,
        color=_EDGE_MORTISE_COLOR, stroke_width=1.9, head_size=5.6,
    ))
    prims.append(TextPrim(
        panel_end_x + 62.0, slot_cy + 3.2, "plunge into end",
        font_size=9.5, color=_EDGE_MORTISE_COLOR, anchor="start", bold=True,
    ))

    # Vertical 10 mm dimension from REF FACE down to edge slot axis
    dim_x = panel_end_x + 22.0
    prims.append(LinePrim(panel_end_x + 2.0, panel_y_top, dim_x + 5.0, panel_y_top, stroke=_DIM_COLOR, stroke_width=0.8))
    prims.append(LinePrim(dim_x, panel_y_top, dim_x, slot_cy, stroke=_FACE_MORTISE_COLOR, stroke_width=1.1))
    prims.append(TextPrim(
        dim_x + 5.0, 0.5 * (panel_y_top + slot_cy) + 2.0, "10 mm",
        font_size=9.5, color=_FACE_MORTISE_COLOR, anchor="start", bold=True,
    ))


def _draw_reg_scene_3_assembled(
    prims: list[Any],
    ox: float,
    oy: float,
    w: float,
    h: float,
    labels: dict[str, str],
) -> None:
    """Draw Panel 3 (Assembled — shared 10 mm axis, flush, no math)."""
    prims.append(RectPrim(ox, oy, w, h, fill="#ffffff", stroke="#cbd5e1", stroke_width=0.9, rx=4.0))
    prims.append(RectPrim(ox, oy, w, 22.0, fill="#f0fdf4", stroke="none", stroke_width=0.0, rx=3.5))
    prims.append(LinePrim(ox, oy + 22.0, ox + w, oy + 22.0, stroke="#bbf7d0", stroke_width=0.75))
    prims.append(CirclePrim(ox + 14.0, oy + 11.0, 7.5, fill="#15803d", stroke="none", stroke_width=0.0))
    prims.append(TextPrim(ox + 14.0, oy + 14.3, "3", font_size=9.5, color="#ffffff", anchor="middle", bold=True))
    prims.append(TextPrim(
        ox + 28.0, oy + 14.5, "Assembled - both cuts share ONE 10 mm plane",
        font_size=9.8, color="#1f2933", anchor="start", bold=True,
    ))

    panel_x0 = ox + 18.0
    panel_w = w - 36.0
    panel_t = 24.0
    panel_y_top = oy + h - 46.0
    panel_y_bot = panel_y_top + panel_t
    lx = ox + 210.0
    ax = lx + 18.0
    stand_w = 30.0
    stand_h = 64.0

    # Host panel (bottom/top or side)
    prims.append(RectPrim(
        panel_x0, panel_y_top, panel_w, panel_t,
        fill=_ACTIVE_FILLS[0], stroke=_ACTIVE_SILHOUETTE, stroke_width=1.45,
    ))
    prims.append(TextPrim(
        panel_x0 + 8.0, panel_y_top + 15.5, labels["host"],
        font_size=9.5, color="#4a3b22", anchor="start", bold=True,
    ))

    # Standing panel seated flush ON the layout line
    prims.append(RectPrim(
        lx, panel_y_top - stand_h, stand_w, stand_h,
        fill=_ACTIVE_FILLS[1], stroke=_ACTIVE_SILHOUETTE, stroke_width=1.45,
    ))
    # Left-align standing label strictly RIGHT of lx so wider names ("fixed shelf") never collide with "your layout line"!
    prims.append(TextPrim(
        lx + 4.0, panel_y_top - stand_h - 6.0, labels["standing"],
        font_size=9.5, color="#1f2933", anchor="start", bold=True,
    ))

    # Red layout line & REF FACE contact highlight
    prims.append(LinePrim(
        lx, oy + 28.0, lx, panel_y_bot + 16.0,
        stroke=_FACE_MORTISE_COLOR, stroke_width=1.6, dash=(4.0, 2.5),
    ))
    prims.append(TextPrim(
        lx - 8.0, oy + 44.0, "your layout line",
        font_size=9.4, color=_FACE_MORTISE_COLOR, anchor="end", bold=True,
    ))

    # Beech Domino tenon bridging BOTH face (red) and edge (blue) mortises
    ten_w = 8.0
    ten_half = 18.0
    prims.append(RectPrim(
        ax - ten_w * 0.5, panel_y_top - ten_half, ten_w, ten_half * 2.0,
        fill="#8b5a2b", stroke="#5c3a1a", stroke_width=1.1, rx=2.0,
    ))
    # Red face-slot outline (bottom half) and Blue edge-slot outline (top half)
    prims.append(RectPrim(
        ax - ten_w * 0.5 - 1.0, panel_y_top, ten_w + 2.0, ten_half + 1.0,
        fill="none", stroke=_FACE_MORTISE_COLOR, stroke_width=1.35,
    ))
    prims.append(RectPrim(
        ax - ten_w * 0.5 - 1.0, panel_y_top - ten_half - 1.0, ten_w + 2.0, ten_half + 1.0,
        fill="none", stroke=_EDGE_MORTISE_COLOR, stroke_width=1.35,
    ))

    # Right-side callout confirming flushness ("flush, no math")
    callout_x = lx + stand_w + 14.0
    callout_y = panel_y_top - stand_h * 0.52
    prims.append(ArrowPrim(
        callout_x - 2.0, callout_y, lx + 2.0, callout_y,
        color="#15803d", stroke_width=1.3, head_size=4.5,
    ))
    prims.append(TextPrim(
        callout_x + 2.0, callout_y - 3.0, f"{labels['ride_face']} lands ON the line",
        font_size=9.6, color="#15803d", anchor="start", bold=True,
    ))
    prims.append(TextPrim(
        callout_x + 2.0, callout_y + 11.0, "- flush, no math",
        font_size=9.5, color="#1f2933", anchor="start", bold=True,
    ))

    # Bottom shared 10 mm dimension
    dim_y = panel_y_bot + 13.0
    prims.append(LinePrim(ax, panel_y_bot, ax, dim_y + 4.0, stroke=_DIM_COLOR, stroke_width=0.8))
    _add_double_arrow_dim(prims, (lx, dim_y), (ax, dim_y), color="#15803d", stroke_width=1.0, head_size=4.0)
    prims.append(TextPrim(
        ax + 7.0, dim_y + 3.2, "10 mm in BOTH parts (shared axis)",
        font_size=9.5, color="#15803d", anchor="start", bold=True,
    ))


def build_registration_scene_diagrams(
    case: str = "divider",
    *,
    stock_thickness: float = 18.0,
    n_dividers: int = 0,
) -> list[StepDiagram]:
    """Build 3 individual polished registration cross-section ``StepDiagram`` cards."""
    labels = _reg_case_labels(case)
    w = 480.0
    scenes: list[tuple[int, str, str, float, Callable[..., None]]] = [
        (
            1,
            "1 · FACE slots - host panel, machine on its base",
            "Clamp batten on layout line; DF 500 base puts slot 10 mm past line.",
            152.0,
            _draw_reg_scene_1_face,
        ),
        (
            2,
            "2 · EDGE slots - standing panel, fence on reference face",
            f"Ride fence @ 10 mm on {labels['ride_face']}; plunge into panel end.",
            116.0,
            _draw_reg_scene_2_edge,
        ),
        (
            3,
            "3 · Assembled - both cuts meet on one axis",
            f"{labels['ride_face']} lands on the line - flush, no math.",
            156.0,
            _draw_reg_scene_3_assembled,
        ),
    ]
    out: list[StepDiagram] = []
    for idx, title, cap, h, draw_fn in scenes:
        prims: list[Any] = []
        draw_fn(prims, 1.0, 1.0, w - 2.0, h - 2.0, labels)
        out.append(StepDiagram(
            step_index=idx,
            title=title,
            caption=cap,
            kind="registration",
            width=w,
            height=h,
            primitives=tuple(prims),
        ))
    return out


def build_registration_diagram(
    case: str = "divider",
    *,
    stock_thickness: float = 18.0,
    n_dividers: int = 0,
) -> StepDiagram:
    """Build ONE unified 3-scene 10 mm Registration technical illustration.

    Renders Face Slots (1), Edge Slots (2), and Assembled Joint (3) in the
    same modern technical-illustration palette as the 3D step cards, while
    preserving exact text contracts (``"DF 500 standing on its base,"``,
    ``"flush, no math"``, ``"10 mm"``).
    """
    labels = _reg_case_labels(case)
    w = 490.0
    gap = 10.0
    h1, h2, h3 = 152.0, 114.0, 154.0
    thin = float(stock_thickness) < 15.0
    extra_h = 24.0 if thin else 0.0
    total_h = h1 + h2 + h3 + gap * 2.0 + extra_h + 4.0

    prims: list[Any] = []
    y = 2.0
    _draw_reg_scene_1_face(prims, 2.0, y, w - 4.0, h1, labels)
    y += h1 + gap
    _draw_reg_scene_2_edge(prims, 2.0, y, w - 4.0, h2, labels)
    y += h2 + gap
    _draw_reg_scene_3_assembled(prims, 2.0, y, w - 4.0, h3, labels)
    y += h3 + 6.0

    if thin:
        shift = round(10.0 - float(stock_thickness) * 0.5, 1)
        prims.append(RectPrim(
            2.0, y, w - 4.0, 19.0,
            fill="#fef3c7", stroke="#b45309", stroke_width=0.9, rx=3.0,
        ))
        prims.append(TextPrim(
            x=w * 0.5, y=y + 12.8,
            text=(
                f"THIN STOCK ({_fmt_mm(stock_thickness)} mm < 15 mm): "
                f"fence t/2 ({_fmt_mm(stock_thickness * 0.5)} mm), "
                f"shift batten {_fmt_mm(shift)} mm short of line."
            ),
            font_size=9.1, color="#92400e", anchor="middle", bold=True,
        ))

    div_note = f" ({n_dividers} dividers)" if n_dividers > 0 and labels["case"] == "divider" else ""
    return StepDiagram(
        step_index=1,
        title=f"10 mm Registration Reference ({labels['case']}{div_note})",
        caption="Both halves reference 10 mm from one marked face - flush, no math.",
        kind="registration",
        width=w,
        height=total_h,
        primitives=tuple(prims),
    )


# ─── Arrowhead Geometry Helper ────────────────────────────────────────────────


def _arrow_head_polygon(
    x1: float, y1: float, x2: float, y2: float, size: float
) -> tuple[Pt2, Pt2, Pt2]:
    dx, dy = x2 - x1, y2 - y1
    d = math.hypot(dx, dy)
    if d < 1e-6:
        ux, uy = (1.0, 0.0)
    else:
        ux, uy = (dx / d, dy / d)
    px, py = (-uy, ux)
    base_x = x2 - ux * size
    base_y = y2 - uy * size
    hw = size * 0.45
    return (
        (x2, y2),
        (base_x + px * hw, base_y + py * hw),
        (base_x - px * hw, base_y - py * hw),
    )


# ─── Renderer 1: Pure-Python Inline SVG ───────────────────────────────────────


def render_diagram_svg(diagram: StepDiagram, *, max_width_px: float = 340.0) -> str:
    """Render a :class:`StepDiagram` as a self-contained inline ``<svg>`` string."""
    w = max(float(diagram.width), 1.0)
    h = max(float(diagram.height), 1.0)
    out_w = min(max_width_px, w * 1.45) if max_width_px > 0 else w
    out_h = out_w * (h / w)

    aria = _xml_escape(f"{diagram.title}: {diagram.caption}", quote=True)
    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {w:.1f} {h:.1f}" '
            f'width="{out_w:.1f}" height="{out_h:.1f}" '
            f'role="img" aria-label="{aria}" '
            f'style="max-width:100%;height:auto;display:block;'
            f'font-family:Helvetica,Arial,sans-serif">'
        )
    ]

    for p in diagram.primitives:
        if isinstance(p, PolyPrim):
            pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in p.points)
            dash = f' stroke-dasharray="{",".join(f"{d:g}" for d in p.dash)}"' if p.dash else ""
            parts.append(
                f'<polygon points="{pts}" fill="{p.fill}" '
                f'stroke="{p.stroke}" stroke-width="{p.stroke_width:.2f}" '
                f'stroke-linejoin="round"{dash}/>'
            )
        elif isinstance(p, RectPrim):
            dash = f' stroke-dasharray="{",".join(f"{d:g}" for d in p.dash)}"' if p.dash else ""
            rx = f' rx="{p.rx:.1f}"' if p.rx > 0 else ""
            parts.append(
                f'<rect x="{p.x:.1f}" y="{p.y:.1f}" width="{p.w:.1f}" height="{p.h:.1f}"'
                f'{rx} fill="{p.fill}" stroke="{p.stroke}" '
                f'stroke-width="{p.stroke_width:.2f}"{dash}/>'
            )
        elif isinstance(p, LinePrim):
            dash = f' stroke-dasharray="{",".join(f"{d:g}" for d in p.dash)}"' if p.dash else ""
            parts.append(
                f'<line x1="{p.x1:.1f}" y1="{p.y1:.1f}" x2="{p.x2:.1f}" y2="{p.y2:.1f}" '
                f'stroke="{p.stroke}" stroke-width="{p.stroke_width:.2f}" '
                f'stroke-linecap="round"{dash}/>'
            )
        elif isinstance(p, CirclePrim):
            parts.append(
                f'<circle cx="{p.cx:.1f}" cy="{p.cy:.1f}" r="{p.r:.1f}" '
                f'fill="{p.fill}" stroke="{p.stroke}" stroke-width="{p.stroke_width:.2f}"/>'
            )
        elif isinstance(p, ArrowPrim):
            head = _arrow_head_polygon(p.x1, p.y1, p.x2, p.y2, p.head_size)
            # Shorten shaft slightly so stroke cap doesn't poke past arrowhead tip
            dx, dy = p.x2 - p.x1, p.y2 - p.y1
            d = math.hypot(dx, dy)
            sx2, sy2 = (
                (p.x2 - dx * (p.head_size * 0.65 / d), p.y2 - dy * (p.head_size * 0.65 / d))
                if d > p.head_size else (p.x1, p.y1)
            )
            hpts = " ".join(f"{x:.1f},{y:.1f}" for x, y in head)
            parts.append(
                f'<line x1="{p.x1:.1f}" y1="{p.y1:.1f}" x2="{sx2:.1f}" y2="{sy2:.1f}" '
                f'stroke="{p.color}" stroke-width="{p.stroke_width:.2f}" stroke-linecap="round"/>'
            )
            parts.append(f'<polygon points="{hpts}" fill="{p.color}"/>')
        elif isinstance(p, CurvedArrowPrim):
            # Tangent at end of quadratic Bezier is (p2 - control)
            head = _arrow_head_polygon(p.cx, p.cy, p.x2, p.y2, p.head_size)
            hpts = " ".join(f"{x:.1f},{y:.1f}" for x, y in head)
            parts.append(
                f'<path d="M {p.x1:.1f},{p.y1:.1f} Q {p.cx:.1f},{p.cy:.1f} {p.x2:.1f},{p.y2:.1f}" '
                f'fill="none" stroke="{p.color}" stroke-width="{p.stroke_width:.2f}" '
                f'stroke-linecap="round"/>'
            )
            parts.append(f'<polygon points="{hpts}" fill="{p.color}"/>')
        elif isinstance(p, TextPrim):
            fw = ' font-weight="bold"' if p.bold else ""
            esc = _xml_escape(p.text)
            parts.append(
                f'<text x="{p.x:.1f}" y="{p.y:.1f}" font-size="{p.font_size:.1f}" '
                f'fill="{p.color}" text-anchor="{p.anchor}"{fw}>{esc}</text>'
            )
        elif isinstance(p, CalloutPrim):
            pw, ph = _estimate_pill_size(p.text, p.font_size)
            if p.tx is not None and p.ty is not None:
                parts.append(
                    f'<line x1="{p.x:.1f}" y1="{p.y:.1f}" x2="{p.tx:.1f}" y2="{p.ty:.1f}" '
                    f'stroke="{p.border}" stroke-width="0.75"/>'
                )
                parts.append(
                    f'<circle cx="{p.tx:.1f}" cy="{p.ty:.1f}" r="1.8" fill="{p.border}"/>'
                )
            rx = p.x - pw * 0.5
            ry = p.y - ph * 0.5
            fw = ' font-weight="bold"' if p.bold else ""
            esc = _xml_escape(p.text)
            parts.append(
                f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
                f'rx="3.0" fill="{p.bg}" stroke="{p.border}" stroke-width="0.85"/>'
            )
            parts.append(
                f'<text x="{p.x:.1f}" y="{p.y + p.font_size * 0.34:.1f}" '
                f'font-size="{p.font_size:.1f}" fill="{p.color}" '
                f'text-anchor="middle"{fw}>{esc}</text>'
            )

    parts.append("</svg>")
    return "".join(parts)


# ─── Renderer 2: Lazy-Imported ReportLab Vector Flowable ──────────────────────


def make_diagram_flowable(diagram: StepDiagram, avail_w: float, avail_h: float):
    """Wrap a :class:`StepDiagram` in a ReportLab ``Flowable`` (lazy import).

    Raises :class:`ImportError` cleanly if ``reportlab`` is not installed.
    """
    try:
        from reportlab.lib.colors import HexColor
        from reportlab.platypus import Flowable
    except ImportError as exc:
        raise ImportError(
            "reportlab is required to render PDF step diagrams. "
            "Install with: pip install reportlab"
        ) from exc

    class _StepDiagramFlowable(Flowable):
        def __init__(self, diag: StepDiagram, max_w: float, max_h: float) -> None:
            super().__init__()
            self._diag = diag
            dw = max(float(diag.width), 1.0)
            dh = max(float(diag.height), 1.0)
            self._scale = min(max_w / dw, max_h / dh)
            self.width = dw * self._scale
            self.height = dh * self._scale

        def draw(self) -> None:
            c = self.canv
            s = self._scale
            h_pts = self.height

            def X(x: float) -> float:
                return x * s

            def Y(y: float) -> float:
                # Flip Y-down logical coordinates into ReportLab Y-up coordinates
                return h_pts - y * s

            def _set_dash(dash: tuple[float, ...]) -> None:
                if dash:
                    c.setDash([max(0.5, d * s) for d in dash])
                else:
                    c.setDash()

            def _font_size(logical_fs: float) -> float:
                # Guarantee bench-legible >= 9.0 pt text at target 2-up PDF cell sizes
                return max(9.0, logical_fs * s)

            c.saveState()
            c.setLineJoin(1)  # round joins
            c.setLineCap(1)   # round caps

            for p in self._diag.primitives:
                if isinstance(p, PolyPrim):
                    if not p.points:
                        continue
                    _set_dash(p.dash)
                    path = c.beginPath()
                    path.moveTo(X(p.points[0][0]), Y(p.points[0][1]))
                    for px, py in p.points[1:]:
                        path.lineTo(X(px), Y(py))
                    path.close()
                    do_fill = 1 if p.fill and p.fill != "none" else 0
                    do_stroke = 1 if (p.stroke and p.stroke != "none" and p.stroke_width > 0) else 0
                    if do_fill:
                        c.setFillColor(HexColor(p.fill))
                    if do_stroke:
                        c.setStrokeColor(HexColor(p.stroke))
                        c.setLineWidth(max(0.35, p.stroke_width * s))
                    c.drawPath(path, stroke=do_stroke, fill=do_fill)
                    c.setDash()

                elif isinstance(p, RectPrim):
                    _set_dash(p.dash)
                    do_fill = 1 if p.fill and p.fill != "none" else 0
                    do_stroke = 1 if (p.stroke and p.stroke != "none" and p.stroke_width > 0) else 0
                    if do_fill:
                        c.setFillColor(HexColor(p.fill))
                    if do_stroke:
                        c.setStrokeColor(HexColor(p.stroke))
                        c.setLineWidth(max(0.35, p.stroke_width * s))
                    rx0 = X(p.x)
                    ry0 = Y(p.y + p.h)
                    rw = p.w * s
                    rh = p.h * s
                    if p.rx > 0:
                        c.roundRect(rx0, ry0, rw, rh, p.rx * s, stroke=do_stroke, fill=do_fill)
                    else:
                        c.rect(rx0, ry0, rw, rh, stroke=do_stroke, fill=do_fill)
                    c.setDash()

                elif isinstance(p, LinePrim):
                    _set_dash(p.dash)
                    c.setStrokeColor(HexColor(p.stroke))
                    c.setLineWidth(max(0.35, p.stroke_width * s))
                    c.line(X(p.x1), Y(p.y1), X(p.x2), Y(p.y2))
                    c.setDash()

                elif isinstance(p, CirclePrim):
                    do_fill = 1 if p.fill and p.fill != "none" else 0
                    do_stroke = 1 if (p.stroke and p.stroke != "none" and p.stroke_width > 0) else 0
                    if do_fill:
                        c.setFillColor(HexColor(p.fill))
                    if do_stroke:
                        c.setStrokeColor(HexColor(p.stroke))
                        c.setLineWidth(max(0.35, p.stroke_width * s))
                    c.circle(X(p.cx), Y(p.cy), p.r * s, stroke=do_stroke, fill=do_fill)

                elif isinstance(p, ArrowPrim):
                    head = _arrow_head_polygon(p.x1, p.y1, p.x2, p.y2, p.head_size)
                    dx, dy = p.x2 - p.x1, p.y2 - p.y1
                    d = math.hypot(dx, dy)
                    sx2, sy2 = (
                        (p.x2 - dx * (p.head_size * 0.65 / d), p.y2 - dy * (p.head_size * 0.65 / d))
                        if d > p.head_size else (p.x1, p.y1)
                    )
                    col = HexColor(p.color)
                    c.setStrokeColor(col)
                    c.setFillColor(col)
                    c.setLineWidth(max(0.6, p.stroke_width * s))
                    c.line(X(p.x1), Y(p.y1), X(sx2), Y(sy2))
                    path = c.beginPath()
                    path.moveTo(X(head[0][0]), Y(head[0][1]))
                    path.lineTo(X(head[1][0]), Y(head[1][1]))
                    path.lineTo(X(head[2][0]), Y(head[2][1]))
                    path.close()
                    c.drawPath(path, stroke=0, fill=1)

                elif isinstance(p, CurvedArrowPrim):
                    # Convert quadratic Bezier (P0, Q, P2) to cubic Bezier for ReportLab
                    c1x = p.x1 + (2.0 / 3.0) * (p.cx - p.x1)
                    c1y = p.y1 + (2.0 / 3.0) * (p.cy - p.y1)
                    c2x = p.x2 + (2.0 / 3.0) * (p.cx - p.x2)
                    c2y = p.y2 + (2.0 / 3.0) * (p.cy - p.y2)
                    col = HexColor(p.color)
                    c.setStrokeColor(col)
                    c.setFillColor(col)
                    c.setLineWidth(max(0.6, p.stroke_width * s))
                    path = c.beginPath()
                    path.moveTo(X(p.x1), Y(p.y1))
                    path.curveTo(X(c1x), Y(c1y), X(c2x), Y(c2y), X(p.x2), Y(p.y2))
                    c.drawPath(path, stroke=1, fill=0)

                    head = _arrow_head_polygon(p.cx, p.cy, p.x2, p.y2, p.head_size)
                    hpath = c.beginPath()
                    hpath.moveTo(X(head[0][0]), Y(head[0][1]))
                    hpath.lineTo(X(head[1][0]), Y(head[1][1]))
                    hpath.lineTo(X(head[2][0]), Y(head[2][1]))
                    hpath.close()
                    c.drawPath(hpath, stroke=0, fill=1)

                elif isinstance(p, TextPrim):
                    fs = _font_size(p.font_size)
                    c.setFont("Helvetica-Bold" if p.bold else "Helvetica", fs)
                    c.setFillColor(HexColor(p.color))
                    txt = _pdf_safe_text(p.text)
                    tx, ty = X(p.x), Y(p.y)
                    if p.anchor == "middle":
                        c.drawCentredString(tx, ty, txt)
                    elif p.anchor == "end":
                        c.drawRightString(tx, ty, txt)
                    else:
                        c.drawString(tx, ty, txt)

                elif isinstance(p, CalloutPrim):
                    fs = _font_size(p.font_size)
                    txt = _pdf_safe_text(p.text)
                    font_name = "Helvetica-Bold" if p.bold else "Helvetica"
                    text_w = c.stringWidth(txt, font_name, fs)
                    pw_pts = max(text_w + 7.5, _estimate_pill_size(p.text, p.font_size)[0] * s)
                    ph_pts = max(fs + 4.5, _estimate_pill_size(p.text, p.font_size)[1] * s)
                    # Keep pill inside flowable bounds even when font is clamped at 9 pt
                    cx_pts = min(max(X(p.x), pw_pts * 0.5 + 1.5), self.width - pw_pts * 0.5 - 1.5)
                    cy_pts = min(max(Y(p.y), ph_pts * 0.5 + 1.5), self.height - ph_pts * 0.5 - 1.5)

                    if p.tx is not None and p.ty is not None:
                        c.setStrokeColor(HexColor(p.border))
                        c.setFillColor(HexColor(p.border))
                        c.setLineWidth(max(0.5, 0.75 * s))
                        c.line(cx_pts, cy_pts, X(p.tx), Y(p.ty))
                        c.circle(X(p.tx), Y(p.ty), max(1.4, 1.8 * s), stroke=0, fill=1)

                    c.setFillColor(HexColor(p.bg))
                    c.setStrokeColor(HexColor(p.border))
                    c.setLineWidth(max(0.6, 0.85 * s))
                    c.roundRect(
                        cx_pts - pw_pts * 0.5, cy_pts - ph_pts * 0.5,
                        pw_pts, ph_pts, max(2.0, 3.0 * s), stroke=1, fill=1,
                    )
                    c.setFont(font_name, fs)
                    c.setFillColor(HexColor(p.color))
                    c.drawCentredString(cx_pts, cy_pts - fs * 0.34, txt)

            c.restoreState()

    return _StepDiagramFlowable(diagram, float(avail_w), float(avail_h))


# ─── Interior Slide & Shelf-Pin Wall Drilling Cards ──────────────────────────

_INT_WALL_FILL = "#f5efe6"
_INT_WALL_STROKE = "#334155"
_INT_FRONT_COLOR = "#1d4ed8"
_INT_FLOOR_COLOR = "#0f172a"
_INT_MOVENTO_FILL = "#fef3c7"
_INT_MOVENTO_STROKE = "#b45309"
_INT_TANDEM_FILL = "#dbeafe"
_INT_TANDEM_STROKE = "#1d4ed8"
_INT_STAGGER_COLOR = "#b91c1c"
_INT_PIN_STROKE = "#0f766e"
_INT_PIN_FILL = "#ccfbf1"
_INT_FIXED_SHELF_FILL = "#e2e8f0"
_INT_FIXED_SHELF_STROKE = "#475569"


def _fmt_inch_32(mm: float) -> str:
    """Format millimetres to the nearest 1/32 inch (pure Python)."""
    thirty_seconds = round((mm / 25.4) * 32)
    whole = thirty_seconds // 32
    rem = thirty_seconds % 32
    if rem == 0:
        return f'{whole}"'
    num, den = rem, 32
    while num % 2 == 0 and den > 1:
        num //= 2
        den //= 2
    if whole == 0:
        return f'{num}/{den}"'
    return f'{whole} {num}/{den}"'


@dataclass(frozen=True)
class InteriorSlideTrack:
    """One drawer-slide mounting track on a cabinet wall face."""

    slot_label: str
    slide_name: str
    slide_key: str
    is_movento: bool
    z_floor_mm: float        # bottom resting edge of runner above inside floor (Z = 0)
    z_hole_mm: float         # screw-hole centerline (+38 Movento, +37 Tandem)
    front_setback_mm: float  # 0.0 FLUSH for Movento on <=13 mm sub-front; 3.0 otherwise
    profile_len_mm: float    # actual metal runner length (e.g. 544 mm 769 / 548 mm 563H)
    profile_h_mm: float      # actual runner height (47.5 mm Movento / 42.0 mm Tandem)
    staggered: bool = False


@dataclass(frozen=True)
class InteriorShelfPinGrid:
    """One adjustable shelf-pin boring grid (32 mm pitch) on a cabinet wall face."""

    y_front_mm: float
    y_rear_mm: float
    z_start_mm: float
    z_end_mm: float
    pitch_mm: float = 32.0
    ref_shelf_z_mm: Optional[float] = None
    is_outer_side: bool = False


@dataclass(frozen=True)
class InteriorFixedShelf:
    """One fixed (Domino/dado) shelf band plotted on inside-floor datum."""

    z_bot_mm: float
    z_top_mm: float
    label: str


@dataclass(frozen=True)
class InteriorDrillingPlan:
    """Complete visual bench drilling packet for one cabinet design."""

    cabinet_name: str
    copies: int
    interior_depth_mm: float
    interior_height_mm: float
    side_thickness_mm: float
    drawer_box_thickness_mm: float
    summary_line: str
    overview_diagram: StepDiagram
    wall_cards: tuple[StepDiagram, ...]


def build_wall_drilling_card(
    *,
    title: str,
    subtitle: str,
    interior_depth_mm: float,
    interior_height_mm: float,
    front_on_left: bool,
    slides: tuple[InteriorSlideTrack, ...] = (),
    shelf_pins: Optional[InteriorShelfPinGrid] = None,
    fixed_shelves: tuple[InteriorFixedShelf, ...] = (),
    badge_note: Optional[str] = None,
    footer_note: str = "",
    canvas_w: float = 520.0,
    canvas_h: float = 326.0,
) -> StepDiagram:
    """Build a 1-up full-width (1:1 pt -> 10-12 pt text) flat wall drilling card.

    Coordinate convention:
      - ``Z = 0`` is the INSIDE TOP FACE of the bottom panel (post-glue-up datum).
      - ``Y = 0`` is the FRONT edge of the carcass (highlighted in blue).
      - Slide Z dimensions point directly to the BOTTOM resting edge of each runner.
    """
    prims: list = []

    pad_left = 20.0
    pad_right = 175.0
    pad_top = 56.0
    pad_bottom = 52.0

    avail_w = canvas_w - pad_left - pad_right
    avail_h = canvas_h - pad_top - pad_bottom
    scale = min(
        avail_w / max(interior_depth_mm, 1.0),
        avail_h / max(interior_height_mm, 1.0),
    )

    wall_w = interior_depth_mm * scale
    wall_h = interior_height_mm * scale
    wx0 = pad_left + (avail_w - wall_w) * 0.5
    wy0 = pad_top + (avail_h - wall_h) * 0.5
    wx1 = wx0 + wall_w
    wy1 = wy0 + wall_h

    def pt(y_mm: float, z_mm: float) -> tuple[float, float]:
        x = (wx0 + y_mm * scale) if front_on_left else (wx1 - y_mm * scale)
        y = wy1 - z_mm * scale
        return (x, y)

    # Outer card border
    prims.append(RectPrim(
        1.0, 1.0, canvas_w - 2.0, canvas_h - 2.0,
        fill="#ffffff", stroke="#94a3b8", stroke_width=0.9, rx=5.0,
    ))

    # Header title & subtitle (12 pt title, 9.5 pt subtitle)
    prims.append(TextPrim(
        12.0, 16.0, title, font_size=12.0, color="#0f172a", anchor="start", bold=True,
    ))
    prims.append(TextPrim(
        12.0, 30.0, subtitle, font_size=9.5, color="#334155", anchor="start", bold=False,
    ))

    # Optional stagger badge top-right
    if badge_note:
        bw = max(125.0, len(badge_note) * 6.4 + 18.0)
        bx = canvas_w - bw - 10.0
        prims.append(RectPrim(
            bx, 6.0, bw, 18.0,
            fill="#fef2f2", stroke=_INT_STAGGER_COLOR, stroke_width=1.1, rx=4.0,
        ))
        prims.append(TextPrim(
            bx + bw * 0.5, 18.5, badge_note,
            font_size=9.5, color=_INT_STAGGER_COLOR, anchor="middle", bold=True,
        ))

    # Scaled wall panel rectangle
    prims.append(RectPrim(
        wx0, wy0, wall_w, wall_h,
        fill=_INT_WALL_FILL, stroke=_INT_WALL_STROKE, stroke_width=1.3,
    ))

    # Subtle 6 mm rear back-rabbet shading on rear edge
    rear_band_w = max(4.0, 6.0 * scale)
    rx = (wx1 - rear_band_w) if front_on_left else wx0
    prims.append(RectPrim(rx, wy0, rear_band_w, wall_h, fill="#cbd5e1", stroke="none"))
    rear_lbl_x = wx1 if front_on_left else wx0
    rear_anchor = "end" if front_on_left else "start"
    prims.append(TextPrim(
        rear_lbl_x, wy0 - 6.0, f"BACK (Y={interior_depth_mm:.0f})",
        font_size=9.0, color="#475569", anchor=rear_anchor, bold=False,
    ))

    # Bold blue FRONT edge highlight bar + label
    fx = wx0 if front_on_left else wx1
    f_anchor = "start" if front_on_left else "end"
    prims.append(LinePrim(fx, wy0, fx, wy1, stroke=_INT_FRONT_COLOR, stroke_width=3.5))
    prims.append(TextPrim(
        fx, wy0 - 6.0, "FRONT (Y=0)",
        font_size=10.0, color=_INT_FRONT_COLOR, anchor=f_anchor, bold=True,
    ))

    # Bold INSIDE FLOOR (Z = 0) datum line + centered label (never crossed by ticks)
    prims.append(LinePrim(
        wx0 - 8.0, wy1, wx1 + 8.0, wy1, stroke=_INT_FLOOR_COLOR, stroke_width=2.2,
    ))
    prims.append(TextPrim(
        (wx0 + wx1) * 0.5, wy1 + 14.0, "INSIDE FLOOR (Z = 0)",
        font_size=9.5, color=_INT_FLOOR_COLOR, anchor="middle", bold=True,
    ))

    # Right-hand Z rail header
    if slides:
        prims.append(TextPrim(
            wx1 + 14.0, wy0 - 6.0, "Z = RUNNER BOTTOM",
            font_size=9.5, color="#0f172a", anchor="start", bold=True,
        ))
    elif shelf_pins is not None:
        prims.append(TextPrim(
            wx1 + 14.0, wy0 - 6.0, "SHELF PIN GRID",
            font_size=9.5, color=_INT_PIN_STROKE, anchor="start", bold=True,
        ))
    elif fixed_shelves:
        prims.append(TextPrim(
            wx1 + 14.0, wy0 - 6.0, "FIXED SHELVES",
            font_size=9.5, color="#334155", anchor="start", bold=True,
        ))

    # ── Fixed shelf bands ────────────────────────────────────────────────────
    for fs in fixed_shelves:
        _, y_bot = pt(0.0, fs.z_bot_mm)
        _, y_top = pt(0.0, fs.z_top_mm)
        prims.append(RectPrim(
            wx0 + 1.0, y_top, wall_w - 2.0, max(2.0, y_bot - y_top),
            fill=_INT_FIXED_SHELF_FILL, stroke=_INT_FIXED_SHELF_STROKE, stroke_width=1.1,
        ))
        prims.append(TextPrim(
            (wx0 + wx1) * 0.5, y_top - 4.5, fs.label,
            font_size=9.0, color="#334155", anchor="middle", bold=True,
        ))
        prims.append(LinePrim(
            wx1, y_bot, wx1 + 10.0, y_bot,
            stroke=_INT_FIXED_SHELF_STROKE, stroke_width=1.0, dash=(2.5, 2.0),
        ))
        prims.append(TextPrim(
            wx1 + 14.0, y_bot + 3.5, f"{fs.z_bot_mm:.0f} mm ({_fmt_inch_32(fs.z_bot_mm)})",
            font_size=9.5, color="#334155", anchor="start", bold=True,
        ))
        prims.append(TextPrim(
            wx1 + 14.0, y_bot + 15.0, "Fixed shelf underside",
            font_size=8.8, color="#475569", anchor="start",
        ))

    # ── Shelf-pin grid ───────────────────────────────────────────────────────
    if shelf_pins is not None:
        zs: list[float] = []
        z_cur = shelf_pins.z_start_mm
        while z_cur <= shelf_pins.z_end_mm + 0.01:
            zs.append(z_cur)
            z_cur += shelf_pins.pitch_mm

        if zs:
            if shelf_pins.ref_shelf_z_mm is not None:
                _, sy = pt(0.0, shelf_pins.ref_shelf_z_mm)
                prims.append(LinePrim(
                    wx0 + 4.0, sy, wx1 - 4.0, sy,
                    stroke="#64748b", stroke_width=1.0, dash=(4.0, 3.0),
                ))
                prims.append(TextPrim(
                    (wx0 + wx1) * 0.5, sy - 5.0,
                    f"suggested shelf ~{shelf_pins.ref_shelf_z_mm:.0f} mm",
                    font_size=9.0, color="#475569", anchor="middle",
                ))

            r_pin = max(2.6, 2.5 * scale)
            for y_row in (shelf_pins.y_front_mm, shelf_pins.y_rear_mm):
                x_row, _ = pt(y_row, 0.0)
                _, y_bot = pt(y_row, zs[0])
                _, y_top = pt(y_row, zs[-1])
                prims.append(LinePrim(
                    x_row, y_top, x_row, y_bot,
                    stroke="#99f6e4", stroke_width=1.0, dash=(2.5, 2.5),
                ))
                for z_val in zs:
                    cx, cy = pt(y_row, z_val)
                    prims.append(CirclePrim(
                        cx, cy, r_pin,
                        fill=_INT_PIN_FILL, stroke=_INT_PIN_STROKE, stroke_width=1.1,
                    ))

            z_rail_x = wx1 + 14.0
            _, y_z0 = pt(0.0, zs[0])
            _, y_z1 = pt(0.0, zs[-1])
            prims.append(LinePrim(
                wx1, y_z0, z_rail_x + 4.0, y_z0,
                stroke=_INT_PIN_STROKE, stroke_width=0.9, dash=(2.5, 2.0),
            ))
            prims.append(LinePrim(
                wx1, y_z1, z_rail_x + 4.0, y_z1,
                stroke=_INT_PIN_STROKE, stroke_width=0.9, dash=(2.5, 2.0),
            ))
            prims.append(LinePrim(
                z_rail_x, y_z1, z_rail_x, y_z0, stroke=_INT_PIN_STROKE, stroke_width=1.2,
            ))
            prims.append(TextPrim(
                z_rail_x + 8.0, y_z1 + 3.5,
                f"Top: {zs[-1]:.0f} mm ({_fmt_inch_32(zs[-1])})",
                font_size=10.5, color=_INT_PIN_STROKE, anchor="start", bold=True,
            ))
            prims.append(TextPrim(
                z_rail_x + 8.0, y_z0 + 3.5,
                f"Start: {zs[0]:.0f} mm ({_fmt_inch_32(zs[0])})",
                font_size=10.5, color=_INT_PIN_STROKE, anchor="start", bold=True,
            ))
            mid_y = (y_z0 + y_z1) * 0.5
            prims.append(TextPrim(
                z_rail_x + 8.0, mid_y - 10.0, f"{len(zs)} holes / row",
                font_size=10.5, color="#0f172a", anchor="start", bold=True,
            ))
            prims.append(TextPrim(
                z_rail_x + 8.0, mid_y + 4.0, f"{shelf_pins.pitch_mm:.0f} mm pitch",
                font_size=10.0, color="#334155", anchor="start",
            ))
            prims.append(TextPrim(
                z_rail_x + 8.0, mid_y + 18.0, "\u00d85 x 10 mm deep",
                font_size=10.0, color=_INT_PIN_STROKE, anchor="start", bold=True,
            ))

            if not slides:
                y_lbl_y = wy1 + 30.0
                xf, _ = pt(shelf_pins.y_front_mm, 0.0)
                xr, _ = pt(shelf_pins.y_rear_mm, 0.0)
                prims.append(LinePrim(
                    xf, wy1 + 18.0, xf, y_lbl_y - 10.0,
                    stroke=_INT_PIN_STROKE, stroke_width=0.9,
                ))
                prims.append(LinePrim(
                    xr, wy1 + 18.0, xr, y_lbl_y - 10.0,
                    stroke=_INT_PIN_STROKE, stroke_width=0.9,
                ))
                prims.append(TextPrim(
                    xf, y_lbl_y, f"Y={shelf_pins.y_front_mm:.0f} mm",
                    font_size=9.5, color=_INT_PIN_STROKE, anchor="middle", bold=True,
                ))
                rear_note = (
                    f"Y={shelf_pins.y_rear_mm:.0f} mm (37 in-back / 43 outer)"
                    if shelf_pins.is_outer_side
                    else f"Y={shelf_pins.y_rear_mm:.0f} mm (37 from back)"
                )
                prims.append(TextPrim(
                    xr, y_lbl_y, rear_note,
                    font_size=9.5, color=_INT_PIN_STROKE, anchor="middle", bold=True,
                ))

    # ── Drawer slide tracks ──────────────────────────────────────────────────
    if slides:
        for tr in slides:
            fill_c = _INT_MOVENTO_FILL if tr.is_movento else _INT_TANDEM_FILL
            stroke_c = _INT_MOVENTO_STROKE if tr.is_movento else _INT_TANDEM_STROKE
            x_a, y_bot = pt(tr.front_setback_mm, tr.z_floor_mm)
            x_b, y_top = pt(
                min(interior_depth_mm - 2.0, tr.front_setback_mm + tr.profile_len_mm),
                tr.z_floor_mm + tr.profile_h_mm,
            )
            _, y_hole = pt(tr.front_setback_mm, tr.z_hole_mm)
            bx0, bx1 = min(x_a, x_b), max(x_a, x_b)

            prims.append(RectPrim(
                bx0, y_top, max(8.0, bx1 - bx0), max(6.0, y_bot - y_top),
                fill=fill_c, stroke=stroke_c, stroke_width=1.1, rx=1.5,
            ))

            # Emphasized bottom resting flange (offset 1.5 pt above floor line for S0)
            flange_y = (y_bot - 1.5) if tr.z_floor_mm < 1.0 else y_bot
            prims.append(LinePrim(bx0, flange_y, bx1, flange_y, stroke=stroke_c, stroke_width=2.2))

            # Screw-hole centerline + schematic stamped-hole dots
            prims.append(LinePrim(
                bx0 + 6.0, y_hole, bx1 - 6.0, y_hole,
                stroke=stroke_c, stroke_width=0.6, dash=(3.0, 2.5),
            ))
            hole_c = _INT_STAGGER_COLOR if tr.staggered else stroke_c
            sample_fracs = (0.12, 0.34, 0.56, 0.78) if tr.staggered else (0.07, 0.28, 0.50, 0.85)
            eff_len = min(interior_depth_mm - 2.0 - tr.front_setback_mm, tr.profile_len_mm)
            for frac in sample_fracs:
                hy = tr.front_setback_mm + eff_len * frac
                hx, _ = pt(hy, tr.z_hole_mm)
                prims.append(CirclePrim(hx, y_hole, 2.5, fill=hole_c, stroke="#ffffff", stroke_width=0.6))

            # Clean tag above runner body
            setback_lbl = (
                "0 mm FLUSH" if tr.front_setback_mm == 0.0
                else f"{tr.front_setback_mm:.0f} mm back"
            )
            tag = f"{tr.slot_label}: {tr.slide_name} ({setback_lbl})"
            prims.append(TextPrim(
                (bx0 + bx1) * 0.5, y_top - 3.5, tag,
                font_size=8.8, color=stroke_c, anchor="middle", bold=True,
            ))

            # Right-hand Z rail pointing directly to runner bottom edge
            tick_y = (y_bot - 1.5) if tr.z_floor_mm < 1.0 else y_bot
            prims.append(LinePrim(wx1, tick_y, wx1 + 10.0, tick_y, stroke=stroke_c, stroke_width=1.2))
            if tr.z_floor_mm < 0.5:
                z_txt = '0 mm (floor)'
                imp_txt = '0"'
            else:
                z_txt = f"{tr.z_floor_mm:.0f} mm"
                imp_txt = f"({_fmt_inch_32(tr.z_floor_mm)})"
            prims.append(TextPrim(
                wx1 + 14.0, tick_y + 3.5, f"{z_txt}  {imp_txt}",
                font_size=10.5, color="#0f172a", anchor="start", bold=True,
            ))

        if slides[0].staggered:
            inst = "STAGGERED: rest rail on Z spacer; drill 4-5 screws in alternate stamped holes (>=25 mm off opposite face)"
            inst_c = _INT_STAGGER_COLOR
        else:
            inst = "Use rail on Z spacer + front setback gauge as template; drive 4-5 screws through stamped holes"
            inst_c = "#334155"
        prims.append(TextPrim(
            canvas_w * 0.5, wy1 + 31.0, inst,
            font_size=9.0, color=inst_c, anchor="middle", bold=slides[0].staggered,
        ))

    if footer_note:
        prims.append(TextPrim(
            12.0, canvas_h - 6.0, footer_note,
            font_size=8.8, color="#475569", anchor="start", bold=False,
        ))

    return StepDiagram(
        step_index=0,
        title=title,
        caption=subtitle,
        kind="interior_wall",
        width=canvas_w,
        height=canvas_h,
        primitives=tuple(prims),
    )


def _slide_short_name(slide_key: str) -> str:
    low = slide_key.lower()
    if "movento" in low and "769" in low:
        return "Movento 769"
    if "movento" in low and "760" in low:
        return "Movento 760H"
    if "563h" in low:
        return "Tandem 563H"
    if "563f" in low:
        return "Tandem 563F"
    if "550h" in low:
        return "Tandem 550H"
    return slide_key.replace("_", " ").title()


def _slide_profile_len_mm(slide_key: str, interior_depth_mm: float) -> float:
    from .hardware import get_slide

    try:
        spec = get_slide(slide_key)
        fits = [ln for ln in spec.available_lengths if ln + 15.0 <= interior_depth_mm]
        nom = float(max(fits)) if fits else float(min(spec.available_lengths))
    except Exception:
        nom = min(533.0, max(229.0, interior_depth_mm - 50.0))
    # Real Blum 21" (533 mm) metal rails extend ~11 mm (769) / ~15 mm (563H) past nominal
    extra = 11.0 if "movento" in slide_key.lower() else 15.0
    return min(interior_depth_mm - 4.0, nom + extra)


def build_interior_drilling_plan(
    cfg,
    *,
    cabinet_name: str = "Cabinet",
    copies: int = 1,
    id_map: Optional[dict[str, str]] = None,
    assembled=None,
) -> Optional[InteriorDrillingPlan]:
    """Build 3D wall key + 1-up full-width wall drilling cards for a cabinet.

    Single-compile IR projection: reuses ``assembled`` when provided.
    Returns ``None`` if the cabinet has no drawer slides, shelf-pin grids, or
    fixed shelves to map.
    """
    from .cabinet import bays_from_config, opening_stack
    from .model import compile_cabinet

    ac = assembled if assembled is not None else compile_cabinet(cfg)
    id_lookup = id_map or {}

    side_t = float(getattr(cfg, "side_thickness", 18.0))
    bot_t = float(getattr(cfg, "bottom_thickness", 18.0))
    top_t = float(getattr(cfg, "top_thickness", 18.0))
    int_d = float(cfg.interior_depth)
    int_h = float(cfg.interior_height)
    box_t = float(getattr(cfg, "drawer_box_thickness", 12.0))
    default_slide = str(getattr(cfg, "drawer_slide", "blum_tandem_plus_563h"))
    adj_pins_enabled = bool(getattr(cfg, "adj_shelf_holes", False))
    pin_start_cfg = float(getattr(cfg, "shelf_pin_start_z", 80.0))
    pin_end_cfg = float(getattr(cfg, "shelf_pin_end_z", max(80.0, int_h - 80.0)))

    bays = bays_from_config(cfg)
    if not bays:
        return None

    # Compute each bay's X span in cabinet coordinates
    bay_x_spans: list[tuple[float, float]] = []
    cur_x = side_t
    for bay in bays:
        w = float(bay.interior_width)
        bay_x_spans.append((cur_x, cur_x + w))
        cur_x += w + side_t

    # Pre-collect compiled fixed shelves from IR (canonical may be "shelf",
    # "shelf_1", "fixed_shelf", etc.)
    ir_shelves = [
        p for p in ac.panels
        if p.role == "carcass" and (
            p.canonical == "shelf"
            or p.canonical.startswith("shelf_")
            or p.canonical.startswith("fixed_shelf")
        )
    ]

    # Build per-bay hardware contents (slides, fixed shelves, shelf-pin grids)
    bay_slides: list[tuple[InteriorSlideTrack, ...]] = []
    bay_fixed: list[tuple[InteriorFixedShelf, ...]] = []
    bay_pins_base: list[Optional[InteriorShelfPinGrid]] = []
    bay_descs: list[str] = []

    for bi, bay in enumerate(bays):
        bx0, bx1 = bay_x_spans[bi]
        bw = float(bay.interior_width)
        slots = opening_stack(bay)

        # Drawer slides in this bay
        tracks: list[InteriorSlideTrack] = []
        open_zones: list[tuple[float, float, str]] = []
        for s in slots:
            z0 = float(s.z) - bot_t
            oh = float(s.opening.height_mm)
            if s.opening.opening_type == "drawer":
                sk = str(s.opening.slide_key or default_slide)
                is_mov = "movento" in sk.lower()
                # Blum Movento 769/760H on <=13 mm sub-fronts mounts FLUSH (0 mm)
                setback = 0.0 if (is_mov and box_t <= 13.0) else 3.0
                tracks.append(InteriorSlideTrack(
                    slot_label=f"S{s.index}",
                    slide_name=_slide_short_name(sk),
                    slide_key=sk,
                    is_movento=is_mov,
                    z_floor_mm=z0,
                    z_hole_mm=z0 + (38.0 if is_mov else 37.0),
                    front_setback_mm=setback,
                    profile_len_mm=_slide_profile_len_mm(sk, int_d),
                    profile_h_mm=47.5 if is_mov else 42.0,
                    staggered=False,
                ))
            else:
                open_zones.append((z0, z0 + oh, str(s.opening.opening_type)))

        # Fixed shelves overlapping this bay in X
        fixed_list: list[InteriorFixedShelf] = []
        for sp in ir_shelves:
            if sp.bbox.x1 > bx0 + 1.0 and sp.bbox.x0 < bx1 - 1.0:
                zb = float(sp.bbox.z0) - bot_t
                zt = float(sp.bbox.z1) - bot_t
                fixed_list.append(InteriorFixedShelf(
                    z_bot_mm=zb,
                    z_top_mm=zt,
                    label="FIXED DOMINO SHELF (NO PINS)",
                ))
        fixed_list.sort(key=lambda f: f.z_bot_mm)

        # Adjustable shelf pins: only when enabled, bay has open/door zone,
        # and no Domino-fixed shelf already occupies that bay.
        pin_grid: Optional[InteriorShelfPinGrid] = None
        if adj_pins_enabled and open_zones and not fixed_list:
            oz0, oz1, otype = max(open_zones, key=lambda z: z[1] - z[0])
            # System-32 aligned start/end safely inside the open/door zone
            # (clears upper hinge plates on door bays and runner below/above)
            min_z = max(oz0 + 84.0, pin_start_cfg - bot_t)
            # Snap to 32 mm grid anchored at 116 mm (or 84 mm for short zones)
            anchor = 84.0 if (oz1 - oz0) < 600.0 else 116.0
            n_start = math.ceil((min_z - anchor - 1e-6) / 32.0)
            z_start = anchor + max(0, n_start) * 32.0
            top_margin = 140.0 if otype in ("door", "door_pair") else 100.0
            max_z = min(oz1 - top_margin, pin_end_cfg - bot_t)
            if max_z >= z_start + 32.0:
                n_steps = int((max_z - z_start) // 32.0)
                z_end = z_start + n_steps * 32.0
                mid_idx = n_steps // 2
                ref_z = z_start + mid_idx * 32.0
                pin_grid = InteriorShelfPinGrid(
                    y_front_mm=37.0,
                    y_rear_mm=max(69.0, int_d - 37.0),
                    z_start_mm=z_start,
                    z_end_mm=z_end,
                    pitch_mm=32.0,
                    ref_shelf_z_mm=ref_z,
                    is_outer_side=False,
                )

        bay_slides.append(tuple(tracks))
        bay_fixed.append(tuple(fixed_list))
        bay_pins_base.append(pin_grid)

        if tracks and fixed_list:
            bay_descs.append(f"Bay {bi} ({bw:g} W): fixed shelf + {len(tracks)} drawer(s)")
        elif tracks and pin_grid is not None:
            bay_descs.append(f"Bay {bi} ({bw:g} W): shelf pins + {len(tracks)} drawer(s)")
        elif tracks:
            bay_descs.append(f"Bay {bi} ({bw:g} W): {len(tracks)} drawer(s)")
        elif fixed_list:
            bay_descs.append(f"Bay {bi} ({bw:g} W): fixed shelf")
        elif pin_grid is not None:
            bay_descs.append(f"Bay {bi} ({bw:g} W): open cubby (shelf pins)")
        else:
            bay_descs.append(f"Bay {bi} ({bw:g} W): open")

    has_any = any(bay_slides) or any(bay_fixed) or any(p is not None for p in bay_pins_base)
    if not has_any:
        return None

    # Helper to look up cutlist part IDs
    side_pid = id_lookup.get("side") or ""
    div_pid = id_lookup.get("column_divider") or ""
    side_tag = f"  [Part {side_pid}]" if side_pid else ""
    div_tag = f"  [Part {div_pid}]" if div_pid else ""

    def _stagger_tracks(tracks: tuple[InteriorSlideTrack, ...]) -> tuple[InteriorSlideTrack, ...]:
        return tuple(
            InteriorSlideTrack(
                slot_label=t.slot_label,
                slide_name=t.slide_name,
                slide_key=t.slide_key,
                is_movento=t.is_movento,
                z_floor_mm=t.z_floor_mm,
                z_hole_mm=t.z_hole_mm,
                front_setback_mm=t.front_setback_mm,
                profile_len_mm=t.profile_len_mm,
                profile_h_mm=t.profile_h_mm,
                staggered=True,
            )
            for t in tracks
        )

    def _with_outer_flag(pg: Optional[InteriorShelfPinGrid], is_outer: bool) -> Optional[InteriorShelfPinGrid]:
        if pg is None:
            return None
        return InteriorShelfPinGrid(
            y_front_mm=pg.y_front_mm,
            y_rear_mm=pg.y_rear_mm,
            z_start_mm=pg.z_start_mm,
            z_end_mm=pg.z_end_mm,
            pitch_mm=pg.pitch_mm,
            ref_shelf_z_mm=pg.ref_shelf_z_mm,
            is_outer_side=is_outer,
        )

    def _face_subtitle(
        bi: int,
        tracks: tuple[InteriorSlideTrack, ...],
        pg: Optional[InteriorShelfPinGrid],
        fixed: tuple[InteriorFixedShelf, ...],
        *,
        front_on_left: bool,
        stagger_reason: Optional[str] = None,
    ) -> str:
        bw = float(bays[bi].interior_width)
        parts: list[str] = []
        if tracks:
            has_mov = any(t.is_movento for t in tracks)
            has_tan = any(not t.is_movento for t in tracks)
            if has_mov and has_tan:
                mov_s = [t for t in tracks if t.is_movento]
                set_m = "FLUSH" if mov_s[0].front_setback_mm == 0.0 else "3 mm back"
                parts.append(f"Movento {set_m} + Tandem 563H 3 mm back")
            elif has_mov:
                set_m = "FLUSH" if tracks[0].front_setback_mm == 0.0 else "3 mm back"
                parts.append(f"{tracks[0].slide_name} ({set_m})")
            else:
                parts.append(f"{tracks[0].slide_name} (3 mm back)")
            if stagger_reason:
                parts.append(stagger_reason)
        if pg is not None:
            trim_w = bw - 2.0
            parts.append(f"\u00d85 x 10 mm shelf pins (trim shelf to {trim_w:g} mm)")
        if fixed:
            parts.append("Domino-fixed shelf (NO shelf pins)")
        if not front_on_left:
            parts.append("FRONT is on RIGHT")
        return f"Bay {bi} ({bw:g} W) — " + " | ".join(parts)

    # Walk all walls left-to-right: W1 (left outer), W2..W(n) (dividers), W(n+1) (right outer)
    n_bays = len(bays)
    wall_cards: list[StepDiagram] = []
    wall_labels: list[str] = []

    # W1: Left Outer Side (inside face -> Bay 0, front_on_left=True)
    wall_labels.append(f"W1: Left Side ({side_pid})" if side_pid else "W1: Left Side")
    if bay_slides[0] or bay_pins_base[0] is not None or bay_fixed[0]:
        wall_cards.append(build_wall_drilling_card(
            title=f"{cabinet_name} — W1: Left Outer Side (inside face){side_tag}",
            subtitle=_face_subtitle(
                0, bay_slides[0], bay_pins_base[0], bay_fixed[0], front_on_left=True,
            ),
            interior_depth_mm=int_d,
            interior_height_mm=int_h,
            front_on_left=True,
            slides=bay_slides[0],
            shelf_pins=_with_outer_flag(bay_pins_base[0], True),
            fixed_shelves=bay_fixed[0],
        ))

    # Interior dividers W2 .. W(n_bays)
    for di in range(n_bays - 1):
        w_num = di + 2
        wall_labels.append(
            f"W{w_num}: Div {di + 1} ({div_pid})" if div_pid else f"W{w_num}: Div {di + 1}"
        )
        left_bi = di
        right_bi = di + 1
        l_tracks = bay_slides[left_bi]
        r_tracks = bay_slides[right_bi]
        l_pins = bay_pins_base[left_bi]
        r_pins = bay_pins_base[right_bi]
        l_fixed = bay_fixed[left_bi]
        r_fixed = bay_fixed[right_bi]

        # Determine opposing-face stagger on shared thin divider (<= 22 mm)
        l_badge: Optional[str] = None
        r_badge: Optional[str] = None
        l_reason: Optional[str] = None
        r_reason: Optional[str] = None
        if side_t <= 22.0:
            if l_tracks and r_tracks:
                # Stagger the narrower bay's face (or right face if equal)
                lw = float(bays[left_bi].interior_width)
                rw = float(bays[right_bi].interior_width)
                if lw < rw - 0.5:
                    l_tracks = _stagger_tracks(l_tracks)
                    l_badge = f"STAGGER vs W{w_num}-R"
                    l_reason = f"staggered off W{w_num}-R screws"
                else:
                    r_tracks = _stagger_tracks(r_tracks)
                    r_badge = f"STAGGER vs W{w_num}-L"
                    r_reason = f"staggered off W{w_num}-L screws"
            elif l_tracks and r_pins is not None:
                l_tracks = _stagger_tracks(l_tracks)
                l_badge = "STAGGER vs Y=37 PINS"
                l_reason = f"staggered off W{w_num}-R Y=37 shelf pins"
            elif r_tracks and l_pins is not None:
                r_tracks = _stagger_tracks(r_tracks)
                r_badge = "STAGGER vs Y=37 PINS"
                r_reason = f"staggered off W{w_num}-L Y=37 shelf pins"

        # Left face of divider faces Bay `left_bi` -> -X normal -> front_on_left=False
        if l_tracks or l_pins is not None or l_fixed:
            wall_cards.append(build_wall_drilling_card(
                title=f"{cabinet_name} — W{w_num}-L: Divider {di + 1} (left face){div_tag}",
                subtitle=_face_subtitle(
                    left_bi, l_tracks, l_pins, l_fixed,
                    front_on_left=False, stagger_reason=l_reason,
                ),
                interior_depth_mm=int_d,
                interior_height_mm=int_h,
                front_on_left=False,
                slides=l_tracks,
                shelf_pins=_with_outer_flag(l_pins, False),
                fixed_shelves=l_fixed,
                badge_note=l_badge,
            ))

        # Right face of divider faces Bay `right_bi` -> +X normal -> front_on_left=True
        if r_tracks or r_pins is not None or r_fixed:
            wall_cards.append(build_wall_drilling_card(
                title=f"{cabinet_name} — W{w_num}-R: Divider {di + 1} (right face){div_tag}",
                subtitle=_face_subtitle(
                    right_bi, r_tracks, r_pins, r_fixed,
                    front_on_left=True, stagger_reason=r_reason,
                ),
                interior_depth_mm=int_d,
                interior_height_mm=int_h,
                front_on_left=True,
                slides=r_tracks,
                shelf_pins=_with_outer_flag(r_pins, False),
                fixed_shelves=r_fixed,
                badge_note=r_badge,
            ))

    # Last wall: Right Outer Side (inside face -> Bay n_bays-1, front_on_left=False)
    last_w = n_bays + 1
    wall_labels.append(
        f"W{last_w}: Right Side ({side_pid})" if side_pid else f"W{last_w}: Right Side"
    )
    last_bi = n_bays - 1
    if bay_slides[last_bi] or bay_pins_base[last_bi] is not None or bay_fixed[last_bi]:
        wall_cards.append(build_wall_drilling_card(
            title=f"{cabinet_name} — W{last_w}: Right Outer Side (inside face){side_tag}",
            subtitle=_face_subtitle(
                last_bi, bay_slides[last_bi], bay_pins_base[last_bi], bay_fixed[last_bi],
                front_on_left=False,
            ),
            interior_depth_mm=int_d,
            interior_height_mm=int_h,
            front_on_left=False,
            slides=bay_slides[last_bi],
            shelf_pins=_with_outer_flag(bay_pins_base[last_bi], True),
            fixed_shelves=bay_fixed[last_bi],
        ))

    if not wall_cards:
        return None

    # 3D isometric Wall Key using _render_carcass_frame (single-compile IR)
    walls_3d = sorted(
        [p for p in ac.panels if p.role == "carcass" and p.canonical in ("side", "column_divider")],
        key=lambda p: p.bbox.x0,
    )
    ghosts_3d = [p for p in ac.panels if p.role in ("carcass", "back") and p not in walls_3d]
    active_specs = [(p, (0.0, 0.0, 0.0), "active") for p in walls_3d]
    callout_panels = [
        (p, (0.0, 0.0, 0.0), wall_labels[i] if i < len(wall_labels) else p.canonical)
        for i, p in enumerate(walls_3d)
    ]
    overview = _render_carcass_frame(
        step_index=0,
        title=f"{cabinet_name} Wall Key",
        caption=" | ".join(bay_descs),
        kind="overview",
        cab_w=float(cfg.width),
        cab_h=float(cfg.height),
        cab_d=float(cfg.depth),
        side_t=side_t,
        bot_t=bot_t,
        top_t=top_t,
        back_eng=float(getattr(cfg, "back_thickness", 6.0)),
        orientation="upright",
        ghost_panels=ghosts_3d,
        active_specs=active_specs,
        guides=(),
        arrows=(),
        callout_panels=callout_panels,
        id_map=None,
        show_front=True,
    )

    return InteriorDrillingPlan(
        cabinet_name=cabinet_name,
        copies=copies,
        interior_depth_mm=int_d,
        interior_height_mm=int_h,
        side_thickness_mm=side_t,
        drawer_box_thickness_mm=box_t,
        summary_line=" | ".join(bay_descs),
        overview_diagram=overview,
        wall_cards=tuple(wall_cards),
    )

