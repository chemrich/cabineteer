"""Unified pure-Python 3D Assembly IR and Tier 1 + Tier 2 Virtual Dry-Fit.

All coordinates are right-handed millimetres in the canonical cabinet frame:
  - Origin ``(0, 0, 0)``: exterior front-bottom-left corner of the carcass
    (carcass underside = ``z = 0``; feet extend into ``z < 0``).
  - ``+X``: Left → Right (``0`` to ``cfg.width``).
  - ``+Y``: Front → Back (``0`` at carcass front edge to ``cfg.depth`` at rear
    exterior face). Overlay faces/doors/caps sit at ``y ∈ [-face_t, 0]``;
    inset doors sit physically at ``y ∈ [0, door_t]`` inside the opening.
  - ``+Z``: Bottom → Top (``0`` at carcass underside to ``cfg.height`` at
    carcass top surface).

Dependency DAG
--------------
This module sits strictly ABOVE ``cabinet``, ``drawer``, ``door``, ``hardware``,
``joinery``, and ``pulls``. It NEVER imports ``cutlist``, ``assembly``,
``evaluation``, ``project``, ``server``, or ``cadquery``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Literal, Optional

from .cabinet import (
    CabinetConfig,
    back_capture_geometry,
    bay_x_offsets,
    bays_from_config,
    carcass_panel_dims,
    drawer_box_placement,
    face_layout,
    resolve_face_styles,
)
from .drawer import drawer_part_offsets
from .hardware import (
    BLUM_UNDERMOUNT_WIDTH_DEDUCTION,
    DRAWER_FRONT_SCREW_MIN_CLEARANCE_MM,
    MIN_THREAD_ENGAGEMENT_MM,
    STOCKED_DRAWER_FRONT_SCREWS,
    ClearanceReference,
    MountStyle,
    OverlayType,
    drawer_front_screw_plan,
    get_hinge,
    get_leg,
    get_pull,
    get_slide,
)
from .joinery import (
    CarcassJoinery,
    DominoSpec,
    DrawerJoineryStyle,
    carcass_domino_size_for_thickness,
    get_domino_size,
)
from .pulls import (
    door_leaf_hinge_side,
    door_leaf_pull_x,
    door_pull_is_vertical,
    drill_plan_for_face,
)

#: Default linear tolerance (mm) for Tier 1 contact, overlap, and tiling checks.
DEFAULT_TOL_MM: float = 0.05

#: Minimum remaining wall thickness (mm) behind a back rabbet or dado capture.
MIN_CAPTURE_WALL_MM: float = 6.0

#: Minimum remaining wall thickness (mm) outboard of a drawer bottom groove.
MIN_DRAWER_GROOVE_WALL_MM: float = 3.0

#: Minimum back panel thickness (mm) for a half-lap back capture.
HALF_LAP_MIN_BACK_MM: float = 9.0

#: Festool DF 500 fixed base-height registration offset (mm) for stock >= 15 mm.
DF500_BASE_HEIGHT_MM: float = 10.0

#: Minimum stock thickness (mm) for DF 500 base-height registration (t/2 below).
BASE_REF_MIN_THICKNESS_MM: float = 15.0

#: System-32 setback (mm) for Blum 173L8100 wing mounting-plate pilots.
HINGE_PLATE_SETBACK_MM: float = 37.0

#: System-32 vertical spacing (mm) between the two 5 mm hinge-plate pilots (±16 mm).
HINGE_PLATE_PILOT_SPACING_MM: float = 32.0

#: System-32 5 mm Euro screw pilot diameter (mm) for Blum 173L8100 plates.
HINGE_PLATE_PILOT_DIAMETER_MM: float = 5.0

#: System-32 Euro screw pilot depth (mm) for Blum 173L8100 pre-mounted screws.
HINGE_PLATE_PILOT_DEPTH_MM: float = 11.5

#: Center coincidence tolerance (mm) for ``coincident_ok_with`` feature pairs.
COINCIDENT_TOL_MM: float = 0.5

#: Default minimum remaining end wall (mm) behind a blind bore or face mortise.
MIN_BLIND_BORE_END_WALL_MM: float = 3.0

#: Minimum remaining side wall (mm) on either face of a Domino edge mortise.
MIN_EDGE_MORTISE_SIDE_WALL_MM: float = 2.0

#: Minimum remaining core wall (mm) between opposing Domino mortises on a divider.
MIN_OPPOSING_MORTISE_WALL_MM: float = 3.0

#: Nominal shank diameter (mm) for #8 pan-head false-front screws.
FALSE_FRONT_SCREW_SHANK_DIAMETER_MM: float = 4.2

#: Surface slice thickness (mm) used to represent runner clearance envelopes on bay walls.
RUNNER_ENVELOPE_THICKNESS_MM: float = 1.0

#: Registry of all Tier 1 DryFitIssue codes. Every code here must have an
#: explicit triggering test in ``tests/test_assembled_model.py``.
TIER1_ISSUE_CODES: frozenset[str] = frozenset({
    "panel_overlap",
    "butt_contact_gap",
    "joint_overlap_mismatch",
    "joint_spec_invariant",
    "drawer_side_clearance",
    "drawer_depth_clearance",
    "face_stack_tiling",
})

#: Registry of all Tier 2 DryFitIssue codes. Every code here must have an
#: explicit triggering test in ``tests/test_assembled_model.py``.
TIER2_ISSUE_CODES: frozenset[str] = frozenset({
    "feature_out_of_bounds",
    "bore_blow_through",
    "edge_mortise_thin_wall",
    "tenon_exceeds_mortises",
    "pull_screw_reach",
    "pull_screw_bottom_out",
    "opposing_divider_mortise",
    "shelf_pin_obstruction",
    "feature_collision",
})

#: Registry of all project-level DryFitIssue codes. Every code here must have
#: an explicit triggering test in ``tests/test_assembled_model.py``.
PROJECT_ISSUE_CODES: frozenset[str] = frozenset({
    "worktop_collision",
    "worktop_leg_collision",
})

#: Complete registry of all Tier 1 + Tier 2 + project DryFitIssue codes.
ALL_ISSUE_CODES: frozenset[str] = (
    TIER1_ISSUE_CODES | TIER2_ISSUE_CODES | PROJECT_ISSUE_CODES
)


# ─── Core immutable dataclasses ───────────────────────────────────────────────


@dataclass(frozen=True)
class AABB:
    """Axis-aligned 3D bounding box in cabinet coordinates (mm)."""

    x0: float
    y0: float
    z0: float
    x1: float
    y1: float
    z1: float

    @property
    def size(self) -> tuple[float, float, float]:
        """``(dx, dy, dz)`` extents of the box."""
        return (self.x1 - self.x0, self.y1 - self.y0, self.z1 - self.z0)

    def overlap_extents(self, other: "AABB") -> tuple[float, float, float]:
        """Per-axis overlap lengths ``(dx, dy, dz)``; all > 0 iff interiors intersect."""
        return (
            max(0.0, min(self.x1, other.x1) - max(self.x0, other.x0)),
            max(0.0, min(self.y1, other.y1) - max(self.y0, other.y0)),
            max(0.0, min(self.z1, other.z1) - max(self.z0, other.z0)),
        )

    def intersection_box(self, other: "AABB") -> Optional["AABB"]:
        """Return the 3D intersection ``AABB``, or ``None`` if interiors do not overlap."""
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        iz0 = max(self.z0, other.z0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        iz1 = min(self.z1, other.z1)
        if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
            return None
        return AABB(ix0, iy0, iz0, ix1, iy1, iz1)


@dataclass(frozen=True)
class Panel3D:
    """One physical panel positioned in the canonical cabinet 3D frame."""

    id: str
    canonical: str
    role: Literal["carcass", "back", "drawer_box", "face", "door", "cap"]
    bay: Optional[int]
    slot: Optional[int]
    leaf: Optional[int]
    bbox: AABB
    axis_map: tuple[str, str, str]
    finished_dims: tuple[float, float, float]
    core_dims: tuple[float, float, float]
    material: str
    grain: Literal["length", "width", ""]
    banded_edges: tuple[str, ...] = ()
    bevel_ends: bool = False
    meta: tuple[tuple[str, Any], ...] = ()

    def get_meta(self, key: str, default: Any = None) -> Any:
        """Look up a key in the immutable ``meta`` tuple."""
        for k, v in self.meta:
            if k == key:
                return v
        return default


@dataclass(frozen=True)
class Mate:
    """Declared physical joint or contact between two panels."""

    panel_a: str
    panel_b: str
    kind: Literal[
        "butt_contact",
        "rabbet",
        "dado",
        "half_lap",
        "qqq_tongue",
        "drawer_lock",
        "bottom_groove",
        "miter_corner",
    ]
    contact_plane: Optional[Literal["x", "y", "z"]] = None
    expected_overlap: Optional[AABB] = None
    tol_mm: float = DEFAULT_TOL_MM
    meta: tuple[tuple[str, Any], ...] = ()

    def get_meta(self, key: str, default: Any = None) -> Any:
        """Look up a key in the immutable ``meta`` tuple."""
        for k, v in self.meta:
            if k == key:
                return v
        return default


@dataclass(frozen=True)
class MachiningFeature:
    """Typed machining or hardware feature positioned in cabinet 3D coords."""

    id: str
    host_panel_id: str
    kind: Literal[
        "domino_mortise",
        "shelf_pin",
        "hinge_cup",
        "hinge_plate_pilot",
        "pull_bore",
        "blum_rear_notch",
        "blum_hook_bore",
        "false_front_screw",
        "pull_screw",
        "runner_envelope",
    ]
    feature_class: Literal[
        "through_bore",
        "blind_bore",
        "paired_tenon",
        "cutaway",
        "clearance_volume",
    ]
    bbox: AABB
    bore_axis: Literal["+x", "-x", "+y", "-y", "+z", "-z"]
    depth_mm: float
    min_end_wall_mm: float
    min_side_wall_mm: float
    mate_id: Optional[str] = None
    coincident_ok_with: tuple[str, ...] = ()
    sourced: bool = True
    source_ref: str = ""
    meta: tuple[tuple[str, Any], ...] = ()

    def get_meta(self, key: str, default: Any = None) -> Any:
        """Look up a key in the immutable ``meta`` tuple."""
        for k, v in self.meta:
            if k == key:
                return v
        return default


@dataclass(frozen=True)
class DryFitIssue:
    """A physical or geometric defect caught by ``verify_assembly``."""

    severity: Literal["error", "warning"]
    code: str
    message: str
    project: str = ""
    cabinet: str = ""
    panel_ids: tuple[str, ...] = ()
    feature_ids: tuple[str, ...] = ()
    measured: Optional[float] = None
    limit: Optional[float] = None
    unsourced: bool = False


@dataclass(frozen=True)
class MeasuredOverlay:
    """Reserved frozen dataclass for as-built caliper/tape measurements (PR 5)."""

    stock_thickness_mm: tuple[tuple[str, float], ...] = ()
    face_thickness_mm: Optional[float] = None
    taped_openings_w_mm: tuple[tuple[int, float], ...] = ()
    taped_openings_h_mm: tuple[tuple[tuple[int, int], float], ...] = ()
    taped_exterior_width_mm: Optional[float] = None
    taped_interior_height_mm: Optional[float] = None


@dataclass(frozen=True)
class AssembledCabinet:
    """Immutable compiled 3D representation of one cabinet."""

    config_snapshot: tuple[tuple[str, Any], ...]
    measured: Optional[MeasuredOverlay]
    panels: tuple[Panel3D, ...]
    mates: tuple[Mate, ...]
    features: tuple[MachiningFeature, ...] = ()
    verified_joinery: bool = True
    caveats: tuple[str, ...] = ()

    def panel_by_id(self, panel_id: str) -> Optional[Panel3D]:
        """Return the panel with ``id == panel_id``, or ``None``."""
        for p in self.panels:
            if p.id == panel_id:
                return p
        return None

    def snapshot_get(self, key: str, default: Any = None) -> Any:
        """Read a field from ``config_snapshot``."""
        for k, v in self.config_snapshot:
            if k == key:
                return v
        return default


@dataclass(frozen=True)
class AssembledProject:
    """Multi-cabinet run with optional floor-referenced worktop."""

    name: str
    cabinets: tuple[tuple[str, float, AssembledCabinet], ...]
    worktop_bbox: Optional[AABB] = None
    worktop_leg_bboxes: tuple[AABB, ...] = ()
    foot_height_mm: float = 0.0
    gap_mm: float = 0.0
    caveats: tuple[str, ...] = ()


# ─── Config snapshot helper ───────────────────────────────────────────────────


def _freeze_value(val: Any) -> Any:
    """Recursively convert mutable containers into hashable/immutable tuples."""
    if isinstance(val, dict):
        return tuple(sorted((str(k), _freeze_value(v)) for k, v in val.items()))
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_value(v) for v in val)
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        return tuple(
            (f.name, _freeze_value(getattr(val, f.name)))
            for f in dataclasses.fields(val)
        )
    return val


def _snapshot_config(cfg: CabinetConfig) -> tuple[tuple[str, Any], ...]:
    """Create a genuinely immutable snapshot of ``cfg``."""
    return tuple(
        (f.name, _freeze_value(getattr(cfg, f.name)))
        for f in dataclasses.fields(cfg)
    )


# ─── Compiler: CabinetConfig -> AssembledCabinet ──────────────────────────────


def compile_cabinet(
    cfg: CabinetConfig,
    columns: Optional[list] = None,
    *,
    face_overrides: Optional[dict[str, Any]] = None,
    measured: Optional[MeasuredOverlay] = None,
) -> AssembledCabinet:
    """Compile a ``CabinetConfig`` into an immutable Tier 1 ``AssembledCabinet``.

    Places all carcass panels, back, drawer-box panels, show faces, doors, and
    cap strips in the canonical cabinet 3D frame and declares all physical
    ``Mate`` relationships.
    """
    bays = bays_from_config(cfg, columns)
    x_offsets, _total_width = bay_x_offsets(bays)
    n_bays = len(bays)

    geo = back_capture_geometry(cfg)
    miter = getattr(cfg, "carcass_corner_style", "butt") == "miter"
    is_dado_rabbet = cfg.carcass_joinery == CarcassJoinery.DADO_RABBET
    verified_joinery = not is_dado_rabbet
    caveats: list[str] = []
    if is_dado_rabbet:
        caveats.append(
            "CarcassJoinery.DADO_RABBET uses housed joinery not modeled as "
            "cut-size allowances in carcass_panel_dims; carcass-carcass Tier 1 "
            "overlap checks are skipped."
        )

    band_t = (
        float(getattr(cfg, "edge_band_thickness_mm", 0.6))
        if getattr(cfg, "edge_band_mode", "none") == "hardwood"
        else 0.0
    )
    side_t = float(cfg.side_thickness)
    bot_t = float(cfg.bottom_thickness)
    top_t = float(cfg.top_thickness)
    cab_w = float(cfg.width)
    cab_h = float(cfg.height)
    cab_d = float(cfg.depth)

    panels: list[Panel3D] = []
    mates: list[Mate] = []

    # Track interior carcass panel IDs (dividers, shelves, floors) for back mates.
    interior_carcass_ids: list[str] = []
    floor_counter = 0

    # ── 1. Carcass & back panels from carcass_panel_dims ──────────────────────
    carcass_dims = carcass_panel_dims(cfg, columns)
    back_spec = None

    for p in carcass_dims:
        cut_l, cut_w = p.core(band_t)
        finished = (float(p.length), float(p.width), float(p.thickness))
        core = (float(cut_l), float(cut_w), float(p.thickness))

        if p.kind == "side":
            panels.append(Panel3D(
                id="side_L",
                canonical=p.name,
                role="carcass",
                bay=None,
                slot=None,
                leaf=0,
                bbox=AABB(0.0, 0.0, 0.0, side_t, p.width, p.length),
                axis_map=("z", "y", "x"),
                finished_dims=finished,
                core_dims=core,
                material=cfg.carcass_material,
                grain="length",
                banded_edges=p.banded_edges,
                bevel_ends=p.bevel_ends,
            ))
            panels.append(Panel3D(
                id="side_R",
                canonical=p.name,
                role="carcass",
                bay=None,
                slot=None,
                leaf=1,
                bbox=AABB(cab_w - side_t, 0.0, 0.0, cab_w, p.width, p.length),
                axis_map=("z", "y", "x"),
                finished_dims=finished,
                core_dims=core,
                material=cfg.carcass_material,
                grain="length",
                banded_edges=p.banded_edges,
                bevel_ends=p.bevel_ends,
            ))

        elif p.kind == "bottom":
            bx0 = 0.0 if miter else side_t
            bx1 = bx0 + p.length
            panels.append(Panel3D(
                id="bottom",
                canonical=p.name,
                role="carcass",
                bay=None,
                slot=None,
                leaf=None,
                bbox=AABB(bx0, 0.0, 0.0, bx1, p.width, p.thickness),
                axis_map=("x", "y", "z"),
                finished_dims=finished,
                core_dims=core,
                material=cfg.carcass_material,
                grain="length",
                banded_edges=p.banded_edges,
                bevel_ends=p.bevel_ends,
            ))
            if verified_joinery:
                if miter:
                    mates.append(Mate(
                        "side_L", "bottom", "miter_corner",
                        expected_overlap=AABB(0.0, 0.0, 0.0, side_t, p.width, p.thickness),
                    ))
                    mates.append(Mate(
                        "side_R", "bottom", "miter_corner",
                        expected_overlap=AABB(cab_w - side_t, 0.0, 0.0, cab_w, p.width, p.thickness),
                    ))
                else:
                    mates.append(Mate("side_L", "bottom", "butt_contact", contact_plane="x"))
                    mates.append(Mate("side_R", "bottom", "butt_contact", contact_plane="x"))

        elif p.kind == "top":
            tx0 = 0.0 if miter else side_t
            tx1 = tx0 + p.length
            tz0 = cab_h - top_t
            panels.append(Panel3D(
                id="top",
                canonical=p.name,
                role="carcass",
                bay=None,
                slot=None,
                leaf=None,
                bbox=AABB(tx0, 0.0, tz0, tx1, p.width, cab_h),
                axis_map=("x", "y", "z"),
                finished_dims=finished,
                core_dims=core,
                material=cfg.carcass_material,
                grain="length",
                banded_edges=p.banded_edges,
                bevel_ends=p.bevel_ends,
            ))
            if verified_joinery:
                if miter:
                    mates.append(Mate(
                        "side_L", "top", "miter_corner",
                        expected_overlap=AABB(0.0, 0.0, tz0, side_t, p.width, cab_h),
                    ))
                    mates.append(Mate(
                        "side_R", "top", "miter_corner",
                        expected_overlap=AABB(cab_w - side_t, 0.0, tz0, cab_w, p.width, cab_h),
                    ))
                else:
                    mates.append(Mate("side_L", "top", "butt_contact", contact_plane="x"))
                    mates.append(Mate("side_R", "top", "butt_contact", contact_plane="x"))

        elif p.kind == "divider":
            for d_idx in range(p.quantity):
                div_id = f"divider_{d_idx}"
                div_x0 = float(x_offsets[d_idx + 1])
                div_z0 = 0.0 if is_dado_rabbet else bot_t
                panels.append(Panel3D(
                    id=div_id,
                    canonical=p.name,
                    role="carcass",
                    bay=None,
                    slot=None,
                    leaf=d_idx,
                    bbox=AABB(div_x0, 0.0, div_z0, div_x0 + side_t, p.width, div_z0 + p.length),
                    axis_map=("z", "y", "x"),
                    finished_dims=finished,
                    core_dims=core,
                    material=cfg.carcass_material,
                    grain="length",
                    banded_edges=p.banded_edges,
                    bevel_ends=p.bevel_ends,
                    meta=(("divider_index", d_idx),),
                ))
                interior_carcass_ids.append(div_id)
                if verified_joinery:
                    mates.append(Mate(div_id, "bottom", "butt_contact", contact_plane="z"))
                    mates.append(Mate(div_id, "top", "butt_contact", contact_plane="z"))

        elif p.kind == "shelf":
            sz0 = float(p.z) if p.z is not None else 0.0
            if p.column is None:
                shelf_id = p.name
                sx0 = side_t
                left_wall, right_wall = "side_L", "side_R"
            else:
                ci = p.column
                shelf_id = f"bay{ci}_{p.name}"
                sx0 = float(x_offsets[ci]) + side_t
                left_wall = "side_L" if ci == 0 else f"divider_{ci - 1}"
                right_wall = "side_R" if ci == n_bays - 1 else f"divider_{ci}"
            panels.append(Panel3D(
                id=shelf_id,
                canonical=p.name,
                role="carcass",
                bay=p.column,
                slot=None,
                leaf=None,
                bbox=AABB(sx0, 0.0, sz0, sx0 + p.length, p.width, sz0 + p.thickness),
                axis_map=("x", "y", "z"),
                finished_dims=finished,
                core_dims=core,
                material=cfg.carcass_material,
                grain="length",
                banded_edges=p.banded_edges,
                bevel_ends=p.bevel_ends,
            ))
            interior_carcass_ids.append(shelf_id)
            if verified_joinery:
                mates.append(Mate(shelf_id, left_wall, "butt_contact", contact_plane="x"))
                mates.append(Mate(shelf_id, right_wall, "butt_contact", contact_plane="x"))

        elif p.kind == "floor":
            ci = p.column if p.column is not None else 0
            fl_id = f"floor_{floor_counter}"
            floor_counter += 1
            fx0 = float(x_offsets[ci]) + side_t
            fz0 = float(p.z) if p.z is not None else 0.0
            left_wall = "side_L" if ci == 0 else f"divider_{ci - 1}"
            right_wall = "side_R" if ci == n_bays - 1 else f"divider_{ci}"
            panels.append(Panel3D(
                id=fl_id,
                canonical=p.name,
                role="carcass",
                bay=p.column,
                slot=None,
                leaf=None,
                bbox=AABB(fx0, 0.0, fz0, fx0 + p.length, p.width, fz0 + p.thickness),
                axis_map=("x", "y", "z"),
                finished_dims=finished,
                core_dims=core,
                material=cfg.carcass_material,
                grain="length",
                banded_edges=p.banded_edges,
                bevel_ends=p.bevel_ends,
            ))
            interior_carcass_ids.append(fl_id)
            if verified_joinery:
                mates.append(Mate(fl_id, left_wall, "butt_contact", contact_plane="x"))
                mates.append(Mate(fl_id, right_wall, "butt_contact", contact_plane="x"))

        elif p.kind == "back":
            back_spec = p

    # Emit back panel and its mates
    if back_spec is not None:
        back_t = float(back_spec.thickness)
        if geo.capture == "pocket":
            back_x0 = side_t
            back_y0 = cab_d - back_t
            back_z0 = 0.0
        else:
            eng = float(geo.engagement)
            back_x0 = side_t - eng
            back_y0 = cab_d - float(geo.setback) - back_t
            back_z0 = bot_t - eng
        back_bbox = AABB(
            back_x0,
            back_y0,
            back_z0,
            back_x0 + float(back_spec.width),
            back_y0 + back_t,
            back_z0 + float(back_spec.length),
        )
        back_finished = (float(back_spec.length), float(back_spec.width), back_t)
        panels.append(Panel3D(
            id="back",
            canonical=back_spec.name,
            role="back",
            bay=None,
            slot=None,
            leaf=None,
            bbox=back_bbox,
            axis_map=("z", "x", "y"),
            finished_dims=back_finished,
            core_dims=back_finished,
            material="baltic_birch",
            grain="",
            banded_edges=(),
            bevel_ends=False,
            meta=(("back_capture", geo.capture),),
        ))

        if verified_joinery:
            if geo.capture == "pocket":
                mates.append(Mate("side_L", "back", "butt_contact", contact_plane="x"))
                mates.append(Mate("side_R", "back", "butt_contact", contact_plane="x"))
                mates.append(Mate("bottom", "back", "butt_contact", contact_plane="y"))
                under_top = (cfg.back_style == "under_top" and not miter)
                mates.append(Mate(
                    "top", "back", "butt_contact",
                    contact_plane="z" if under_top else "y",
                ))
            else:
                # rabbet / half_lap / dado — expected overlap boxes derived from
                # the declared back-capture geometry (never from bbox intersection).
                eng = float(geo.engagement)
                y0_exp = cab_d - float(geo.setback) - back_t
                y1_exp = cab_d - float(geo.setback)
                z0_exp = bot_t - eng
                z1_exp = cab_h - top_t + eng
                tb_x0 = (side_t - eng) if miter else side_t
                tb_x1 = (cab_w - side_t + eng) if miter else (cab_w - side_t)
                common_meta = (
                    ("engagement", eng),
                    ("capture", geo.capture),
                    ("setback", float(geo.setback)),
                    ("back_thickness", back_t),
                )
                capture_boxes = (
                    ("side_L", 0, AABB(side_t - eng, y0_exp, z0_exp, side_t, y1_exp, z1_exp)),
                    ("side_R", 0, AABB(cab_w - side_t, y0_exp, z0_exp, cab_w - side_t + eng, y1_exp, z1_exp)),
                    ("bottom", 2, AABB(tb_x0, y0_exp, bot_t - eng, tb_x1, y1_exp, bot_t)),
                    ("top", 2, AABB(tb_x0, y0_exp, cab_h - top_t, tb_x1, y1_exp, cab_h - top_t + eng)),
                )
                for host_id, axis_idx, exp_ov in capture_boxes:
                    mates.append(Mate(
                        host_id,
                        "back",
                        geo.capture,  # "rabbet" | "half_lap" | "dado"
                        expected_overlap=exp_ov,
                        meta=common_meta + (("wall_axis", axis_idx),),
                    ))
            for ic_id in interior_carcass_ids:
                mates.append(Mate(ic_id, "back", "butt_contact", contact_plane="y"))

    # ── 2. Drawer boxes from drawer_box_placement + drawer_part_offsets ───────
    box_material = (
        "baltic_birch_prefinished" if cfg.drawer_box_prefinished else "baltic_birch"
    )
    for bay_idx, (bay, bx) in enumerate(zip(bays, x_offsets)):
        opening_x0 = float(bx) + side_t
        opening_x1 = opening_x0 + float(bay.interior_width)
        for slot_idx, op in enumerate(bay.openings):
            if op.opening_type != "drawer":
                continue
            pl = drawer_box_placement(bay, slot_idx, bay_x=bx)
            dcfg = pl.drawer_config
            off = drawer_part_offsets(dcfg)
            jspec = dcfg.joinery

            bt = float(dcfg.side_thickness)
            fbt = float(dcfg.front_back_thickness)
            dbot_t = float(dcfg.bottom_thickness)
            bh = float(dcfg.box_height)
            side_len = float(dcfg.side_panel_length)
            fb_len = float(dcfg.front_back_panel_length)
            bot_w = float(dcfg.bottom_panel_width)
            bot_d = float(dcfg.bottom_panel_depth)

            prefix = f"bay{bay_idx}_slot{slot_idx}"
            id_sl = f"{prefix}_drawer_side_L"
            id_sr = f"{prefix}_drawer_side_R"
            id_sf = f"{prefix}_drawer_front"
            id_bk = f"{prefix}_drawer_back"
            id_bt = f"{prefix}_drawer_bottom"

            ox, oy, oz = off["side_L"]
            bb_sl = AABB(pl.x + ox, pl.y + oy, pl.z + oz,
                         pl.x + ox + bt, pl.y + oy + side_len, pl.z + oz + bh)
            ox, oy, oz = off["side_R"]
            bb_sr = AABB(pl.x + ox, pl.y + oy, pl.z + oz,
                         pl.x + ox + bt, pl.y + oy + side_len, pl.z + oz + bh)
            ox, oy, oz = off["sub_front"]
            bb_sf = AABB(pl.x + ox, pl.y + oy, pl.z + oz,
                         pl.x + ox + fb_len, pl.y + oy + fbt, pl.z + oz + bh)
            ox, oy, oz = off["back"]
            bb_bk = AABB(pl.x + ox, pl.y + oy, pl.z + oz,
                         pl.x + ox + fb_len, pl.y + oy + fbt, pl.z + oz + bh)
            ox, oy, oz = off["bottom"]
            bb_bt = AABB(pl.x + ox, pl.y + oy, pl.z + oz,
                         pl.x + ox + bot_w, pl.y + oy + bot_d, pl.z + oz + dbot_t)

            slide_meta = (
                ("slide_key", dcfg.slide_key),
                ("opening_x0", opening_x0),
                ("opening_x1", opening_x1),
                ("opening_depth", float(bay.drawer_opening_depth)),
                ("front_gap", float(dcfg.front_gap)),
                ("opening_z0", float(pl.opening_z)),
                ("opening_z1", float(pl.opening_z + pl.opening_height)),
            )

            panels.extend([
                Panel3D(
                    id=id_sl, canonical="drawer_box_side", role="drawer_box",
                    bay=bay_idx, slot=slot_idx, leaf=0, bbox=bb_sl,
                    axis_map=("y", "z", "x"),
                    finished_dims=(side_len, bh, bt),
                    core_dims=(side_len, bh, bt),
                    material=box_material, grain="",
                    meta=slide_meta,
                ),
                Panel3D(
                    id=id_sr, canonical="drawer_box_side", role="drawer_box",
                    bay=bay_idx, slot=slot_idx, leaf=1, bbox=bb_sr,
                    axis_map=("y", "z", "x"),
                    finished_dims=(side_len, bh, bt),
                    core_dims=(side_len, bh, bt),
                    material=box_material, grain="",
                ),
                Panel3D(
                    id=id_sf, canonical="drawer_box_front", role="drawer_box",
                    bay=bay_idx, slot=slot_idx, leaf=None, bbox=bb_sf,
                    axis_map=("x", "z", "y"),
                    finished_dims=(fb_len, bh, fbt),
                    core_dims=(fb_len, bh, fbt),
                    material=box_material, grain="",
                ),
                Panel3D(
                    id=id_bk, canonical="drawer_box_back", role="drawer_box",
                    bay=bay_idx, slot=slot_idx, leaf=None, bbox=bb_bk,
                    axis_map=("x", "z", "y"),
                    finished_dims=(fb_len, bh, fbt),
                    core_dims=(fb_len, bh, fbt),
                    material=box_material, grain="",
                ),
                Panel3D(
                    id=id_bt, canonical="drawer_box_bottom", role="drawer_box",
                    bay=bay_idx, slot=slot_idx, leaf=None, bbox=bb_bt,
                    axis_map=("x", "y", "z"),
                    finished_dims=(bot_w, bot_d, dbot_t),
                    core_dims=(bot_w, bot_d, dbot_t),
                    material=box_material, grain="",
                ),
            ])

            # 4 corner mates — expected overlaps derived from declared joinery spec
            bw = float(dcfg.box_width)
            bd = float(dcfg.box_depth)
            if jspec.style == DrawerJoineryStyle.BUTT:
                for sid, fid in (
                    (id_sl, id_sf),
                    (id_sr, id_sf),
                    (id_sl, id_bk),
                    (id_sr, id_bk),
                ):
                    mates.append(Mate(sid, fid, "butt_contact", contact_plane="x"))
            else:
                kind_map = {
                    DrawerJoineryStyle.HALF_LAP: "half_lap",
                    DrawerJoineryStyle.QQQ: "qqq_tongue",
                    DrawerJoineryStyle.DRAWER_LOCK: "drawer_lock",
                }
                mkind = kind_map[jspec.style]
                lip = float(jspec.lip)
                eng_x = float(jspec.engagement_x)
                cmeta: tuple[tuple[str, Any], ...] = (
                    ("lip", lip),
                    ("groove", float(dcfg.bottom_dado_depth)),
                    ("engagement_x", eng_x),
                )
                if jspec.laps_front:
                    corner_boxes = (
                        (id_sl, id_sf, AABB(pl.x, pl.y + lip, pl.z, pl.x + bt, pl.y + fbt, pl.z + bh)),
                        (id_sr, id_sf, AABB(pl.x + bw - bt, pl.y + lip, pl.z, pl.x + bw, pl.y + fbt, pl.z + bh)),
                        (id_sl, id_bk, AABB(pl.x, pl.y + bd - fbt, pl.z, pl.x + bt, pl.y + bd - lip, pl.z + bh)),
                        (id_sr, id_bk, AABB(pl.x + bw - bt, pl.y + bd - fbt, pl.z, pl.x + bw, pl.y + bd - lip, pl.z + bh)),
                    )
                else:
                    corner_boxes = (
                        (id_sl, id_sf, AABB(pl.x + bt - eng_x, pl.y, pl.z, pl.x + bt, pl.y + fbt, pl.z + bh)),
                        (id_sr, id_sf, AABB(pl.x + bw - bt, pl.y, pl.z, pl.x + bw - bt + eng_x, pl.y + fbt, pl.z + bh)),
                        (id_sl, id_bk, AABB(pl.x + bt - eng_x, pl.y + bd - fbt, pl.z, pl.x + bt, pl.y + bd, pl.z + bh)),
                        (id_sr, id_bk, AABB(pl.x + bw - bt, pl.y + bd - fbt, pl.z, pl.x + bw - bt + eng_x, pl.y + bd, pl.z + bh)),
                    )
                for sid, fid, exp_ov in corner_boxes:
                    mates.append(Mate(
                        sid, fid, mkind,
                        expected_overlap=exp_ov,
                        meta=cmeta,
                    ))

            # 4 bottom-groove mates — expected overlaps derived from dado depth & inset
            dado = float(dcfg.bottom_dado_depth)
            inset = float(dcfg.bottom_dado_inset)
            gz0 = pl.z + inset
            gz1 = gz0 + dbot_t
            bot_x0_exp = pl.x + bt - dado
            bot_x1_exp = pl.x + bw - bt + dado
            bot_y0_exp = pl.y + fbt - dado
            bot_y1_exp = pl.y + bd - fbt + dado
            side_y0_exp = pl.y + (float(jspec.lip) if jspec.laps_front else 0.0)
            side_y1_exp = pl.y + bd - (float(jspec.lip) if jspec.laps_front else 0.0)
            fb_x0_exp = pl.x + (0.0 if jspec.laps_front else (bt - float(jspec.engagement_x)))
            fb_x1_exp = pl.x + bw - (0.0 if jspec.laps_front else (bt - float(jspec.engagement_x)))
            groove_boxes = (
                (id_sl, 0, AABB(bot_x0_exp, max(bot_y0_exp, side_y0_exp), gz0, pl.x + bt, min(bot_y1_exp, side_y1_exp), gz1)),
                (id_sr, 0, AABB(pl.x + bw - bt, max(bot_y0_exp, side_y0_exp), gz0, bot_x1_exp, min(bot_y1_exp, side_y1_exp), gz1)),
                (id_sf, 1, AABB(max(bot_x0_exp, fb_x0_exp), bot_y0_exp, gz0, min(bot_x1_exp, fb_x1_exp), pl.y + fbt, gz1)),
                (id_bk, 1, AABB(max(bot_x0_exp, fb_x0_exp), pl.y + bd - fbt, gz0, min(bot_x1_exp, fb_x1_exp), bot_y1_exp, gz1)),
            )
            for wall_id, wall_axis, exp_ov in groove_boxes:
                mates.append(Mate(
                    id_bt, wall_id, "bottom_groove",
                    expected_overlap=exp_ov,
                    meta=(("dado_depth", dado), ("wall_axis", wall_axis)),
                ))

    # ── 3. Show faces, doors, and cap strips from face_layout ─────────────────
    fo = dict(face_overrides) if face_overrides else {}
    eff_top_style, _eff_bot_style = resolve_face_styles(
        bays[0],
        furniture_top=fo.get("furniture_top"),
        face_top_style=fo.get("face_top_style"),
        face_bottom_style=fo.get("face_bottom_style"),
    )
    has_any_openings = any(bool(b.openings) for b in bays)
    if has_any_openings or eff_top_style == "cap":
        layout = face_layout(bays, **fo)
        eff_gap = float(fo["face_gap"]) if fo.get("face_gap") is not None else float(cfg.face_gap_mm)

        for fp in layout:
            if fp.kind == "drawer_face":
                bb = AABB(
                    float(fp.x), -float(fp.thickness), float(fp.z),
                    float(fp.x + fp.width), 0.0, float(fp.z + fp.height),
                )
                panels.append(Panel3D(
                    id=f"bay{fp.bay}_face{fp.slot}",
                    canonical="false_front",
                    role="face",
                    bay=fp.bay,
                    slot=fp.slot,
                    leaf=fp.leaf,
                    bbox=bb,
                    axis_map=("x", "z", "y"),
                    finished_dims=(float(fp.width), float(fp.height), float(fp.thickness)),
                    core_dims=(
                        float(fp.width - 2.0 * band_t),
                        float(fp.height - 2.0 * band_t),
                        float(fp.thickness),
                    ),
                    material=cfg.face_material,
                    grain="length",
                    banded_edges=("all",),
                    meta=(("inset", False), ("face_gap_mm", eff_gap)),
                ))

            elif fp.kind == "door":
                bay_cfg = bays[fp.bay]
                op = bay_cfg.openings[fp.slot]
                hinge = get_hinge(op.hinge_key or bay_cfg.door_hinge)
                is_inset = hinge.overlay_type == OverlayType.INSET
                # Charlie's locked-in call #2: inset doors sit physically at
                # y ∈ [0, door_t] inside the opening; overlay doors sit at
                # y ∈ [-door_t, 0].
                if is_inset:
                    y0, y1 = 0.0, float(fp.thickness)
                else:
                    y0, y1 = -float(fp.thickness), 0.0
                bb = AABB(
                    float(fp.x), y0, float(fp.z),
                    float(fp.x + fp.width), y1, float(fp.z + fp.height),
                )
                # Doors swap length/width in the cutlist (vertical grain).
                panels.append(Panel3D(
                    id=f"bay{fp.bay}_door{fp.slot}_{fp.leaf}",
                    canonical="door",
                    role="door",
                    bay=fp.bay,
                    slot=fp.slot,
                    leaf=fp.leaf,
                    bbox=bb,
                    axis_map=("z", "x", "y"),
                    finished_dims=(float(fp.height), float(fp.width), float(fp.thickness)),
                    core_dims=(
                        float(fp.height - 2.0 * band_t),
                        float(fp.width - 2.0 * band_t),
                        float(fp.thickness),
                    ),
                    material=cfg.face_material,
                    grain="length",
                    banded_edges=("all",),
                    meta=(("inset", is_inset), ("face_gap_mm", eff_gap)),
                ))

            elif fp.kind == "top_cap":
                bb = AABB(
                    float(fp.x), -float(fp.thickness), float(fp.z),
                    float(fp.x + fp.width), 0.0, float(fp.z + fp.height),
                )
                panels.append(Panel3D(
                    id="top_front_cap",
                    canonical="top_front_cap",
                    role="cap",
                    bay=None,
                    slot=None,
                    leaf=None,
                    bbox=bb,
                    axis_map=("x", "z", "y"),
                    finished_dims=(float(fp.width), float(fp.height), float(fp.thickness)),
                    core_dims=(float(fp.width), float(fp.height), float(fp.thickness)),
                    material=cfg.face_material,
                    grain="length",
                    banded_edges=(),
                ))
                mates.append(Mate("top_front_cap", "top", "butt_contact", contact_plane="y"))

    # ── 4. Tier 2 machining & hardware features ───────────────────────────────
    panel_by_id: dict[str, Panel3D] = {p.id: p for p in panels}
    features: list[MachiningFeature] = []
    _compile_domino_mortises(
        cfg, panels, panel_by_id, n_bays, miter, features, caveats,
    )
    _compile_shelf_pins(cfg, panel_by_id, features)
    _compile_hinges(cfg, bays, panels, panel_by_id, n_bays, features)
    _compile_pulls_and_fasteners(cfg, bays, panels, panel_by_id, features)
    _compile_drawer_machining_and_runners(panels, panel_by_id, n_bays, features)

    return AssembledCabinet(
        config_snapshot=_snapshot_config(cfg),
        measured=measured,
        panels=tuple(panels),
        mates=tuple(mates),
        features=tuple(features),
        verified_joinery=verified_joinery,
        caveats=tuple(caveats),
    )


# ─── Tier 2 Feature Compilers ─────────────────────────────────────────────────


def _df500_ref_offset(thickness_mm: float) -> float:
    """Mortise-centre distance from a panel's reference face (DF 500 rule)."""
    return (
        DF500_BASE_HEIGHT_MM
        if thickness_mm >= BASE_REF_MIN_THICKNESS_MM
        else thickness_mm / 2.0
    )


def _compile_domino_mortises(
    cfg: CabinetConfig,
    panels: list[Panel3D],
    panel_by_id: dict[str, Panel3D],
    n_bays: int,
    miter: bool,
    features: list[MachiningFeature],
    caveats: list[str],
) -> None:
    """Emit paired Domino mortises for all floating-tenon carcass butt joints."""
    if cfg.carcass_joinery != CarcassJoinery.FLOATING_TENON:
        return

    if miter:
        caveats.append(
            "Mitered exterior corners (45° beveled ends) omit axis-aligned "
            "Domino mortise features; divider, shelf, and door-floor butt "
            "joints are still modeled."
        )

    side_t = float(cfg.side_thickness)
    size_key = carcass_domino_size_for_thickness(side_t)
    size = get_domino_size(size_key)
    spec = DominoSpec(size_key=size_key, max_spacing=150.0)
    span = float(cfg.interior_depth)
    positions = spec.positions_for_span(span)
    if not positions:
        return

    depth = float(size.mortise_depth_per_side)
    half_l = float(size.mortise_length) / 2.0
    half_w = float(size.mortise_width) / 2.0
    tenon_len = float(size.tenon_length)
    src_ref = f"Festool {size.machine} {size_key} (part {size.part_number})"

    base_meta = (
        ("domino_size", size_key),
        ("tenon_length", tenon_len),
        ("mortise_width", float(size.mortise_width)),
        ("mortise_length", float(size.mortise_length)),
    )

    def _emit_horizontal_joint(
        edge_p: Panel3D,
        face_p: Panel3D,
        end: Literal["left", "right"],
        ref_from_top: bool = False,
    ) -> None:
        edge_t = edge_p.bbox.size[2]
        off = _df500_ref_offset(edge_t)
        zc = (edge_p.bbox.z1 - off) if ref_from_top else (edge_p.bbox.z0 + off)
        z0, z1 = zc - half_w, zc + half_w

        if end == "left":
            ex0, ex1 = edge_p.bbox.x0, edge_p.bbox.x0 + depth
            e_axis: Literal["+x", "-x"] = "+x"
            fx0, fx1 = face_p.bbox.x1 - depth, face_p.bbox.x1
            f_axis: Literal["+x", "-x"] = "-x"
        else:
            ex0, ex1 = edge_p.bbox.x1 - depth, edge_p.bbox.x1
            e_axis = "-x"
            fx0, fx1 = face_p.bbox.x0, face_p.bbox.x0 + depth
            f_axis = "+x"

        for idx, yc in enumerate(positions):
            y0, y1 = yc - half_l, yc + half_l
            mate_id = f"domino_{edge_p.id}_{face_p.id}_{idx}"
            features.append(MachiningFeature(
                id=f"{mate_id}_edge",
                host_panel_id=edge_p.id,
                kind="domino_mortise",
                feature_class="paired_tenon",
                bbox=AABB(ex0, y0, z0, ex1, y1, z1),
                bore_axis=e_axis,
                depth_mm=depth,
                min_end_wall_mm=0.0,
                min_side_wall_mm=MIN_EDGE_MORTISE_SIDE_WALL_MM,
                mate_id=mate_id,
                sourced=True,
                source_ref=src_ref,
                meta=(("mortise_role", "edge"),) + base_meta,
            ))
            features.append(MachiningFeature(
                id=f"{mate_id}_face",
                host_panel_id=face_p.id,
                kind="domino_mortise",
                feature_class="paired_tenon",
                bbox=AABB(fx0, y0, z0, fx1, y1, z1),
                bore_axis=f_axis,
                depth_mm=depth,
                min_end_wall_mm=MIN_BLIND_BORE_END_WALL_MM,
                min_side_wall_mm=0.0,
                mate_id=mate_id,
                sourced=True,
                source_ref=src_ref,
                meta=(("mortise_role", "face"),) + base_meta,
            ))

    def _emit_divider_end_joint(
        div_p: Panel3D,
        face_p: Panel3D,
        end: Literal["bottom", "top"],
    ) -> None:
        div_t = div_p.bbox.size[0]
        xc = div_p.bbox.x0 + _df500_ref_offset(div_t)
        x0, x1 = xc - half_w, xc + half_w

        if end == "bottom":
            ez0, ez1 = div_p.bbox.z0, div_p.bbox.z0 + depth
            e_axis: Literal["+z", "-z"] = "+z"
            fz0, fz1 = face_p.bbox.z1 - depth, face_p.bbox.z1
            f_axis: Literal["+z", "-z"] = "-z"
        else:
            ez0, ez1 = div_p.bbox.z1 - depth, div_p.bbox.z1
            e_axis = "-z"
            fz0, fz1 = face_p.bbox.z0, face_p.bbox.z0 + depth
            f_axis = "+z"

        for idx, yc in enumerate(positions):
            y0, y1 = yc - half_l, yc + half_l
            mate_id = f"domino_{div_p.id}_{face_p.id}_{idx}"
            features.append(MachiningFeature(
                id=f"{mate_id}_edge",
                host_panel_id=div_p.id,
                kind="domino_mortise",
                feature_class="paired_tenon",
                bbox=AABB(x0, y0, ez0, x1, y1, ez1),
                bore_axis=e_axis,
                depth_mm=depth,
                min_end_wall_mm=0.0,
                min_side_wall_mm=MIN_EDGE_MORTISE_SIDE_WALL_MM,
                mate_id=mate_id,
                sourced=True,
                source_ref=src_ref,
                meta=(("mortise_role", "edge"),) + base_meta,
            ))
            features.append(MachiningFeature(
                id=f"{mate_id}_face",
                host_panel_id=face_p.id,
                kind="domino_mortise",
                feature_class="paired_tenon",
                bbox=AABB(x0, y0, fz0, x1, y1, fz1),
                bore_axis=f_axis,
                depth_mm=depth,
                min_end_wall_mm=MIN_BLIND_BORE_END_WALL_MM,
                min_side_wall_mm=0.0,
                mate_id=mate_id,
                sourced=True,
                source_ref=src_ref,
                meta=(("mortise_role", "face"),) + base_meta,
            ))

    side_l = panel_by_id.get("side_L")
    side_r = panel_by_id.get("side_R")
    bottom = panel_by_id.get("bottom")
    top = panel_by_id.get("top")

    if not miter and side_l is not None and side_r is not None:
        if bottom is not None:
            _emit_horizontal_joint(bottom, side_l, "left", ref_from_top=False)
            _emit_horizontal_joint(bottom, side_r, "right", ref_from_top=False)
        if top is not None:
            _emit_horizontal_joint(top, side_l, "left", ref_from_top=True)
            _emit_horizontal_joint(top, side_r, "right", ref_from_top=True)

    for p in panels:
        if p.role != "carcass":
            continue
        if p.id.startswith("divider_"):
            if bottom is not None:
                _emit_divider_end_joint(p, bottom, "bottom")
            if top is not None:
                _emit_divider_end_joint(p, top, "top")
        elif p.axis_map == ("x", "y", "z") and p.id not in ("bottom", "top"):
            # Fixed shelf or door floor
            if p.bay is None:
                lw = side_l
                rw = side_r
            else:
                lw = panel_by_id.get("side_L" if p.bay == 0 else f"divider_{p.bay - 1}")
                rw = panel_by_id.get(
                    "side_R" if p.bay == n_bays - 1 else f"divider_{p.bay}"
                )
            if lw is not None:
                _emit_horizontal_joint(p, lw, "left", ref_from_top=False)
            if rw is not None:
                _emit_horizontal_joint(p, rw, "right", ref_from_top=False)


def _compile_shelf_pins(
    cfg: CabinetConfig,
    panel_by_id: dict[str, Panel3D],
    features: list[MachiningFeature],
) -> None:
    """Emit System-32 adjustable shelf-pin blind bores on outer sides."""
    if not getattr(cfg, "adj_shelf_holes", False):
        return
    spacing = float(cfg.shelf_pin_spacing)
    if spacing <= 0.0:
        return

    side_l = panel_by_id.get("side_L")
    side_r = panel_by_id.get("side_R")
    dia = float(cfg.shelf_pin_diameter)
    rad = dia / 2.0
    depth = float(cfg.shelf_pin_depth)
    inset = float(cfg.shelf_pin_row_inset)
    rear_ref = float(cfg.interior_depth)
    start_z = float(cfg.shelf_pin_start_z)
    end_z = float(cfg.shelf_pin_end_z)
    src_ref = "System-32 5 mm shelf pin (37 mm setback, 32 mm pitch)"

    rows = (("front", inset), ("rear", rear_ref - inset))
    z = start_z
    k = 0
    while z <= end_z + 1e-6:
        for row_name, y in rows:
            meta = (
                ("row", row_name),
                ("diameter_mm", dia),
                ("center_y", y),
                ("center_z", z),
            )
            if side_l is not None:
                features.append(MachiningFeature(
                    id=f"shelf_pin_side_L_{row_name}_{k}",
                    host_panel_id="side_L",
                    kind="shelf_pin",
                    feature_class="blind_bore",
                    bbox=AABB(
                        side_l.bbox.x1 - depth, y - rad, z - rad,
                        side_l.bbox.x1, y + rad, z + rad,
                    ),
                    bore_axis="-x",
                    depth_mm=depth,
                    min_end_wall_mm=MIN_BLIND_BORE_END_WALL_MM,
                    min_side_wall_mm=0.0,
                    coincident_ok_with=("hinge_plate_pilot",),
                    sourced=True,
                    source_ref=src_ref,
                    meta=meta,
                ))
            if side_r is not None:
                features.append(MachiningFeature(
                    id=f"shelf_pin_side_R_{row_name}_{k}",
                    host_panel_id="side_R",
                    kind="shelf_pin",
                    feature_class="blind_bore",
                    bbox=AABB(
                        side_r.bbox.x0, y - rad, z - rad,
                        side_r.bbox.x0 + depth, y + rad, z + rad,
                    ),
                    bore_axis="+x",
                    depth_mm=depth,
                    min_end_wall_mm=MIN_BLIND_BORE_END_WALL_MM,
                    min_side_wall_mm=0.0,
                    coincident_ok_with=("hinge_plate_pilot",),
                    sourced=True,
                    source_ref=src_ref,
                    meta=meta,
                ))
        k += 1
        z = start_z + spacing * k


def _compile_hinges(
    cfg: CabinetConfig,
    bays: list[CabinetConfig],
    panels: list[Panel3D],
    panel_by_id: dict[str, Panel3D],
    n_bays: int,
    features: list[MachiningFeature],
) -> None:
    """Emit door hinge cups and paired 173L8100 System-32 mounting-plate pilots."""
    door_panels = [p for p in panels if p.role == "door"]
    if not door_panels:
        return

    # Count leaves per (bay, slot) to distinguish single vs pair doors.
    leaf_counts: dict[tuple[int, int], int] = {}
    for dp in door_panels:
        if dp.bay is not None and dp.slot is not None:
            key = (dp.bay, dp.slot)
            leaf_counts[key] = leaf_counts.get(key, 0) + 1

    pilot_r = HINGE_PLATE_PILOT_DIAMETER_MM / 2.0
    pilot_d = HINGE_PLATE_PILOT_DEPTH_MM
    half_pitch = HINGE_PLATE_PILOT_SPACING_MM / 2.0

    for dp in door_panels:
        if dp.bay is None or dp.slot is None:
            continue
        bay_cfg = bays[dp.bay]
        op = bay_cfg.openings[dp.slot]
        hinge = get_hinge(op.hinge_key or bay_cfg.door_hinge)
        n_leaves = leaf_counts.get((dp.bay, dp.slot), 1)
        leaf_idx = dp.leaf if dp.leaf is not None else 0
        default_hs = op.hinge_side or cfg.door_hinge_side
        hinge_side = door_leaf_hinge_side(leaf_idx, n_leaves, default=default_hs)

        door_h = dp.bbox.z1 - dp.bbox.z0
        door_t = dp.bbox.size[1]
        cup_r = float(hinge.cup_diameter) / 2.0
        cup_d = float(hinge.cup_depth)
        cup_x = (
            dp.bbox.x0 + float(hinge.cup_boring_distance)
            if hinge_side == "left"
            else dp.bbox.x1 - float(hinge.cup_boring_distance)
        )
        cup_src = f"Blum {hinge.part_number or hinge.name} 35 mm cup"

        # Hinge-side carcass wall and System-32 setback (37 mm; + door_t for inset).
        is_inset = dp.get_meta("inset", hinge.overlay_type == OverlayType.INSET)
        plate_y = HINGE_PLATE_SETBACK_MM + (door_t if is_inset else 0.0)
        plate_src = (
            f"Blum {hinge.mounting_plate_part or '173L8100'} mounting plate "
            f"({plate_y:g} mm System-32 setback)"
        )
        if hinge_side == "left":
            wall_id = "side_L" if dp.bay == 0 else f"divider_{dp.bay - 1}"
            wall_panel = panel_by_id.get(wall_id)
            wall_axis: Literal["+x", "-x"] = "-x"
        else:
            wall_id = "side_R" if dp.bay == n_bays - 1 else f"divider_{dp.bay}"
            wall_panel = panel_by_id.get(wall_id)
            wall_axis = "+x"

        for hi, z_local in enumerate(hinge.hinge_positions(door_h)):
            hz = dp.bbox.z0 + float(z_local)
            features.append(MachiningFeature(
                id=f"hinge_cup_{dp.id}_{hi}",
                host_panel_id=dp.id,
                kind="hinge_cup",
                feature_class="blind_bore",
                bbox=AABB(
                    cup_x - cup_r, dp.bbox.y1 - cup_d, hz - cup_r,
                    cup_x + cup_r, dp.bbox.y1, hz + cup_r,
                ),
                bore_axis="-y",
                depth_mm=cup_d,
                min_end_wall_mm=MIN_BLIND_BORE_END_WALL_MM,
                min_side_wall_mm=0.0,
                sourced=True,
                source_ref=cup_src,
                meta=(
                    ("hinge_index", hi),
                    ("hinge_side", hinge_side),
                    ("diameter_mm", float(hinge.cup_diameter)),
                    ("center_x", cup_x),
                    ("center_z", hz),
                ),
            ))

            if wall_panel is not None:
                if wall_axis == "-x":
                    px0, px1 = wall_panel.bbox.x1 - pilot_d, wall_panel.bbox.x1
                else:
                    px0, px1 = wall_panel.bbox.x0, wall_panel.bbox.x0 + pilot_d
                for p_lbl, dz in (("lo", -half_pitch), ("hi", half_pitch)):
                    pz = hz + dz
                    features.append(MachiningFeature(
                        id=f"hinge_plate_{dp.id}_{hi}_{p_lbl}",
                        host_panel_id=wall_id,
                        kind="hinge_plate_pilot",
                        feature_class="blind_bore",
                        bbox=AABB(
                            px0, plate_y - pilot_r, pz - pilot_r,
                            px1, plate_y + pilot_r, pz + pilot_r,
                        ),
                        bore_axis=wall_axis,
                        depth_mm=pilot_d,
                        min_end_wall_mm=MIN_BLIND_BORE_END_WALL_MM,
                        min_side_wall_mm=0.0,
                        coincident_ok_with=("shelf_pin",),
                        sourced=True,
                        source_ref=plate_src,
                        meta=(
                            ("hinge_index", hi),
                            ("door_id", dp.id),
                            ("pilot_offset_z", dz),
                            ("diameter_mm", HINGE_PLATE_PILOT_DIAMETER_MM),
                            ("center_y", plate_y),
                            ("center_z", pz),
                        ),
                    ))


def _compile_pulls_and_fasteners(
    cfg: CabinetConfig,
    bays: list[CabinetConfig],
    panels: list[Panel3D],
    panel_by_id: dict[str, Panel3D],
    features: list[MachiningFeature],
) -> None:
    """Emit pull bores, pull screws, and drawer false-front mounting screws."""
    # Count door leaves per (bay, slot) for door_leaf_pull_x.
    leaf_counts: dict[tuple[int, int], int] = {}
    for p in panels:
        if p.role == "door" and p.bay is not None and p.slot is not None:
            key = (p.bay, p.slot)
            leaf_counts[key] = leaf_counts.get(key, 0) + 1

    for p in panels:
        if p.role not in ("face", "door"):
            continue
        face_w = p.bbox.size[0]
        face_h = p.bbox.size[2]
        face_t = p.bbox.size[1]
        if face_w <= 0.0 or face_h <= 0.0:
            continue

        backer_panel: Optional[Panel3D] = None
        front_gap = 0.0
        if p.role == "face" and p.bay is not None and p.slot is not None:
            backer_panel = panel_by_id.get(f"bay{p.bay}_slot{p.slot}_drawer_front")
            side_l = panel_by_id.get(f"bay{p.bay}_slot{p.slot}_drawer_side_L")
            if side_l is not None:
                front_gap = float(side_l.get_meta("front_gap", 2.0))

        # ── 1. Pull bores & pull screws ───────────────────────────────────────
        pull_key = cfg.drawer_pull if p.role == "face" else cfg.door_pull
        if pull_key:
            pull = get_pull(pull_key)
            if pull.mount_style is not MountStyle.FLUSH:
                x_override: Optional[float] = None
                if p.role == "door" and p.bay is not None and p.slot is not None:
                    bay_cfg = bays[p.bay]
                    op = bay_cfg.openings[p.slot]
                    n_leaves = leaf_counts.get((p.bay, p.slot), 1)
                    leaf_idx = p.leaf if p.leaf is not None else 0
                    default_hs = op.hinge_side or cfg.door_hinge_side
                    x_override = door_leaf_pull_x(
                        face_w,
                        pull,
                        leaf_idx,
                        n_leaves,
                        hinge_side=default_hs,
                        inset_mm=cfg.door_pull_inset_mm,
                    )
                backer_t = (
                    backer_panel.bbox.size[1]
                    if backer_panel is not None
                    else (float(cfg.drawer_box_thickness) if p.role == "face" else 0.0)
                )
                plan = drill_plan_for_face(
                    face_w,
                    face_h,
                    pull,
                    pull_key,
                    label=p.id,
                    face_thickness_mm=face_t,
                    backer_thickness_mm=backer_t,
                    x_override_mm=x_override,
                    edge_band_mode=cfg.edge_band_mode,
                    edge_band_thickness_mm=cfg.edge_band_thickness_mm,
                )

                # Vertical bar pulls on doors space their two bores vertically.
                if (
                    p.role == "door"
                    and x_override is not None
                    and door_pull_is_vertical(pull)
                    and len(pull.hole_offsets_from_center) > 1
                ):
                    cz_local = face_h / 2.0
                    local_holes = [
                        (x_override, cz_local + dz)
                        for dz in pull.hole_offsets_from_center
                    ]
                else:
                    local_holes = [
                        (h.x_from_left_mm, h.z_from_bottom_mm) for h in plan.holes
                    ]

                dia = float(pull.bore_diameter)
                rad = dia / 2.0
                pull_src = f"Pull {pull.brand} {pull.model_number} ({pull_key})"

                for hi, (hx_l, hz_l) in enumerate(local_holes):
                    hx = p.bbox.x0 + hx_l
                    hz = p.bbox.z0 + hz_l
                    hole_bb = AABB(
                        hx - rad, p.bbox.y0, hz - rad,
                        hx + rad, p.bbox.y1, hz + rad,
                    )
                    features.append(MachiningFeature(
                        id=f"pull_bore_{p.id}_{hi}",
                        host_panel_id=p.id,
                        kind="pull_bore",
                        feature_class="through_bore",
                        bbox=hole_bb,
                        bore_axis="+y",
                        depth_mm=face_t,
                        min_end_wall_mm=0.0,
                        min_side_wall_mm=0.0,
                        coincident_ok_with=("pull_screw",),
                        sourced=True,
                        source_ref=pull_src,
                        meta=(
                            ("pull_key", pull_key),
                            ("diameter_mm", dia),
                            ("center_x", hx),
                            ("center_z", hz),
                        ),
                    ))
                    if plan.screw is not None:
                        screw = plan.screw
                        features.append(MachiningFeature(
                            id=f"pull_screw_{p.id}_{hi}",
                            host_panel_id=p.id,
                            kind="pull_screw",
                            feature_class="through_bore",
                            bbox=hole_bb,
                            bore_axis="+y",
                            depth_mm=float(screw.length_mm),
                            min_end_wall_mm=0.0,
                            min_side_wall_mm=0.0,
                            coincident_ok_with=("pull_bore",),
                            sourced=True,
                            source_ref=(
                                f"Pull screw {screw.thread} x {screw.length_label} "
                                f"({pull_key})"
                            ),
                            meta=(
                                ("pull_key", pull_key),
                                ("screw_thread", screw.thread),
                                ("screw_length_mm", float(screw.length_mm)),
                                ("backer_panel_id", backer_panel.id if backer_panel is not None else None),
                                ("front_gap_mm", front_gap),
                                ("thread_depth_mm", pull.thread_depth_mm),
                                ("min_engagement_mm", float(MIN_THREAD_ENGAGEMENT_MM)),
                                ("diameter_mm", dia),
                                ("center_x", hx),
                                ("center_z", hz),
                            ),
                        ))

        # ── 2. False-front mounting screws (2 per drawer false front) ─────────
        if p.role == "face" and backer_panel is not None:
            box_t = backer_panel.bbox.size[1]
            try:
                ff_plan = drawer_front_screw_plan(box_t, face_t)
                screw_len = float(ff_plan.length_mm)
                screw_sku = ff_plan.sku
                screw_label = ff_plan.imperial_label
            except ValueError:
                fallback = STOCKED_DRAWER_FRONT_SCREWS[0]
                screw_len = float(fallback.length_mm)
                screw_sku = fallback.sku
                screw_label = fallback.imperial_label

            pen = screw_len - box_t
            bf_w = backer_panel.bbox.size[0]
            bf_h = backer_panel.bbox.size[2]
            inset_x = min(35.0, bf_w * 0.15)
            rad = FALSE_FRONT_SCREW_SHANK_DIAMETER_MM / 2.0

            x_lo = max(p.bbox.x0 + rad + 5.0, backer_panel.bbox.x0 + inset_x)
            x_hi = min(p.bbox.x1 - rad - 5.0, backer_panel.bbox.x1 - inset_x)
            if x_hi < x_lo:
                x_mid = (p.bbox.x0 + p.bbox.x1) * 0.5
                x_lo = x_hi = x_mid

            # Upper quarter of drawer box front: clears bottom groove & centered pulls.
            sz_target = backer_panel.bbox.z0 + max(bf_h * 0.75, bf_h - 20.0)
            sz_min = max(p.bbox.z0 + rad + 5.0, backer_panel.bbox.z0 + rad + 5.0)
            sz_max = min(p.bbox.z1 - rad - 5.0, backer_panel.bbox.z1 - rad - 5.0)
            if sz_max < sz_min:
                sz = (p.bbox.z0 + p.bbox.z1) * 0.5
            else:
                sz = min(max(sz_target, sz_min), sz_max)

            ff_src = f"#8 x {screw_label} pan-head false-front screw ({screw_sku})"
            for side_lbl, sx in (("L", x_lo), ("R", x_hi)):
                features.append(MachiningFeature(
                    id=f"false_front_screw_{p.id}_{side_lbl}",
                    host_panel_id=p.id,
                    kind="false_front_screw",
                    feature_class="blind_bore",
                    bbox=AABB(
                        sx - rad, p.bbox.y1 - pen, sz - rad,
                        sx + rad, p.bbox.y1, sz + rad,
                    ),
                    bore_axis="-y",
                    depth_mm=pen,
                    min_end_wall_mm=DRAWER_FRONT_SCREW_MIN_CLEARANCE_MM,
                    min_side_wall_mm=0.0,
                    sourced=True,
                    source_ref=ff_src,
                    meta=(
                        ("screw_sku", screw_sku),
                        ("screw_length_mm", screw_len),
                        ("box_front_id", backer_panel.id),
                        ("diameter_mm", FALSE_FRONT_SCREW_SHANK_DIAMETER_MM),
                        ("center_x", sx),
                        ("center_z", sz),
                    ),
                ))


def _compile_drawer_machining_and_runners(
    panels: list[Panel3D],
    panel_by_id: dict[str, Panel3D],
    n_bays: int,
    features: list[MachiningFeature],
) -> None:
    """Emit Blum rear notches (cutaways) and runner clearance envelopes."""
    t_env = RUNNER_ENVELOPE_THICKNESS_MM
    for p in panels:
        if p.canonical != "drawer_box_side" or p.leaf != 0:
            continue
        if p.bay is None or p.slot is None:
            continue
        slide_key = p.get_meta("slide_key")
        if not slide_key:
            continue
        slide = get_slide(slide_key)
        prefix = f"bay{p.bay}_slot{p.slot}"

        # 1. Blum rear notches on drawer_box_back (when slide.back_machining is set)
        if slide.back_machining is not None:
            bk = panel_by_id.get(f"{prefix}_drawer_back")
            if bk is not None:
                bm = slide.back_machining
                nw = float(bm.notch_min_width_mm)
                nh = float(bm.notch_height_mm)
                bk_t = bk.bbox.size[1]
                notch_src = "Blum INST-TDM563H-563 05.16 p2"
                for side_lbl, nx0, nx1 in (
                    ("L", bk.bbox.x0, bk.bbox.x0 + nw),
                    ("R", bk.bbox.x1 - nw, bk.bbox.x1),
                ):
                    features.append(MachiningFeature(
                        id=f"blum_rear_notch_{prefix}_{side_lbl}",
                        host_panel_id=bk.id,
                        kind="blum_rear_notch",
                        feature_class="cutaway",
                        bbox=AABB(
                            nx0, bk.bbox.y0, bk.bbox.z0,
                            nx1, bk.bbox.y1, bk.bbox.z0 + nh,
                        ),
                        bore_axis="+y",
                        depth_mm=bk_t,
                        min_end_wall_mm=0.0,
                        min_side_wall_mm=0.0,
                        sourced=True,
                        source_ref=notch_src,
                        meta=(
                            ("side", side_lbl),
                            ("notch_width_mm", nw),
                            ("notch_height_mm", nh),
                            ("template_part", bm.template_part),
                        ),
                    ))

        # 2. Runner clearance envelopes along the bay's left & right walls
        #    (slide mounting-screw coordinates are unsourced -> sourced=False)
        z0 = float(p.get_meta("opening_z0", p.bbox.z0))
        z1 = float(p.bbox.z1)
        y0 = float(p.bbox.y0)
        y1 = float(p.bbox.y1)
        lw_id = "side_L" if p.bay == 0 else f"divider_{p.bay - 1}"
        rw_id = "side_R" if p.bay == n_bays - 1 else f"divider_{p.bay}"
        env_src = (
            f"{slide.name} runner clearance envelope "
            "(slide screw coordinates unsourced)"
        )
        env_meta = (
            ("slide_key", slide_key),
            ("bay", p.bay),
            ("slot", p.slot),
        )
        lw = panel_by_id.get(lw_id)
        if lw is not None:
            features.append(MachiningFeature(
                id=f"runner_env_{prefix}_L",
                host_panel_id=lw_id,
                kind="runner_envelope",
                feature_class="clearance_volume",
                bbox=AABB(
                    lw.bbox.x1 - t_env,
                    max(y0, lw.bbox.y0),
                    max(z0, lw.bbox.z0),
                    lw.bbox.x1,
                    min(y1, lw.bbox.y1),
                    min(z1, lw.bbox.z1),
                ),
                bore_axis="-x",
                depth_mm=0.0,
                min_end_wall_mm=0.0,
                min_side_wall_mm=0.0,
                sourced=False,
                source_ref=env_src,
                meta=env_meta,
            ))
        rw = panel_by_id.get(rw_id)
        if rw is not None:
            features.append(MachiningFeature(
                id=f"runner_env_{prefix}_R",
                host_panel_id=rw_id,
                kind="runner_envelope",
                feature_class="clearance_volume",
                bbox=AABB(
                    rw.bbox.x0,
                    max(y0, rw.bbox.y0),
                    max(z0, rw.bbox.z0),
                    rw.bbox.x0 + t_env,
                    min(y1, rw.bbox.y1),
                    min(z1, rw.bbox.z1),
                ),
                bore_axis="+x",
                depth_mm=0.0,
                min_end_wall_mm=0.0,
                min_side_wall_mm=0.0,
                sourced=False,
                source_ref=env_src,
                meta=env_meta,
            ))


# ─── Tier 1 Virtual Dry-Fit Verifier ──────────────────────────────────────────


def _axis_bounds(bb: AABB, axis: str) -> tuple[float, float]:
    if axis == "x":
        return bb.x0, bb.x1
    if axis == "y":
        return bb.y0, bb.y1
    return bb.z0, bb.z1


def verify_assembly(assembled: AssembledCabinet) -> list[DryFitIssue]:
    """Run Tier 1 pure-Python virtual dry-fit checks on an ``AssembledCabinet``.

    Non-circular by construction: every predicate measures directly from
    ``Panel3D.bbox`` and checks against external physical specs
    (``DrawerSlideSpec``, ``BLUM_UNDERMOUNT_WIDTH_DEDUCTION``, joinery wall
    limits, contact closure, and non-overlap).
    """
    issues: list[DryFitIssue] = []
    panels = assembled.panels
    by_id: dict[str, Panel3D] = {p.id: p for p in panels}

    # Index mates by unordered pair of panel IDs for O(1) lookup.
    mate_by_pair: dict[frozenset[str], Mate] = {
        frozenset((m.panel_a, m.panel_b)): m for m in assembled.mates
    }

    # ── 1. Unintended pairwise overlap (per-axis linear penetration > 0.05 mm)
    n = len(panels)
    for i in range(n):
        pa = panels[i]
        ba = pa.bbox
        for j in range(i + 1, n):
            pb = panels[j]
            if (
                not assembled.verified_joinery
                and pa.role in ("carcass", "back")
                and pb.role in ("carcass", "back")
            ):
                continue
            mate = mate_by_pair.get(frozenset((pa.id, pb.id)))
            if mate is not None and mate.kind != "butt_contact":
                continue
            dx, dy, dz = ba.overlap_extents(pb.bbox)
            pen = min(dx, dy, dz)
            if pen > DEFAULT_TOL_MM:
                issues.append(DryFitIssue(
                    severity="error",
                    code="panel_overlap",
                    message=(
                        f"Panels '{pa.id}' and '{pb.id}' overlap by "
                        f"{dx:.2f}×{dy:.2f}×{dz:.2f} mm (min axis penetration "
                        f"{pen:.2f} mm > {DEFAULT_TOL_MM:g} mm)."
                    ),
                    panel_ids=(pa.id, pb.id),
                    measured=pen,
                    limit=DEFAULT_TOL_MM,
                ))

    # ── 2. ButtContact closure & 3. Interlocking OverlapBox + invariants ──────
    for m in assembled.mates:
        pa = by_id.get(m.panel_a)
        pb = by_id.get(m.panel_b)
        if pa is None or pb is None:
            continue
        tol = m.tol_mm

        if m.kind == "butt_contact":
            plane = m.contact_plane or "x"
            a0, a1 = _axis_bounds(pa.bbox, plane)
            b0, b1 = _axis_bounds(pb.bbox, plane)
            gap = max(a0, b0) - min(a1, b1)
            if gap > tol:
                issues.append(DryFitIssue(
                    severity="error",
                    code="butt_contact_gap",
                    message=(
                        f"Butt contact between '{pa.id}' and '{pb.id}' along "
                        f"{plane}-axis has a {gap:.2f} mm gap (> {tol:g} mm)."
                    ),
                    panel_ids=(pa.id, pb.id),
                    measured=gap,
                    limit=tol,
                ))
            else:
                # Verify positive contact area on the two in-plane axes.
                ov = pa.bbox.overlap_extents(pb.bbox)
                in_plane = [
                    ov[idx] for idx, ax in enumerate(("x", "y", "z")) if ax != plane
                ]
                min_span = min(in_plane)
                if min_span <= tol:
                    issues.append(DryFitIssue(
                        severity="error",
                        code="butt_contact_gap",
                        message=(
                            f"Butt contact between '{pa.id}' and '{pb.id}' along "
                            f"{plane}-axis has zero contact area (min in-plane "
                            f"overlap {min_span:.2f} mm)."
                        ),
                        panel_ids=(pa.id, pb.id),
                        measured=min_span,
                        limit=tol,
                    ))
        else:
            # Interlocking joint or miter_corner: check 6-face OverlapBox match.
            actual = pa.bbox.intersection_box(pb.bbox)
            exp = m.expected_overlap
            if actual is None or exp is None:
                issues.append(DryFitIssue(
                    severity="error",
                    code="joint_overlap_mismatch",
                    message=(
                        f"Interlocking '{m.kind}' mate between '{pa.id}' and "
                        f"'{pb.id}' has no actual 3D overlap."
                    ),
                    panel_ids=(pa.id, pb.id),
                    measured=0.0,
                    limit=tol,
                ))
            else:
                max_err = max(
                    abs(actual.x0 - exp.x0),
                    abs(actual.y0 - exp.y0),
                    abs(actual.z0 - exp.z0),
                    abs(actual.x1 - exp.x1),
                    abs(actual.y1 - exp.y1),
                    abs(actual.z1 - exp.z1),
                )
                if max_err > tol:
                    issues.append(DryFitIssue(
                        severity="error",
                        code="joint_overlap_mismatch",
                        message=(
                            f"Interlocking '{m.kind}' mate between '{pa.id}' and "
                            f"'{pb.id}' deviates from expected OverlapBox by "
                            f"{max_err:.2f} mm (> {tol:g} mm)."
                        ),
                        panel_ids=(pa.id, pb.id),
                        measured=max_err,
                        limit=tol,
                    ))

            # Explicit joinery-spec invariants measured from panel bboxes.
            _check_joint_spec_invariants(m, pa, pb, actual, issues)

    # ── 4. Non-circular drawer-box clearance checks ───────────────────────────
    _check_drawer_box_clearances(panels, issues)

    # ── 5. Face stack vertical tiling checks ──────────────────────────────────
    _check_face_stack_tiling(panels, issues)

    # ── 6. Tier 2 machining & hardware feature checks (bucketed by host) ──────
    if assembled.features:
        _verify_tier2_features(assembled, by_id, issues)

    return issues


def _check_joint_spec_invariants(
    m: Mate,
    pa: Panel3D,
    pb: Panel3D,
    actual: Optional[AABB],
    issues: list[DryFitIssue],
) -> None:
    """Verify physical wall/thickness invariants on interlocking mates."""
    tol = m.tol_mm

    if m.kind == "qqq_tongue":
        # pa = drawer side (thickness along X), pb = drawer front/back (thickness along Y)
        t_s = pa.bbox.size[0]
        t_fb = pb.bbox.size[1]
        if t_fb < t_s - tol:
            issues.append(DryFitIssue(
                severity="error",
                code="joint_spec_invariant",
                message=(
                    f"QQQ joint between '{pa.id}' and '{pb.id}' requires "
                    f"front/back thickness ({t_fb:.2f} mm) >= side thickness "
                    f"({t_s:.2f} mm)."
                ),
                panel_ids=(pa.id, pb.id),
                measured=t_fb,
                limit=t_s,
            ))

    elif m.kind == "drawer_lock":
        # pa = drawer side, pb = drawer front/back (thickness along Y)
        t_fb = pb.bbox.size[1]
        lip = m.get_meta("lip")
        groove = m.get_meta("groove")
        if lip is not None and groove is not None:
            remaining = t_fb - float(groove)
            if remaining < float(lip) - tol:
                issues.append(DryFitIssue(
                    severity="error",
                    code="joint_spec_invariant",
                    message=(
                        f"Drawer-lock joint between '{pa.id}' and '{pb.id}': "
                        f"t_fb - groove ({remaining:.2f} mm) < lip "
                        f"({float(lip):.2f} mm) — bottom groove cuts into lock lip."
                    ),
                    panel_ids=(pa.id, pb.id),
                    measured=remaining,
                    limit=float(lip),
                ))

    elif m.kind in ("rabbet", "dado", "half_lap") and pb.role == "back":
        wall_axis = m.get_meta("wall_axis")
        if wall_axis is not None and actual is not None:
            host_t = pa.bbox.size[wall_axis]
            eng = actual.size[wall_axis]
            wall_left = host_t - eng
            if wall_left < MIN_CAPTURE_WALL_MM - tol:
                issues.append(DryFitIssue(
                    severity="error",
                    code="joint_spec_invariant",
                    message=(
                        f"Back {m.kind} in '{pa.id}' leaves only "
                        f"{wall_left:.2f} mm wall (< {MIN_CAPTURE_WALL_MM:g} mm)."
                    ),
                    panel_ids=(pa.id, pb.id),
                    measured=wall_left,
                    limit=MIN_CAPTURE_WALL_MM,
                ))
        if m.kind == "half_lap":
            back_t = pb.bbox.size[1]
            if back_t < HALF_LAP_MIN_BACK_MM - tol:
                issues.append(DryFitIssue(
                    severity="error",
                    code="joint_spec_invariant",
                    message=(
                        f"Half-lap back '{pb.id}' thickness {back_t:.2f} mm "
                        f"< minimum {HALF_LAP_MIN_BACK_MM:g} mm."
                    ),
                    panel_ids=(pa.id, pb.id),
                    measured=back_t,
                    limit=HALF_LAP_MIN_BACK_MM,
                ))

    elif m.kind == "bottom_groove":
        wall_axis = m.get_meta("wall_axis")
        if wall_axis is not None and actual is not None:
            wall_t = pb.bbox.size[wall_axis]
            groove_d = actual.size[wall_axis]
            wall_left = wall_t - groove_d
            if wall_left < MIN_DRAWER_GROOVE_WALL_MM - tol:
                issues.append(DryFitIssue(
                    severity="error",
                    code="joint_spec_invariant",
                    message=(
                        f"Drawer bottom groove in '{pb.id}' leaves only "
                        f"{wall_left:.2f} mm wall (< {MIN_DRAWER_GROOVE_WALL_MM:g} mm)."
                    ),
                    panel_ids=(pa.id, pb.id),
                    measured=wall_left,
                    limit=MIN_DRAWER_GROOVE_WALL_MM,
                ))

    elif m.kind == "miter_corner":
        if not (pa.bevel_ends and pb.bevel_ends):
            issues.append(DryFitIssue(
                severity="error",
                code="joint_spec_invariant",
                message=(
                    f"Miter corner between '{pa.id}' and '{pb.id}' requires "
                    "bevel_ends=True on both panels."
                ),
                panel_ids=(pa.id, pb.id),
            ))
        else:
            # Side thickness (X) must equal top/bottom thickness (Z) for a 45° miter.
            t_a = pa.bbox.size[0]
            t_b = pb.bbox.size[2]
            if abs(t_a - t_b) > tol:
                issues.append(DryFitIssue(
                    severity="error",
                    code="joint_spec_invariant",
                    message=(
                        f"Miter corner between '{pa.id}' ({t_a:.2f} mm) and "
                        f"'{pb.id}' ({t_b:.2f} mm) requires equal panel thicknesses."
                    ),
                    panel_ids=(pa.id, pb.id),
                    measured=abs(t_a - t_b),
                    limit=tol,
                ))


def _check_drawer_box_clearances(
    panels: tuple[Panel3D, ...],
    issues: list[DryFitIssue],
) -> None:
    """Measure drawer-box clearances from 3D bboxes against external slide specs."""
    boxes: dict[tuple[int, int], dict[str, Panel3D]] = {}
    for p in panels:
        if p.role != "drawer_box" or p.bay is None or p.slot is None:
            continue
        key = (p.bay, p.slot)
        grp = boxes.setdefault(key, {})
        if p.canonical == "drawer_box_side":
            grp["side_L" if p.leaf == 0 else "side_R"] = p
        elif p.canonical == "drawer_box_front":
            grp["front"] = p
        elif p.canonical == "drawer_box_back":
            grp["back"] = p

    for (_bay, _slot), grp in sorted(boxes.items()):
        side_l = grp.get("side_L")
        side_r = grp.get("side_R")
        front = grp.get("front")
        back = grp.get("back")
        if not (side_l and side_r and front and back):
            continue

        slide_key = side_l.get_meta("slide_key")
        opening_x0 = side_l.get_meta("opening_x0")
        opening_x1 = side_l.get_meta("opening_x1")
        opening_depth = side_l.get_meta("opening_depth")
        if slide_key is None or opening_x0 is None or opening_x1 is None:
            continue

        slide = get_slide(slide_key)
        opening_w = float(opening_x1) - float(opening_x0)
        box_inside_w = side_r.bbox.x0 - side_l.bbox.x1
        box_outside_w = side_r.bbox.x1 - side_l.bbox.x0
        side_t = side_l.bbox.x1 - side_l.bbox.x0
        left_air = side_l.bbox.x0 - float(opening_x0)
        right_air = float(opening_x1) - side_r.bbox.x1

        if left_air < -DEFAULT_TOL_MM or right_air < -DEFAULT_TOL_MM:
            issues.append(DryFitIssue(
                severity="error",
                code="drawer_side_clearance",
                message=(
                    f"Drawer box '{side_l.id}'/'{side_r.id}' exceeds opening "
                    f"width (air gaps L={left_air:.2f} mm, R={right_air:.2f} mm)."
                ),
                panel_ids=(side_l.id, side_r.id),
                measured=min(left_air, right_air),
                limit=0.0,
            ))
        elif slide.clearance_reference is ClearanceReference.INSIDE:
            per_side_inside = (opening_w - box_inside_w) / 2.0
            if (
                per_side_inside < slide.min_side_clearance - DEFAULT_TOL_MM
                or per_side_inside > slide.max_side_clearance + DEFAULT_TOL_MM
            ):
                issues.append(DryFitIssue(
                    severity="error",
                    code="drawer_side_clearance",
                    message=(
                        f"Undermount drawer box '{side_l.id}'/'{side_r.id}' "
                        f"inside-face clearance {per_side_inside:.2f} mm/side "
                        f"outside {slide.name} range "
                        f"[{slide.min_side_clearance:g}, {slide.max_side_clearance:g}] mm."
                    ),
                    panel_ids=(side_l.id, side_r.id),
                    measured=per_side_inside,
                    limit=(
                        slide.min_side_clearance
                        if per_side_inside < slide.min_side_clearance
                        else slide.max_side_clearance
                    ),
                ))
            elif (
                slide.manufacturer == "Blum"
                and round(side_t, 3) in BLUM_UNDERMOUNT_WIDTH_DEDUCTION
            ):
                expected_ded = BLUM_UNDERMOUNT_WIDTH_DEDUCTION[round(side_t, 3)]
                actual_ded = opening_w - box_outside_w
                ded_tol = 2.0 * (slide.max_side_clearance - slide.nominal_side_clearance)
                if abs(actual_ded - expected_ded) > ded_tol + DEFAULT_TOL_MM:
                    issues.append(DryFitIssue(
                        severity="error",
                        code="drawer_side_clearance",
                        message=(
                            f"Blum undermount width deduction {actual_ded:.2f} mm "
                            f"disagrees with published table {expected_ded:g} mm "
                            f"for {side_t:g} mm sides."
                        ),
                        panel_ids=(side_l.id, side_r.id),
                        measured=actual_ded,
                        limit=expected_ded,
                    ))
        else:
            per_side_outside = (opening_w - box_outside_w) / 2.0
            if (
                per_side_outside < slide.min_side_clearance - DEFAULT_TOL_MM
                or per_side_outside > slide.max_side_clearance + DEFAULT_TOL_MM
            ):
                issues.append(DryFitIssue(
                    severity="error",
                    code="drawer_side_clearance",
                    message=(
                        f"Side-mount drawer box '{side_l.id}'/'{side_r.id}' "
                        f"outside-face clearance {per_side_outside:.2f} mm/side "
                        f"outside {slide.name} range "
                        f"[{slide.min_side_clearance:g}, {slide.max_side_clearance:g}] mm."
                    ),
                    panel_ids=(side_l.id, side_r.id),
                    measured=per_side_outside,
                    limit=(
                        slide.min_side_clearance
                        if per_side_outside < slide.min_side_clearance
                        else slide.max_side_clearance
                    ),
                ))

        if opening_depth is not None:
            box_depth = back.bbox.y1 - front.bbox.y0
            required_depth = (
                box_depth
                + float(slide.front_bracket_inset)
                + float(slide.rear_bracket_inset)
            )
            if required_depth > float(opening_depth) + DEFAULT_TOL_MM:
                issues.append(DryFitIssue(
                    severity="error",
                    code="drawer_depth_clearance",
                    message=(
                        f"Drawer box '{front.id}'..'{back.id}' needs "
                        f"{required_depth:.2f} mm depth (box {box_depth:.2f} + "
                        f"insets {slide.front_bracket_inset + slide.rear_bracket_inset:g}) "
                        f"> opening depth {float(opening_depth):.2f} mm."
                    ),
                    panel_ids=(front.id, back.id),
                    measured=required_depth,
                    limit=float(opening_depth),
                ))


def _check_face_stack_tiling(
    panels: tuple[Panel3D, ...],
    issues: list[DryFitIssue],
) -> None:
    """Verify positive dimensions and consistent vertical tiling of faces/doors."""
    by_bay: dict[int, list[Panel3D]] = {}
    top_cap: Optional[Panel3D] = None

    for p in panels:
        if p.role == "cap":
            top_cap = p
            continue
        if p.role not in ("face", "door") or p.bay is None or p.slot is None:
            continue
        dx, _dy, dz = p.bbox.size
        if dx <= DEFAULT_TOL_MM or dz <= DEFAULT_TOL_MM:
            issues.append(DryFitIssue(
                severity="error",
                code="face_stack_tiling",
                message=(
                    f"Face/door '{p.id}' has non-positive size "
                    f"{dx:.2f}×{dz:.2f} mm."
                ),
                panel_ids=(p.id,),
                measured=min(dx, dz),
                limit=DEFAULT_TOL_MM,
            ))
        # Deduplicate door pairs on the vertical axis (keep leaf 0).
        if p.leaf in (None, 0):
            by_bay.setdefault(p.bay, []).append(p)

    for _bay, stack in sorted(by_bay.items()):
        stack.sort(key=lambda pn: pn.slot if pn.slot is not None else -1)
        for prev, curr in zip(stack, stack[1:]):
            if prev.slot is None or curr.slot is None:
                continue
            if curr.slot != prev.slot + 1:
                continue  # non-adjacent (e.g. an open cubby separates them)
            if prev.get_meta("inset", False) or curr.get_meta("inset", False):
                continue  # inset doors use per-opening swing gaps, not face_gap_mm
            expected_gap = curr.get_meta("face_gap_mm")
            if expected_gap is None:
                continue
            actual_gap = curr.bbox.z0 - prev.bbox.z1
            if abs(actual_gap - float(expected_gap)) > DEFAULT_TOL_MM:
                issues.append(DryFitIssue(
                    severity="error",
                    code="face_stack_tiling",
                    message=(
                        f"Vertical gap between '{prev.id}' and '{curr.id}' is "
                        f"{actual_gap:.2f} mm, expected {float(expected_gap):g} mm "
                        f"(±{DEFAULT_TOL_MM:g} mm)."
                    ),
                    panel_ids=(prev.id, curr.id),
                    measured=actual_gap,
                    limit=float(expected_gap),
                ))

        if top_cap is not None and stack:
            top_face = stack[-1]
            if not top_face.get_meta("inset", False):
                cap_gap = top_cap.bbox.z0 - top_face.bbox.z1
                expected_gap = top_face.get_meta("face_gap_mm")
                if (
                    expected_gap is not None
                    and cap_gap < float(expected_gap) - DEFAULT_TOL_MM
                    and cap_gap >= -DEFAULT_TOL_MM
                ):
                    issues.append(DryFitIssue(
                        severity="error",
                        code="face_stack_tiling",
                        message=(
                            f"Gap between top face '{top_face.id}' and "
                            f"'{top_cap.id}' is {cap_gap:.2f} mm, expected "
                            f"{float(expected_gap):g} mm."
                        ),
                        panel_ids=(top_face.id, top_cap.id),
                        measured=cap_gap,
                        limit=float(expected_gap),
                    ))


# ─── Tier 2 Virtual Dry-Fit Verifier ──────────────────────────────────────────

_IN_PLANE_AXES: dict[str, tuple[str, str]] = {
    "+x": ("y", "z"),
    "-x": ("y", "z"),
    "+y": ("x", "z"),
    "-y": ("x", "z"),
    "+z": ("x", "y"),
    "-z": ("x", "y"),
}

_OPPOSITE_AXIS: dict[str, str] = {
    "+x": "-x",
    "-x": "+x",
    "+y": "-y",
    "-y": "+y",
    "+z": "-z",
    "-z": "+z",
}


def _extent_along(bb: AABB, bore_axis: str) -> float:
    ax = bore_axis[1]
    lo, hi = _axis_bounds(bb, ax)
    return hi - lo


def _end_wall_along(host_bb: AABB, feat_bb: AABB, bore_axis: str) -> float:
    """Remaining material between the bottom of a bore and the host's far face."""
    if bore_axis == "+x":
        return host_bb.x1 - feat_bb.x1
    if bore_axis == "-x":
        return feat_bb.x0 - host_bb.x0
    if bore_axis == "+y":
        return host_bb.y1 - feat_bb.y1
    if bore_axis == "-y":
        return feat_bb.y0 - host_bb.y0
    if bore_axis == "+z":
        return host_bb.z1 - feat_bb.z1
    return feat_bb.z0 - host_bb.z0


def _in_plane_center_delta(
    bb_a: AABB, bb_b: AABB, bore_axis: str
) -> tuple[float, float]:
    ax1, ax2 = _IN_PLANE_AXES[bore_axis]
    a1_0, a1_1 = _axis_bounds(bb_a, ax1)
    b1_0, b1_1 = _axis_bounds(bb_b, ax1)
    a2_0, a2_1 = _axis_bounds(bb_a, ax2)
    b2_0, b2_1 = _axis_bounds(bb_b, ax2)
    return (
        abs((a1_0 + a1_1) * 0.5 - (b1_0 + b1_1) * 0.5),
        abs((a2_0 + a2_1) * 0.5 - (b2_0 + b2_1) * 0.5),
    )


def _verify_tier2_features(
    assembled: AssembledCabinet,
    by_id: dict[str, Panel3D],
    issues: list[DryFitIssue],
) -> None:
    """Run Tier 2 machining and hardware checks, bucketed by ``host_panel_id``."""
    by_host: dict[str, list[MachiningFeature]] = {}
    tenons_by_mate: dict[str, list[MachiningFeature]] = {}

    for feat in assembled.features:
        by_host.setdefault(feat.host_panel_id, []).append(feat)
        if feat.feature_class == "paired_tenon" and feat.mate_id:
            tenons_by_mate.setdefault(feat.mate_id, []).append(feat)

    # Pre-collect horizontal interior carcass panels (fixed shelves, door floors)
    # for shelf-pin obstruction checks.
    horiz_interior: list[Panel3D] = [
        p
        for p in assembled.panels
        if p.role == "carcass"
        and p.axis_map == ("x", "y", "z")
        and p.id not in ("bottom", "top")
    ]

    for host_id, host_feats in by_host.items():
        host = by_id.get(host_id)
        if host is None:
            for f in host_feats:
                issues.append(DryFitIssue(
                    severity="error",
                    code="feature_out_of_bounds",
                    message=(
                        f"Feature '{f.id}' ({f.kind}) references missing host "
                        f"panel '{host_id}'."
                    ),
                    panel_ids=(host_id,),
                    feature_ids=(f.id,),
                    unsourced=not f.sourced,
                ))
            continue

        hbb = host.bbox
        thickness_axis = host.axis_map[2]
        is_divider = (
            host.canonical == "column_divider" or host.id.startswith("divider_")
        )

        # Horizontal panels that meet this vertical wall along X (for shelf pins).
        mating_shelves: list[Panel3D] = []
        if host.axis_map[2] == "x" and any(f.kind == "shelf_pin" for f in host_feats):
            for sh in horiz_interior:
                # Shelf meets wall at butt contact (gap <= 1 mm) or dado overlap.
                x_gap = max(sh.bbox.x0, hbb.x0) - min(sh.bbox.x1, hbb.x1)
                if x_gap <= 1.0:
                    mating_shelves.append(sh)

        # ── Per-feature checks ────────────────────────────────────────────────
        for f in host_feats:
            fbb = f.bbox

            # 1. Host in-plane containment
            for ax in _IN_PLANE_AXES[f.bore_axis]:
                f0, f1 = _axis_bounds(fbb, ax)
                h0, h1 = _axis_bounds(hbb, ax)
                if f0 < h0 - DEFAULT_TOL_MM or f1 > h1 + DEFAULT_TOL_MM:
                    over = max(h0 - f0, f1 - h1)
                    issues.append(DryFitIssue(
                        severity="error",
                        code="feature_out_of_bounds",
                        message=(
                            f"Feature '{f.id}' ({f.kind}) extends {over:.2f} mm "
                            f"outside host '{host_id}' along {ax}-axis "
                            f"([{f0:.1f}, {f1:.1f}] vs [{h0:.1f}, {h1:.1f}])."
                        ),
                        panel_ids=(host_id,),
                        feature_ids=(f.id,),
                        measured=over,
                        limit=0.0,
                        unsourced=not f.sourced,
                    ))
                    break

            # 2. Blind-bore / face-mortise end-wall (blow-through)
            if (
                f.feature_class in ("blind_bore", "paired_tenon")
                and f.min_end_wall_mm > 0.0
            ):
                end_wall = _end_wall_along(hbb, fbb, f.bore_axis)
                if end_wall < f.min_end_wall_mm - DEFAULT_TOL_MM:
                    issues.append(DryFitIssue(
                        severity="error",
                        code="bore_blow_through",
                        message=(
                            f"Feature '{f.id}' ({f.kind}) in '{host_id}' leaves "
                            f"{end_wall:.2f} mm end wall (< minimum "
                            f"{f.min_end_wall_mm:g} mm)."
                        ),
                        panel_ids=(host_id,),
                        feature_ids=(f.id,),
                        measured=end_wall,
                        limit=f.min_end_wall_mm,
                        unsourced=not f.sourced,
                    ))

            # 3. Edge-mortise side-wall (thickness-axis wall on paired_tenon)
            if (
                f.feature_class == "paired_tenon"
                and f.min_side_wall_mm > 0.0
                and thickness_axis in _IN_PLANE_AXES[f.bore_axis]
            ):
                f0, f1 = _axis_bounds(fbb, thickness_axis)
                h0, h1 = _axis_bounds(hbb, thickness_axis)
                side_wall = min(f0 - h0, h1 - f1)
                if side_wall < f.min_side_wall_mm - DEFAULT_TOL_MM:
                    issues.append(DryFitIssue(
                        severity="error",
                        code="edge_mortise_thin_wall",
                        message=(
                            f"Edge mortise '{f.id}' in '{host_id}' leaves only "
                            f"{side_wall:.2f} mm side wall along {thickness_axis} "
                            f"(< minimum {f.min_side_wall_mm:g} mm)."
                        ),
                        panel_ids=(host_id,),
                        feature_ids=(f.id,),
                        measured=side_wall,
                        limit=f.min_side_wall_mm,
                        unsourced=not f.sourced,
                    ))

            # 4. Through-bore pull-screw reach & bottom-out check
            if f.kind == "pull_screw":
                stack = hbb.size[1]
                backer_id = f.get_meta("backer_panel_id")
                pids: tuple[str, ...] = (host_id,)
                if backer_id is not None and backer_id in by_id:
                    stack += by_id[backer_id].bbox.size[1]
                    pids = (host_id, backer_id)
                screw_len = float(f.get_meta("screw_length_mm", f.depth_mm))
                engagement = screw_len - stack
                min_eng = float(
                    f.get_meta("min_engagement_mm", MIN_THREAD_ENGAGEMENT_MM)
                )
                if engagement < min_eng - DEFAULT_TOL_MM:
                    issues.append(DryFitIssue(
                        severity="error",
                        code="pull_screw_reach",
                        message=(
                            f"Pull screw '{f.id}' (length {screw_len:g} mm) "
                            f"across {stack:g} mm stack leaves only "
                            f"{engagement:.2f} mm thread engagement "
                            f"(< minimum {min_eng:g} mm)."
                        ),
                        panel_ids=pids,
                        feature_ids=(f.id,),
                        measured=engagement,
                        limit=min_eng,
                        unsourced=not f.sourced,
                    ))
                else:
                    thread_depth = f.get_meta("thread_depth_mm")
                    if (
                        thread_depth is not None
                        and engagement > float(thread_depth) + DEFAULT_TOL_MM
                    ):
                        issues.append(DryFitIssue(
                            severity="warning",
                            code="pull_screw_bottom_out",
                            message=(
                                f"Pull screw '{f.id}' engagement "
                                f"{engagement:.2f} mm exceeds pull tapped depth "
                                f"{float(thread_depth):g} mm — screw will bottom out."
                            ),
                            panel_ids=pids,
                            feature_ids=(f.id,),
                            measured=engagement,
                            limit=float(thread_depth),
                            unsourced=not f.sourced,
                        ))

            # 5. Shelf pin covered by a mating fixed shelf / door floor
            if f.kind == "shelf_pin" and mating_shelves:
                for sh in mating_shelves:
                    dy = min(fbb.y1, sh.bbox.y1) - max(fbb.y0, sh.bbox.y0)
                    dz = min(fbb.z1, sh.bbox.z1) - max(fbb.z0, sh.bbox.z0)
                    if dy > DEFAULT_TOL_MM and dz > DEFAULT_TOL_MM:
                        issues.append(DryFitIssue(
                            severity="warning",
                            code="shelf_pin_obstruction",
                            message=(
                                f"Shelf pin '{f.id}' on '{host_id}' "
                                f"(z={f.get_meta('center_z', (fbb.z0 + fbb.z1) * 0.5):.1f} mm) "
                                f"is obstructed by '{sh.id}' "
                                f"(z={sh.bbox.z0:.1f}..{sh.bbox.z1:.1f} mm)."
                            ),
                            panel_ids=(host_id, sh.id),
                            feature_ids=(f.id,),
                            measured=dz,
                            limit=0.0,
                            unsourced=not f.sourced,
                        ))

        # ── Pairwise feature-to-feature checks on this host ───────────────────
        nf = len(host_feats)
        for i in range(nf):
            fa = host_feats[i]
            ba = fa.bbox
            for j in range(i + 1, nf):
                fb = host_feats[j]
                bb = fb.bbox

                # Opposing Domino mortises on the two faces of a shared divider
                if (
                    is_divider
                    and fa.kind == "domino_mortise"
                    and fb.kind == "domino_mortise"
                    and _OPPOSITE_AXIS.get(fa.bore_axis) == fb.bore_axis
                ):
                    dy = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
                    dz = min(ba.z1, bb.z1) - max(ba.z0, bb.z0)
                    if dy > DEFAULT_TOL_MM and dz > DEFAULT_TOL_MM:
                        d1 = _extent_along(ba, fa.bore_axis)
                        d2 = _extent_along(bb, fb.bore_axis)
                        core_wall = hbb.size[0] - d1 - d2
                        if core_wall < MIN_OPPOSING_MORTISE_WALL_MM - DEFAULT_TOL_MM:
                            issues.append(DryFitIssue(
                                severity="warning",
                                code="opposing_divider_mortise",
                                message=(
                                    f"Opposing Domino mortises '{fa.id}' and "
                                    f"'{fb.id}' on divider '{host_id}' "
                                    f"({hbb.size[0]:g} mm) leave {core_wall:.2f} mm "
                                    f"core wall (< {MIN_OPPOSING_MORTISE_WALL_MM:g} mm)."
                                ),
                                panel_ids=(host_id,),
                                feature_ids=(fa.id, fb.id),
                                measured=core_wall,
                                limit=MIN_OPPOSING_MORTISE_WALL_MM,
                                unsourced=not (fa.sourced and fb.sourced),
                            ))
                    continue

                dx, dy, dz = ba.overlap_extents(bb)
                pen = min(dx, dy, dz)
                if pen <= DEFAULT_TOL_MM:
                    continue

                # Allowed exact coincidence (e.g. System-32 hinge plate pilot in
                # 5 mm shelf pin, or pull_screw inside pull_bore)
                if (
                    fb.kind in fa.coincident_ok_with
                    or fa.kind in fb.coincident_ok_with
                ):
                    if fa.bore_axis == fb.bore_axis:
                        d1, d2 = _in_plane_center_delta(ba, bb, fa.bore_axis)
                        if d1 <= COINCIDENT_TOL_MM and d2 <= COINCIDENT_TOL_MM:
                            continue

                # Shelf pin inside a drawer runner clearance envelope -> warning
                if {fa.kind, fb.kind} == {"shelf_pin", "runner_envelope"}:
                    if fa.bore_axis == fb.bore_axis:
                        pin = fa if fa.kind == "shelf_pin" else fb
                        env = fb if fa.kind == "shelf_pin" else fa
                        issues.append(DryFitIssue(
                            severity="warning",
                            code="shelf_pin_obstruction",
                            message=(
                                f"Shelf pin '{pin.id}' on '{host_id}' "
                                f"(z={pin.get_meta('center_z', (pin.bbox.z0 + pin.bbox.z1) * 0.5):.1f} mm) "
                                f"falls inside drawer runner envelope '{env.id}'."
                            ),
                            panel_ids=(host_id,),
                            feature_ids=(pin.id, env.id),
                            measured=pen,
                            limit=0.0,
                            unsourced=not (pin.sourced and env.sourced),
                        ))
                    continue

                # Clearance envelopes do not trigger hard feature_collision
                # against unrelated features (e.g. bottom/shelf Domino mortises).
                if (
                    fa.feature_class == "clearance_volume"
                    or fb.feature_class == "clearance_volume"
                ):
                    continue

                issues.append(DryFitIssue(
                    severity="error",
                    code="feature_collision",
                    message=(
                        f"Features '{fa.id}' ({fa.kind}) and '{fb.id}' "
                        f"({fb.kind}) collide on '{host_id}' by "
                        f"{dx:.2f}×{dy:.2f}×{dz:.2f} mm."
                    ),
                    panel_ids=(host_id,),
                    feature_ids=(fa.id, fb.id),
                    measured=pen,
                    limit=DEFAULT_TOL_MM,
                    unsourced=not (fa.sourced and fb.sourced),
                ))

    # ── Paired tenon depth closure (D14: depth_a + depth_b >= tenon_length) ───
    for mate_id, pair in tenons_by_mate.items():
        if len(pair) != 2:
            continue
        fa, fb = pair[0], pair[1]
        tenon_len = fa.get_meta("tenon_length")
        if tenon_len is None:
            tenon_len = fb.get_meta("tenon_length")
        if tenon_len is None:
            continue
        da = min(fa.depth_mm, _extent_along(fa.bbox, fa.bore_axis))
        db = min(fb.depth_mm, _extent_along(fb.bbox, fb.bore_axis))
        total_depth = da + db
        if total_depth < float(tenon_len) - DEFAULT_TOL_MM:
            issues.append(DryFitIssue(
                severity="error",
                code="tenon_exceeds_mortises",
                message=(
                    f"Paired Domino mortises '{mate_id}' total depth "
                    f"{total_depth:.2f} mm ({da:g} + {db:g}) < tenon length "
                    f"{float(tenon_len):g} mm — joint cannot close."
                ),
                panel_ids=(fa.host_panel_id, fb.host_panel_id),
                feature_ids=(fa.id, fb.id),
                measured=total_depth,
                limit=float(tenon_len),
                unsourced=not (fa.sourced and fb.sourced),
            ))


# ─── Project Compiler & Verifier (AssembledProject) ──────────────────────────


def _shift_aabb_x(bb: AABB, dx: float) -> AABB:
    """Return a copy of ``bb`` translated by ``+dx`` along the X axis."""
    if dx == 0.0:
        return bb
    return AABB(bb.x0 + dx, bb.y0, bb.z0, bb.x1 + dx, bb.y1, bb.z1)


def compile_project(
    proj: Any,
    *,
    gap_mm: float = 0.0,
    foot_height_mm: Optional[float] = None,
) -> AssembledProject:
    """Compile a ``CabinetProject`` (duck-typed) into an ``AssembledProject``.

    Places each resolved cabinet along ``+X`` separated by ``gap_mm``, resolves
    floor-referenced ``worktop`` coordinates into the cabinet Z frame (carcass
    underside = ``z = 0``, floor = ``z = -foot_height_mm``), and builds bounding
    envelopes for the worktop slab and any support legs.

    This function deliberately accepts ``proj`` by duck typing (``proj.name``,
    ``proj.resolved()``, ``proj.worktop``) so ``model.py`` stays strictly above
    ``project.py`` in the dependency DAG.
    """
    resolved = list(proj.resolved())
    gap = float(gap_mm)
    caveats: list[str] = []

    placed: list[tuple[str, float, AssembledCabinet]] = []
    x_off = 0.0
    for cname, cfg in resolved:
        asm = compile_cabinet(cfg)
        placed.append((cname, x_off, asm))
        x_off += float(cfg.width) + gap

    # Resolve foot height (carcass underside Z=0 -> floor Z=-foot_height_mm).
    if foot_height_mm is not None:
        resolved_foot_h = float(foot_height_mm)
    else:
        resolved_foot_h = 0.0
        if resolved:
            cfg0 = resolved[0][1]
            leg_key = getattr(cfg0, "leg_key", None)
            leg_count = getattr(cfg0, "leg_count", 4)
            if leg_key and leg_count > 0:
                try:
                    resolved_foot_h = float(get_leg(leg_key).height_mm)
                    caveats.append(
                        f"foot_height_mm inferred from leg_key={leg_key!r} "
                        f"({resolved_foot_h:g} mm)."
                    )
                except KeyError:
                    caveats.append(
                        f"foot_height_mm could not be resolved from unknown "
                        f"leg_key={leg_key!r}; assumed 0.0 mm."
                    )
            else:
                caveats.append(
                    "foot_height_mm not specified and no legs configured; "
                    "assumed 0.0 mm."
                )
        else:
            caveats.append(
                "foot_height_mm not specified on empty project; assumed 0.0 mm."
            )

    worktop = getattr(proj, "worktop", None)
    worktop_bbox: Optional[AABB] = None
    worktop_leg_bboxes: tuple[AABB, ...] = ()

    if worktop is not None:
        z_top = float(worktop.surface_height_mm) - resolved_foot_h
        z_bot = z_top - float(worktop.thickness_mm)
        wx0 = float(worktop.x_offset_mm)
        wy0 = float(worktop.y_offset_mm)
        worktop_bbox = AABB(
            wx0,
            wy0,
            z_bot,
            wx0 + float(worktop.width_mm),
            wy0 + float(worktop.depth_mm),
            z_top,
        )
        leg_pts = worktop.leg_points()
        if leg_pts:
            r = float(worktop.leg_diameter_mm) / 2.0
            leg_z0 = -resolved_foot_h
            leg_z1 = z_bot
            worktop_leg_bboxes = tuple(
                AABB(
                    float(lx) - r,
                    float(ly) - r,
                    leg_z0,
                    float(lx) + r,
                    float(ly) + r,
                    leg_z1,
                )
                for lx, ly in leg_pts
            )

    return AssembledProject(
        name=str(proj.name),
        cabinets=tuple(placed),
        worktop_bbox=worktop_bbox,
        worktop_leg_bboxes=worktop_leg_bboxes,
        foot_height_mm=resolved_foot_h,
        gap_mm=gap,
        caveats=tuple(caveats),
    )


_WORKTOP_CHECK_ROLES: frozenset[str] = frozenset({
    "carcass",
    "back",
    "face",
    "door",
    "cap",
})


def verify_project(assembled_proj: AssembledProject) -> list[DryFitIssue]:
    """Run virtual dry-fit across every cabinet and any project worktop/legs.

    Checks:
      1. ``verify_assembly`` on every placed cabinet (tagging ``project`` and
         ``cabinet`` on each returned issue).
      2. ``worktop_collision``: ``worktop_bbox`` vs every placed cabinet's
         carcass and face/door/cap panels (per-axis linear penetration
         ``> DEFAULT_TOL_MM``).
      3. ``worktop_leg_collision``: each entry in ``worktop_leg_bboxes`` vs
         every placed cabinet's carcass panels (per-axis linear penetration
         ``> DEFAULT_TOL_MM``).
    """
    issues: list[DryFitIssue] = []

    for cname, _x_off, asm in assembled_proj.cabinets:
        for issue in verify_assembly(asm):
            issues.append(dataclasses.replace(
                issue,
                project=assembled_proj.name,
                cabinet=cname,
            ))

    wt_bb = assembled_proj.worktop_bbox
    if wt_bb is not None:
        for cname, x_off, asm in assembled_proj.cabinets:
            for p in asm.panels:
                if p.role not in _WORKTOP_CHECK_ROLES:
                    continue
                p_bb = _shift_aabb_x(p.bbox, x_off)
                dx, dy, dz = wt_bb.overlap_extents(p_bb)
                pen = min(dx, dy, dz)
                if pen > DEFAULT_TOL_MM:
                    issues.append(DryFitIssue(
                        severity="error",
                        code="worktop_collision",
                        message=(
                            f"Worktop slab collides with cabinet '{cname}' "
                            f"panel '{p.id}' by {dx:.2f}×{dy:.2f}×{dz:.2f} mm."
                        ),
                        project=assembled_proj.name,
                        cabinet=cname,
                        panel_ids=("worktop", f"{cname}:{p.id}"),
                        measured=pen,
                        limit=DEFAULT_TOL_MM,
                    ))

    if assembled_proj.worktop_leg_bboxes:
        for li, leg_bb in enumerate(assembled_proj.worktop_leg_bboxes):
            leg_id = f"worktop_leg_{li}"
            for cname, x_off, asm in assembled_proj.cabinets:
                for p in asm.panels:
                    if p.role != "carcass":
                        continue
                    p_bb = _shift_aabb_x(p.bbox, x_off)
                    dx, dy, dz = leg_bb.overlap_extents(p_bb)
                    pen = min(dx, dy, dz)
                    if pen > DEFAULT_TOL_MM:
                        issues.append(DryFitIssue(
                            severity="error",
                            code="worktop_leg_collision",
                            message=(
                                f"Worktop leg '{leg_id}' collides with "
                                f"cabinet '{cname}' carcass panel '{p.id}' by "
                                f"{dx:.2f}×{dy:.2f}×{dz:.2f} mm."
                            ),
                            project=assembled_proj.name,
                            cabinet=cname,
                            panel_ids=(leg_id, f"{cname}:{p.id}"),
                            measured=pen,
                            limit=DEFAULT_TOL_MM,
                        ))

    return issues
