"""Unified pure-Python 3D Assembly IR and Tier 1 Virtual Dry-Fit.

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
    ClearanceReference,
    OverlayType,
    get_hinge,
    get_slide,
)
from .joinery import CarcassJoinery, DrawerJoineryStyle

#: Default linear tolerance (mm) for Tier 1 contact, overlap, and tiling checks.
DEFAULT_TOL_MM: float = 0.05

#: Minimum remaining wall thickness (mm) behind a back rabbet or dado capture.
MIN_CAPTURE_WALL_MM: float = 6.0

#: Minimum remaining wall thickness (mm) outboard of a drawer bottom groove.
MIN_DRAWER_GROOVE_WALL_MM: float = 3.0

#: Minimum back panel thickness (mm) for a half-lap back capture.
HALF_LAP_MIN_BACK_MM: float = 9.0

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
    """Typed machining or hardware feature (populated in PR 1b)."""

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
    """Multi-cabinet run with optional floor-referenced worktop (PR 4a)."""

    name: str
    cabinets: tuple[tuple[str, float, AssembledCabinet], ...]
    worktop_bbox: Optional[AABB] = None
    foot_height_mm: float = 0.0
    gap_mm: float = 0.0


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

    return AssembledCabinet(
        config_snapshot=_snapshot_config(cfg),
        measured=measured,
        panels=tuple(panels),
        mates=tuple(mates),
        features=(),
        verified_joinery=verified_joinery,
        caveats=tuple(caveats),
    )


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
