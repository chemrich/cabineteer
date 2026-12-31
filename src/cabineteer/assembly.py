"""Carcass assembly instructions — floating-tenon (Domino) construction.

Pure Python (no CadQuery).  Builds an :class:`AssemblyPlan` from a
``CabinetConfig`` — the per-joint tenon layout, DF 500 machine settings,
per-panel mortise maps, and an ordered step list with a mandatory dry fit
before glue-up — then renders it as a self-contained HTML document or a
portrait PDF (US Letter default, A4 optional).

Conventions
-----------
* Every carcass joint runs along the cabinet depth; the fastener span is
  ``interior_depth`` (front edge to back-panel face), matching the hardware
  BOM census in cutlist.py.  All mortise positions are measured **from the
  front edge** — both mating parts register off the front, so any variance
  pushes to the back where the back panel hides it.
* The tenon size follows the carcass stock thickness via
  :func:`joinery.carcass_domino_size_for_thickness` (5×30 for 3/4" ply).
* Dry fitting uses 3D-printed PETG reduced-size dominos ("Festool Reduced
  Size Dominos for Dry Fit" by paulengel, printables.com model 689403) —
  slightly undersized for easy insertion and removal.  The plan reports how
  many to print.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .model import AssembledCabinet

from .joinery import (
    DominoSize,
    DominoSpec,
    DOMINO_PACK_QUANTITIES,
    carcass_domino_size_for_thickness,
    get_domino_size,
)

DRY_FIT_TENON_URL = (
    "https://www.printables.com/model/689403-festool-reduced-size-dominos-"
    "for-dry-fit-4mm-5mm-6"
)
DRY_FIT_TENON_NAME = (
    'PETG dry-fit tenons — "Festool Reduced Size Dominos for Dry Fit" '
    "by paulengel (printables.com model 689403)"
)


# ─── Plan data model ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CarcassJoint:
    """One tenon-joined carcass joint.

    ``edge_part`` takes mortises in its panel *end* (plunge into end grain);
    ``face_part`` takes the matching mortises in its *face*.  ``positions``
    are mortise centres from the cabinet FRONT edge, identical on both parts.
    """

    index: int                 # 1-based, J1…
    name: str                  # "bottom ↔ left side"
    edge_part: str             # panel that takes EDGE mortises
    face_part: str             # panel that takes FACE mortises
    span: float                # joint length (mm) — interior_depth
    positions: tuple[float, ...]
    kind: str = "butt"         # "butt" | "miter" (both parts: 45° miter face)


@dataclass(frozen=True)
class MortiseRow:
    """A row of mortises on one panel of the mortise map.

    ``axis`` — "h": the row runs along the panel's drawn width (offset is a
    height from the panel's bottom edge); "v": the row runs along the drawn
    height (offset is a distance from the panel's left edge).
    ``kind`` — "face" (plunge into the face), "edge" (plunge into the
    panel end), or "miter" (plunge perpendicular to a 45° beveled end).
    ``positions`` are mortise centres measured from the FRONT
    edge of the panel (drawn left → right or bottom → top as noted per map).
    ``layout_line`` is the struck pencil line (panel end, shelf underside, or
    divider LEFT face); ``batten_offset`` is where the straight batten clamps
    (equals ``layout_line`` for stock ≥ 15 mm, shifted short by ``10 − t/2``
    for thin stock); ``batten_side`` names which side takes the batten.
    """

    label: str                 # "bottom (J1)" — what lands here
    axis: str                  # "h" | "v"
    offset: float              # mm, mortise centre — see class docstring
    positions: tuple[float, ...]
    kind: str                  # "face" | "edge" | "miter"
    layout_line: Optional[float] = None
    batten_offset: Optional[float] = None
    batten_side: str = ""      # "left" | "right" | "below" | "above" | "end"
    face_side: str = ""        # "inner face" | "top face" | "underside" | "left face" | "right face" | "45° miter"


@dataclass(frozen=True)
class PanelMortiseMap:
    """Flat drawing of one panel with every mortise row it carries."""

    panel: str                 # "left side"
    part_id: str               # cutlist part ID ("A-S1") or ""
    draw_width: float          # mm — horizontal extent of the drawing
    draw_height: float         # mm — vertical extent
    #: The cutlist row family this drawing is OF — "side", "bottom", "top",
    #: "column_divider", "shelf", "floor". ``panel`` is display prose and
    #: cannot be joined on.
    canonical: str
    width_label: str           # axis meaning, e.g. "depth (front → back)"
    height_label: str
    rows: tuple[MortiseRow, ...]
    note: str = ""
    front_edge: str = ""       # "left" | "bottom"
    ref_face: str = ""         # "OUTSIDE" | "UNDERSIDE" | "LEFT FACE" | "INNER FACE" | "45° MITER"
    back_capture_tag: str = "" # e.g. "rabbet 6×6", "dado 6×6 @ 12"
    stock_thickness: float = 0.0


@dataclass(frozen=True)
class AssemblyStep:
    """One step of the bench document.

    ``body`` is the crisp spec/action lead-in. ``checklist`` carries the
    discrete bench actions. ``why`` holds optional conceptual rationale
    rendered once in a compact Shop Reference footer, never cluttering the
    bench checklist itself.
    """

    title: str
    body: str                  # plain text; renderers wrap/escape
    checklist: tuple[str, ...] = ()
    why: str = ""


@dataclass(frozen=True)
class DrawerBoxPlan:
    """One drawer box: its cut parts, its corner joint, and where it lands.

    Dimensions come from ``drawer.box_config_for_opening`` — the same
    function the cutlist resolves boxes through — so the numbers here and
    the numbers on the parts list are the same numbers, not two
    derivations that happen to agree today.
    """

    label: str                 # "column 1, drawer 2 (from the bottom)"
    column: int                # 1-based
    position: int              # 1-based from the BOTTOM of the stack
    #: Cut parts. Which one runs full length depends on the corner: see
    #: ``laps_front``. Never assume sides = box depth AND front/back = box
    #: width — that double-counts both corners and the box comes out
    #: oversize in both directions.
    side_length: float
    side_height: float
    front_back_length: float
    front_back_height: float
    stock_thickness: float
    bottom_length: float
    bottom_width: float
    bottom_thickness: float
    #: Bottom groove: ``dado_depth`` deep, ``dado_inset`` up from the
    #: bottom edge, cut on the INSIDE face of all four parts.
    dado_depth: float
    dado_inset: float
    joinery: str               # drawer-lock, half-lap, …
    slide_key: str
    slide_length: float
    opening_width: float
    opening_height: float
    part_ids: tuple = ()       # cutlist IDs for side/front/back/bottom
    #: True when the front and back span the full box width and wrap the
    #: ends of the sides (drawer lock). False when the sides run the full
    #: depth and the front/back is buried between them.
    laps_front: bool = False
    #: Front-lapping only: wall left outboard of the socket, per corner. The
    #: sides are cut 2 x this short of the box depth.
    lip: float = 0.0
    #: Side-lapping only: how far the front/back seats into each side.
    engagement: float = 0.0
    #: Finished box, for the check that matters at glue-up.
    box_width: float = 0.0
    box_depth: float = 0.0
    #: Box width wall to wall. For an undermount runner this is the number
    #: the slide maker constrains (Blum: opening − 42 mm, "must equal"), so
    #: it is what a built box gets measured against — the outside width is
    #: a consequence of it and the side stock, not the other way round.
    box_inside_width: float = 0.0
    #: Which box face the slide's side clearance is quoted to.
    clearance_reference: str = "outside"
    #: Rear-panel machining required by this box's runner (notches + angled
    #: hook bores + template), or ``None`` when the runner imposes none.
    back_machining: Optional[object] = None


@dataclass
class AssemblyPlan:
    cabinet_name: str
    copies: int                # identical cabinets built from this plan
    size_key: str              # "5x30"
    size: DominoSize
    stock_thickness: float
    span: float                # per-joint fastener span (interior_depth)
    per_joint: int             # tenons per joint
    positions: tuple[float, ...]
    joints: list[CarcassJoint] = field(default_factory=list)
    panels: list[PanelMortiseMap] = field(default_factory=list)
    steps: list[AssemblyStep] = field(default_factory=list)
    corner_style: str = "butt"          # butt | miter
    miter_placement: Optional[object] = None   # MiterMortisePlacement
    edge_band_mode: str = "none"        # none | hot_melt | hardwood
    #: Rip width of a hardwood band strip, from ``edge_band_stock``. The
    #: banding step said "ripped ~20 mm wide" as a literal while the cutlist
    #: BOM printed the config's real ``strip_width_mm`` — two numbers for
    #: one setting, on two documents at the same bench. The step had no
    #: object to read, which is why it invented one.
    edge_band_strip_width_mm: float = 0.0
    #: Thicknesses of the panels that actually take a FACE mortise. Computed
    #: once here so the step and the machine table cannot disagree — the
    #: table renderer has no config to derive from, which is how it ended up
    #: with its own copy of the wall arithmetic.
    face_mortised_thicknesses: tuple = ()
    edge_band_thickness_mm: float = 0.0
    #: Distinct carcass panel thicknesses (sorted). Panels below
    #: BASE_REF_MIN_THICKNESS_MM take the centred t/2 fallback; everything
    #: else shares the single 10 mm base-height fence setting.
    panel_thicknesses: tuple = ()
    #: Every drawer box this carcass carries, bottom-up per column.
    drawer_boxes: list = field(default_factory=list)
    #: Steps for building the boxes — a separate sequence from the carcass
    #: one, because they are a separate day's work at the bench.
    box_steps: list = field(default_factory=list)
    #: 3D axonometric step diagrams (Agrawala et al. 2003), from assembly_diagrams.py.
    step_diagrams: tuple = ()
    #: Interior slide & shelf-pin wall drilling cards (from assembly_diagrams.py).
    interior_drilling: Optional[Any] = None
    back_capture: str = "pocket"
    back_capture_engagement: float = 0.0
    back_style: str = "full_height"
    width: float = 0.0
    height: float = 0.0
    depth: float = 0.0
    drawer_box_prefinished: bool = False

    @property
    def tenons_per_cabinet(self) -> int:
        return self.per_joint * len(self.joints)

    @property
    def tenons_total(self) -> int:
        return self.tenons_per_cabinet * self.copies

    @property
    def dry_fit_tenons_needed(self) -> int:
        """PETG tenons to print — one full cabinet dry-fits at a time."""
        return self.tenons_per_cabinet


# ─── Registration system (DF 500) ─────────────────────────────────────────────
# The DF 500's cutter axis sits a FIXED 10 mm above its base plate, and face
# mortises mid-panel can only be base-registered (the fence has nothing to
# hook onto mid-panel). So every mortise — fence-cut edge mortises included —
# references 10 mm from ONE marked face per panel (the "reference face":
# top/bottom → outside face, fixed shelves → underside, dividers → left
# face), and the fence height is 10 mm to match the base, NOT t/2. A
# 0-offset base plate (e.g. Seneca 0" Domiplate) gives the identical 10 mm
# without fence drift. Slots land off-centre in the stock; that is
# intentional and harmless — flushness comes from both halves of a joint
# sharing one reference, not from centring.
# (Docs generated before 2026-08 said fence t/2, which mismatches
# base-registered face mortises by |10 − t/2| — 1 mm in 18 mm stock, enough
# that a tight-width joint will not close. Charlie caught it, 2026-08-02.)
DF500_BASE_HEIGHT_MM = 10.0
# Below ~15 mm a 10 mm reference would break out of the far face
# (10 + cutter/2 + 2 mm wall ≈ 14.5 mm for a 5 mm cutter): fall back to
# centred t/2 slots, with the mating face-row batten clamped (10 − t/2) mm
# short of the reference line to compensate.
BASE_REF_MIN_THICKNESS_MM = 15.0


def _ref_offset(t: float) -> float:
    """Mortise-centre distance from the panel's reference face."""
    return DF500_BASE_HEIGHT_MM if t >= BASE_REF_MIN_THICKNESS_MM else t / 2.0


def _batten_offset_for(layout_line: float, t: float, sign: float = 1.0) -> float:
    """Batten clamping position for a face-mortise row.

    For stock ≥ 15 mm, the batten clamps directly ON ``layout_line`` (because
    the DF 500 base height equals ``_ref_offset(t) = 10 mm``). For thin stock
    ``t < 15 mm``, edge slots are centred at ``t/2``, so the batten shifts
    ``(10 − t/2) mm`` short of the line (opposite ``sign``) so ``batten +
    sign * 10 == layout_line + sign * t/2 == offset``.
    """
    if t >= BASE_REF_MIN_THICKNESS_MM:
        return round(layout_line, 2)
    return round(layout_line - sign * (DF500_BASE_HEIGHT_MM - t / 2.0), 2)


def _back_capture_tag(geo) -> str:
    """Short badge string for a machined back capture on perimeter maps."""
    if not geo.machined:
        return ""
    if geo.capture == "dado":
        return f"dado {geo.cut_run:g}×{geo.cut_depth:g} @ {geo.setback:g}"
    if geo.capture == "half_lap":
        return f"half-lap {geo.cut_run:g}×{geo.cut_depth:g}"
    return f"rabbet {geo.cut_run:g}×{geo.cut_depth:g}"


def _build_carcass_diagrams(
    cab_cfg,
    id_map: Optional[dict],
    cabinet_name: str,
    assembled: Optional["AssembledCabinet"] = None,
) -> tuple:
    """Build pure-Python 3D→2D Agrawala step diagrams."""
    from .assembly_diagrams import build_carcass_step_diagrams
    return tuple(build_carcass_step_diagrams(
        cab_cfg, id_map=id_map, cabinet_name=cabinet_name,
        assembled=assembled))


def _and_list(items: list[str]) -> str:
    """Join part names for step prose: "a", "a and b", "a, b, and c"."""
    if len(items) < 3:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


# ─── Plan construction ────────────────────────────────────────────────────────


def _column_shelf_walls(col_index: int, n_cols: int) -> tuple[str, str]:
    left = "left side" if col_index == 0 else f"divider {col_index}"
    right = (
        "right side" if col_index >= n_cols - 1 else f"divider {col_index + 1}"
    )
    return left, right


def build_assembly_plan(
    cab_cfg,
    cabinet_name: str = "Cabinet",
    copies: int = 1,
    id_map: Optional[dict] = None,
    assembled: Optional["AssembledCabinet"] = None,
) -> AssemblyPlan:
    """Build the carcass assembly plan for one cabinet design.

    ``id_map`` optionally maps cutlist panel names ("side", "bottom",
    "column_divider", "shelf_1", …) to part IDs ("A-S1") so the doc and the
    cutlist agree on labels.

    ``assembled`` optionally supplies a pre-compiled :class:`AssembledCabinet`
    so callers that already ran ``compile_cabinet`` (e.g. the dry-fit print
    gate) avoid compiling twice.
    """
    from .cabinet import CarcassJoinery

    joinery = getattr(cab_cfg, "carcass_joinery", CarcassJoinery.FLOATING_TENON)
    if joinery != CarcassJoinery.FLOATING_TENON:
        raise ValueError(
            "Assembly instructions currently cover floating-tenon carcasses "
            f"only; this cabinet uses {getattr(joinery, 'value', joinery)!r}."
        )

    if assembled is None:
        from .model import compile_cabinet
        assembled = compile_cabinet(cab_cfg)

    side_panel = assembled.panel_by_id("side_L")
    side_t = (
        float(side_panel.finished_dims[2])
        if side_panel is not None
        else float(getattr(cab_cfg, "side_thickness", 18.0))
    )
    span = float(cab_cfg.interior_depth)

    # Project Domino mortise size and front-to-back positions from Tier 2
    # domino_mortise features when present (butt joints); fall back to
    # DominoSpec only when no axis-aligned butt mortises exist (e.g. an
    # all-miter box with no dividers, shelves, or door floors).
    domino_features = [
        f for f in assembled.features if f.kind == "domino_mortise"
    ]
    if domino_features:
        size_key = str(
            domino_features[0].get_meta(
                "domino_size", carcass_domino_size_for_thickness(side_t)
            )
        )
        positions = tuple(sorted({
            round((f.bbox.y0 + f.bbox.y1) / 2.0, 1)
            for f in domino_features
        }))
    else:
        size_key = carcass_domino_size_for_thickness(side_t)
        spec = DominoSpec(size_key=size_key, max_spacing=150.0)
        positions = tuple(round(p, 1) for p in spec.positions_for_span(span))
    size = get_domino_size(size_key)
    per_joint = len(positions)

    corner_style = getattr(cab_cfg, "carcass_corner_style", "butt")
    miter = corner_style == "miter"
    miter_placement = None
    if miter:
        from .joinery import miter_mortise_placement
        # Raises ValueError on infeasible stock — the caller reports it.
        miter_placement = miter_mortise_placement(size, side_t)

    band_mode = getattr(cab_cfg, "edge_band_mode", "none")
    band_t = float(getattr(cab_cfg, "edge_band_thickness_mm", 0.6))

    id_map = id_map or {}

    def pid(panel_name: str) -> str:
        return id_map.get(panel_name, "")

    # ── Joint census (mirrors the hardware-BOM count) ─────────────────────
    joints: list[CarcassJoint] = []

    def add(name: str, edge_part: str, face_part: str,
            kind: str = "butt") -> None:
        joints.append(CarcassJoint(
            index=len(joints) + 1, name=name,
            edge_part=edge_part, face_part=face_part,
            span=span, positions=positions, kind=kind,
        ))

    corner_kind = "miter" if miter else "butt"
    add("bottom ↔ left side", "bottom", "left side", corner_kind)
    add("bottom ↔ right side", "bottom", "right side", corner_kind)
    add("top ↔ left side", "top", "left side", corner_kind)
    add("top ↔ right side", "top", "right side", corner_kind)

    cols = list(getattr(cab_cfg, "columns", []) or [])
    n_cols = len(cols)
    n_dividers = max(0, n_cols - 1)
    for d in range(1, n_dividers + 1):
        add(f"divider {d} ↔ bottom", f"divider {d}", "bottom")
        add(f"divider {d} ↔ top", f"divider {d}", "top")

    global_shelves = list(getattr(cab_cfg, "fixed_shelf_positions", []) or [])
    for si, _z in enumerate(global_shelves, start=1):
        add(f"fixed shelf {si} ↔ left side", f"fixed shelf {si}", "left side")
        add(f"fixed shelf {si} ↔ right side", f"fixed shelf {si}", "right side")

    for ci, col in enumerate(cols):
        for si, _z in enumerate(
                getattr(col, "fixed_shelf_positions", ()) or (), start=1):
            left_wall, right_wall = _column_shelf_walls(ci, n_cols)
            shelf = f"col {ci + 1} shelf {si}"
            add(f"{shelf} ↔ {left_wall}", shelf, left_wall)
            add(f"{shelf} ↔ {right_wall}", shelf, right_wall)

    # Door floors — two joints each, into the same pair of walls a fixed
    # shelf in that column uses. The BOM counts them the same way; this
    # census and cutlist.joinery_lines_for_cabinet_config are one count and
    # a test holds them together.
    from .cabinet import bays_from_config as _bays, opening_stack as _ostack
    floor_labels: list[tuple[str, float]] = []
    for ci, bay in enumerate(_bays(cab_cfg, None)):
        for slot in _ostack(bay):
            if not slot.has_floor:
                continue
            left_wall, right_wall = _column_shelf_walls(ci, n_cols)
            label = ("door floor" if n_cols <= 1
                     else f"col {ci + 1} door floor")
            add(f"{label} ↔ {left_wall}", label, left_wall)
            add(f"{label} ↔ {right_wall}", label, right_wall)
            floor_labels.append((label, slot.floor_z))

    # ── Panel mortise maps ────────────────────────────────────────────────
    panels: list[PanelMortiseMap] = []
    depth = float(cab_cfg.depth)
    # Panel outlines come from AssembledCabinet.panels (finished_dims) — the
    # same single-source IR the cutlist and dry-fit verifier read — so a map
    # can never draw a panel the paper does not cut. Mortise positions still
    # span interior_depth from the front edge, safely inside the panel.
    from .cabinet import back_capture_geometry
    geo = back_capture_geometry(cab_cfg)
    _side = assembled.panel_by_id("side_L")
    assert _side is not None, "AssembledCabinet missing side_L"
    _div_panel = assembled.panel_by_id("divider_0")
    _global_shelf_panels = [
        p for p in assembled.panels
        if p.role == "carcass"
        and p.axis_map == ("x", "y", "z")
        and p.id not in ("bottom", "top")
        and not p.id.startswith("floor_")
        and p.bay is None
    ]
    _col_shelf_panels: dict[int, list] = {}
    for p in assembled.panels:
        if (
            p.role == "carcass"
            and p.axis_map == ("x", "y", "z")
            and p.id not in ("bottom", "top")
            and not p.id.startswith("floor_")
            and p.bay is not None
        ):
            _col_shelf_panels.setdefault(p.bay, []).append(p)
    _floor_panels_by_bay: dict[int, list] = {}
    for p in assembled.panels:
        if p.role == "carcass" and p.id.startswith("floor_"):
            _floor_panels_by_bay.setdefault(
                p.bay if p.bay is not None else 0, []
            ).append(p)
    # Interior panels (dividers, fixed shelves) stop at the back's front
    # face whatever the capture; only the perimeter members hold the back.
    interior_panel_depth = float(cab_cfg.interior_depth)
    # These are FINISHED dims. Under hardwood banding the cutlist cuts a core
    # one band thickness shorter on the front edge, but the band is glued and
    # flush-trimmed BEFORE any mortising (see the banding step), so the panel
    # in hand when this map is used measures the finished number. The note
    # says so rather than leaving the reader to guess which face is meant.
    #
    # Per PANEL, not per cabinet: a "cap" or "flush" top is never banded
    # (the cap strip / the tall top face covers that edge, and
    # carcass_panel_dims says so with banded_edges=()), so a cabinet-wide
    # note would tell the builder to band the one edge the cutlist row
    # forbids banding — the same pair of contradictory instructions the
    # cutlist comment says it exists to remove, re-created in the document
    # taped to the other machine.
    def _band_note(panel) -> str:
        if band_mode != "hardwood" or not panel.banded_edges:
            return ""
        return (f" Dims are FINISHED — the front edge already carries its "
                f"{band_t:g} mm band (the cutlist cut the core that much "
                f"shorter).")
    # back_style "under_top": the top runs full depth and caps the back —
    # its map must draw the panel at the dims in hand (butt corners only).
    # Nothing caps the back under a machined capture: a rabbet or a dado
    # seats it inside the perimeter, with the top full depth either way.
    under_top = (getattr(cab_cfg, "back_style", "full_height") == "under_top"
                 and not miter)
    caps_back = under_top and not geo.machined
    height = float(cab_cfg.height)
    bottom_t = float(getattr(cab_cfg, "bottom_thickness", side_t))
    top_t = float(getattr(cab_cfg, "top_thickness", side_t))
    shelf_t = float(getattr(cab_cfg, "shelf_thickness", side_t))
    interior_w = float(cab_cfg.interior_width)
    capture_tag = _back_capture_tag(geo)

    # Side panels (inner face, front edge at LEFT of the drawing).
    if miter:
        side_rows: list[MortiseRow] = [
            MortiseRow("bottom miter (J1/J2)", "h", 0.0, positions, "miter",
                       face_side="45° miter"),
            MortiseRow("top miter (J3/J4)", "h", height, positions, "miter",
                       face_side="45° miter"),
        ]
    else:
        side_rows = [
            MortiseRow("bottom (J1/J2)", "h", _ref_offset(bottom_t),
                       positions, "face",
                       layout_line=0.0,
                       batten_offset=_batten_offset_for(0.0, bottom_t, +1.0),
                       batten_side="end", face_side="inner face"),
            MortiseRow("top (J3/J4)", "h", height - _ref_offset(top_t),
                       positions, "face",
                       layout_line=round(height, 2),
                       batten_offset=_batten_offset_for(height, top_t, -1.0),
                       batten_side="end", face_side="inner face"),
        ]
    for si, z in enumerate(global_shelves, start=1):
        zf = float(z)
        side_rows.append(MortiseRow(
            f"fixed shelf {si}", "h", zf + _ref_offset(shelf_t),
            positions, "face",
            layout_line=round(zf, 2),
            batten_offset=_batten_offset_for(zf, shelf_t, +1.0),
            batten_side="below", face_side="inner face"))
    # Column shelves land on a side only when their column borders it.
    for ci, col in enumerate(cols):
        for si, z in enumerate(
                getattr(col, "fixed_shelf_positions", ()) or (), start=1):
            zf = float(z)
            b_off = _batten_offset_for(zf, shelf_t, +1.0)
            if n_cols == 1:
                # A single column's shelves join BOTH sides — one shared
                # row on the mirrored side map (review 2026-07-29).
                side_rows.append(MortiseRow(
                    f"col 1 shelf {si} (both sides)", "h",
                    zf + _ref_offset(shelf_t), positions, "face",
                    layout_line=round(zf, 2), batten_offset=b_off,
                    batten_side="below", face_side="inner face"))
                continue
            if ci == 0:
                side_rows.append(MortiseRow(
                    f"col 1 shelf {si} (left side only)", "h",
                    zf + _ref_offset(shelf_t), positions, "face",
                    layout_line=round(zf, 2), batten_offset=b_off,
                    batten_side="below", face_side="inner face"))
            if ci == n_cols - 1:
                side_rows.append(MortiseRow(
                    f"col {n_cols} shelf {si} (right side only)", "h",
                    zf + _ref_offset(shelf_t), positions, "face",
                    layout_line=round(zf, 2), batten_offset=b_off,
                    batten_side="below", face_side="inner face"))
    # A door floor mortises into whatever wall it meets, and on a
    # single-column cabinet — or the outer column of a multi-column one —
    # that wall is a SIDE. Without these rows the map shows a joint in the
    # census that has no hole drawn for it.
    for ci, bay in enumerate(_bays(cab_cfg, None)):
        for slot in _ostack(bay):
            if not slot.has_floor:
                continue
            lw, rw = _column_shelf_walls(ci, n_cols)
            single = n_cols <= 1
            lbl = "door floor" if single else f"col {ci + 1} door floor"
            fz = float(slot.floor_z)
            b_off = _batten_offset_for(fz, shelf_t, +1.0)
            if single:
                side_rows.append(MortiseRow(
                    f"{lbl} (both sides)", "h",
                    fz + _ref_offset(shelf_t), positions, "face",
                    layout_line=round(fz, 2), batten_offset=b_off,
                    batten_side="below", face_side="inner face"))
            else:
                if lw == "left side":
                    side_rows.append(MortiseRow(
                        f"{lbl} (left side only)", "h",
                        fz + _ref_offset(shelf_t), positions, "face",
                        layout_line=round(fz, 2), batten_offset=b_off,
                        batten_side="below", face_side="inner face"))
                if rw == "right side":
                    side_rows.append(MortiseRow(
                        f"{lbl} (right side only)", "h",
                        fz + _ref_offset(shelf_t), positions, "face",
                        layout_line=round(fz, 2), batten_offset=b_off,
                        batten_side="below", face_side="inner face"))

    panels.append(PanelMortiseMap(
        panel="side (make 2, mirror-image)", part_id=pid("side"),
        draw_width=_side.finished_dims[1], draw_height=_side.finished_dims[0],
        canonical=_side.canonical,
        width_label="depth — front edge at left",
        height_label="height" + (" (long-point)" if miter else ""),
        rows=tuple(side_rows),
        note=(("Ends beveled 45° — mortise the MITER FACES top and bottom. "
               if miter else "Mortise the INNER face. ")
              + "The two sides are a mirrored pair — mark them L and R "
              "before machining." + _band_note(_side)),
        front_edge="left",
        ref_face="45° MITER" if miter else "INNER FACE",
        back_capture_tag=capture_tag,
        stock_thickness=side_t,
    ))

    # Divider centrelines from the left END of the top/bottom panel.
    div_centres: list[float] = []
    if n_dividers:
        x = 0.0
        for ci in range(n_dividers):
            x += float(cols[ci].width_mm)
            div_centres.append(x + side_t / 2)
            x += side_t

    tb_width = float(cab_cfg.width) if miter else interior_w
    end_kind = "miter" if miter else "edge"
    # Divider centrelines were measured from the panel's left end; under
    # miter the panel end moves out by side_thickness (long point).
    div_offset = side_t if miter else 0.0
    for pname, canonical in (("bottom", "bottom"), ("top", "top")):
        tb_t = bottom_t if pname == "bottom" else top_t
        tb_face = "top face" if pname == "bottom" else "underside"
        # End rows carry no on-drawing label — the note text and the row
        # colour identify them, and a label at the panel end collides with
        # the divider labels on narrow drawings.
        rows = [MortiseRow("", "v", 0.0, positions, end_kind,
                           face_side="45° miter" if miter else ""),
                MortiseRow("", "v", tb_width, positions, end_kind,
                           face_side="45° miter" if miter else "")]
        for di, cx in enumerate(div_centres, start=1):
            # Row sits _ref_offset past the divider's LEFT face (cx is the
            # centreline, left face = cx − side_t/2) — the same distance the
            # fence/plate puts the divider's edge slots from that face.
            l_line = cx - side_t / 2 + div_offset
            rows.append(MortiseRow(
                f"divider {di} (face mortises)", "v",
                l_line + _ref_offset(side_t),
                positions, "face",
                layout_line=round(l_line, 2),
                batten_offset=_batten_offset_for(l_line, side_t, +1.0),
                batten_side="left", face_side=tb_face))
        end_txt = ("45° miter faces both ends"
                   if miter else "Edge mortises in both ends (ride the "
                   "fence/plate on the OUTSIDE face)")
        _tb = assembled.panel_by_id(pname)
        assert _tb is not None, f"AssembledCabinet missing {pname}"
        panel_draw_depth = _tb.finished_dims[1]
        if pname == "top" and caps_back:
            cap_txt = (" Full-depth panel — rear edge flush with the sides; "
                       "it caps the back.")
        elif geo.machined:
            cap_txt = (f" Full-depth panel — the {geo.capture.replace('_', ' ')} "
                       f"in its {tb_face} "
                       f"takes the back {geo.engagement:g} mm.")
        else:
            cap_txt = ""
        panels.append(PanelMortiseMap(
            panel=pname, part_id=pid(canonical),
            draw_width=_tb.finished_dims[0], draw_height=panel_draw_depth,
            canonical=_tb.canonical,
            width_label=("length (= exterior width, long-point)" if miter
                         else "length (= interior width)"),
            height_label="depth — front edge at bottom",
            rows=tuple(rows),
            note=(f"{end_txt}; face mortises ({tb_face}) "
                  f"{_ref_offset(side_t):g} mm past each divider's "
                  "LEFT-face line — mark left-face lines, not centrelines."
                  f"{cap_txt}{_band_note(_tb)}"
                  if div_centres else f"{end_txt}.{cap_txt}{_band_note(_tb)}"),
            front_edge="bottom",
            ref_face="45° MITER" if miter else "OUTSIDE",
            back_capture_tag=capture_tag,
            stock_thickness=tb_t,
        ))

    if n_dividers:
        div_rows_by_d: dict[int, list[MortiseRow]] = {}
        for d in range(1, n_dividers + 1):
            rows_d: list[MortiseRow] = [
                MortiseRow("bottom end", "h", 0.0, positions, "edge"),
                MortiseRow("top end", "h", float(cab_cfg.interior_height),
                           positions, "edge"),
            ]
            for ci, side_label in ((d - 1, "left face"),
                                   (d, "right face")):
                for si, z in enumerate(
                        getattr(cols[ci], "fixed_shelf_positions", ())
                        or (), start=1):
                    ll = float(z) - bottom_t
                    rows_d.append(MortiseRow(
                        f"col {ci + 1} shelf {si} ({side_label})", "h",
                        ll + _ref_offset(shelf_t),
                        positions, "face",
                        layout_line=round(ll, 2),
                        batten_offset=_batten_offset_for(ll, shelf_t, +1.0),
                        batten_side="below", face_side=side_label))
                for slot in _ostack(_bays(cab_cfg, None)[ci]):
                    if not slot.has_floor:
                        continue
                    ll = float(slot.floor_z) - bottom_t
                    rows_d.append(MortiseRow(
                        f"col {ci + 1} door floor ({side_label})", "h",
                        ll + _ref_offset(shelf_t),
                        positions, "face",
                        layout_line=round(ll, 2),
                        batten_offset=_batten_offset_for(ll, shelf_t, +1.0),
                        batten_side="below", face_side=side_label))
            div_rows_by_d[d] = rows_d

        grouped: dict[tuple, list[int]] = {}
        for d, rows_d in div_rows_by_d.items():
            grouped.setdefault(tuple(rows_d), []).append(d)
        for rows_key, ds in grouped.items():
            has_faces = any(r.kind == "face" for r in rows_key)
            if len(grouped) == 1:
                label = f"column divider (make {n_dividers})"
            elif len(ds) > 1:
                label = ("column divider "
                         f"{', '.join(str(d) for d in ds)} (make {len(ds)})")
            else:
                label = f"column divider {ds[0]}"
            _div_src = _div_panel or _side
            panels.append(PanelMortiseMap(
                panel=label,
                part_id=pid("column_divider"),
                draw_width=_div_src.finished_dims[1],
                draw_height=_div_src.finished_dims[0],
                canonical=_div_src.canonical if _div_panel is not None else "column_divider",
                width_label="depth — front edge at left",
                height_label="height (fits between bottom and top)",
                rows=rows_key,
                note=("Both faces show; edge mortises in the two ENDS "
                      "(ride the fence/plate on the LEFT face — mark it), "
                      "face mortises at each shelf row (face noted per "
                      "row, measured from the shelf's UNDERSIDE line)."
                      if has_faces else
                      "Both faces show; mortise the two ENDS only — ride "
                      "the fence/plate on the LEFT face (mark it).")
                     + _band_note(_div_src),
                front_edge="left",
                ref_face="LEFT FACE",
                back_capture_tag="",
                stock_thickness=side_t,
            ))

    shelf_like = []
    if global_shelves:
        _gp = _global_shelf_panels[0] if _global_shelf_panels else None
        shelf_like.append((
            "fixed shelf",
            len(global_shelves),
            _gp.finished_dims[0] if _gp is not None else interior_w,
            _gp.finished_dims[1] if _gp is not None else interior_panel_depth,
            _gp or _side,
        ))
    for ci, col in enumerate(cols):
        ns = len(getattr(col, "fixed_shelf_positions", ()) or ())
        if ns:
            _cp_list = _col_shelf_panels.get(ci) or []
            _cp = _cp_list[0] if _cp_list else None
            shelf_like.append((
                f"col {ci + 1} fixed shelf",
                ns,
                _cp.finished_dims[0] if _cp is not None else float(cols[ci].width_mm),
                _cp.finished_dims[1] if _cp is not None else interior_panel_depth,
                _cp or _side,
            ))
    # A door floor is drawn like a shelf — same panel, same two edge
    # mortises — but it gets its own map so the part it names on the
    # drawing is the part on the cutlist, not a shelf the cabinet has not
    # got. Grouped by label so two columns' identical floors collapse.
    _floor_widths: dict[str, list[float]] = {}
    for _lbl, _z in floor_labels:
        _floor_widths.setdefault(_lbl, []).append(_z)
    for ci, bay in enumerate(_bays(cab_cfg, None)):
        lbl = "door floor" if n_cols <= 1 else f"col {ci + 1} door floor"
        if lbl in _floor_widths:
            _fp_list = _floor_panels_by_bay.get(ci) or []
            _fp = _fp_list[0] if _fp_list else None
            shelf_like.append((
                lbl,
                len(_floor_widths[lbl]),
                _fp.finished_dims[0] if _fp is not None else float(bay.interior_width),
                _fp.finished_dims[1] if _fp is not None else interior_panel_depth,
                _fp or _side,
            ))
    for label, count, length, draw_depth, _shelf_panel in shelf_like:
        panels.append(PanelMortiseMap(
            panel=f"{label} (make {count})" if count > 1 else label,
            part_id=(pid(f"floor@{round(length, 1)}") or pid("floor")
                     if "door floor" in label else
                     pid(f"shelf_1@{round(length, 1)}") or pid("shelf_1")),
            draw_width=length, draw_height=draw_depth,
            canonical="floor" if "door floor" in label else "shelf",
            width_label="length",
            height_label="depth — front edge at bottom",
            rows=(
                MortiseRow("", "v", 0.0, positions, "edge"),
                MortiseRow("", "v", length, positions, "edge"),
            ),
            note=("Edge mortises in both ends — ride the fence/plate on "
                  "the UNDERSIDE."
                  + (" This is the floor the door closes on, not an "
                     "adjustable shelf — it is glued in with the case."
                     if "door floor" in label else "")
                  ) + _band_note(_shelf_panel),
            front_edge="bottom",
            ref_face="UNDERSIDE",
            back_capture_tag="",
            stock_thickness=shelf_t,
        ))

    thicknesses = {side_t, bottom_t, top_t}
    if (global_shelves or floor_labels or any(
            getattr(c_, "fixed_shelf_positions", ()) or () for c_ in cols)):
        thicknesses.add(shelf_t)
    plan = AssemblyPlan(
        cabinet_name=cabinet_name, copies=copies,
        size_key=size_key, size=size, stock_thickness=side_t,
        span=span, per_joint=per_joint, positions=positions,
        joints=joints, panels=panels,
        corner_style=corner_style, miter_placement=miter_placement,
        edge_band_mode=band_mode,
        edge_band_thickness_mm=band_t if band_mode != "none" else 0.0,
        edge_band_strip_width_mm=float(
            (getattr(cab_cfg, "edge_band_stock", None) or {})
            .get("strip_width_mm", 20.0)),
        face_mortised_thicknesses=(),
        panel_thicknesses=tuple(sorted(thicknesses)),
        back_capture=geo.capture,
        back_capture_engagement=float(geo.engagement) if geo.machined else 0.0,
        back_style=getattr(cab_cfg, "back_style", "full_height"),
        width=float(cab_cfg.width),
        height=height,
        depth=depth,
        drawer_box_prefinished=bool(
            getattr(cab_cfg, "drawer_box_prefinished", False)),
    )
    plan.face_mortised_thicknesses = tuple(
        _face_mortised_thicknesses(plan, cab_cfg))
    plan.step_diagrams = _build_carcass_diagrams(
        cab_cfg, id_map=id_map, cabinet_name=cabinet_name,
        assembled=assembled)
    plan.steps = _build_steps(plan, cab_cfg)
    plan.drawer_boxes = build_drawer_box_plans(
        cab_cfg, id_map, assembled=assembled)
    plan.box_steps = _build_box_steps(plan.drawer_boxes, cab_cfg)
    from .assembly_diagrams import build_interior_drilling_plan
    plan.interior_drilling = build_interior_drilling_plan(
        cab_cfg, cabinet_name=cabinet_name, copies=copies,
        id_map=id_map, assembled=assembled)
    return plan


def _face_mortised_thicknesses(plan: AssemblyPlan, cab_cfg) -> list[float]:
    """Thicknesses of the panels that actually take a FACE mortise.

    Not every panel does, and a wall claim is only about the ones that do:
    an edge mortise goes into the panel's END and has the whole panel behind
    it. Mirrors how the maps are built — the top and bottom get face rows
    only where there are dividers, the sides only where there are shelves
    or door floors, and a divider only where its columns carry shelves or
    door floors.

    Reducing over every thickness instead put a stop-work warning on a case
    whose 12 mm panels are edge-mortised only, and told the builder to
    shorten a plunge that was correct.
    """
    cols = list(getattr(cab_cfg, "columns", []) or [])
    n_div = max(0, len(cols) - 1)
    global_shelves = list(getattr(cab_cfg, "fixed_shelf_positions", []) or [])
    col_shelves = any(getattr(c, "fixed_shelf_positions", ()) or ()
                      for c in cols)
    has_floors = any(pm.canonical == "floor" for pm in plan.panels)
    side_t = float(getattr(cab_cfg, "side_thickness", plan.stock_thickness))
    out: list[float] = []
    if global_shelves or col_shelves or has_floors:
        out.append(side_t)                       # side faces take shelf/floor rows
    if n_div:
        out.append(float(getattr(cab_cfg, "bottom_thickness", side_t)))
        out.append(float(getattr(cab_cfg, "top_thickness", side_t)))
    if (col_shelves or has_floors) and n_div:
        out.append(side_t)                       # divider faces take them too
    return sorted(set(out))


def _wall_text(plan: AssemblyPlan, spec) -> str:
    """What the plunge leaves behind a FACE mortise, on the thinnest panel.

    This read ``plan.stock_thickness`` — which is the SIDE thickness — and
    asserted it of every panel. The top and bottom carry face mortises too
    (their divider rows), so on a case with 18 mm sides and a 12 mm top a
    15 mm plunge does not leave a 3 mm wall: it comes out the far face by
    3 mm. The correct pattern was already two sentences away in the same
    paragraph — ``_fence_text`` reads ``plan.panel_thicknesses``.

    But it must reduce over the FACE-mortised panels only. Reducing over all
    of them cried wolf on a case whose thin panels are edge-mortised.
    """
    depth = spec.mortise_depth_per_side
    ts = sorted(plan.face_mortised_thicknesses)
    if not ts:
        return ("no face mortises in this carcass — every joint is cut into "
                "a panel END, which has the full panel behind it")
    thinnest = ts[0]
    wall = thinnest - depth
    if wall <= 0:
        return (f"this BREAKS THROUGH {abs(wall):g} mm on the "
                f"{thinnest:g} mm panels — reduce the plunge or use a "
                "shorter tenon before cutting any face mortise")
    if len(ts) == 1:
        return f"this leaves a {wall:g} mm wall behind face mortises in " \
               f"{thinnest:g} mm stock"
    return (f"this leaves {wall:g} mm behind a face mortise in the thinnest "
            f"stock here ({thinnest:g} mm); "
            + ", ".join(f"{t:g} mm → {t - depth:g} mm" for t in ts[1:])
            + " elsewhere")


def _fence_text(plan: AssemblyPlan) -> str:
    """Fence-height wording. One 10 mm setting (the DF 500's fixed base
    height, = a 0-offset Domiplate) covers every panel thick enough to take
    it; thin stock gets a centred fallback with an explicit batten offset."""
    ts = plan.panel_thicknesses or (plan.stock_thickness,)
    thin = sorted(t for t in ts if t < BASE_REF_MIN_THICKNESS_MM)
    base = (f"height {DF500_BASE_HEIGHT_MM:g} mm (DF 500 fixed base height / "
            "0-offset Domiplate) from each panel's REFERENCE face — do NOT "
            "recentre to t/2")
    if not thin:
        return base + ". ONE setting covers every panel"
    per = " · ".join(
        f"{t:g} mm panels → fence {t / 2:g} mm (centred), clamp face-row "
        f"battens {DF500_BASE_HEIGHT_MM - t / 2:g} mm SHORT of reference line"
        for t in thin)
    return (base + f" on panels ≥ {BASE_REF_MIN_THICKNESS_MM:g} mm. "
            f"THIN stock: {per}")


def _back_capture_step(geo) -> AssemblyStep:
    """The router work a machined back capture adds, with real numbers."""
    cut = f"{geo.cut_run:g} mm wide × {geo.cut_depth:g} mm deep"
    if geo.capture == "dado":
        where = f"a groove {cut}, set {geo.setback:g} mm in from rear edge"
        checks = (
            "Cut test groove in scrap — back must slide in smoothly without forcing.",
            f"STOP side grooves {geo.engagement:g} mm past bottom top-face and top underside (no exit notch).",
            "Run top and bottom grooves full length through both ends.",
        )
        why = "Captive dado backs cannot be fitted after glue-up; stopping side cuts hides the groove at top/bottom corners."
    elif geo.capture == "half_lap":
        where = f"a rabbet {cut} at rear edge"
        checks = (
            f"STOP side rabbets {geo.engagement:g} mm past bottom top-face and top underside; run top/bottom through.",
            f"Test-lap scrap first, then machine all 4 edges of the back panel's FRONT face ({geo.lap_run:g} × {geo.lap_depth:g} mm).",
        )
        why = "Half-lap splits the back thickness across case and back rabbets; stopping side cuts avoids exposed corner notches."
    else:
        where = f"a rabbet {cut} at rear edge"
        checks = (
            f"STOP side rabbets {geo.engagement:g} mm past bottom top-face and top underside (no corner exit notch).",
            "Run top and bottom rabbets full length; err a hair deep so back never sits proud.",
        )
        why = "Stopping side rabbets keeps rear notches off the visible top and bottom surfaces."
    extra = (f" Then rabbet the BACK panel itself ({geo.lap_run:g} × {geo.lap_depth:g} mm, FRONT face)."
             if geo.capture == "half_lap" else "")
    return AssemblyStep(
        "Machine the back capture",
        f"Cut {where} on INNER face of sides, underside of top, and top face of bottom. "
        f"One fence setting covers all four.{extra}",
        checklist=checks,
        why=why,
    )


def build_drawer_box_plans(
    cab_cfg,
    id_map=None,
    assembled: Optional["AssembledCabinet"] = None,
) -> list[DrawerBoxPlan]:
    """Resolve every drawer box in a carcass, bottom-up per column.

    Boxes come from ``drawer.box_config_for_opening`` — the cutlist's own
    resolver — so a box described here is the box on the parts list. When
    ``assembled`` is provided, panel dimensions and ``blum_rear_notch``
    presence are cross-checked against the compiled ``AssembledCabinet`` IR.
    """
    from .drawer import box_config_for_opening

    id_map = id_map or {}
    interior_depth = cab_cfg.interior_depth
    interior_width = cab_cfg.interior_width

    def _box_pid(name: str, a: float, b: float, t: float) -> str:
        sa, sb, st = f"{float(a):.1f}", f"{float(b):.1f}", f"{float(t):.1f}"
        return (
            id_map.get(f"{name}@{sa}x{sb}x{st}")
            or id_map.get(f"{name}@{sb}x{sa}x{st}")
            or id_map.get(f"{name}@{sa}x{sb}")
            or id_map.get(f"{name}@{sb}x{sa}")
            or id_map.get(name, "")
        )

    # Index IR drawer-box panels and Blum rear-notch features when available.
    ir_box_panels: dict[tuple[int, int, str], object] = {}
    ir_notched_backs: set[str] = set()
    if assembled is not None:
        for p in assembled.panels:
            if p.role == "drawer_box" and p.bay is not None and p.slot is not None:
                ir_box_panels.setdefault((p.bay, p.slot, p.canonical), p)
        for feat in assembled.features:
            if feat.kind == "blum_rear_notch":
                ir_notched_backs.add(feat.host_panel_id)

    # A single-column cabinet carries its stack on the config itself; a
    # multi-column one carries one stack per column.
    if cab_cfg.columns:
        columns = [(i + 1, col.width_mm, list(col.openings))
                   for i, col in enumerate(cab_cfg.columns)]
    else:
        columns = [(1, interior_width, list(cab_cfg.openings or []))]

    plans: list[DrawerBoxPlan] = []
    for bay_idx, (col_no, col_width, openings) in enumerate(columns):
        drawer_no = 0
        for slot_idx, op in enumerate(openings):
            if op.opening_type != "drawer":
                continue
            drawer_no += 1
            d = box_config_for_opening(
                cab_cfg, col_width, op.height_mm, interior_depth, op)
            ir_side = ir_box_panels.get((bay_idx, slot_idx, "drawer_box_side"))
            ir_back = ir_box_panels.get((bay_idx, slot_idx, "drawer_box_back"))
            ir_bot = ir_box_panels.get((bay_idx, slot_idx, "drawer_box_bottom"))
            s_len = round(
                ir_side.finished_dims[0] if ir_side is not None
                else d.side_panel_length, 1
            )
            s_ht = round(
                ir_side.finished_dims[1] if ir_side is not None
                else d.box_height, 1
            )
            fb_len = round(
                ir_back.finished_dims[0] if ir_back is not None
                else d.front_back_panel_length, 1
            )
            fb_ht = round(
                ir_back.finished_dims[1] if ir_back is not None
                else d.box_height, 1
            )
            b_len = round(
                ir_bot.finished_dims[0] if ir_bot is not None
                else d.bottom_panel_width, 1
            )
            b_wid = round(
                ir_bot.finished_dims[1] if ir_bot is not None
                else d.bottom_panel_depth, 1
            )
            back_machining = d.slide.back_machining
            if (
                assembled is not None
                and ir_back is not None
                and ir_back.id not in ir_notched_backs
            ):
                back_machining = None
            plans.append(DrawerBoxPlan(
                label=(f"column {col_no}, drawer {drawer_no} from the bottom"
                       if len(columns) > 1 else
                       f"drawer {drawer_no} from the bottom"),
                column=col_no,
                position=drawer_no,
                side_length=s_len,
                side_height=s_ht,
                front_back_length=fb_len,
                front_back_height=fb_ht,
                stock_thickness=d.side_thickness,
                bottom_length=b_len,
                bottom_width=b_wid,
                bottom_thickness=d.bottom_thickness,
                dado_depth=d.bottom_dado_depth,
                dado_inset=d.bottom_dado_inset,
                joinery=d.joinery_style.value,
                laps_front=d.joinery.laps_front,
                lip=d.joinery.lip,
                engagement=d.joinery.engagement_x,
                box_width=round(d.box_width, 1),
                box_depth=round(d.box_depth, 1),
                box_inside_width=round(d.box_inside_width, 1),
                clearance_reference=d.slide.clearance_reference.value,
                back_machining=back_machining,
                slide_key=d.slide_key,
                slide_length=round(d.box_depth, 1),
                opening_width=round(col_width, 1),
                opening_height=round(op.height_mm, 1),
                part_ids=(
                    _box_pid("drawer_box_side", s_len, s_ht, d.side_thickness),
                    _box_pid("drawer_box_front", fb_len, s_ht, d.side_thickness),
                    _box_pid("drawer_box_back", fb_len, s_ht, d.side_thickness),
                    _box_pid("drawer_box_bottom", b_len, b_wid, d.bottom_thickness),
                ),
            ))
    return plans


def _slide_label(key: str) -> str:
    """Resolve a slide config key to its BOM display name."""
    from .hardware import get_slide
    try:
        return get_slide(key).name
    except KeyError:
        return key


def _slide_name(boxes: list) -> str:
    """Name the slides the way the hardware BOM does, not by config key."""
    keys = sorted({b.slide_key for b in boxes})
    if len(keys) == 1:
        return f"{_slide_label(keys[0])} throughout."
    named = ", ".join(_slide_label(k) for k in keys)
    return (f"MIXED slides in this run — {named}. Verify each box's row "
            "before mounting.")


def _box_table_caption(boxes: list) -> str:
    """One concise line explaining corner lap direction (order-invariant)."""
    if not boxes:
        return ""
    joints = sorted({b.joinery.replace("_", "-") for b in boxes})
    joint = " / ".join(joints)
    front_boxes = [b for b in boxes if b.laps_front]
    side_boxes = [b for b in boxes if not b.laps_front]
    if front_boxes and side_boxes:
        f_joints = " / ".join(sorted({b.joinery.replace("_", "-") for b in front_boxes}))
        s_joints = " / ".join(sorted({b.joinery.replace("_", "-") for b in side_boxes}))
        front_lips = sorted({b.lip for b in front_boxes})
        lip_txt = " / ".join(f"{l:g} mm" for l in front_lips)
        engs = sorted({b.engagement for b in side_boxes})
        seat = (f" seating {' / '.join(f'{e:g} mm' for e in engs)} into each side"
                if any(engs) else " butting between sides")
        return (
            f"MIXED corners ({joint}): {f_joints} (front-lapping, "
            f"{len(front_boxes)} box{'es' if len(front_boxes) != 1 else ''}) — "
            f"front & back run FULL box width, sides cut short by 2× lip "
            f"({lip_txt}/corner — verify on a test corner); "
            f"{s_joints} (side-lapping, "
            f"{len(side_boxes)} box{'es' if len(side_boxes) != 1 else ''}) — "
            f"sides run FULL box depth, front & back cut short{seat}. "
            "Check finished dims against table."
        )
    if front_boxes:
        front_lips = sorted({b.lip for b in front_boxes})
        lip_txt = " / ".join(f"{l:g} mm" for l in front_lips)
        return (f"{joint} corners (front-lapping): front & back run FULL box "
                f"width; sides are cut short by 2× lip ({lip_txt}/corner — "
                "verify on a test corner). Check finished dims against table.")
    engs = sorted({b.engagement for b in side_boxes})
    seat = (f" seating {' / '.join(f'{e:g} mm' for e in engs)} into each side"
            if any(engs) else " butting between sides")
    return (f"{joint} corners (side-lapping): sides run FULL box depth; "
            f"front & back cut short{seat}. Check finished dims against table.")


def _groove_step(bottoms: list, depths: list, insets: list) -> AssemblyStep:
    """The bottom-groove step, reduced across the whole run (order-invariant)."""
    uniform = len(bottoms) == 1 and len(depths) == 1 and len(insets) == 1

    def _mm(vals):
        return " and ".join(f"{v:g} mm" for v in vals)

    if uniform:
        return AssemblyStep(
            "Groove for the bottoms — one saw setup, every part",
            f"Cut {bottoms[0]:g} mm wide × {depths[0]:g} mm deep, "
            f"{insets[0]:g} mm up from bottom edge on INSIDE face of all four parts.",
            checklist=(
                f"Set fence {insets[0]:g} mm from BOTTOM edge and cutter to "
                f"{bottoms[0]:g} mm wide.",
                "Test-groove offcut and dry-fit an actual bottom (snug, slides freely).",
                "Run all 4 parts of every box before tearing down setup.",
            ),
            why="A bottom forced into an undersized groove bows the box out of square.",
        )

    varies = []
    if len(bottoms) > 1:
        varies.append(f"width ({_mm(bottoms)})")
    if len(depths) > 1:
        varies.append(f"depth ({_mm(depths)})")
    if len(insets) > 1:
        varies.append(f"height ({_mm(insets)})")
    same = []
    if len(depths) == 1:
        same.append(f"{depths[0]:g} mm deep")
    if len(insets) == 1:
        same.append(f"{insets[0]:g} mm up from bottom edge")
    same_txt = (" " + " and ".join(same) + " on every part." if same else "")
    n_setups = len(bottoms) if len(bottoms) > 1 else max(
        len(depths), len(insets))
    return AssemblyStep(
        f"Groove for the bottoms — {n_setups} setups, NOT one",
        "Groove " + ", ".join(varies) + " varies across boxes." + same_txt
        + " Sort by bottom thickness and batch each width separately.",
        checklist=(
            "Sort parts into groups by bottom thickness BEFORE approaching saw.",
            "Per group: set cutter width (" + _mm(bottoms)
            + "), test-fit actual bottom in offcut, verify fence height.",
            "Run all 4 parts of every box in each group.",
        ),
        why="Groove width matches each box's bottom panel thickness; re-checking fence height after cutter swaps prevents misaligned grooves.",
    )


def _back_machining_step(boxes: list) -> Optional[AssemblyStep]:
    """Rear drawer-back preparation step (notches + angled hook bores)."""
    machined = [b for b in boxes if b.back_machining is not None]
    if not machined:
        return None

    specs = sorted(
        {b.back_machining for b in machined},
        key=lambda m: (m.notch_min_width_mm, m.notch_height_mm,
                       m.hook_bore_diameter_mm, m.hook_bore_depth_mm,
                       m.template_part),
    )
    all_machined = len(machined) == len(boxes)

    slide_names = sorted({_slide_label(b.slide_key) for b in machined})
    scope = ("Every drawer back in this run" if all_machined else
             f"The {len(machined)} of {len(boxes)} drawer backs running on "
             f"{_and_list(slide_names)}")

    clauses = []
    checklist_items = []
    for bm in specs:
        tmpl = (f" (Blum template {bm.template_part})"
                if bm.template_part else "")
        clauses.append(
            f"two rear bottom notches ≥ {bm.notch_min_width_mm:g} mm wide × "
            f"{bm.notch_height_mm:g} mm tall and two "
            f"Ø {bm.hook_bore_diameter_mm:g} × {bm.hook_bore_depth_mm:g} mm "
            f"hook bores{tmpl}"
        )
        checklist_items.append(
            f"Cut 2 bottom-end notches in back panel: ≥ "
            f"{bm.notch_min_width_mm:g} mm wide × {bm.notch_height_mm:g} mm tall."
        )
        checklist_items.append(
            f"Bore 2 angled Ø {bm.hook_bore_diameter_mm:g} × "
            f"{bm.hook_bore_depth_mm:g} mm hook bores in rear face"
            + (f" using Blum template {bm.template_part}."
               if bm.template_part else ".")
        )

    if not all_machined:
        checklist_items.insert(
            0,
            f"Separate the {len(machined)} backs for {_and_list(slide_names)} "
            "(other boxes need no rear machining).",
        )

    checklist_items.append(
        "Test-seat a runner's rear hook and confirm clearance through both notches."
    )

    return AssemblyStep(
        "Machine the drawer backs for the runners",
        f"{scope} requires rear machining before mounting: "
        + "; ".join(clauses) + ".",
        checklist=tuple(checklist_items),
    )


def _build_box_steps(boxes: list, cab_cfg) -> list[AssemblyStep]:
    """Batch bench sequence for drawer boxes (strictly order-invariant)."""
    if not boxes:
        return []

    def _set(attr):
        return sorted({getattr(b, attr) for b in boxes})

    def _mm(vals) -> str:
        return " and ".join(f"{v:g} mm" for v in vals)

    stocks = _set("stock_thickness")
    depths = _set("dado_depth")
    insets = _set("dado_inset")
    joints = sorted({b.joinery.replace("_", "-") for b in boxes})
    front_boxes = [b for b in boxes if b.laps_front]
    side_boxes = [b for b in boxes if not b.laps_front]
    mixed_laps = bool(front_boxes and side_boxes)
    front_lips = sorted({b.lip for b in front_boxes})
    bottoms = _set("bottom_thickness")
    heights = _set("side_height")
    n = len(boxes)
    inside_widths = sorted({
        (b.opening_width, b.box_width, b.box_inside_width)
        for b in boxes if b.clearance_reference == "inside"
    })
    inside_ref = bool(inside_widths)

    pf = getattr(cab_cfg, "drawer_box_prefinished", False)
    if pf == "mixed":
        stock_txt = "Baltic birch (MIXED raw & pre-finished — check cutlist per box)"
    elif pf is True or pf == "all":
        stock_txt = "pre-finished Baltic birch"
    else:
        stock_txt = "Baltic birch"
    t_txt = _mm(stocks)
    joint = " and ".join(joints)
    all_txt = "all " if len(stocks) == 1 and len(joints) == 1 else ""
    bottom_txt = (f"{bottoms[0]:g} mm" if len(bottoms) == 1 else
                  _mm(bottoms) +
                  " — check table row, they are NOT all the same")
    h_word = "height" if len(heights) == 1 else "heights"

    if mixed_laps:
        f_joints = " and ".join(sorted({b.joinery.replace("_", "-") for b in front_boxes}))
        s_joints = " and ".join(sorted({b.joinery.replace("_", "-") for b in side_boxes}))
        lap_check = (
            f"MIXED corner styles — {f_joints} ({len(front_boxes)}): fronts/backs run FULL "
            f"box width and wrap sides (sides cut short); {s_joints} ({len(side_boxes)}): "
            "sides run FULL box depth (fronts/backs cut short between sides) — use cutlist dims."
        )
        lip_txt = _mm(front_lips)
        corner_body = (
            f"Batch each corner style separately on marked INSIDE faces: {f_joints} "
            f"({len(front_boxes)} box{'es' if len(front_boxes) != 1 else ''} — cutlist "
            f"assumes {lip_txt} lip, CONFIRM ON A TEST CORNER before cutting sides to length) "
            f"and {s_joints} ({len(side_boxes)} box{'es' if len(side_boxes) != 1 else ''}, "
            "side-lapping)."
        )
    elif front_boxes:
        lap_check = (
            "Fronts/backs run FULL box width and wrap sides; sides cut short — use cutlist dims."
        )
        lip_txt = _mm(front_lips)
        corner_body = (
            f"Batch all four {joint} corners on marked INSIDE faces. Cutlist assumes "
            f"{lip_txt} lip — CONFIRM ON A TEST CORNER before cutting sides to length."
        )
    else:
        lap_check = (
            "Sides run FULL box depth; fronts/backs cut short between sides — use cutlist dims."
        )
        corner_body = f"Batch all four {joint} corners on marked INSIDE faces."

    steps = [
        AssemblyStep(
            "Drawer boxes — read before cutting",
            f"{n} boxes · {all_txt}{t_txt} {stock_txt} · {joint} corners · "
            f"{bottom_txt} captured bottom. Mark INSIDE face on all 4 parts first.",
            checklist=(
                f"Group parts into per-box sets ({len(heights)} box {h_word}).",
                "Mark INSIDE face on every part — all corner joints and bottom grooves cut on this face.",
                lap_check,
            ) + ((
                "Runners constrain INSIDE width: " + "; ".join(
                    f"{ow:g} mm opening → {bw:g} outside / {iw:g} inside"
                    for ow, bw, iw in inside_widths) + ".",
            ) if inside_ref else ()),
        ),
        _groove_step(bottoms, depths, insets),
        AssemblyStep(
            f"Cut the {joint} corners",
            corner_body,
            checklist=(
                "Dial setup on same-stock offcut; verify 90° hand-pressure fit and keep test corner on bench.",
                "Cut all parts keeping box sets separate; confirm joint lands on INSIDE face.",
            ),
        ),
        AssemblyStep(
            "Assemble the boxes",
            "Dry-fit each box with its captured bottom before gluing.",
            checklist=(
                "Dry-fit with bottom in grooves; verify finished W×D against table row, diagonals equal, and sits flat.",
                "Glue the corners only — bottom FLOATS in its grooves (never glue bottom).",
                "Clamp, check equal diagonals and zero twist, wipe wet inside squeeze-out.",
            ),
            why="Gluing a captured bottom turns seasonal movement into a split panel; twist binds even high-end runners.",
        ),
    ]
    back_step = _back_machining_step(boxes)
    if back_step is not None:
        steps.append(back_step)
    steps.append(
        AssemblyStep(
            "Fit the slides",
            f"{_slide_name(boxes)} Mount only after carcass cures on final feet.",
            checklist=(
                ("Check box height and INSIDE width before drilling: "
                 + "; ".join(f"{ow:g} mm opening → {iw:g} mm inside"
                             for ow, _bw, iw in inside_widths) + "."
                 if inside_ref else
                 "Check box height and width against opening before drilling."),
                "Mount and cycle each box full travel before hanging faces; clear any bind while empty.",
            ),
        ),
    )
    return steps


def _classify_glue_topology(plan: AssemblyPlan) -> dict:
    """Classify carcass interior joinery from ``plan.joints`` into the exact
    physical assembly topology so glue-up order matches real mechanics."""
    dividers = sorted({j.edge_part for j in plan.joints
                       if j.edge_part.startswith("divider")})
    horiz_walls: dict[str, set[str]] = {}
    for j in plan.joints:
        if j.edge_part in ("bottom", "top") or j.edge_part.startswith("divider"):
            continue
        horiz_walls.setdefault(j.edge_part, set()).add(j.face_part)

    side_to_side = sorted(
        p for p, walls in horiz_walls.items()
        if walls == {"left side", "right side"})
    between_divs = sorted(
        p for p, walls in horiz_walls.items()
        if walls and all(w.startswith("divider") for w in walls))
    outer_col = sorted(
        p for p, walls in horiz_walls.items()
        if any(w in ("left side", "right side") for w in walls)
        and any(w.startswith("divider") for w in walls))
    return {
        "dividers": dividers,
        "side_to_side": side_to_side,
        "between_divs": between_divs,
        "outer_col": outer_col,
        "has_inner": bool(dividers or horiz_walls),
    }


def _glue_up_step(plan: AssemblyPlan, miter: bool,
                  has_inner: bool, captive_back: bool = False) -> AssemblyStep:
    """Topology-aware carcass glue-up sequence (all 5 physical topologies +
    captive dado back)."""
    topo = _classify_glue_topology(plan)
    has_struct = has_inner or topo["has_inner"]
    divs = topo["dividers"]
    s2s = topo["side_to_side"]
    b_div = topo["between_divs"]
    o_col = topo["outer_col"]

    glue_rule = (
        "Apply glue into BOTH mortises and onto mating edges — never onto "
        "the tenon itself, which swells on contact and can jam.")

    stages: list[str] = []
    if not has_struct:
        stages.append(
            f"Glue the case in ONE stage (no interior structure). {glue_rule}")
        if miter:
            if captive_back:
                stages.append(
                    "Slide the back panel into the bottom, left-side, and top "
                    "grooves BEFORE closing the final side — it cannot go in afterwards.")
            stages += [
                "Run painter's tape across each miter's OUTSIDE corner as a "
                "hinge, glue miter faces, and fold closed.",
                "Pull corners tight with band clamps (plus bar clamps and "
                "cauls as backup).",
            ]
        elif captive_back:
            stages.append(
                "Seat bottom and top squarely into left side, slide the back "
                "panel into the bottom, left-side, and top grooves NOW "
                "(BEFORE closing the final side — it cannot go in afterwards), "
                "then close right side onto ends and clamp across every joint with cauls.")
        else:
            stages.append(
                "Seat bottom and top squarely into left side, lower right "
                "side onto ends, and clamp across every joint with cauls.")
    elif not divs and s2s:
        parts_txt = _and_list(s2s)
        stages.append(
            f"STAGE 1 — lay left side flat (inner face up). {glue_rule} "
            f"Glue bottom, {parts_txt}, and top squarely into left side.")
        if captive_back:
            stages.append(
                "Slide the back panel into the bottom, left-side, and top "
                "grooves NOW (BEFORE closing the final side — it cannot go in afterwards).")
        if miter:
            stages.append(
                "STAGE 2 — tape outside miter corners as hinges, fold right "
                "side onto all horizontal ends, and pull tight with band clamps.")
        else:
            stages.append(
                "STAGE 2 — lower right side squarely onto all horizontal "
                "ends at once; clamp across every joint with cauls.")
    elif divs and not (b_div or o_col or s2s):
        stages.append(
            f"STAGE 1 — inner core. {glue_rule} Glue dividers into BOTTOM "
            "panel, check square, and cap evenly with TOP panel.")
        if miter:
            if captive_back:
                stages.append(
                    "Slide the back panel into the bottom, left-side, and top "
                    "grooves BEFORE closing the final side — it cannot go in afterwards.")
            stages.append(
                "STAGE 2 — tape outside miter corners as hinges, fold sides "
                "closed, and pull tight with band clamps + cauls.")
        elif captive_back:
            stages.append(
                "STAGE 2 — seat left side onto bottom and top ends, slide the "
                "back panel into the bottom, left-side, and top grooves NOW "
                "(BEFORE closing the final side — it cannot go in afterwards), "
                "then close right side and clamp across every joint with cauls.")
        else:
            stages.append(
                "STAGE 2 — bring both sides squarely onto bottom and top ends; "
                "clamp across every joint with cauls.")
    elif b_div:
        b_txt = _and_list(b_div)
        extra_outer = (f" seat {_and_list(o_col)} into their divider faces,"
                       if o_col else "")
        stages.append(
            f"STAGE 1 — inner subassembly. {glue_rule} Glue {b_txt} between "
            f"its bounding dividers FIRST, seat subassembly into BOTTOM "
            f"(check square),{extra_outer} and cap evenly with TOP.")
        if miter:
            if captive_back:
                stages.append(
                    "Slide the back panel into the bottom, left-side, and top "
                    "grooves BEFORE closing the final side — it cannot go in afterwards.")
            stages.append(
                "STAGE 2 — tape outside miter corners as hinges, fold sides "
                "closed onto all outer ends, and pull tight with band clamps.")
        elif captive_back:
            outer_ends = ("bottom, top, and outer shelf/floor ends"
                          if o_col else "bottom and top ends")
            stages.append(
                f"STAGE 2 — seat left side onto its {outer_ends}, slide the "
                "back panel into the bottom, left-side, and top grooves NOW "
                "(BEFORE closing the final side — it cannot go in afterwards), "
                "then close right side onto all outer ends and clamp across every joint with cauls.")
        else:
            outer_ends = ("bottom, top, and outer shelf/floor ends"
                          if o_col else "bottom and top ends")
            stages.append(
                f"STAGE 2 — bring each outer side squarely onto {outer_ends} "
                "simultaneously; clamp across every joint with cauls.")
    else:
        o_txt = _and_list(o_col + s2s)
        stages.append(
            f"STAGE 1 — inner core. {glue_rule} Glue dividers into BOTTOM "
            f"panel, seat {o_txt} into divider faces, check square, and cap "
            "evenly with TOP.")
        if miter:
            if captive_back:
                stages.append(
                    "Slide the back panel into the bottom, left-side, and top "
                    "grooves BEFORE closing the final side — it cannot go in afterwards.")
            stages.append(
                "STAGE 2 — tape outside miter corners as hinges, fold sides "
                "closed onto all ends, and pull tight with band clamps.")
        elif captive_back:
            stages.append(
                "STAGE 2 — seat left side onto its bottom, top, and outer "
                "shelf/floor ends, slide the back panel into the bottom, "
                "left-side, and top grooves NOW (BEFORE closing the final side "
                "— it cannot go in afterwards), then close right side and clamp with cauls.")
        else:
            stages.append(
                "STAGE 2 — bring each outer side squarely onto bottom, top, "
                "and outer shelf/floor ends simultaneously; clamp with cauls.")

    stages += [
        "Measure both diagonals IMMEDIATELY and rack square before glue tacks.",
        "Confirm zero twist (no rock on reference surface) and wipe all wet "
        "squeeze-out inside corners.",
    ]
    return AssemblyStep(
        "Glue up in stages",
        "Read through before opening glue — execute in sequence without pausing.",
        checklist=tuple(stages),
        why="A joint needing heavy clamp force will spring open; cured squeeze-out blocks finish and shows pale.",
    )


def _show_face_step(plan: AssemblyPlan, cab_cfg) -> AssemblyStep:
    """Decide show faces and grain BEFORE anything is cut or mortised."""
    on_legs = getattr(cab_cfg, "leg_count", 0) > 0
    has_doors = any(op.opening_type in ("door", "door_pair")
                    for col in (cab_cfg.columns or [])
                    for op in col.openings) or any(
        op.opening_type in ("door", "door_pair")
        for op in (cab_cfg.openings or []))
    n_shelf = len(cab_cfg.fixed_shelf_positions or ())
    n_div = max(len(cab_cfg.columns or []) - 1, 0)

    seen = [
        "SIDES: OUTSIDE face shows (bury worst faces on abutting cabinets).",
        "TOP: upper face is primary show surface.",
        ("BOTTOM: UNDERSIDE shows (stands on legs)."
         if on_legs else
         "BOTTOM: upper face shows; underside is never seen."),
    ]
    if n_div:
        seen.append(
            f"DIVIDERS ({n_div}): BOTH faces are seen — no hidden side.")
    if n_shelf:
        seen.append(
            f"FIXED SHELVES ({n_shelf}): top and underside both show.")
    if has_doors:
        seen.append(
            "INTERIOR: visible whenever doors open.")

    return AssemblyStep(
        "Choose show faces and grain direction — before any other cut",
        "Lay all panels good-face up and orient before mortising; grain direction beats minor face flaws.",
        checklist=tuple(seen) + (
            "GRAIN runs along each panel's LENGTH (first cutlist dim) — stand panels up to check flow.",
            "Mark each panel's HIDDEN face with part ID, grain arrow, and FRONT edge.",
        ),
        why="Once mortised a panel is committed — marking the wrong face puts every slot on the show surface.",
    )


def _build_steps(plan: AssemblyPlan, cab_cfg) -> list[AssemblyStep]:
    s = plan.size
    t = plan.stock_thickness
    pos_txt = ", ".join(f"{p:.0f}" for p in plan.positions)
    n_joints = len(plan.joints)
    miter = plan.corner_style == "miter"
    n_butt = sum(1 for j in plan.joints if j.kind == "butt")
    under_top = (getattr(cab_cfg, "back_style", "full_height") == "under_top"
                 and not miter)
    has_divider = any("divider" in pm.panel for pm in plan.panels)
    has_shelf = any("shelf" in pm.panel for pm in plan.panels)
    has_floor = any(pm.canonical == "floor" for pm in plan.panels)
    back_edges = _and_list(
        (["top"] if not under_top else []) + ["bottom"]
        + (["dividers"] if has_divider else [])
        + (["fixed shelves"] if has_shelf else []))
    from .cabinet import back_capture_geometry
    geo = back_capture_geometry(cab_cfg)
    if geo.machined:
        seat = "grooves" if geo.capture == "dado" else "rabbets"
        back_seat_txt = (
            f"test-fit back in {seat} ({geo.engagement:g} mm engagement)"
            + (", and it must go in NOW: once closed it cannot be fitted"
               if geo.captive else ", dropping in from behind"))
    else:
        back_seat_txt = (
            "slide back up from bottom end (behind "
            f"rear edges of the {back_edges}) against underside of the full-depth top"
            if under_top else
            "test-fit the back panel in its rear pocket — drops in from "
            f"behind against rear edges of the {back_edges}, flush with sides")
    face_panels = [pm.panel for pm in plan.panels
                   if any(r.kind == "face" for r in pm.rows)]

    steps = [
        _show_face_step(plan, cab_cfg),
        AssemblyStep(
            "Inventory and label the parts",
            "Pull carcass panels from cutlist; pencil part ID on HIDDEN face near a back corner. "
            "Mark mirrored sides L / R."
            + (" Verify 45° miter long-points land on the OUTSIDE face."
               if miter else ""),
        ),
        AssemblyStep(
            "Mark every joint",
            f"Dry-stack carcass and draw a cabinetmaker's triangle across all {n_joints} seams. "
            "Mark every panel's FRONT edge (datum for all mortises).",
        ),
    ]

    if plan.edge_band_mode == "hardwood":
        bt = plan.edge_band_thickness_mm
        steps.append(AssemblyStep(
            "Band the front edges (hardwood strips)",
            f"Glue {bt:g} mm hardwood strips (ripped {plan.edge_band_strip_width_mm:g} mm wide) "
            "to FRONT edges of all carcass panels, cure, and flush-trim BEFORE mortising — "
            "all positions reference the BANDED front edge.",
            why="Cores were cut short by band thickness; face panels get 4-edge banding at finishing (footage on BOM).",
        ))

    steps.append(AssemblyStep(
        "Set up the Domino machine",
        f"DF 500 · {s.tenon_thickness:g} mm cutter · plunge {s.mortise_depth_per_side:g} mm "
        f"({_wall_text(plan, s)}) · fence 90°, {_fence_text(plan)}. "
        "Width: TIGHT front mortise, middle (slotted) for all others.",
        why="Matching fence to the DF 500's 10 mm base height puts edge and face slots in one plane; tight front slots register flush while slotted mates absorb tolerance.",
    ))

    if n_butt:
        thin_t = [th for th in (plan.panel_thicknesses or (t,))
                  if th < BASE_REF_MIN_THICKNESS_MM]
        steps.append(AssemblyStep(
            "Mark the reference faces",
            "Mark ONE reference face per interior panel: bottom/top → OUTSIDE · "
            "fixed shelves → UNDERSIDE · dividers → LEFT face. "
            f"Every slot registers {DF500_BASE_HEIGHT_MM:g} mm from this face.",
            why="Flushness comes from sharing one reference plane, not from centring slots in stock thickness.",
        ))
        steps.append(AssemblyStep(
            "Cut the edge mortises (butt joints)",
            f"Batch all panel-END mortises (dividers, fixed shelves"
            f"{'' if miter else ', bottom, top'}): {plan.per_joint}/end at "
            f"{pos_txt} mm from FRONT edge, riding fence/0-offset plate on REFERENCE face."
            + (f" Single {DF500_BASE_HEIGHT_MM:g} mm setting covers all edge slots."
               if not thin_t else
               " Thin panels use centred fallback per setup table."),
        ))
        steps.append(AssemblyStep(
            "Cut the face mortises",
            "Strike each row's REFERENCE LINE square off FRONT edge "
            "(panel END for sides; UNDERSIDE for shelves; LEFT-face line for dividers). "
            "Clamp straight batten ON the line, stand DF 500 on base inside footprint "
            f"against batten, plunge {DF500_BASE_HEIGHT_MM:g} mm past line "
            "(front TIGHT, rest slotted)."
            + (f" Face rows on: {', '.join(face_panels)}." if face_panels else "")
            + (" Miter corners come next." if miter else ""),
            why="See one-time 10 mm Registration cross-sections on Page 2; never align face slots by eye.",
        ))

    if miter and plan.miter_placement is not None:
        mp = plan.miter_placement
        steps.append(AssemblyStep(
            "Cut the miter mortises (corners)",
            f"Fence 45° on miter face; centreline {mp.from_heel:.1f} mm from HEEL "
            f"({mp.from_long_point:.1f} mm from long point on {mp.face_width:.1f} mm face; "
            f"{mp.show_face_wall:.1f} mm show-face wall at {mp.depth:.0f} mm plunge). "
            f"Centres: {pos_txt} mm from front (front TIGHT, rest slotted). DIAL IN ON SCRAP MITER FIRST.",
        ))

    steps.append(AssemblyStep(
        "Prep interior surfaces",
        "Vacuum all mortises. Sand/finish interior faces flat now and mask glue zones.",
    ))
    if geo.machined:
        steps.append(_back_capture_step(geo))
    steps.extend([
        AssemblyStep(
            "DRY FIT — full carcass, no glue",
            f"Assemble full carcass dry with {plan.dry_fit_tenons_needed} "
            f"{DRY_FIT_TENON_NAME} ({plan.size_key}): {DRY_FIT_TENON_URL}.",
            checklist=(
                "Seat every joint fully by hand (pare tight mortises; never force).",
                "Check flatness on reference surface — zero rock (no twist).",
                "Measure both front diagonals — must match within 1 mm.",
                f"Back: {back_seat_txt}.",
                "Verify drawer openings with slide/spacer at both FRONT and BACK of every bay.",
                "Stage and rehearse every clamp and caul; snap a reference photo.",
            ),
            why="Reduced-size PETG tenons pull out by hand; catching twist, bow, or clamp shortages here avoids ruining glue-up.",
        ),
        AssemblyStep(
            "Disassemble and stage",
            "Pull dry-fit tenons and stage everything within reach before opening glue.",
            checklist=(
                f"Count {plan.tenons_per_cabinet} real beech tenons into a tray.",
                "Stage panels in assembly order (show faces oriented), clamps opened, cauls stacked.",
                "Stage glue, brush/roller, damp rag, water, square, and tape measure.",
                "Verify PVA open time (5–10 min) fits the stages below; split into two sessions if tight.",
            ),
        ),
        _glue_up_step(plan, miter, has_divider or has_shelf or has_floor,
                      captive_back=(geo.capture == "dado")),
        AssemblyStep(
            "Square with the back, then cure",
            (("Set back into its grooves during glue-up — it cannot go in afterwards. "
              "Glue top/bottom edges only if solid wood so it can move in the grooves "
              "(plywood: glue all round)."
              if geo.captive else
              "You have a choice: fit the rabbeted back from behind while clamps are on "
              "(squares the case reliably) or after the cure (keeps glue-up off the clock).")
             if geo.machined else
             "While clamped, slide back up from bottom end against the underside of the "
             f"full-depth top; glue/pin to rear edges of the {back_edges}."
             if under_top else
             "While clamped, drop the back panel into the rear pocket from behind; "
             f"glue/pin to rear edges of the {back_edges}, flush with sides."),
            checklist=(
                "Fasten back home while checking diagonals."
                if not geo.captive and geo.machined else
                "Re-check both diagonals with back seated.",
                "Wipe all wet squeeze-out (especially inside corners).",
                "Leave CLAMPED 30–60 min (PVA clamp time).",
                "Leave UNSTRESSED 24 hours before machining, hanging doors, or loading.",
            ),
            why="A square back locks carcass square; PVA reaches handling strength in 30–60 min but full cure takes 24 h.",
        ),
    ])

    if plan.edge_band_mode == "hot_melt":
        steps.append(AssemblyStep(
            "Iron on the edge banding",
            "After cure, iron pre-glued banding onto exposed front edges, trim flush, "
            "and break corners (roll footage on cutlist BOM).",
        ))

    return steps


# ─── Rendering helpers ────────────────────────────────────────────────────────


def _inch(mm: float) -> str:
    from .cutlist import _inch_frac
    return _inch_frac(mm)


def _machine_rows(plan: AssemblyPlan) -> list[tuple[str, str]]:
    s = plan.size
    t = plan.stock_thickness
    return [
        ("Machine", s.machine),
        ("Cutter", f"{s.tenon_thickness:.0f} mm"),
        ("Tenon", f"Domino {plan.size_key.replace('x', '×')} beech — "
                  f"Festool {s.part_number} "
                  f"(pack of {DOMINO_PACK_QUANTITIES[plan.size_key]})"),
        ("Plunge depth", f"{s.mortise_depth_per_side:.0f} mm each part "
                         f"({_wall_text(plan, s)})"),
        ("Fence", f"90° · {_fence_text(plan)}"),
        ("Width setting", "TIGHT for the front mortise of each joint; "
                          "middle (slotted) for all others"),
        ("Registration", "Every mortise measured from the FRONT edge on "
                         "both mating parts; in the thickness direction, "
                         f"every slot sits {DF500_BASE_HEIGHT_MM:g} mm from "
                         "the panel's REFERENCE face (top/bottom: outside "
                         "· shelves: underside · dividers: left face)"),
        ("Mortise slot", f"{s.mortise_length:.1f} × {s.mortise_width:.1f} mm"),
    ] + ([
        ("Miter corners", "Fence tilted 45°, standing on the miter face — "
                          "dial in on a scrap miter first"),
        ("Miter placement",
         f"centreline {plan.miter_placement.from_heel:.1f} mm from "
         f"the HEEL ({plan.miter_placement.from_long_point:.1f} mm from "
         f"the long point) along the {plan.miter_placement.face_width:.1f} mm "
         f"face — {plan.miter_placement.show_face_wall:.1f} mm show-face "
         f"wall at the full {plan.miter_placement.depth:.0f} mm plunge"),
    ] if plan.corner_style == "miter" and plan.miter_placement is not None
       else [])


# ─── SVG mortise maps (HTML) ─────────────────────────────────────────────────

_SVG_W = 460.0   # px drawing width per panel

#: Mortise-row colours by kind (shared by the SVG and PDF renderers).
_ROW_COLOURS = {"face": "#c0392b", "edge": "#2471a3", "miter": "#8e44ad"}


# ─── Registration explainer (section diagrams) ──────────────────────────────
# Charlie couldn't picture how an internal divider's mortises line up from
# the flat maps alone (2026-08-02): the maps show WHERE the rows go, but not
# how the two halves of a joint register in the thickness direction. These
# three section views — cut the face slots, cut the edge slots, assembled —
# make the shared 10 mm reference visible. Scene geometry is built ONCE
# (primitive shapes in mm coordinates, y-up) and walked by a small SVG
# renderer for HTML and a small Flowable for the PDF.

_EXPLAIN_GREY = "#b9b1a3"      # battens / fence / machine bodies
_EXPLAIN_WOOD = "#f7efd8"      # panel fill (matches the mortise maps)
_EXPLAIN_WOOD_EDGE = "#7a6a4f"
_EXPLAIN_REF = "#c0392b"       # the reference line — same red as face rows
_EXPLAIN_TENON = "#6d4c2f"


def _registration_case(plan: AssemblyPlan) -> Optional[dict]:
    """Pick the most instructive butt joint for the explainer's labels.

    Dividers first (the case that confuses — mid-panel, nothing to hook a
    fence on), then fixed shelves (same geometry), then plain corners.
    Returns None when the plan has no butt joints (all-miter corners only).
    """
    if not any(j.kind == "butt" for j in plan.joints):
        return None
    names = " ".join(j.name for j in plan.joints)
    if "divider" in names:
        return {
            "case": "divider",
            "host": "bottom (or top) panel",
            "standing": "divider",
            "ref_line": "divider's LEFT-face layout line",
            "ride_face": "LEFT face",
            "footprint": "divider stands here",
        }
    if "shelf" in names:
        return {
            "case": "shelf",
            "host": "side panel (or divider), lying on the bench",
            "standing": "fixed shelf",
            "ref_line": "shelf's UNDERSIDE layout line",
            "ride_face": "UNDERSIDE",
            "footprint": "shelf lands here",
        }
    return {
        "case": "corner",
        "host": "side panel",
        "standing": "bottom / top panel",
        "ref_line": "panel END (= outside-face line)",
        "ride_face": "OUTSIDE face",
        "footprint": "top/bottom sits here",
    }


def _registration_scenes(plan: AssemblyPlan) -> Optional[dict]:
    """Build the explainer: concise intro + three primitive-shape scenes.

    Primitives (mm coordinates, y-up; renderers scale and flip as needed):
      ("rect",  x, y, w, h, fill, stroke, dashed)
      ("line",  x1, y1, x2, y2, colour, dashed)
      ("text",  x, y, string, anchor)          anchor: start|middle|end
      ("dim",   x1, x2, y, label)              horizontal dimension
      ("dimv",  y1, y2, x, label)              vertical dimension
    """
    labels = _registration_case(plan)
    if labels is None:
        return None
    t = plan.stock_thickness
    off = DF500_BASE_HEIGHT_MM
    thin = t < BASE_REF_MIN_THICKNESS_MM

    intro = [
        f"Every butt joint aligns FACE slots (machine on base, fixed {off:g} mm "
        f"above surface) with EDGE slots (fence @ {off:g} mm or 0-offset "
        "Domiplate) off ONE marked REFERENCE face per panel: top/bottom → "
        "outside · fixed shelves → underside · dividers → left face. "
        "Off-centre slots are intentional — do NOT recentre to t/2.",
    ]
    if labels["case"] == "divider":
        div_names = sorted({j.edge_part for j in plan.joints
                            if j.edge_part.startswith("divider")})
        n_div = len(div_names)
        intro.append(
            "Internal dividers have no panel end to register against: strike "
            "the divider's LEFT-face layout line on top/bottom (marked on "
            "maps), clamp a straight batten ON it, and plunge from base "
            f"({n_div} divider{'s' if n_div != 1 else ''}, all cut identically).")
    if thin:
        intro.append(
            f"THIN-STOCK EXCEPTION ({t:g} mm < {BASE_REF_MIN_THICKNESS_MM:g} mm): "
            f"fence {t / 2:g} mm (centred) and clamp face-row batten "
            f"{off - t / 2:g} mm SHORT of layout line.")

    # Diagrams always draw the standard ≥ 15 mm geometry (18 mm stock,
    # 10 mm reference) — the thin-stock intro note covers the exception.
    host_t = 18.0
    lx = 120.0
    ax = lx + off

    # Scene A — face slots on the host panel.
    a: list = [
        ("rect", 0, 0, 250, host_t, _EXPLAIN_WOOD, _EXPLAIN_WOOD_EDGE, False),
        ("text", 4, host_t / 2 - 3, labels["host"], "start"),
        ("rect", lx, host_t, host_t, 58, "none", _EXPLAIN_WOOD_EDGE, True),
        ("text", lx + host_t + 4, host_t + 46, labels["footprint"],
         "start"),
        ("line", lx, -6, lx, 92, _EXPLAIN_REF, True),
        ("text", lx - 4, 84, labels["ref_line"] + " — batten HERE", "end"),
        ("rect", lx - 26, host_t, 26, 24, _EXPLAIN_GREY,
         _EXPLAIN_WOOD_EDGE, False),
        ("text", lx - 13, host_t + 9, "batten", "middle"),
        ("rect", lx, host_t, 114, 42, "#e8e4dc", _EXPLAIN_WOOD_EDGE, False),
        ("text", ax + 4, host_t + 28, "DF 500 standing on its base,",
         "start"),
        ("text", ax + 4, host_t + 17, "front butted against the batten",
         "start"),
        ("line", ax, host_t + 42, ax, 1, _ROW_COLOURS["face"], True),
        ("rect", ax - 2.5, host_t - 15, 5, 15, "none",
         _ROW_COLOURS["face"], False),
        ("dim", lx, ax, -12, f"{(ax - lx):g} mm — fixed base height"),
    ]
    scene_a = {"title": "1 · FACE slots — host panel, machine on its base",
               "w": 250.0, "h": 100.0, "pad_b": 22.0, "prims": a}

    # Scene B — edge slots on the standing panel (lying flat, ref face up).
    end_x = 170.0
    slot_cy = host_t - (ax - lx)
    b: list = [
        ("rect", 0, 0, end_x, host_t, _EXPLAIN_WOOD, _EXPLAIN_WOOD_EDGE,
         False),
        ("text", 4, host_t / 2 - 3, labels["standing"] + " (lying flat)",
         "start"),
        ("line", 0, host_t, end_x, host_t, _EXPLAIN_REF, False),
        ("rect", 40, host_t, 130, 9, _EXPLAIN_GREY, _EXPLAIN_WOOD_EDGE,
         False),
        ("text", 105, host_t + 12,
         f"fence @ {(ax - lx):g} mm (or 0-offset plate) rides the "
         f"{labels['ride_face']} — the REFERENCE face", "middle"),
        ("rect", end_x - 15, slot_cy - 2.5, 15, 5, "none",
         _ROW_COLOURS["edge"], False),
        ("text", end_x - 16, slot_cy - 1.5, "plunge into the end", "end"),
        ("dimv", host_t, slot_cy, end_x + 10, f"{(ax - lx):g}"),
    ]
    scene_b = {"title": "2 · EDGE slots — standing panel, fence or plate "
                        "on the reference face",
               "w": 200.0, "h": 52.0, "pad_b": 8.0, "prims": b}

    # Scene C — assembled: one shared axis, flush by construction.
    c: list = [
        ("rect", 0, 0, 250, host_t, _EXPLAIN_WOOD, _EXPLAIN_WOOD_EDGE,
         False),
        ("text", 4, host_t / 2 - 3, labels["host"], "start"),
        ("rect", lx, host_t, host_t, 74, _EXPLAIN_WOOD, _EXPLAIN_WOOD_EDGE,
         False),
        ("text", lx + host_t / 2, host_t + 78, labels["standing"],
         "middle"),
        ("line", lx, -6, lx, 100, _EXPLAIN_REF, True),
        ("text", lx - 4, 92, "your layout line", "end"),
        ("rect", ax - 2.5, host_t - 15, 5, 30, _EXPLAIN_TENON,
         _EXPLAIN_TENON, False),
        ("rect", ax - 2.5, host_t - 15, 5, 15, "none",
         _ROW_COLOURS["face"], False),
        ("rect", ax - 2.5, host_t, 5, 15, "none", _ROW_COLOURS["edge"],
         False),
        ("dim", lx, ax, -12, f"{(ax - lx):g} mm in BOTH parts"),
        ("text", lx + host_t + 6, host_t + 40,
         f"{labels['ride_face']} lands ON the line — flush, no math",
         "start"),
    ]
    scene_c = {"title": "3 · Assembled — the two cuts meet on one axis",
               "w": 250.0, "h": 118.0, "pad_b": 22.0, "prims": c}

    return {"intro": intro, "scenes": [scene_a, scene_b, scene_c],
            "case": labels["case"]}


# ─── Project-level deduplication, mirror detection & batch consolidation ──────


def _validate_section(section: str) -> str:
    sec = str(section or "all").lower()
    if sec not in ("all", "carcass", "drawers", "interior"):
        raise ValueError(
            f"section must be 'all', 'carcass', 'drawers', or 'interior', got {section!r}."
        )
    return sec


def _panel_dedup_key(pm: PanelMortiseMap) -> tuple:
    """Strict panel-identity key for cross-referencing across designs.

    Includes ``part_id`` and ``stock_thickness`` so distinct cutlist stacks
    (e.g. S1 vs S2, SH1 vs SH2) are NEVER collapsed into one reference.
    """
    return (
        pm.part_id,
        pm.canonical,
        round(pm.draw_width, 1),
        round(pm.draw_height, 1),
        pm.rows,
        pm.note,
        round(pm.stock_thickness, 1),
        pm.back_capture_tag,
    )


def _is_mirror_pair(a: AssemblyPlan, b: AssemblyPlan) -> bool:
    """Return True if ``b`` is an exact L↔R mirror of ``a`` (and not identical).

    Reflects divider footprints ``[L, L + t] -> [W - L - t, W - L]`` rather
    than mortise centres (respecting the DF 500 2 mm offset asymmetry where
    ``_ref_offset(18) = 10 mm != t/2 = 9 mm``).
    """
    if (
        a.size_key != b.size_key
        or a.corner_style != b.corner_style
        or a.back_capture != b.back_capture
        or a.back_style != b.back_style
        or a.edge_band_mode != b.edge_band_mode
        or round(a.span, 1) != round(b.span, 1)
        or a.positions != b.positions
        or a.panel_thicknesses != b.panel_thicknesses
        or round(a.stock_thickness, 1) != round(b.stock_thickness, 1)
    ):
        return False

    a_bot = next((p for p in a.panels if p.canonical == "bottom"), None)
    b_bot = next((p for p in b.panels if p.canonical == "bottom"), None)
    a_side = next((p for p in a.panels if p.canonical == "side"), None)
    b_side = next((p for p in b.panels if p.canonical == "side"), None)
    if not (a_bot and b_bot and a_side and b_side):
        return False
    if (
        round(a_bot.draw_width, 1) != round(b_bot.draw_width, 1)
        or round(a_bot.draw_height, 1) != round(b_bot.draw_height, 1)
        or round(a_side.draw_width, 1) != round(b_side.draw_width, 1)
        or round(a_side.draw_height, 1) != round(b_side.draw_height, 1)
    ):
        return False

    t = a.stock_thickness
    ref = _ref_offset(t)
    w = a_bot.draw_width

    def _div_lines(bot_pm: PanelMortiseMap) -> list[float]:
        lines = []
        for r in bot_pm.rows:
            if r.kind == "face" and r.axis == "v":
                ll = r.layout_line if r.layout_line is not None else (r.offset - ref)
                lines.append(round(ll, 1))
        return sorted(lines)

    a_divs = _div_lines(a_bot)
    b_divs = _div_lines(b_bot)
    if len(a_divs) != len(b_divs):
        return False

    # Reflect footprints [L, L+t] across panel width w -> left face at w - L - t.
    a_reflected = sorted(round(w - ll - t, 1) for ll in a_divs)
    if any(abs(x - y) > 0.25 for x, y in zip(a_reflected, b_divs)):
        return False

    # Compare side-panel shelf/floor rows under L↔R swap.
    def _side_sig(pm: PanelMortiseMap, flip: bool) -> list[tuple]:
        out = []
        for r in pm.rows:
            if r.kind != "face":
                continue
            lbl = r.label
            if "left side only" in lbl:
                side_tag = "R" if flip else "L"
            elif "right side only" in lbl:
                side_tag = "L" if flip else "R"
            else:
                side_tag = "B"
            out.append((side_tag, round(r.offset, 1)))
        return sorted(out)

    if _side_sig(a_side, flip=True) != _side_sig(b_side, flip=False):
        return False

    # Also verify divider shelf/floor heights match under L↔R reflection,
    # keyed by mirrored divider index (d -> n_div + 1 - d) so 4+ column
    # cabinets with interior-column shelves never false-positive.
    n_div = len(a_divs)

    def _div_indices(pm: PanelMortiseMap) -> list[int]:
        import re
        m = re.match(r"^column divider\s+([\d,\s]+)", pm.panel)
        if m:
            nums = [int(tok) for tok in re.findall(r"\d+", m.group(1))]
            if nums:
                return nums
        return list(range(1, n_div + 1))

    def _div_shelf_sig(plan: AssemblyPlan, flip: bool) -> list[tuple]:
        out = []
        for pm in plan.panels:
            if pm.canonical != "column_divider":
                continue
            ds = _div_indices(pm)
            for d in ds:
                d_key = (n_div + 1 - d) if flip else d
                for r in pm.rows:
                    if r.kind != "face":
                        continue
                    fs = r.face_side
                    if flip:
                        fs = ("right face" if fs == "left face"
                              else "left face" if fs == "right face" else fs)
                    out.append((d_key, fs, round(r.offset, 1)))
        return sorted(out)

    if _div_shelf_sig(a, flip=True) != _div_shelf_sig(b, flip=False):
        return False

    # Must actually differ (not identical) to count as a mirror pair.
    identical = (
        a_divs == b_divs
        and _side_sig(a_side, flip=False) == _side_sig(b_side, flip=False)
        and _div_shelf_sig(a, flip=False) == _div_shelf_sig(b, flip=False)
    )
    return not identical


def _find_mirror_sources(plans: list[AssemblyPlan]) -> dict[int, int]:
    """Map plan index ``i -> primary_idx`` when ``plans[i]`` mirrors an earlier design."""
    mirrors: dict[int, int] = {}
    for i in range(1, len(plans)):
        for j in range(i):
            if j in mirrors:
                continue
            if _is_mirror_pair(plans[j], plans[i]):
                mirrors[i] = j
                break
    return mirrors


def _project_registration(plans: list[AssemblyPlan]) -> Optional[dict]:
    """Pick the richest 10 mm registration explainer across the whole project."""
    rank = {"divider": 3, "shelf": 2, "corner": 1}
    best_plan: Optional[AssemblyPlan] = None
    best_score = -1
    for p in plans:
        case_info = _registration_case(p)
        if case_info is None:
            continue
        sc = rank.get(case_info["case"], 0)
        if sc > best_score:
            best_plan = p
            best_score = sc
    if best_plan is None:
        return None
    best = _registration_scenes(best_plan)
    if best is None:
        return None
    best = dict(best)
    if best["case"] == "divider":
        reg_t = float(best_plan.stock_thickness)
    elif best["case"] == "shelf":
        shelf_ts = [pm.stock_thickness for pm in best_plan.panels
                    if pm.canonical in ("shelf", "floor") and pm.stock_thickness > 0]
        reg_t = float(min(shelf_ts)) if shelf_ts else float(best_plan.stock_thickness)
    else:
        reg_t = float(min(best_plan.panel_thicknesses or (best_plan.stock_thickness,)))
    div_names = {j.edge_part for j in best_plan.joints
                 if j.edge_part.startswith("divider")}
    best["stock_thickness"] = reg_t
    best["n_dividers"] = len(div_names)
    return best


def _machine_setup_groups(
    plans: list[AssemblyPlan],
) -> tuple[list[tuple[str, str]], list[tuple[str, list[tuple[str, str]]]]]:
    """Return ``(primary_rows, overrides)`` where ``overrides`` lists only
    settings that differ from ``primary_rows`` for non-matching plans.

    Order-invariant: picks a deterministic primary (preferring non-miter
    and modal setup) and diffs symmetrically so keys present only on the
    primary emit ``"n/a"`` overrides on plans that lack them.
    """
    if not plans:
        return [], []
    per_plan = [(p, _machine_rows(p)) for p in plans]
    counts: dict[tuple[tuple[str, str], ...], int] = {}
    for _p, rows in per_plan:
        sig = tuple(rows)
        counts[sig] = counts.get(sig, 0) + 1

    # Prefer non-miter, then most frequent setup, then deterministic lex order.
    non_miter = [(p, rows) for p, rows in per_plan if p.corner_style != "miter"]
    pool = non_miter if non_miter else per_plan
    _prim_plan, prim_rows = min(
        pool,
        key=lambda pr: (-counts[tuple(pr[1])], tuple(pr[1])),
    )
    prim_dict = dict(prim_rows)
    overrides: list[tuple[str, list[tuple[str, str]]]] = []
    for p, rows in per_plan:
        row_dict = dict(rows)
        diff = [(k, v) for k, v in rows if prim_dict.get(k) != v]
        for k, _v in prim_rows:
            if k not in row_dict:
                diff.append((k, "n/a"))
        if diff:
            overrides.append((p.cabinet_name, diff))
    return prim_rows, overrides


def _dedupe_project_steps(plans: list[AssemblyPlan]) -> tuple[list[dict], list[tuple[str, str]]]:
    """Consolidate carcass assembly steps across all designs once per project.

    Returns ``(merged_steps, why_notes)`` where each entry in ``merged_steps``
    is ``{"step": AssemblyStep, "deltas": [(cab_names, detail_text), ...],
    "gate": Optional[str]}`` and ``why_notes`` is a deduplicated list of
    ``(step_title, why_text)`` for the Shop Reference footer.
    """
    if not plans:
        return [], []

    # Build canonical ordered list of step titles across all plans.
    ordered_titles: list[str] = []
    for p in plans:
        for st in p.steps:
            if st.title not in ordered_titles:
                ordered_titles.append(st.title)

    by_title: list[dict] = []
    why_notes: list[tuple[str, str]] = []
    seen_why: set[str] = set()

    for title in ordered_titles:
        present: list[tuple[AssemblyPlan, AssemblyStep]] = []
        for p in plans:
            match = next((s for s in p.steps if s.title == title), None)
            if match is not None:
                present.append((p, match))
        if not present:
            continue

        # Choose the most common step variant (tie-break: first plan carrying it).
        variants: dict[tuple, list[tuple[AssemblyPlan, AssemblyStep]]] = {}
        for p, st in present:
            key = (st.body, st.checklist)
            variants.setdefault(key, []).append((p, st))
        ordered_variants = sorted(
            variants.values(), key=lambda grp: -len(grp))
        primary_grp = ordered_variants[0]
        primary_step = primary_grp[0][1]

        deltas: list[tuple[str, str]] = []
        # Note when an optional step applies only to a subset of cabinets.
        if len(present) < len(plans):
            cabs = ", ".join(p.cabinet_name for p, _ in present)
            deltas.append((f"Applies only to {cabs}", ""))
        # Note any variant that differs from primary (concise delta only).
        for grp in ordered_variants[1:]:
            cabs = ", ".join(p.cabinet_name for p, _ in grp)
            p0, st = grp[0]
            diff_parts: list[str] = []
            if st.body != primary_step.body:
                if title == "Mark every joint":
                    diff_parts.append(f"{len(p0.joints)} joints")
                elif title.startswith("DRY FIT"):
                    diff_parts.append(
                        f"{p0.dry_fit_tenons_needed} PETG dry-fit tenons ({p0.size_key})")
                elif title == "Cut the face mortises" and "Face rows on:" in st.body:
                    diff_parts.append("Face rows on:" + st.body.split("Face rows on:", 1)[1])
                else:
                    diff_parts.append(st.body)
            if st.checklist != primary_step.checklist:
                prim_set = set(primary_step.checklist)
                st_set = set(st.checklist)
                extra_items = [c for c in st.checklist if c not in prim_set]
                dropped_items = [c for c in primary_step.checklist if c not in st_set]
                if extra_items:
                    if title == "Glue up in stages" and dropped_items:
                        diff_parts.append(
                            "Replaces Stage 1/2 above: " + " · ".join(extra_items))
                    else:
                        diff_parts.append(" · ".join(extra_items))
            if diff_parts:
                deltas.append((cabs, " — ".join(diff_parts)))

        # Tag the 3 Gawande pause gates.
        gate = None
        if title == "Set up the Domino machine":
            gate = "GATE 1 — PRE-PLUNGE SETUP GATE"
        elif title.startswith("DRY FIT"):
            gate = "GATE 2 — DRY-FIT PAUSE GATE (NO GLUE)"
        elif title == "Glue up in stages":
            gate = "GATE 3 — GLUE-UP GO / NO-GO"

        by_title.append({"step": primary_step, "deltas": deltas, "gate": gate})

        for _p, st in present:
            if st.why and st.why not in seen_why:
                seen_why.add(st.why)
                why_notes.append((st.title, st.why))

    return by_title, why_notes


def _project_drawer_boxes(
    plans: list[AssemblyPlan],
) -> tuple[list[dict], list[DrawerBoxPlan], list[AssemblyStep]]:
    """Consolidate ALL drawer boxes across the project into ONE batch table
    (collapsing identical box builds across mirrored/repeated cabinets), a
    flat box list (expanded by ``plan.copies``), and ONE deduplicated
    order-invariant batch step sequence."""
    buckets: dict[tuple, dict] = {}
    order: list[tuple] = []
    all_boxes: list[DrawerBoxPlan] = []
    pf_flags = {bool(p.drawer_box_prefinished) for p in plans if p.drawer_boxes}
    if pf_flags == {True}:
        prefinished = "all"
    elif pf_flags == {False} or not pf_flags:
        prefinished = "none"
    else:
        prefinished = "mixed"

    for plan in plans:
        if not plan.drawer_boxes:
            continue
        for b in plan.drawer_boxes:
            copies = max(1, plan.copies)
            for _ in range(copies):
                all_boxes.append(b)
            key = (
                b.side_length, b.side_height, b.front_back_length,
                b.front_back_height, b.stock_thickness,
                b.bottom_length, b.bottom_width, b.bottom_thickness,
                b.box_width, b.box_depth, b.box_inside_width,
                b.opening_width, b.opening_height, b.slide_key, b.part_ids,
                b.joinery, round(b.lip, 2), round(b.engagement, 2),
                round(b.dado_depth, 2), round(b.dado_inset, 2),
                b.back_machining,
            )
            if key not in buckets:
                buckets[key] = {
                    "cabinets": [plan.cabinet_name],
                    "cabinet": plan.cabinet_name,
                    "qty": copies,
                    "labels": [b.label],
                    "box": b,
                }
                order.append(key)
            else:
                if plan.cabinet_name not in buckets[key]["cabinets"]:
                    buckets[key]["cabinets"].append(plan.cabinet_name)
                    buckets[key]["cabinet"] = ", ".join(buckets[key]["cabinets"])
                buckets[key]["qty"] += copies
                buckets[key]["labels"].append(b.label)

    grouped = [buckets[k] for k in order]
    if not all_boxes:
        return [], [], []

    class _ProxyCfg:
        drawer_box_prefinished = prefinished

    batch_steps = _build_box_steps(all_boxes, _ProxyCfg())
    return grouped, all_boxes, batch_steps


def _diag_heading(diag) -> str:
    """Format a step diagram heading without duplicating leading step numbers."""
    t = str(getattr(diag, "title", "") or "").strip()
    idx = getattr(diag, "step_index", None)
    if idx is not None and (t.startswith(f"{idx} ") or t.startswith(f"{idx}·") or t.startswith(f"Step {idx}")):
        return t
    return f"Step {idx} — {t}" if idx is not None else t


def _load_drawer_box_diagram(boxes: list[DrawerBoxPlan]):
    """Build the canonical Agrawala exploded drawer-box diagram when available."""
    if not boxes:
        return None
    try:
        from .assembly_diagrams import build_drawer_box_diagram
    except ImportError:
        return None
    return build_drawer_box_diagram(boxes)


def _load_edge_mortise_card(
    *,
    positions: tuple[float, ...],
    span: float,
    ref_offset_mm: float = 10.0,
    domino_size: str = "5x30",
    thin_stock: bool = False,
    miter: bool = False,
    miter_from_heel: Optional[float] = None,
    miter_show_wall: Optional[float] = None,
):
    """Build a 3D Edge-Plunge Action Card when ``assembly_diagrams`` is present."""
    try:
        from .assembly_diagrams import build_edge_mortise_card
    except ImportError:
        return None
    return build_edge_mortise_card(
        positions=positions,
        span=span,
        ref_offset_mm=ref_offset_mm,
        domino_size=domino_size,
        thin_stock=thin_stock,
        miter=miter,
        miter_from_heel=miter_from_heel,
        miter_show_wall=miter_show_wall,
    )


def _load_face_mortise_card(
    pm: PanelMortiseMap,
    *,
    paired_panel: Optional[PanelMortiseMap] = None,
    ref_offset_mm: float = 10.0,
    stock_thickness: float = 18.0,
    mirror_pair: bool = False,
    bench_face_label: str = "",
    side_hand: str = "",
    only_face_side: str = "",
    back_capture_stop_margin: float = 0.0,
):
    """Build a true-proportion 3D Face-Mortise Action Card when available."""
    try:
        from .assembly_diagrams import build_face_mortise_card
    except ImportError:
        return None
    return build_face_mortise_card(
        pm,
        paired_panel=paired_panel,
        ref_offset_mm=ref_offset_mm,
        stock_thickness=stock_thickness,
        mirror_pair=mirror_pair,
        bench_face_label=bench_face_label,
        side_hand=side_hand,
        only_face_side=only_face_side,
        back_capture_stop_margin=back_capture_stop_margin,
    )


def _load_registration_diagram(
    case: str,
    *,
    stock_thickness: float = 18.0,
    n_dividers: int = 0,
):
    """Build the unified 3-scene 10 mm Registration illustration when available."""
    try:
        from .assembly_diagrams import build_registration_diagram
    except ImportError:
        return None
    return build_registration_diagram(
        case=case,
        stock_thickness=stock_thickness,
        n_dividers=n_dividers,
    )


def _panel_qty(pm: PanelMortiseMap) -> int:
    """Extract per-cabinet panel quantity from ``pm.panel`` (default 1)."""
    import re
    m = re.search(r"\(make (\d+)", pm.panel)
    return int(m.group(1)) if m else 1


def _panel_clean_name(pm: PanelMortiseMap) -> str:
    """Display name with redundant ``(make N)`` stripped for Qty-column tables."""
    import re
    s = re.sub(r"\s*\(make \d+,\s*([^)]+)\)", r" (\1)", pm.panel)
    s = re.sub(r"\s*\(make \d+\)", "", s)
    return s.strip()


def _edge_mortise_schedule(plan: AssemblyPlan) -> list[dict]:
    """Build Pass 1 Edge-Mortise Batch Schedule rows for every panel with
    end-grain or 45° miter mortises (including edge-only panels so every
    cutlist ``part_id`` is preserved without redundant 2D drawings)."""
    rows: list[dict] = []
    for pm in plan.panels:
        end_rows = [r for r in pm.rows if r.kind in ("edge", "miter")]
        if not end_rows:
            continue
        is_miter = any(r.kind == "miter" for r in end_rows)
        t_mm = pm.stock_thickness or plan.stock_thickness
        thin = 0.0 < t_mm < BASE_REF_MIN_THICKNESS_MM
        if is_miter:
            ends_txt = "Both ends (45° miter)"
            ref_txt = "45° MITER"
        else:
            ends_txt = ("Top & bottom ends"
                        if pm.canonical == "column_divider" else "Both ends")
            ref_txt = pm.ref_face or "OUTSIDE"
            if thin:
                ref_txt = f"{ref_txt} (fence {t_mm / 2:g} mm)"
        dims_txt = (
            f"{pm.draw_width:g} × {pm.draw_height:g} mm"
            + (f" ({t_mm:g} mm)" if thin else "")
        )
        rows.append({
            "part_id": pm.part_id or "—",
            "panel": _panel_clean_name(pm),
            "qty": _panel_qty(pm),
            "ref_face": ref_txt,
            "ends": ends_txt,
            "dims": dims_txt,
            "is_miter": is_miter,
            "stock_thickness": t_mm,
            "thin_stock": thin,
            "pm": pm,
        })
    return rows


def _build_pass1_edge_cards(
    plan: AssemblyPlan,
    schedule: list[dict],
) -> list[dict]:
    """Build Pass 1 3D Edge-Plunge Action Cards for ``plan`` — one per
    distinct setup (45° miter, 90° standard >= 15 mm, and each distinct
    thin-stock < 15 mm centred t/2 setting)."""
    cards: list[dict] = []
    has_miter = any(r["is_miter"] for r in schedule)
    butt_rows = [r for r in schedule if not r["is_miter"]]

    if has_miter:
        mp = plan.miter_placement
        fh = float(mp.from_heel) if mp is not None else None
        sw = float(mp.show_face_wall) if mp is not None else None
        key = (
            plan.positions, round(plan.span, 1), plan.size_key, True,
            round(fh, 1) if fh is not None else None,
            round(sw, 1) if sw is not None else None,
        )
        diag = _load_edge_mortise_card(
            positions=plan.positions,
            span=plan.span,
            ref_offset_mm=DF500_BASE_HEIGHT_MM,
            domino_size=plan.size_key,
            thin_stock=False,
            miter=True,
            miter_from_heel=fh,
            miter_show_wall=sw,
        )
        cards.append({
            "key": key,
            "kind": "miter",
            "ref_offset": DF500_BASE_HEIGHT_MM,
            "title": "45° miter ends — fence tilted 45° on bevel",
            "diagram": diag,
        })

    if butt_rows:
        std_rows = [
            r for r in butt_rows
            if r["stock_thickness"] >= BASE_REF_MIN_THICKNESS_MM
        ]
        thin_ts = sorted({
            round(r["stock_thickness"], 1)
            for r in butt_rows
            if 0.0 < r["stock_thickness"] < BASE_REF_MIN_THICKNESS_MM
        })
        if std_rows:
            ref_off = DF500_BASE_HEIGHT_MM
            key = (
                plan.positions, round(plan.span, 1), plan.size_key, False,
                round(ref_off, 1), False,
            )
            diag = _load_edge_mortise_card(
                positions=plan.positions,
                span=plan.span,
                ref_offset_mm=ref_off,
                domino_size=plan.size_key,
                thin_stock=False,
                miter=False,
            )
            cards.append({
                "key": key,
                "kind": "butt",
                "ref_offset": ref_off,
                "title": f"90° butt ends — fence / 0-offset plate @ {ref_off:g} mm",
                "diagram": diag,
            })
        for thin_t in thin_ts:
            ref_off = _ref_offset(thin_t)
            key = (
                plan.positions, round(plan.span, 1), plan.size_key, False,
                round(ref_off, 1), True,
            )
            diag = _load_edge_mortise_card(
                positions=plan.positions,
                span=plan.span,
                ref_offset_mm=ref_off,
                domino_size=plan.size_key,
                thin_stock=True,
                miter=False,
            )
            cards.append({
                "key": key,
                "kind": "butt_thin",
                "ref_offset": ref_off,
                "title": (
                    f"90° butt ends ({thin_t:g} mm thin stock) — "
                    f"centred t/2 ({ref_off:g} mm)"
                ),
                "diagram": diag,
            })

    return cards


def _normalized_face_rows(pm: PanelMortiseMap) -> tuple:
    """Face-row signature including ``face_side``."""
    return tuple(
        (
            r.label,
            r.axis,
            round(r.offset, 2),
            r.positions,
            r.layout_line,
            r.batten_offset,
            r.batten_side,
            r.face_side,
        )
        for r in pm.rows
        if r.kind == "face"
    )


def _can_pair_bottom_top(bot: PanelMortiseMap, top: PanelMortiseMap) -> bool:
    """Always False: ``bottom`` (TOP FACE UP) has cabinet-left on bench-left,
    whereas ``top`` (UNDERSIDE UP with FRONT toward the builder) rotates 180°
    around the front-to-back axis so cabinet-left lands on bench-RIGHT.
    Sharing one unflipped card is a physical reflection trap (det = -1)."""
    return False


def _filter_face_rows_for_card(
    pm: PanelMortiseMap,
    *,
    side_hand: str = "",
    only_face_side: str = "",
) -> list[MortiseRow]:
    """Filter ``pm`` face rows to match a handed side or single divider face."""
    face_rows = [r for r in pm.rows if r.kind == "face"]
    if side_hand == "left":
        face_rows = [r for r in face_rows if "right side only" not in r.label]
    elif side_hand == "right":
        face_rows = [r for r in face_rows if "left side only" not in r.label]
    if only_face_side:
        face_rows = [r for r in face_rows if r.face_side == only_face_side]
    return face_rows


def _face_card_specs(
    pm: PanelMortiseMap,
    paired_pm: Optional[PanelMortiseMap] = None,
    bench_face_label: str = "",
    *,
    side_hand: str = "",
    only_face_side: str = "",
) -> list[str]:
    """Concise, non-redundant bench callouts for a Pass 2 Face-Mortise card."""
    specs: list[str] = [
        f"Dims: {pm.draw_width:g} × {pm.draw_height:g} mm "
        f"({_inch(pm.draw_width)}\" × {_inch(pm.draw_height)}\")",
    ]
    face_rows = _filter_face_rows_for_card(
        pm, side_hand=side_hand, only_face_side=only_face_side)
    if bench_face_label:
        specs.append(f"Bench face up: {bench_face_label}")
    else:
        face_sides = sorted({r.face_side for r in face_rows if r.face_side})
        if face_sides:
            specs.append(f"Bench face up: {', '.join(face_sides).upper()}")
    mid_parts = []
    end_parts = []
    for r in face_rows:
        short = _short_row_label(r.label) if r.label else "row"
        if r.batten_offset is not None and r.batten_side != "end":
            mid_parts.append(
                f"{short}: batten {r.batten_side} @ {r.batten_offset:g} mm "
                f"(slot {r.offset:g})")
        elif r.batten_side == "end":
            if (r.batten_offset is not None
                    and abs(r.batten_offset - (r.layout_line or 0.0)) > 0.05):
                shift = abs(r.batten_offset - (r.layout_line or 0.0))
                end_parts.append(
                    f"{short}: spacer {shift:g} mm past end -> slot {r.offset:g} mm"
                )
            else:
                end_parts.append(f"{short} flush ({r.offset:g} mm)")
    if mid_parts:
        specs.append("Battens: " + " · ".join(mid_parts))
    if end_parts:
        specs.append("End rows: " + " · ".join(end_parts))
    if pm.back_capture_tag:
        specs.append(f"Rear capture: {pm.back_capture_tag}")
    if side_hand == "left":
        specs.append("LEFT side — INNER face up, BOTTOM on bench-right.")
    elif side_hand == "right":
        specs.append("RIGHT side — INNER face up, BOTTOM on bench-left.")
    elif "mirror" in pm.panel.lower():
        if any(r.batten_offset is not None
               and abs(r.batten_offset - (r.layout_line or 0.0)) > 0.05
               for r in face_rows if r.batten_side == "end"):
            specs.append("Both L & R sides: end rows only (thin-stock spacer) — mark L and R before plunging.")
        else:
            specs.append("Both L & R sides: end-flush top/bottom rows only — mark L and R before plunging.")
    if "Dims are FINISHED" in pm.note:
        specs.append("Dims are FINISHED (front hardwood band already trimmed).")
    return specs


def _face_card_extra_notes(
    pm: PanelMortiseMap,
    paired_pm: Optional[PanelMortiseMap] = None,
    bench_face_label: str = "",
    *,
    side_hand: str = "",
) -> list[str]:
    """Only non-redundant notes NOT already printed inside the 3D face card."""
    notes: list[str] = []
    if paired_pm is not None:
        pids = [p for p in (pm.part_id, paired_pm.part_id) if p]
        if pids and not all(pid in bench_face_label for pid in pids):
            notes.append(f"Part IDs: {' / '.join(pids)}")
    elif pm.part_id:
        notes.append(f"Part ID: {pm.part_id}")
    if not side_hand and "mirror" in pm.panel.lower():
        face_rows = [r for r in pm.rows if r.kind == "face"]
        if any(r.batten_offset is not None
               and abs(r.batten_offset - (r.layout_line or 0.0)) > 0.05
               for r in face_rows if r.batten_side == "end"):
            notes.append("Both L & R sides: end rows with thin-stock spacer — mark L and R before plunging.")
        else:
            notes.append("Both L & R sides: end-flush top/bottom rows only — mark L and R before plunging.")
    if "Dims are FINISHED" in pm.note:
        notes.append("Dims are FINISHED (front hardwood band already trimmed).")
    return notes


def _group_face_mortise_cards(
    plan: AssemblyPlan,
    seen_panels: dict[tuple, str],
    mirror_pair: bool = False,
) -> tuple[list[dict], dict[str, list[str]]]:
    """Build Pass 2 Face-Mortise 3D cards ONLY for panels carrying face rows:
    - ``bottom`` (TOP FACE UP) and ``top`` (UNDERSIDE UP, flipped) are always
      emitted as TWO separate cards (never paired on one unflipped card).
    - ``side`` panels with mid-panel shelves/floors OR asymmetric L/R rows emit
      TWO handed cards (``Left side`` + ``Right side``); plain end-flush sides
      emit one clean card.
    - Dual-face ``column_divider`` panels (rows on both left & right faces)
      emit TWO separate handed cards (``left face`` + ``right face``).
    - Panels already drawn for an earlier cabinet in the project are
      cross-referenced instead of redrawn."""
    unique_face: list[PanelMortiseMap] = []
    reused_by_src: dict[str, list[str]] = {}
    for pm in plan.panels:
        if not any(r.kind == "face" for r in pm.rows):
            continue
        k = _panel_dedup_key(pm)
        if k in seen_panels:
            tag = f"{pm.panel} ({pm.part_id})" if pm.part_id else pm.panel
            reused_by_src.setdefault(seen_panels[k], []).append(tag)
        else:
            seen_panels[k] = plan.cabinet_name
            unique_face.append(pm)

    cards: list[dict] = []
    for pm in unique_face:
        t_mm = pm.stock_thickness or plan.stock_thickness
        ref_off = _ref_offset(t_mm)
        pid_txt = f" · {pm.part_id}" if pm.part_id else ""
        face_rows = [r for r in pm.rows if r.kind == "face"]

        if pm.canonical == "side":
            stop_margin = (
                max(0.0, t_mm - plan.back_capture_engagement)
                if (plan.back_capture in ("rabbet", "dado", "half_lap")
                    and plan.back_capture_engagement > 0.0)
                else 0.0
            )
            has_mid = any(
                r.batten_offset is not None and r.batten_side != "end"
                for r in face_rows
            )
            has_asym = any(
                ("left side only" in r.label) or ("right side only" in r.label)
                for r in face_rows
            )
            if has_mid or has_asym:
                for hand, hand_lbl, title_prefix in (
                    ("left", "Left side · INNER UP", "Left side"),
                    ("right", "Right side · INNER UP", "Right side"),
                ):
                    diag = _load_face_mortise_card(
                        pm,
                        ref_offset_mm=ref_off,
                        stock_thickness=t_mm,
                        mirror_pair=mirror_pair,
                        bench_face_label=hand_lbl,
                        side_hand=hand,
                        back_capture_stop_margin=stop_margin,
                    )
                    cards.append({
                        "title": f"{title_prefix}{pid_txt}",
                        "canonical": pm.canonical,
                        "diagram": diag,
                        "pm": pm,
                        "paired_pm": None,
                        "bench_face_label": hand_lbl,
                        "side_hand": hand,
                        "only_face_side": "",
                        "specs": _face_card_specs(
                            pm, bench_face_label=hand_lbl, side_hand=hand),
                        "extra_notes": _face_card_extra_notes(
                            pm, bench_face_label=hand_lbl, side_hand=hand),
                        "is_wide": (
                            (diag.width > 300.0)
                            if diag is not None
                            else (pm.draw_width >= 700.0)
                        ),
                    })
                continue

            diag = _load_face_mortise_card(
                pm,
                ref_offset_mm=ref_off,
                stock_thickness=t_mm,
                mirror_pair=mirror_pair,
                back_capture_stop_margin=stop_margin,
            )
            cards.append({
                "title": f"{pm.panel}{pid_txt}",
                "canonical": pm.canonical,
                "diagram": diag,
                "pm": pm,
                "paired_pm": None,
                "bench_face_label": "",
                "side_hand": "",
                "only_face_side": "",
                "specs": _face_card_specs(pm),
                "extra_notes": _face_card_extra_notes(pm),
                "is_wide": (
                    (diag.width > 300.0)
                    if diag is not None
                    else (pm.draw_width >= 700.0)
                ),
            })
            continue

        if pm.canonical == "column_divider":
            div_faces = {r.face_side for r in face_rows if r.face_side}
            if "left face" in div_faces and "right face" in div_faces:
                for fside, flbl in (
                    ("left face", "LEFT FACE UP"),
                    ("right face", "RIGHT FACE UP"),
                ):
                    diag = _load_face_mortise_card(
                        pm,
                        ref_offset_mm=ref_off,
                        stock_thickness=t_mm,
                        mirror_pair=mirror_pair,
                        bench_face_label=flbl,
                        only_face_side=fside,
                    )
                    cards.append({
                        "title": f"{pm.panel} — {fside}{pid_txt}",
                        "canonical": pm.canonical,
                        "diagram": diag,
                        "pm": pm,
                        "paired_pm": None,
                        "bench_face_label": flbl,
                        "side_hand": "",
                        "only_face_side": fside,
                        "specs": _face_card_specs(
                            pm, bench_face_label=flbl, only_face_side=fside),
                        "extra_notes": _face_card_extra_notes(
                            pm, bench_face_label=flbl),
                        "is_wide": (
                            (diag.width > 300.0)
                            if diag is not None
                            else (pm.draw_width >= 700.0)
                        ),
                    })
                continue

        diag = _load_face_mortise_card(
            pm,
            ref_offset_mm=ref_off,
            stock_thickness=t_mm,
            mirror_pair=mirror_pair,
        )
        cards.append({
            "title": f"{pm.panel}{pid_txt}",
            "canonical": pm.canonical,
            "diagram": diag,
            "pm": pm,
            "paired_pm": None,
            "bench_face_label": "",
            "side_hand": "",
            "only_face_side": "",
            "specs": _face_card_specs(pm),
            "extra_notes": _face_card_extra_notes(pm),
            "is_wide": (
                (diag.width > 300.0)
                if diag is not None
                else (pm.draw_width >= 700.0)
            ),
        })

    # Order: full-width cards first (e.g. bottom, top), then compact cards
    # grouped so same-canonical pairs (Left/Right side, dual-face divider) sit 2-up.
    wide = [c for c in cards if c["is_wide"]]
    compact = [c for c in cards if not c["is_wide"]]
    if len(compact) > 2:
        counts: dict[str, int] = {}
        for c in compact:
            counts[c["canonical"]] = counts.get(c["canonical"], 0) + 1
        paired_group = [c for c in compact if counts[c["canonical"]] >= 2]
        single_group = [c for c in compact if counts[c["canonical"]] < 2]
        compact = paired_group + single_group
    return wide + compact, reused_by_src


def _joint_census_entries(plan: AssemblyPlan) -> list[str]:
    """Non-redundant joint census lines (eliminates ``A <-> B (A -> B)``)."""
    out: list[str] = []
    for j in plan.joints:
        if j.kind == "miter":
            out.append(f"J{j.index}  {j.edge_part} ↔ {j.face_part} (45° miter face)")
        else:
            out.append(f"J{j.index}  {j.edge_part} (end) → {j.face_part} (face)")
    return out


def _render_diagram_svg(diagram, max_width_px: float = 340.0) -> str:
    try:
        from .assembly_diagrams import render_diagram_svg
    except ImportError:
        return ""
    return render_diagram_svg(diagram, max_width_px=max_width_px)


def _make_diagram_flowable(diagram, avail_w: float, avail_h: float):
    try:
        from .assembly_diagrams import make_diagram_flowable
    except ImportError:
        return None
    return make_diagram_flowable(diagram, avail_w, avail_h)


def _short_row_label(label: str) -> str:
    """Compact row name for on-map labels without losing column/face identity."""
    s = label.replace(" (face mortises)", "")
    s = s.replace(" (left face)", "").replace(" (right face)", "")
    s = s.replace("divider ", "div ").replace("fixed shelf ", "shelf ")
    s = s.replace("left side only", "L only").replace("right side only", "R only")
    s = s.replace("both sides", "both")
    return s


def _row_callout_lines(row: MortiseRow) -> tuple[str, str]:
    """Return ``(primary_line, secondary_line)`` for a face-mortise map callout."""
    short = _short_row_label(row.label) if row.label else ""
    if row.batten_offset is not None and row.batten_side != "end":
        b_mm = row.batten_offset
        l1 = f"{short}: {b_mm:g} mm ({_inch(b_mm)}\")" if short else f"{b_mm:g} mm ({_inch(b_mm)}\")"
        side_hint = f" · {row.face_side}" if row.face_side in ("left face", "right face") else ""
        l2 = f"BATTEN {row.batten_side} · slot {row.offset:g}{side_hint}"
        return l1, l2
    if row.batten_side == "end":
        if (row.batten_offset is not None
                and abs(row.batten_offset - (row.layout_line or 0.0)) > 0.05):
            shift = abs(row.batten_offset - (row.layout_line or 0.0))
            return f"{short} · spacer {shift:g} mm past end", f"slot {row.offset:g} mm"
        return f"{short} · END", f"slot {row.offset:g} mm"
    return short, f"slot {row.offset:g} mm"


def _spread_positions(targets: list[float], min_gap: float,
                      lo: float, hi: float) -> list[float]:
    """Adjust sorted 1D label positions so adjacent entries stay ≥ ``min_gap``
    apart while remaining inside ``[lo, hi]``."""
    if not targets:
        return []
    pos = [min(max(t, lo), hi) for t in targets]
    # Forward pass: push up/right.
    for i in range(1, len(pos)):
        if pos[i] < pos[i - 1] + min_gap:
            pos[i] = pos[i - 1] + min_gap
    # Backward pass: pull back inside [lo, hi].
    if pos[-1] > hi:
        pos[-1] = hi
        for i in range(len(pos) - 2, -1, -1):
            if pos[i] > pos[i + 1] - min_gap:
                pos[i] = pos[i + 1] - min_gap
    if pos[0] < lo:
        pos[0] = lo
    return pos


def _scene_svg(scene: dict) -> str:
    """Render one explainer scene as an inline SVG (y flipped to y-down)."""
    from xml.sax.saxutils import escape

    S = 2.1                     # px per mm
    pad = 14.0
    pad_b = scene.get("pad_b", 8.0) * S
    W = scene["w"] * S + 2 * pad
    H = scene["h"] * S + pad + pad_b

    def X(mm: float) -> float:
        return pad + mm * S

    def Y(mm: float) -> float:
        return pad + scene["h"] * S - mm * S

    out = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" '
           f'style="max-width:{W:.0f}px" xmlns="http://www.w3.org/2000/svg">']
    for p in scene["prims"]:
        kind = p[0]
        if kind == "rect":
            _, x, y, w, h, fill, stroke, dashed = p
            dash = ' stroke-dasharray="5 3"' if dashed else ""
            out.append(
                f'<rect x="{X(x):.1f}" y="{Y(y + h):.1f}" '
                f'width="{w * S:.1f}" height="{h * S:.1f}" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1"{dash}/>')
        elif kind == "line":
            _, x1, y1, x2, y2, colour, dashed = p
            dash = ' stroke-dasharray="5 3"' if dashed else ""
            out.append(
                f'<line x1="{X(x1):.1f}" y1="{Y(y1):.1f}" x2="{X(x2):.1f}" '
                f'y2="{Y(y2):.1f}" stroke="{colour}" '
                f'stroke-width="1.2"{dash}/>')
        elif kind == "text":
            _, x, y, s, anchor = p
            out.append(
                f'<text x="{X(x):.1f}" y="{Y(y):.1f}" font-size="10" '
                f'fill="#333" text-anchor="{anchor}">{escape(s)}</text>')
        elif kind == "dim":
            _, x1, x2, y, label = p
            yy = Y(y)
            out.append(
                f'<line x1="{X(x1):.1f}" y1="{yy:.1f}" x2="{X(x2):.1f}" '
                f'y2="{yy:.1f}" stroke="#333" stroke-width="1"/>')
            for xx in (x1, x2):
                out.append(
                    f'<line x1="{X(xx):.1f}" y1="{yy - 4:.1f}" '
                    f'x2="{X(xx):.1f}" y2="{yy + 4:.1f}" stroke="#333" '
                    'stroke-width="1"/>')
            out.append(
                f'<text x="{X((x1 + x2) / 2):.1f}" y="{yy + 13:.1f}" '
                f'font-size="10" font-weight="bold" fill="#333" '
                f'text-anchor="middle">{escape(label)}</text>')
        elif kind == "dimv":
            _, y1, y2, x, label = p
            xx = X(x)
            out.append(
                f'<line x1="{xx:.1f}" y1="{Y(y1):.1f}" x2="{xx:.1f}" '
                f'y2="{Y(y2):.1f}" stroke="#333" stroke-width="1"/>')
            for yy in (y1, y2):
                out.append(
                    f'<line x1="{xx - 4:.1f}" y1="{Y(yy):.1f}" '
                    f'x2="{xx + 4:.1f}" y2="{Y(yy):.1f}" stroke="#333" '
                    'stroke-width="1"/>')
            out.append(
                f'<text x="{xx + 6:.1f}" y="{Y((y1 + y2) / 2) + 3:.1f}" '
                f'font-size="10" font-weight="bold" fill="#333" '
                f'text-anchor="start">{escape(label)}</text>')
    out.append("</svg>")
    return "".join(out)


def _panel_svg(pm: PanelMortiseMap) -> str:
    """Render one self-sufficient panel mortise map as an inline SVG string.

    Encodes FRONT edge bar + 0→ arrow, REF FACE pill, TIGHT (double-ring) vs
    SLOTTED mortise glyphs, shaded [BATTEN] + bold batten layout-line distance
    (mm + imperial) + slot centre check, collision-free label staggering,
    rear-edge rabbet/dado indicator, and outer dimensions at ≥ 9–10 pt.
    """
    from xml.sax.saxutils import escape

    axis_h = any(r.axis == "h" for r in pm.rows)
    front_left = (pm.front_edge == "left") or (not pm.front_edge and axis_h)
    v_faces = [r for r in pm.rows if r.axis == "v" and r.kind == "face"]
    h_labeled = [r for r in pm.rows if r.axis == "h" and (r.label or r.kind == "face")]

    pad_l = 36.0 if front_left else 56.0
    pad_r = 175.0 if h_labeled else 24.0
    pad_t = 28.0 if not v_faces else (52.0 if len(v_faces) == 1 else 74.0)
    pad_b = 42.0

    target_w = 520.0 if (not front_left and (pm.draw_width >= 700 or len(v_faces) >= 2)) else 460.0
    scale = (target_w - pad_l - pad_r) / max(pm.draw_width, 1.0)
    ph = pm.draw_height * scale
    max_h = 280.0
    if ph > max_h:
        scale *= max_h / ph
        ph = max_h
    min_h = 92.0
    if ph < min_h:
        ph_draw = min_h
        scale_y = ph_draw / max(pm.draw_height, 1.0)
    else:
        ph_draw = ph
        scale_y = scale
    pw = pm.draw_width * scale
    W = pw + pad_l + pad_r
    H = ph_draw + pad_t + pad_b

    def X(mm: float) -> float:
        return pad_l + mm * scale

    def Y(mm: float) -> float:  # mm from panel BOTTOM edge -> SVG y-down
        return pad_t + ph_draw - mm * scale_y

    parts: list[str] = [
        f'<svg viewBox="0 0 {W:.0f} {H:.0f}" '
        f'style="max-width:{W:.0f}px;width:100%;height:auto" '
        'xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="{pad_l:.1f}" y="{pad_t:.1f}" width="{pw:.1f}" height="{ph_draw:.1f}" '
        'fill="#f7efd8" stroke="#7a6a4f" stroke-width="1.2" rx="2"/>',
    ]

    # Top header strip: outer dims + REF FACE badge.
    dim_txt = (f"{pm.draw_width:g} × {pm.draw_height:g} mm "
               f"({_inch(pm.draw_width)}\" × {_inch(pm.draw_height)}\")")
    parts.append(
        f'<text x="{pad_l:.1f}" y="13" font-size="9.5" font-weight="600" '
        f'fill="#444">{escape(dim_txt)}</text>')
    if pm.ref_face:
        rf_txt = f"REF FACE: {pm.ref_face}"
        pill_w = max(84.0, len(rf_txt) * 5.8 + 14.0)
        px = max(pad_l + 150.0, W - pill_w - 6.0)
        parts.append(
            f'<rect x="{px:.1f}" y="2" width="{pill_w:.1f}" height="15" '
            'rx="3" fill="#2c3e50"/>')
        parts.append(
            f'<text x="{px + pill_w / 2:.1f}" y="12.5" font-size="9" '
            f'font-weight="700" fill="#fff" text-anchor="middle">'
            f'{escape(rf_txt)}</text>')

    # Rear-edge back-capture dashed strip (rabbet / dado / half-lap).
    if pm.back_capture_tag:
        if front_left:
            # Rear edge is RIGHT edge.
            rx = pad_l + pw - 8.0
            parts.append(
                f'<rect x="{rx:.1f}" y="{pad_t + 1:.1f}" width="7" '
                f'height="{ph_draw - 2:.1f}" fill="#e8eef3" fill-opacity="0.7" '
                'stroke="#2c3e50" stroke-width="0.9" stroke-dasharray="4 2"/>')
            parts.append(
                f'<text x="{pad_l + pw - 10:.1f}" y="{pad_t + 13:.1f}" '
                'font-size="9" font-weight="600" fill="#2c3e50" '
                f'text-anchor="end">{escape(pm.back_capture_tag)}</text>')
        else:
            # Rear edge is TOP edge.
            parts.append(
                f'<rect x="{pad_l + 1:.1f}" y="{pad_t + 1:.1f}" '
                f'width="{pw - 2:.1f}" height="7" fill="#e8eef3" '
                'fill-opacity="0.7" stroke="#2c3e50" stroke-width="0.9" '
                'stroke-dasharray="4 2"/>')
            parts.append(
                f'<text x="{pad_l + pw - 5:.1f}" y="{pad_t + 18:.1f}" '
                'font-size="9" font-weight="600" fill="#2c3e50" '
                f'text-anchor="end">{escape(pm.back_capture_tag)}</text>')

    # Bold FRONT edge bar + badge + 0→ direction cue.
    if front_left:
        parts.append(
            f'<line x1="{pad_l:.1f}" y1="{pad_t:.1f}" x2="{pad_l:.1f}" '
            f'y2="{pad_t + ph_draw:.1f}" stroke="#1b4f72" stroke-width="4"/>')
        parts.append(
            f'<text x="{pad_l - 12:.1f}" y="{pad_t + ph_draw / 2:.1f}" '
            'font-size="9.5" font-weight="700" fill="#1b4f72" '
            f'text-anchor="middle" transform="rotate(-90 {pad_l - 12:.1f} '
            f'{pad_t + ph_draw / 2:.1f})">FRONT</text>')
        parts.append(
            f'<text x="{pad_l:.1f}" y="{pad_t + ph_draw + 30:.1f}" '
            'font-size="9" font-weight="700" fill="#1b4f72">0 → front-to-back (mm)</text>')
    else:
        by = pad_t + ph_draw
        parts.append(
            f'<line x1="{pad_l:.1f}" y1="{by:.1f}" x2="{pad_l + pw:.1f}" '
            f'y2="{by:.1f}" stroke="#1b4f72" stroke-width="4"/>')
        parts.append(
            f'<rect x="{pad_l + pw / 2 - 28:.1f}" y="{by + 6:.1f}" '
            'width="56" height="15" rx="3" fill="#1b4f72"/>')
        parts.append(
            f'<text x="{pad_l + pw / 2:.1f}" y="{by + 16.5:.1f}" '
            'font-size="9.5" font-weight="700" fill="#fff" '
            'text-anchor="middle">FRONT</text>')
        parts.append(
            f'<text x="8" y="{pad_t + ph_draw - 2:.1f}" '
            'font-size="9" font-weight="700" fill="#1b4f72">0 ↑</text>')

    # Collect callouts for collision-free placement.
    h_callouts: list[tuple[float, str, str, str]] = []
    v_callouts: list[tuple[float, float, str, str, str]] = []

    for row in pm.rows:
        colour = _ROW_COLOURS.get(row.kind, "#2471a3")
        if row.axis == "h":
            y = min(max(Y(row.offset), pad_t + 3), pad_t + ph_draw - 3)
            # Draw batten line + shaded [BATTEN] block for face rows.
            if row.kind == "face" and row.batten_offset is not None and row.batten_side != "end":
                by_line = min(max(Y(row.batten_offset), pad_t + 2), pad_t + ph_draw - 2)
                bat_h = 8.0
                bat_y = by_line if row.batten_side == "below" else by_line - bat_h
                bat_y = min(max(bat_y, pad_t + 1), pad_t + ph_draw - bat_h - 1)
                bat_w = min(pw * 0.55, 110.0)
                parts.append(
                    f'<rect x="{pad_l + 4:.1f}" y="{bat_y:.1f}" '
                    f'width="{bat_w:.1f}" height="{bat_h:.1f}" '
                    'fill="#cfd4da" stroke="#555" stroke-width="0.7"/>')
                parts.append(
                    f'<text x="{pad_l + 4 + bat_w / 2:.1f}" y="{bat_y + 6.8:.1f}" '
                    'font-size="7.5" font-weight="700" fill="#333" '
                    'text-anchor="middle">BATTEN</text>')
                parts.append(
                    f'<line x1="{pad_l:.1f}" y1="{by_line:.1f}" '
                    f'x2="{pad_l + pw:.1f}" y2="{by_line:.1f}" '
                    f'stroke="{colour}" stroke-width="1.3"/>')
            parts.append(
                f'<line x1="{pad_l:.1f}" y1="{y:.1f}" x2="{pad_l + pw:.1f}" '
                f'y2="{y:.1f}" stroke="{colour}" stroke-width="0.8" '
                'stroke-dasharray="4 3"/>')
            for idx, p in enumerate(row.positions):
                cx = X(p)
                if idx == 0:
                    # TIGHT front-most mortise: double-ring bull's-eye.
                    parts.append(
                        f'<ellipse cx="{cx:.1f}" cy="{y:.1f}" rx="7.2" ry="4.0" '
                        f'fill="none" stroke="{colour}" stroke-width="1.3"/>')
                    parts.append(
                        f'<ellipse cx="{cx:.1f}" cy="{y:.1f}" rx="4.2" ry="2.2" '
                        f'fill="{colour}"/>')
                else:
                    # SLOTTED mortise: hollow elongated slot pill.
                    parts.append(
                        f'<ellipse cx="{cx:.1f}" cy="{y:.1f}" rx="6.5" ry="2.6" '
                        f'fill="#fff" stroke="{colour}" stroke-width="1.3"/>')
            if row.label or row.kind == "face":
                l1, l2 = _row_callout_lines(row)
                h_callouts.append((y, l1, l2, colour))
        else:
            x = min(max(X(row.offset), pad_l + 3), pad_l + pw - 3)
            bx_line = x
            if row.kind == "face" and row.batten_offset is not None and row.batten_side != "end":
                bx_line = min(max(X(row.batten_offset), pad_l + 2), pad_l + pw - 2)
                bat_w = 10.0
                bat_x = bx_line - bat_w if row.batten_side == "left" else bx_line
                bat_x = min(max(bat_x, pad_l + 1), pad_l + pw - bat_w - 1)
                bat_h = min(ph_draw * 0.55, 76.0)
                bat_y = pad_t + (ph_draw - bat_h) / 2
                parts.append(
                    f'<rect x="{bat_x:.1f}" y="{bat_y:.1f}" '
                    f'width="{bat_w:.1f}" height="{bat_h:.1f}" '
                    'fill="#cfd4da" stroke="#555" stroke-width="0.7"/>')
                parts.append(
                    f'<line x1="{bx_line:.1f}" y1="{pad_t:.1f}" '
                    f'x2="{bx_line:.1f}" y2="{pad_t + ph_draw:.1f}" '
                    f'stroke="{colour}" stroke-width="1.3"/>')
            parts.append(
                f'<line x1="{x:.1f}" y1="{pad_t:.1f}" x2="{x:.1f}" '
                f'y2="{pad_t + ph_draw:.1f}" stroke="{colour}" stroke-width="0.8" '
                'stroke-dasharray="4 3"/>')
            for idx, p in enumerate(row.positions):
                cy = Y(p)
                if idx == 0:
                    parts.append(
                        f'<ellipse cx="{x:.1f}" cy="{cy:.1f}" rx="4.0" ry="7.2" '
                        f'fill="none" stroke="{colour}" stroke-width="1.3"/>')
                    parts.append(
                        f'<ellipse cx="{x:.1f}" cy="{cy:.1f}" rx="2.2" ry="4.2" '
                        f'fill="{colour}"/>')
                else:
                    parts.append(
                        f'<ellipse cx="{x:.1f}" cy="{cy:.1f}" rx="2.6" ry="6.5" '
                        f'fill="#fff" stroke="{colour}" stroke-width="1.3"/>')
            if row.label or row.kind == "face":
                l1, l2 = _row_callout_lines(row)
                v_callouts.append((bx_line, x, l1, l2, colour))

    # Collision-free right-side labels for horizontal rows.
    if h_callouts:
        h_callouts.sort(key=lambda item: item[0])
        placed_y = _spread_positions(
            [c[0] for c in h_callouts], min_gap=24.0,
            lo=pad_t + 10.0, hi=pad_t + ph_draw - 6.0)
        lx = pad_l + pw + 10.0
        for (ay, l1, l2, colour), ly in zip(h_callouts, placed_y):
            if abs(ly - ay) > 2.5:
                parts.append(
                    f'<polyline points="{pad_l + pw + 1:.1f},{ay:.1f} '
                    f'{pad_l + pw + 5:.1f},{ly:.1f} {lx - 2:.1f},{ly:.1f}" '
                    f'fill="none" stroke="{colour}" stroke-width="0.7"/>')
            parts.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="9.5" '
                f'font-weight="700" fill="{colour}">{escape(l1)}</text>')
            if l2:
                parts.append(
                    f'<text x="{lx:.1f}" y="{ly + 11:.1f}" font-size="9" '
                    f'fill="#444">{escape(l2)}</text>')

    # Staggered top labels for vertical face rows (prevents divider collisions).
    if v_callouts:
        v_callouts.sort(key=lambda item: item[0])
        tier_right = [-1e9, -1e9]
        for bx_line, _x, l1, l2, colour in v_callouts:
            est_w = max(len(l1), len(l2)) * 5.4 + 12.0
            half_w = est_w / 2.0
            cx = min(max(bx_line, pad_l + half_w), W - 8.0 - half_w)
            tier = 0 if (cx - half_w >= tier_right[0] + 6.0) else 1
            if tier == 1 and cx - half_w < tier_right[1] + 6.0:
                cx = min(tier_right[1] + 6.0 + half_w, W - 8.0 - half_w)
            tier_right[tier] = cx + half_w
            ly = pad_t - (16.0 if tier == 0 else 41.0)
            parts.append(
                f'<line x1="{bx_line:.1f}" y1="{pad_t:.1f}" '
                f'x2="{bx_line:.1f}" y2="{ly + 12:.1f}" '
                f'stroke="{colour}" stroke-width="0.8"/>')
            parts.append(
                f'<text x="{cx:.1f}" y="{ly:.1f}" font-size="9.5" '
                f'font-weight="700" fill="{colour}" text-anchor="middle">'
                f'{escape(l1)}</text>')
            parts.append(
                f'<text x="{cx:.1f}" y="{ly + 10.5:.1f}" font-size="9" '
                f'fill="#444" text-anchor="middle">{escape(l2)}</text>')

    # Front-to-back mortise centre ticks + TIGHT callout on positions[0].
    if pm.rows and pm.rows[0].positions:
        for idx, p in enumerate(pm.rows[0].positions):
            if axis_h:
                cx = X(p)
                parts.append(
                    f'<text x="{cx:.1f}" y="{pad_t + ph_draw + 14:.1f}" '
                    f'font-size="9.5" font-weight="{"700" if idx == 0 else "400"}" '
                    f'fill="{"#c0392b" if idx == 0 else "#333"}" '
                    f'text-anchor="middle">{p:.0f}</text>')
                if idx == 0:
                    parts.append(
                        f'<text x="{cx:.1f}" y="{pad_t + ph_draw + 24:.1f}" '
                        'font-size="8.5" font-weight="700" fill="#c0392b" '
                        'text-anchor="middle">TIGHT</text>')
            else:
                cy = Y(p)
                parts.append(
                    f'<text x="{pad_l - 6:.1f}" y="{cy + 3:.1f}" '
                    f'font-size="9.5" font-weight="{"700" if idx == 0 else "400"}" '
                    f'fill="{"#c0392b" if idx == 0 else "#333"}" '
                    f'text-anchor="end">{p:.0f}</text>')
                if idx == 0:
                    parts.append(
                        f'<text x="{pad_l - 6:.1f}" y="{cy + 13:.1f}" '
                        'font-size="8.5" font-weight="700" fill="#c0392b" '
                        'text-anchor="end">TIGHT</text>')

    parts.append("</svg>")
    return "".join(parts)


# ─── HTML renderer ────────────────────────────────────────────────────────────


def generate_assembly_html(
    plans: list[AssemblyPlan],
    project_name: str = "Cabinet",
    section: str = "all",
    dry_fit_overrides: Optional[list[str]] = None,
) -> str:
    """Visual-first, project-deduplicated bench assembly HTML.

    ``section``: ``"all"`` (Carcass + Drawer Boxes), ``"carcass"``,
    ``"drawers"`` (project batch drawer boxes only), or ``"interior"``
    (1-up full-width interior slide & shelf-pin wall drilling cards).
    """
    from datetime import date
    from xml.sax.saxutils import escape

    sec = _validate_section(section)
    grouped_boxes, all_boxes, batch_box_steps = _project_drawer_boxes(plans)
    if sec == "drawers" and not all_boxes:
        raise ValueError("No drawer boxes in this project.")
    interior_plans = [p for p in plans if p.interior_drilling is not None]
    if sec == "interior" and not interior_plans:
        raise ValueError(
            "No interior drawer slides, shelf pins, or fixed shelves in this project."
        )

    mirrors = _find_mirror_sources(plans)

    css = """
    body{font-family:-apple-system,'Helvetica Neue',Arial,sans-serif;
         margin:20px auto;max-width:1040px;color:#1e2328;line-height:1.42;font-size:14px}
    h1{font-size:24px;margin:0 0 6px}
    h2{font-size:19px;margin:28px 0 8px;border-bottom:2px solid #2c3e50;padding-bottom:4px}
    h3{font-size:15px;margin:18px 0 6px;color:#2c3e50}
    .sub{color:#444;margin:0 0 14px;font-size:13.5px}
    .badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11.5px;
           font-weight:700;background:#2c3e50;color:#fff;margin-left:6px;vertical-align:middle}
    .badge.mirror{background:#1b4f72}
    .badge.gate{background:#c0392b}
    table{border-collapse:collapse;margin:8px 0 12px;width:100%}
    th{background:#2c3e50;color:#fff;padding:6px 8px;font-size:12.5px;text-align:left}
    td{border:1px solid #ccc;padding:5px 8px;font-size:12.5px;vertical-align:top}
    tr:nth-child(even) td{background:#f7f8f9}
    .mm{font-weight:700} .in{color:#555}
    .step-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:10px 0 16px}
    .diag-card{border:1px solid #d5dbe1;border-radius:6px;padding:8px 10px;background:#fff}
    .diag-card h4{margin:0 0 4px;font-size:13px;color:#1b4f72}
    .diag-card .cap{font-size:12px;color:#333;margin-top:4px}
    .maps{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:8px 0 14px}
    .map{border:1px solid #d5dbe1;border-radius:6px;padding:8px 10px;background:#fff}
    .map.wide{grid-column:1 / -1}
    .map.solo-compact{grid-column:1 / -1;display:grid;grid-template-columns:minmax(260px,54%) 1fr;gap:14px;align-items:start}
    .map h4{margin:0 0 6px;font-size:13.5px;color:#1b2a38}
    .map .note{font-size:12px;color:#333;margin-top:6px}
    .pass-hdr{margin:14px 0 6px;padding:5px 10px;border-radius:4px;font-size:13.5px;font-weight:700;color:#fff;background:#2471a3}
    .pass-hdr.face{background:#c0392b}
    .pass-hdr.miter{background:#8e44ad}
    .pass1-top{display:grid;grid-template-columns:minmax(260px,49%) 1fr;gap:12px;align-items:stretch;margin:6px 0 8px}
    .pass1-top.two-cards{grid-template-columns:repeat(2,minmax(0,1fr))}
    .spec-box{border:1px solid #d5dbe1;border-radius:6px;padding:10px 12px;background:#f8fafc;font-size:12.5px}
    .spec-box h4{margin:0 0 6px;font-size:13px;color:#1b4f72}
    .spec-box ul{margin:0;padding-left:16px}
    .spec-box li{margin:4px 0}
    .xref{background:#eef4f8;border-left:4px solid #1b4f72;padding:7px 10px;margin:8px 0;font-size:13px}
    .step{margin:10px 0;padding:9px 12px;border-left:4px solid #2c3e50;background:#f8f9fa;border-radius:0 5px 5px 0}
    .step.gate{border:2px solid #2c3e50;border-left-width:6px;background:#f4f7fa;border-radius:6px}
    .step.dryfit{border:2px solid #c0392b;border-left-width:6px;background:#fdf3f2;border-radius:6px}
    .step b.st-title{display:block;margin-bottom:3px;font-size:14px}
    .gate-tag{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.4px;
              color:#fff;background:#2c3e50;padding:1px 7px;border-radius:3px;margin-bottom:4px}
    .step.dryfit .gate-tag{background:#c0392b}
    .delta{margin:5px 0 0;padding:4px 8px;background:#fff8e6;border-left:3px solid #d48806;font-size:12.5px}
    .checklist{margin:6px 0 2px;padding-left:4px;list-style:none}
    .checklist li{margin:4px 0;padding-left:20px;position:relative;line-height:1.4}
    .checklist li::before{content:"☐";position:absolute;left:0;font-weight:700;color:#2c3e50}
    .why-box{margin:16px 0;padding:10px 14px;border:1px solid #ccd3da;background:#fafbfc;border-radius:6px;font-size:12.5px}
    .why-box h4{margin:0 0 6px;font-size:13.5px;color:#2c3e50}
    .why-box ul{margin:0;padding-left:18px}
    .why-box li{margin:3px 0}
    .legend{font-size:12.5px;color:#333;margin:4px 0 8px}
    .legend .f{color:#c0392b;font-weight:700} .legend .e{color:#2471a3;font-weight:700}
    .reg-grid{display:grid;grid-template-columns:1fr;gap:8px;margin:8px 0}
    .reg-card{border:1px solid #d5dbe1;border-radius:6px;padding:6px 10px;background:#fff}
    .reg-card h4{margin:0 0 4px;font-size:13px}
    .joint-strip{font-size:12px;margin:4px 0 12px}
    .override-banner{background:#fff3cd;border:2px solid #c0392b;color:#7b1d1d;
                     padding:8px 12px;margin:10px 0 14px;border-radius:6px;
                     font-size:13px}
    a{color:#2471a3}
    @media print{.page-break{page-break-before:always}}
    """

    title_prefix = {
        "all": "Carcass & Drawer Assembly",
        "carcass": "Carcass Assembly",
        "drawers": "Drawer Box Assembly",
        "interior": "Interior Slide & Shelf-Pin Drilling",
    }[sec]

    subtitle_html = (
        f"<p class='sub'>Generated {date.today().isoformat()} · drawer-box "
        "project batch · dimensions in <b>mm (in)</b>.</p>"
        if sec == "drawers" else
        f"<p class='sub'>Generated {date.today().isoformat()} · 1-up wall "
        "drilling cards · <b>Z = runner bottom</b> above inside floor (Z = 0) · "
        "dimensions in <b>mm (in)</b>.</p>"
        if sec == "interior" else
        f"<p class='sub'>Generated {date.today().isoformat()} · floating-tenon "
        "(Festool Domino) construction · dimensions in <b>mm (in)</b> · DF 500 "
        "settings in <b>mm</b> · all mortise centres measured from the "
        "<b>FRONT edge</b>.</p>"
    )
    out: list[str] = [
        "<!DOCTYPE html><html><head>",
        '<meta charset="utf-8">',
        f"<title>{title_prefix} — {escape(project_name)}</title>",
        f"<style>{css}</style>",
        "</head><body>",
        f"<h1>{title_prefix} — {escape(project_name)}</h1>",
        subtitle_html,
    ]
    if dry_fit_overrides:
        codes_str = ", ".join(str(c) for c in dry_fit_overrides)
        out.append(
            "<div class='override-banner'>"
            f"<strong>ACKNOWLEDGED DRY-FIT OVERRIDES:</strong> "
            f"{escape(codes_str)}</div>"
        )

    # ── PART I — CARCASS ──────────────────────────────────────────────────
    if sec in ("all", "carcass") and plans:
        # 1. Project Summary Matrix + Shared DF 500 Setup + Consumables
        out.append("<h2>Part I — Carcass Summary &amp; Shared Machine Setup</h2>")
        out.append("<table><tr><th>Cabinet</th><th>Qty</th>"
                   "<th>W × H × D (mm)</th><th>Joints / Dominos</th>"
                   "<th>Notes / Mirror</th></tr>")
        for idx, p in enumerate(plans):
            dims_s = (f"{p.width:g} × {p.height:g} × {p.depth:g}"
                      if p.width > 0 else "—")
            notes = []
            if idx in mirrors:
                notes.append(f"Mirrors {plans[mirrors[idx]].cabinet_name} (L↔R)")
            if p.corner_style == "miter":
                notes.append("45° miter corners")
            if p.back_capture != "pocket":
                notes.append(f"{p.back_capture.replace('_', ' ')} back")
            elif p.back_style == "under_top":
                notes.append("under-top back")
            if p.edge_band_mode != "none":
                notes.append(f"{p.edge_band_mode.replace('_', ' ')} banding")
            out.append(
                f"<tr><td><b>{escape(p.cabinet_name)}</b></td>"
                f"<td>×{p.copies}</td>"
                f"<td class='mm'>{escape(dims_s)}</td>"
                f"<td>{len(p.joints)} joints · {p.tenons_per_cabinet}/cab "
                f"({p.tenons_total} total)</td>"
                f"<td>{escape(' · '.join(notes) or 'Standard butt carcass')}</td></tr>")
        out.append("</table>")

        prim_rows, setup_overrides = _machine_setup_groups(plans)
        out.append("<h3>Shared DF 500 Machine Setup</h3><table>")
        out.append("<tr><th>Setting</th><th>Value</th></tr>")
        for k, v in prim_rows:
            out.append(f"<tr><td><b>{escape(k)}</b></td><td>{escape(v)}</td></tr>")
        out.append("</table>")
        if setup_overrides:
            out.append("<div class='delta'><b>Per-cabinet setup overrides:</b> ")
            parts_ov = []
            for cname, diff in setup_overrides:
                parts_ov.append(
                    f"<b>{escape(cname)}</b>: "
                    + " · ".join(f"{escape(k)} = {escape(v)}" for k, v in diff))
            out.append("; ".join(parts_ov) + "</div>")

        # Shared front-edge mortise centres
        span_groups: dict[tuple, list[str]] = {}
        for p in plans:
            key = (round(p.span, 1), p.per_joint, p.positions)
            span_groups.setdefault(key, []).append(p.cabinet_name)
        for (sp, pj, pos), cnames in span_groups.items():
            who = (f" ({escape(', '.join(cnames))})"
                   if len(span_groups) > 1 else "")
            out.append(
                f"<p><b>Front-edge mortise centres{who}:</b> span "
                f"<span class='mm'>{sp:.0f} mm</span> "
                f"<span class='in'>({_inch(sp)}\")</span> · <b>{pj}</b>/joint at "
                "<span class='mm'>" + ", ".join(f"{x:.0f}" for x in pos)
                + " mm</span> <span class='in'>("
                + ", ".join(f"{_inch(x)}" for x in pos)
                + " in)</span> — front <b>TIGHT</b>, rest slotted.</p>")

        # Project Consumables (aggregated across all plans)
        out.append("<h3>Project Consumables</h3><table>")
        out.append("<tr><th>Item</th><th>Qty</th><th>Notes</th></tr>")
        by_size: dict[str, dict] = {}
        for p in plans:
            ent = by_size.setdefault(p.size_key, {
                "size": p.size, "total": 0, "dry": 0})
            ent["total"] += p.tenons_total
            ent["dry"] = max(ent["dry"], p.dry_fit_tenons_needed)
        for sk, ent in by_size.items():
            s_obj = ent["size"]
            pack = DOMINO_PACK_QUANTITIES[sk]
            packs = (ent["total"] + pack - 1) // pack
            out.append(
                f"<tr><td>Beech Domino {sk.replace('x', '×')} "
                f"(Festool {escape(s_obj.part_number)})</td>"
                f"<td class='mm'>{ent['total']}</td>"
                f"<td>{packs} pack{'s' if packs != 1 else ''} of {pack}</td></tr>")
            out.append(
                f"<tr><td><a href='{DRY_FIT_TENON_URL}'>PETG dry-fit tenons "
                f"({escape(sk)})</a></td>"
                f"<td class='mm'>{ent['dry']}</td>"
                f"<td>reduced-size prints by paulengel (Printables #689403) — "
                "one cabinet dry-fits at a time; reused across cabinets</td></tr>")
        out.append("</table>")

        # 2. One-Time 10 mm Registration Reference
        reg = _project_registration(plans)
        if reg is not None:
            out.append("<div class='page-break'></div>")
            out.append("<h2>Registration — how the two halves of a joint line up "
                       "(one-time reference)</h2>")
            for para in reg["intro"]:
                out.append(f"<p>{escape(para)}</p>")
            reg_diag = _load_registration_diagram(
                reg["case"],
                stock_thickness=reg.get("stock_thickness", 18.0),
                n_dividers=reg.get("n_dividers", 0),
            )
            if reg_diag is not None:
                out.append("<div class='reg-card'>")
                out.append(_render_diagram_svg(reg_diag, max_width_px=700.0))
                out.append("</div>")
            else:
                out.append("<div class='reg-grid'>")
                for scene in reg["scenes"]:
                    out.append("<div class='reg-card'>")
                    out.append(f"<h4>{escape(scene['title'])}</h4>")
                    out.append(_scene_svg(scene))
                    out.append("</div>")
                out.append("</div>")

        # 3. Per-Design Visual Assembly Sequence + Operation-Grouped 3D Domino Machining
        seen_panels: dict[tuple, str] = {}
        seen_edge_cards: dict[tuple, str] = {}
        for idx, plan in enumerate(plans):
            out.append("<div class='page-break'></div>")
            copies_b = f"<span class='badge'>×{plan.copies}</span>" if plan.copies > 1 else ""
            mirror_b = (f"<span class='badge mirror'>MIRRORS "
                        f"{escape(plans[mirrors[idx]].cabinet_name)} (L↔R)</span>"
                        if idx in mirrors else "")
            out.append(f"<h2>{escape(plan.cabinet_name)}{copies_b}{mirror_b}</h2>")

            # Visual Assembly Sequence (Agrawala 2-column grid)
            if idx in mirrors:
                src_name = plans[mirrors[idx]].cabinet_name
                out.append(
                    f"<div class='xref'><b>Mirrors {escape(src_name)}</b> — "
                    "follow the same visual assembly sequence mirrored L↔R. "
                    "Use the dedicated bottom and top face-mortise cards below "
                    "(exact LEFT-face batten lines differ by the DF 500 10 mm offset).</div>")
            elif plan.step_diagrams:
                out.append("<h3>Visual assembly sequence</h3>")
                out.append("<div class='step-grid'>")
                for diag in plan.step_diagrams:
                    svg = _render_diagram_svg(diag, max_width_px=380.0)
                    out.append("<div class='diag-card'>")
                    out.append(
                        f"<h4>{escape(_diag_heading(diag))}</h4>")
                    out.append(svg)
                    if diag.caption:
                        out.append(f"<div class='cap'>{escape(diag.caption)}</div>")
                    out.append("</div>")
                out.append("</div>")

            # ── Pass 1: Edge Mortising (3D Edge-Plunge Card + Batch Schedule) ──
            schedule = _edge_mortise_schedule(plan)
            p1_cards = _build_pass1_edge_cards(plan, schedule)
            is_miter_cab = plan.corner_style == "miter"
            pos_txt = ", ".join(f"{x:.0f}" for x in plan.positions)
            has_std_butt = any(c["kind"] == "butt" for c in p1_cards)
            has_thin_butt = any(c["kind"] == "butt_thin" for c in p1_cards)
            if is_miter_cab:
                interior_note = (
                    " · 90° @ 10 mm &amp; thin-stock t/2 interior ends)"
                    if (has_std_butt and has_thin_butt) else
                    " · 90° @ 10 mm on interior ends)"
                    if has_std_butt else
                    " · 90° centred t/2 on thin interior ends)"
                    if has_thin_butt else ")"
                )
                p1_title = (
                    "Pass 1 — Edge &amp; 45° miter mortising "
                    f"(fence tilted 45° on corners{interior_note}"
                )
            elif has_std_butt and has_thin_butt:
                p1_title = (
                    "Pass 1 — Edge mortising (90° @ 10 mm standard · "
                    "centred t/2 on thin stock)"
                )
            else:
                p1_ref = (
                    p1_cards[0]["ref_offset"] if p1_cards
                    else _ref_offset(plan.stock_thickness)
                )
                p1_title = (
                    f"Pass 1 — Edge mortising (fence / 0-offset plate @ {p1_ref:g} mm, 90°)"
                )
            out.append(
                f"<div class='pass-hdr{' miter' if is_miter_cab else ''}'>"
                f"{p1_title}</div>")

            fresh_p1 = []
            reused_p1_srcs: list[str] = []
            for ec in p1_cards:
                if ec["key"] in seen_edge_cards:
                    src = seen_edge_cards[ec["key"]]
                    if src not in reused_p1_srcs:
                        reused_p1_srcs.append(src)
                else:
                    seen_edge_cards[ec["key"]] = plan.cabinet_name
                    fresh_p1.append(ec)

            if reused_p1_srcs and not fresh_p1:
                out.append(
                    f"<div class='xref'><b>Same Pass 1 edge-plunge setup as "
                    f"{escape(', '.join(reused_p1_srcs))}</b> — batch the panels "
                    "below on the same fence/plate setting.</div>")
            elif len(fresh_p1) >= 2:
                out.append("<div class='pass1-top two-cards'>")
                for ec in fresh_p1:
                    out.append("<div class='map'>")
                    out.append(f"<h4>{escape(ec['title'])}</h4>")
                    if ec["diagram"] is not None:
                        out.append(_render_diagram_svg(ec["diagram"], max_width_px=420.0))
                    out.append("</div>")
                out.append("</div>")
            elif len(fresh_p1) == 1:
                ec = fresh_p1[0]
                out.append("<div class='pass1-top'>")
                out.append("<div class='map'>")
                out.append(f"<h4>{escape(ec['title'])}</h4>")
                if ec["diagram"] is not None:
                    out.append(_render_diagram_svg(ec["diagram"], max_width_px=420.0))
                out.append("</div>")
                out.append("<div class='spec-box'><h4>Pass 1 Bench Setup</h4><ul>")
                if ec["kind"] == "miter" and plan.miter_placement is not None:
                    mp = plan.miter_placement
                    out.append(
                        f"<li><b>Fence:</b> 45° on miter face · centreline "
                        f"<b>{mp.from_heel:.1f} mm</b> from HEEL "
                        f"({mp.show_face_wall:.1f} mm show wall).</li>")
                else:
                    ec_ref = ec.get("ref_offset", _ref_offset(plan.stock_thickness))
                    out.append(
                        f"<li><b>Fence / plate:</b> 90° @ "
                        f"<b>{ec_ref:g} mm</b> "
                        "(or 0-offset Domiplate) on each panel's REF FACE.</li>")
                out.append(
                    f"<li><b>Cutter &amp; plunge:</b> {plan.size.tenon_thickness:g} mm · "
                    f"{plan.size.mortise_depth_per_side:g} mm deep "
                    f"({plan.size_key.replace('x', '×')} tenon).</li>")
                out.append(
                    f"<li><b>Centres from FRONT:</b> <b>{plan.per_joint}</b>/end at "
                    f"<b>{escape(pos_txt)} mm</b> — front <b>TIGHT</b>, rest slotted.</li>")
                out.append(
                    "<li><b>Batch rule:</b> Cut every panel end in the table below "
                    "before removing the fence for Pass 2.</li>")
                out.append("</ul></div></div>")

            if schedule:
                out.append(
                    "<table><tr><th>Part ID</th><th>Panel</th><th>Qty</th>"
                    "<th>REF FACE (fence/plate)</th><th>Ends</th>"
                    "<th>Panel dims</th></tr>")
                for row in schedule:
                    miter_sty = " style='color:#8e44ad;font-weight:700'" if row["is_miter"] else ""
                    out.append(
                        f"<tr><td class='mm'>{escape(row['part_id'])}</td>"
                        f"<td><b>{escape(row['panel'])}</b></td>"
                        f"<td>×{row['qty']}</td>"
                        f"<td{miter_sty}>{escape(row['ref_face'])}</td>"
                        f"<td>{escape(row['ends'])}</td>"
                        f"<td>{escape(row['dims'])}</td></tr>")
                out.append("</table>")

            # ── Pass 2: Face Mortising (True-Proportion 3D Workbench Cards) ──
            face_cards, reused_face = _group_face_mortise_cards(
                plan, seen_panels, mirror_pair=(idx in mirrors))
            out.append(
                "<div class='pass-hdr face'>Pass 2 — Face mortising "
                "(machine on base + clamped batten, NO fence)</div>")
            if reused_face:
                refs = [f"<b>{escape(src)}</b>: {escape(', '.join(tags))}"
                        for src, tags in reused_face.items()]
                out.append(
                    "<div class='xref'><b>Identical face-mortised panels "
                    "(reuse earlier card):</b> " + " · ".join(refs) + "</div>")

            if face_cards:
                wide_cards = [c for c in face_cards if c["is_wide"]]
                compact_cards = [c for c in face_cards if not c["is_wide"]]
                out.append("<div class='maps'>")
                for fc in wide_cards:
                    out.append("<div class='map wide'>")
                    if fc["diagram"] is not None:
                        out.append(_render_diagram_svg(fc["diagram"], max_width_px=720.0))
                        if fc["extra_notes"]:
                            out.append(
                                f"<div class='note'>{escape(' · '.join(fc['extra_notes']))}</div>")
                    else:
                        out.append(f"<h4>{escape(fc['title'])}</h4>")
                        out.append(_panel_svg(fc["pm"]))
                        if fc["specs"]:
                            out.append(
                                f"<div class='note'>{escape(' · '.join(fc['specs']))}</div>")
                    out.append("</div>")
                for ci in range(0, len(compact_cards), 2):
                    chunk = compact_cards[ci:ci + 2]
                    if len(chunk) == 2:
                        for fc in chunk:
                            out.append("<div class='map'>")
                            if fc["diagram"] is not None:
                                out.append(_render_diagram_svg(fc["diagram"], max_width_px=420.0))
                                if fc["extra_notes"]:
                                    out.append(
                                        f"<div class='note'>{escape(' · '.join(fc['extra_notes']))}</div>")
                            else:
                                out.append(f"<h4>{escape(fc['title'])}</h4>")
                                out.append(_panel_svg(fc["pm"]))
                                if fc["specs"]:
                                    out.append(
                                        f"<div class='note'>{escape(' · '.join(fc['specs']))}</div>")
                            out.append("</div>")
                    else:
                        fc = chunk[0]
                        out.append("<div class='map solo-compact'><div>")
                        if fc["diagram"] is not None:
                            out.append(_render_diagram_svg(fc["diagram"], max_width_px=420.0))
                        else:
                            out.append(_panel_svg(fc["pm"]))
                        out.append("</div><div class='spec-box'>")
                        out.append(f"<h4>{escape(fc['title'])}</h4><ul>")
                        for sp in fc["specs"]:
                            out.append(f"<li>{escape(sp)}</li>")
                        out.append("</ul></div></div>")
                out.append("</div>")
            elif not reused_face:
                out.append(
                    "<p class='legend'>No face mortises in this carcass — "
                    "every joint is cut in Pass 1.</p>")

            # Non-redundant compact joint census strip
            j_entries = _joint_census_entries(plan)
            out.append("<table class='joint-strip'><tr><th colspan='2'>"
                       "Joint census (End → Face)</th></tr>")
            for ji in range(0, len(j_entries), 2):
                left_j = escape(j_entries[ji])
                right_j = escape(j_entries[ji + 1]) if ji + 1 < len(j_entries) else ""
                out.append(f"<tr><td>{left_j}</td><td>{right_j}</td></tr>")
            out.append("</table>")

        # 4. Deduplicated Carcass Bench Sequence + 3 Gawande Pause Gates + Why
        merged_steps, why_notes = _dedupe_project_steps(plans)
        out.append("<div class='page-break'></div>")
        out.append("<h2>Carcass Bench Sequence (once per project)</h2>")
        for i, entry in enumerate(merged_steps, start=1):
            st = entry["step"]
            gate = entry["gate"]
            deltas = entry["deltas"]
            cls = "step"
            if st.title.startswith("DRY FIT"):
                cls = "step dryfit"
            elif gate:
                cls = "step gate"
            gate_html = (f"<span class='gate-tag'>{escape(gate)}</span>"
                         if gate else "")
            body = escape(st.body).replace(
                escape(DRY_FIT_TENON_URL),
                f"<a href='{DRY_FIT_TENON_URL}'>printables.com/model/689403</a>")
            items = "".join(f"<li>{escape(item)}</li>" for item in st.checklist)
            listing = f"<ol class='checklist'>{items}</ol>" if items else ""
            delta_html = ""
            if deltas:
                d_lines = [
                    f"<b>{escape(c)}:</b> {escape(txt)}" if txt else f"<b>{escape(c)}</b>"
                    for c, txt in deltas
                ]
                delta_html = (
                    "<div class='delta'><b>Per-cabinet:</b> "
                    + " · ".join(d_lines) + "</div>")
            out.append(
                f"<div class='{cls}'>{gate_html}"
                f"<b class='st-title'>Step {i} — {escape(st.title)}</b>"
                f"{body}{listing}{delta_html}</div>")

        if why_notes:
            out.append("<div class='why-box'><h4>Shop Reference &amp; Why</h4><ul>")
            for title, why in why_notes:
                out.append(f"<li><b>{escape(title)}:</b> {escape(why)}</li>")
            out.append("</ul></div>")

    # ── PART II — PROJECT DRAWER BOXES (ONCE PER PROJECT) ─────────────────
    if sec in ("all", "drawers") and all_boxes:
        if sec == "all":
            out.append("<div class='page-break'></div>")
        out.append(f"<h2>Part II — Drawer boxes ({len(all_boxes)} total, project batch)</h2>")
        out.append(f"<p class='legend'>{escape(_box_table_caption(all_boxes))}</p>")

        # Canonical exploded drawer-box diagram (once per project)
        box_diag = _load_drawer_box_diagram(all_boxes)
        if box_diag is not None:
            svg = _render_diagram_svg(box_diag, max_width_px=640.0)
            if svg:
                out.append("<div class='diag-card' style='margin:8px 0 12px'>")
                out.append(f"<h4>{escape(box_diag.title)}</h4>")
                out.append(svg)
                if box_diag.caption:
                    out.append(f"<div class='cap'>{escape(box_diag.caption)}</div>")
                out.append("</div>")

        # Consolidated Project Drawer-Box Cut & Check Table
        mixed_slides = len({b.slide_key for b in all_boxes}) > 1
        show_ids = any(any(b.part_ids) for b in all_boxes)
        out.append("<table><tr><th>Cabinet / Box</th><th>Qty</th>"
                   "<th>Sides (×2)</th><th>Front + back</th>"
                   "<th>Bottom</th><th>Box (finished / inside W)</th>"
                   "<th>Opening</th>"
                   + ("<th>Slide</th>" if mixed_slides else "") + "</tr>")
        for row in grouped_boxes:
            b: DrawerBoxPlan = row["box"]
            lbl = (row["labels"][0] if len(row["labels"]) == 1
                   else f"{row['labels'][0]} (+{len(row['labels']) - 1} same)")
            who = (f"<b>{escape(row['cabinet'])}</b><br>{escape(lbl)}"
                   if len(plans) > 1 else escape(lbl))
            pid_s = f"<br><span class='in'>{escape(b.part_ids[0])}</span>" if (show_ids and b.part_ids[0]) else ""
            fb_id = "/".join(x for x in (b.part_ids[1], b.part_ids[2]) if x)
            pid_fb = f"<br><span class='in'>{escape(fb_id)}</span>" if (show_ids and fb_id) else ""
            pid_bot = f"<br><span class='in'>{escape(b.part_ids[3])}</span>" if (show_ids and b.part_ids[3]) else ""
            inside_s = (f"<br><span class='in'>inside {b.box_inside_width:g}</span>"
                        if b.box_inside_width else "")
            slide_td = ""
            if mixed_slides:
                slide_td = f"<td>{escape(_slide_label(b.slide_key))}</td>"
            out.append(
                f"<tr><td>{who}</td><td class='mm'>×{row['qty']}</td>"
                f"<td class='mm'>{b.side_length:g} × {b.side_height:g} × "
                f"{b.stock_thickness:g}{pid_s}</td>"
                f"<td class='mm'>{b.front_back_length:g} × "
                f"{b.front_back_height:g} × {b.stock_thickness:g}{pid_fb}</td>"
                f"<td class='mm'>{b.bottom_length:g} × {b.bottom_width:g} × "
                f"{b.bottom_thickness:g}{pid_bot}</td>"
                f"<td class='mm'>{b.box_width:g} W × {b.box_depth:g} D{inside_s}</td>"
                f"<td class='in'>{b.opening_width:g} × {b.opening_height:g}</td>"
                f"{slide_td}</tr>")
        out.append("</table>")

        box_whys: list[tuple[str, str]] = []
        for i, st in enumerate(batch_box_steps, start=1):
            gate = None
            if i == 1:
                gate = "BOX GATE 1 — PRE-MACHINING BATCH GATE"
            elif st.title == "Assemble the boxes":
                gate = "BOX GATE 2 — DRY-FIT & SQUARE GATE"
            cls = "step gate" if gate else "step"
            gate_html = f"<span class='gate-tag'>{escape(gate)}</span>" if gate else ""
            items = "".join(f"<li>{escape(item)}</li>" for item in st.checklist)
            listing = f"<ol class='checklist'>{items}</ol>" if items else ""
            out.append(
                f"<div class='{cls}'>{gate_html}"
                f"<b class='st-title'>Box step {i} — {escape(st.title)}</b>"
                f"{escape(st.body)}{listing}</div>")
            if st.why:
                box_whys.append((st.title, st.why))
        if box_whys:
            out.append("<div class='why-box'><h4>Drawer Box Reference &amp; Why</h4><ul>")
            for title, why in box_whys:
                out.append(f"<li><b>{escape(title)}:</b> {escape(why)}</li>")
            out.append("</ul></div>")

    # ── PART III — INTERIOR SLIDE & SHELF-PIN DRILLING ────────────────────
    if sec == "interior" and interior_plans:
        out.append(
            "<div class='override-banner' style='background:#fef2f2;"
            "border:1.5px solid #b91c1c;color:#7f1d1d'>"
            "<b>BENCH SAFETY:</b> Slide Z = <b>bottom edge of runner</b> above "
            "inside floor (Z = 0). Movento 769 on &le;13 mm sub-fronts mounts "
            "<b>0 mm FLUSH</b>; Tandem 563H mounts <b>3 mm back</b>. Use the "
            "physical runner on a Z spacer + front setback gauge as drill "
            "template (4–5 screws/rail; Blum 606N #6 × 5/8\" or 11.5 mm Euro; "
            "pilot &le; 12 mm deep). Shelf pins: <b>&Oslash;5 × 10 mm deep</b> "
            "with depth stop.</div>"
        )
        for p_idx, plan in enumerate(interior_plans):
            ip = plan.interior_drilling
            if p_idx > 0:
                out.append("<div class='page-break'></div>")
            qty_badge = (
                f"<span class='badge'>×{plan.copies}</span>"
                if plan.copies > 1 else ""
            )
            out.append(
                f"<h2>{escape(plan.cabinet_name)}{qty_badge} — "
                f"Interior Drilling Cards</h2>"
            )
            out.append(f"<p class='sub'>{escape(ip.summary_line)}</p>")
            ov_svg = _render_diagram_svg(ip.overview_diagram, max_width_px=420.0)
            if ov_svg:
                out.append("<div class='diag-card' style='margin:8px 0 12px'>")
                out.append(ov_svg)
                out.append("</div>")
            for card in ip.wall_cards:
                c_svg = _render_diagram_svg(card, max_width_px=760.0)
                if c_svg:
                    out.append("<div class='diag-card' style='margin:10px 0'>")
                    out.append(c_svg)
                    out.append("</div>")

    out.append("</body></html>")
    return "\n".join(out)


# ─── PDF renderer ─────────────────────────────────────────────────────────────


def _pdf_safe(text: str) -> str:
    """Replace non-WinAnsi Unicode symbols so standard PDF Helvetica never
    emits missing-glyph black boxes."""
    from .assembly_diagrams import _pdf_safe_text
    return _pdf_safe_text(text)


def generate_assembly_pdf(
    plans: list[AssemblyPlan],
    project_name: str = "Cabinet",
    paper: str = "letter",
    section: str = "all",
    dry_fit_overrides: Optional[list[str]] = None,
) -> bytes:
    """Visual-first, project-deduplicated portrait PDF — US Letter default,
    ``paper="a4"`` for A4, ``section`` in ``("all", "carcass", "drawers", "interior")``."""
    from .cutlist import _REPORTLAB_AVAILABLE
    if not _REPORTLAB_AVAILABLE:
        raise ImportError(
            "reportlab is required for PDF export. "
            "Install with: uv pip install reportlab")

    sec = _validate_section(section)
    grouped_boxes, all_boxes, batch_box_steps = _project_drawer_boxes(plans)
    if sec == "drawers" and not all_boxes:
        raise ValueError("No drawer boxes in this project.")
    interior_plans = [p for p in plans if p.interior_drilling is not None]
    if sec == "interior" and not interior_plans:
        raise ValueError(
            "No interior drawer slides, shelf pins, or fixed shelves in this project."
        )

    import io
    from datetime import date
    from xml.sax.saxutils import escape as xesc

    from .cutlist import (
        _getSampleStyleSheet, _HexColor, _KeepTogether, _PageBreak,
        _Paragraph, _ParagraphStyle, _paper_size, _pdf_dry_fit_override_banner,
        _rl_mm, _SimpleDocTemplate, _Spacer, _Table, _TableStyle, _Flowable,
    )

    def pe(text: str) -> str:
        return xesc(_pdf_safe(text))

    PAGE = _paper_size(paper)
    MARGIN = 12.5 * _rl_mm
    CW = PAGE[0] - 2 * MARGIN

    styles = _getSampleStyleSheet()
    title_sty = _ParagraphStyle(
        "at", parent=styles["Title"], fontSize=17, leading=20,
        spaceAfter=1.5 * _rl_mm, alignment=0, textColor=_HexColor("#1b2a38"))
    h1 = _ParagraphStyle(
        "ah1", parent=styles["Heading1"], fontSize=13.5, leading=16.5,
        spaceBefore=3 * _rl_mm, spaceAfter=1.5 * _rl_mm,
        textColor=_HexColor("#1b2a38"))
    h2 = _ParagraphStyle(
        "ah2", parent=styles["Heading2"], fontSize=11.5, leading=14,
        spaceBefore=2.5 * _rl_mm, spaceAfter=1 * _rl_mm,
        textColor=_HexColor("#2c3e50"))
    norm = _ParagraphStyle(
        "an", parent=styles["Normal"], fontSize=10, leading=13,
        textColor=_HexColor("#1e2328"))
    small_note = _ParagraphStyle(
        "asnote", parent=styles["Normal"], fontSize=9, leading=11.5,
        textColor=_HexColor("#3a3f45"))
    cell = _ParagraphStyle(
        "acell", parent=styles["Normal"], fontSize=9, leading=11.2,
        textColor=_HexColor("#1e2328"))
    step_sty = _ParagraphStyle(
        "astep", parent=styles["Normal"], fontSize=10, leading=12.4,
        spaceAfter=0.8 * _rl_mm, textColor=_HexColor("#1e2328"))
    check_text_sty = _ParagraphStyle(
        "acheckt", parent=styles["Normal"], fontSize=10, leading=12.2,
        textColor=_HexColor("#1e2328"))
    gate_hdr_sty = _ParagraphStyle(
        "agateh", parent=styles["Normal"], fontSize=9.5, leading=11.5,
        textColor=_HexColor("#ffffff"))
    diag_title_sty = _ParagraphStyle(
        "adtitle", parent=styles["Normal"], fontSize=9.5, leading=11.5,
        textColor=_HexColor("#1b4f72"))
    diag_cap_sty = _ParagraphStyle(
        "adcap", parent=styles["Normal"], fontSize=9, leading=11,
        textColor=_HexColor("#333333"))

    def tbl_style() -> _TableStyle:
        return _TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), _HexColor("#2c3e50")),
            ("TEXTCOLOR", (0, 0), (-1, 0), _HexColor("#ffffff")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [_HexColor("#f5f7f9"), _HexColor("#ffffff")]),
            ("GRID", (0, 0), (-1, -1), 0.5, _HexColor("#cccccc")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ])

    def wc(text: str) -> "_Paragraph":
        return _Paragraph(pe(text), cell)

    class _ChecklistItemFlowable(_Flowable):
        """Bench checklist item with a crisp vector square checkbox (never
        raw Helvetica U+2610, which renders as a black box in ReportLab)."""

        def __init__(self, text: str, avail_w: float,
                     indent: float = 10.0) -> None:
            super().__init__()
            self._indent = indent
            self._box_col = 13.0
            self._para = _Paragraph(pe(text), check_text_sty)
            self._avail_w = avail_w
            self.width = avail_w
            self.height = 14.0

        def wrap(self, availWidth, availHeight):
            w = min(self._avail_w, availWidth)
            pw = max(40.0, w - self._indent - self._box_col)
            _, ph = self._para.wrap(pw, availHeight)
            self.width = w
            self.height = max(ph, 12.0) + 2.0
            return self.width, self.height

        def draw(self) -> None:
            c = self.canv
            box_sz = 7.5
            # Align checkbox to the first line of the paragraph.
            by = self.height - 2.0 - 9.2
            bx = self._indent
            c.saveState()
            c.setStrokeColor(_HexColor("#2c3e50"))
            c.setFillColor(_HexColor("#ffffff"))
            c.setLineWidth(0.9)
            c.rect(bx, by, box_sz, box_sz, fill=1, stroke=1)
            c.restoreState()
            self._para.drawOn(c, self._indent + self._box_col, 1.5)

    def _callout_box(flows: list, border_hex: str = "#2c3e50",
                     bg_hex: str = "#f4f7fa",
                     header: Optional[str] = None,
                     width: float = CW) -> "_Table":
        rows = []
        if header:
            rows.append([_Paragraph(f"<b>{pe(header)}</b>", gate_hdr_sty)])
        rows.append([flows])
        t = _Table(rows, colWidths=[width])
        st_cmds = [
            ("BACKGROUND", (0, -1), (-1, -1), _HexColor(bg_hex)),
            ("BOX", (0, 0), (-1, -1), 1.0, _HexColor(border_hex)),
            ("LINEBEFORE", (0, 0), (0, -1), 4.0, _HexColor(border_hex)),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, -1), (-1, -1), 5),
            ("BOTTOMPADDING", (0, -1), (-1, -1), 5),
        ]
        if header:
            st_cmds += [
                ("BACKGROUND", (0, 0), (-1, 0), _HexColor(border_hex)),
                ("TOPPADDING", (0, 0), (-1, 0), 3),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 3),
            ]
        t.setStyle(_TableStyle(st_cmds))
        return t

    class _MapFlowable(_Flowable):
        """Self-sufficient panel mortise map at >= 9 pt labels (zero sub-9 pt)."""

        def __init__(self, pm: PanelMortiseMap, avail_w: float,
                     avail_h: float) -> None:
            super().__init__()
            self._pm = pm
            self.width = avail_w
            self.height = avail_h

        def draw(self) -> None:
            c = self.canv
            pm = self._pm
            axis_h = any(r.axis == "h" for r in pm.rows)
            front_left = (pm.front_edge == "left") or (not pm.front_edge and axis_h)
            v_faces = [r for r in pm.rows if r.axis == "v" and r.kind == "face"]
            h_labeled = [r for r in pm.rows
                         if r.axis == "h" and (r.label or r.kind == "face")]

            # Pre-measure right-side horizontal callouts so nothing can clip.
            max_h_lbl_w = 0.0
            for r in h_labeled:
                l1, l2 = _row_callout_lines(r)
                w1 = c.stringWidth(_pdf_safe(l1), "Helvetica-Bold", 9)
                w2 = c.stringWidth(_pdf_safe(l2), "Helvetica", 9) if l2 else 0.0
                max_h_lbl_w = max(max_h_lbl_w, w1, w2)

            pad_l = 24.0 if front_left else 44.0
            if h_labeled:
                pad_r = min(max(110.0, max_h_lbl_w + 14.0), self.width * 0.54)
            else:
                pad_r = 14.0
            pad_t = 22.0 if not v_faces else (46.0 if len(v_faces) == 1 else 68.0)
            pad_b = 32.0

            inner_w = max(40.0, self.width - pad_l - pad_r)
            inner_h = max(36.0, self.height - pad_t - pad_b)
            if not front_left and (pm.draw_width >= 700 or len(v_faces) >= 2):
                scale = min((inner_w * 0.94) / max(pm.draw_width, 1.0), 0.55)
                pw = pm.draw_width * scale
                ph_draw = min(inner_h, max(58.0, pm.draw_height * scale * 0.65))
            else:
                scale = min(inner_w / max(pm.draw_width, 1.0),
                            inner_h / max(pm.draw_height, 1.0))
                pw = pm.draw_width * scale
                ph = pm.draw_height * scale
                if front_left and pw < min(inner_w, 114.0):
                    pw = min(inner_w, 114.0)
                    scale = pw / max(pm.draw_width, 1.0)
                if ph < 58.0 and inner_h >= 58.0:
                    ph_draw = min(inner_h, 66.0)
                else:
                    ph_draw = ph
            # Always derive vertical scale from ph_draw (never from a clamped
            # horizontal `scale`), so mid-panel shelf/floor rows plot at their
            # exact proportional height.
            scale_y = ph_draw / max(pm.draw_height, 1.0)

            x0 = pad_l + (inner_w - pw) / 2.0
            if h_labeled:
                x0 = pad_l
            y0 = pad_b + (inner_h - ph_draw) / 2.0

            # Header strip: outer dims (left) + REF FACE pill (right), with
            # explicit collision guard in narrow 2-up cells.
            rf_txt = _pdf_safe(f"REF FACE: {pm.ref_face}") if pm.ref_face else ""
            tw = (c.stringWidth(rf_txt, "Helvetica-Bold", 9) + 10) if rf_txt else 0.0
            dim_full = _pdf_safe(
                f"{pm.draw_width:g} × {pm.draw_height:g} mm "
                f"({_inch(pm.draw_width)}\" × {_inch(pm.draw_height)}\")")
            dim_short = _pdf_safe(f"{pm.draw_width:g} × {pm.draw_height:g} mm")
            dim_txt = (
                dim_full
                if (c.stringWidth(dim_full, "Helvetica-Bold", 9) + tw + 12 <= self.width)
                else dim_short
            )
            c.setFillColor(_HexColor("#333333"))
            c.setFont("Helvetica-Bold", 9)
            c.drawString(4, self.height - 11, dim_txt)
            if rf_txt:
                rx = max(self.width - tw - 2,
                         4 + c.stringWidth(dim_txt, "Helvetica-Bold", 9) + 6)
                c.setFillColor(_HexColor("#2c3e50"))
                c.roundRect(rx, self.height - 14.5, tw, 13, 2, fill=1, stroke=0)
                c.setFillColor(_HexColor("#ffffff"))
                c.setFont("Helvetica-Bold", 9)
                c.drawCentredString(rx + tw / 2, self.height - 11, rf_txt)

            # Panel body rectangle.
            c.setFillColor(_HexColor("#f7efd8"))
            c.setStrokeColor(_HexColor("#7a6a4f"))
            c.setLineWidth(1.0)
            c.roundRect(x0, y0, pw, ph_draw, 2, fill=1, stroke=1)

            # Rear-edge back-capture dashed strip.
            if pm.back_capture_tag:
                c.saveState()
                c.setFillColor(_HexColor("#e8eef3"))
                c.setStrokeColor(_HexColor("#2c3e50"))
                c.setLineWidth(0.8)
                c.setDash(3, 2)
                if front_left:
                    c.rect(x0 + pw - 6, y0 + 1, 5.5, ph_draw - 2, fill=1, stroke=1)
                    c.setDash()
                    c.setFillColor(_HexColor("#2c3e50"))
                    c.setFont("Helvetica-Bold", 9)
                    c.drawRightString(x0 + pw - 8, y0 + ph_draw - 20,
                                      _pdf_safe(pm.back_capture_tag))
                else:
                    c.rect(x0 + 1, y0 + ph_draw - 6, pw - 2, 5.5, fill=1, stroke=1)
                    c.setDash()
                    c.setFillColor(_HexColor("#2c3e50"))
                    c.setFont("Helvetica-Bold", 9)
                    # Place left-aligned inside rear strip so it stays clear of right-hand dividers.
                    c.drawString(x0 + 8, y0 + ph_draw - 16,
                                 _pdf_safe(pm.back_capture_tag))
                c.restoreState()

            # Bold FRONT edge bar + badge + 0 -> cue.
            c.saveState()
            c.setStrokeColor(_HexColor("#1b4f72"))
            c.setLineWidth(3.5)
            if front_left:
                c.line(x0, y0, x0, y0 + ph_draw)
                c.saveState()
                c.translate(x0 - 11, y0 + ph_draw / 2)
                c.rotate(90)
                c.setFillColor(_HexColor("#1b4f72"))
                c.setFont("Helvetica-Bold", 9)
                c.drawCentredString(0, 0, "FRONT")
                c.restoreState()
                c.setFillColor(_HexColor("#1b4f72"))
                c.setFont("Helvetica-Bold", 9)
                c.drawString(x0 + 34, 2, "0 -> front-to-back (mm)")
            else:
                c.line(x0, y0, x0 + pw, y0)
                bw = 46
                c.setFillColor(_HexColor("#1b4f72"))
                c.roundRect(x0 + pw / 2 - bw / 2, y0 - 16, bw, 12.5, 2,
                            fill=1, stroke=0)
                c.setFillColor(_HexColor("#ffffff"))
                c.setFont("Helvetica-Bold", 9)
                c.drawCentredString(x0 + pw / 2, y0 - 12.5, "FRONT")
                c.setFillColor(_HexColor("#1b4f72"))
                c.setFont("Helvetica-Bold", 9)
                c.drawRightString(max(18.0, x0 - 24.0), y0 + 2, "0 ^")
            c.restoreState()

            h_callouts: list[tuple[float, str, str, str]] = []
            v_callouts: list[tuple[float, str, str, str]] = []

            for row in pm.rows:
                chex = _ROW_COLOURS.get(row.kind, "#2471a3")
                col = _HexColor(chex)
                if row.axis == "h":
                    y = min(max(y0 + row.offset * scale_y, y0 + 3),
                            y0 + ph_draw - 3)
                    if (row.kind == "face" and row.batten_offset is not None
                            and row.batten_side != "end"):
                        by_line = min(max(y0 + row.batten_offset * scale_y,
                                          y0 + 2), y0 + ph_draw - 2)
                        bat_h = 7.0
                        bat_y = (by_line - bat_h if row.batten_side == "below"
                                 else by_line)
                        bat_y = min(max(bat_y, y0 + 1),
                                    y0 + ph_draw - bat_h - 1)
                        bat_w = min(pw * 0.52, 84.0)
                        c.setFillColor(_HexColor("#cfd4da"))
                        c.setStrokeColor(_HexColor("#555555"))
                        c.setLineWidth(0.6)
                        c.rect(x0 + 4, bat_y, bat_w, bat_h, fill=1, stroke=1)
                        c.setStrokeColor(col)
                        c.setLineWidth(1.2)
                        c.setDash()
                        c.line(x0, by_line, x0 + pw, by_line)
                    c.setStrokeColor(col)
                    c.setLineWidth(0.7)
                    c.setDash(3, 2)
                    c.line(x0, y, x0 + pw, y)
                    c.setDash()
                    for idx, p in enumerate(row.positions):
                        cx = x0 + p * scale
                        if idx == 0:
                            c.setStrokeColor(col)
                            c.setLineWidth(1.1)
                            c.ellipse(cx - 5.8, y - 3.3, cx + 5.8, y + 3.3,
                                      fill=0, stroke=1)
                            c.setFillColor(col)
                            c.ellipse(cx - 3.4, y - 1.9, cx + 3.4, y + 1.9,
                                      fill=1, stroke=0)
                        else:
                            c.setFillColor(_HexColor("#ffffff"))
                            c.setStrokeColor(col)
                            c.setLineWidth(1.1)
                            c.ellipse(cx - 5.2, y - 2.2, cx + 5.2, y + 2.2,
                                      fill=1, stroke=1)
                    if row.label or row.kind == "face":
                        l1, l2 = _row_callout_lines(row)
                        h_callouts.append((y, l1, l2, chex))
                else:
                    x = min(max(x0 + row.offset * scale, x0 + 3),
                            x0 + pw - 3)
                    bx_line = x
                    if (row.kind == "face" and row.batten_offset is not None
                            and row.batten_side != "end"):
                        bx_line = min(max(x0 + row.batten_offset * scale,
                                          x0 + 2), x0 + pw - 2)
                        bat_w = 8.0
                        bat_x = (bx_line - bat_w if row.batten_side == "left"
                                 else bx_line)
                        bat_x = min(max(bat_x, x0 + 1),
                                    x0 + pw - bat_w - 1)
                        bat_h = min(ph_draw * 0.55, 62.0)
                        bat_y = y0 + (ph_draw - bat_h) / 2.0
                        c.setFillColor(_HexColor("#cfd4da"))
                        c.setStrokeColor(_HexColor("#555555"))
                        c.setLineWidth(0.6)
                        c.rect(bat_x, bat_y, bat_w, bat_h, fill=1, stroke=1)
                        c.setStrokeColor(col)
                        c.setLineWidth(1.2)
                        c.setDash()
                        c.line(bx_line, y0, bx_line, y0 + ph_draw)
                    c.setStrokeColor(col)
                    c.setLineWidth(0.7)
                    c.setDash(3, 2)
                    c.line(x, y0, x, y0 + ph_draw)
                    c.setDash()
                    for idx, p in enumerate(row.positions):
                        cy = y0 + p * scale_y
                        if idx == 0:
                            c.setStrokeColor(col)
                            c.setLineWidth(1.1)
                            c.ellipse(x - 3.3, cy - 5.8, x + 3.3, cy + 5.8,
                                      fill=0, stroke=1)
                            c.setFillColor(col)
                            c.ellipse(x - 1.9, cy - 3.4, x + 1.9, cy + 3.4,
                                      fill=1, stroke=0)
                        else:
                            c.setFillColor(_HexColor("#ffffff"))
                            c.setStrokeColor(col)
                            c.setLineWidth(1.1)
                            c.ellipse(x - 2.2, cy - 5.2, x + 2.2, cy + 5.2,
                                      fill=1, stroke=1)
                    if row.label or row.kind == "face":
                        l1, l2 = _row_callout_lines(row)
                        v_callouts.append((bx_line, l1, l2, chex))

            # Right-side collision-free labels for horizontal rows (>= 9 pt).
            if h_callouts:
                h_callouts.sort(key=lambda item: item[0])
                placed_y = _spread_positions(
                    [item[0] for item in h_callouts], min_gap=22.0,
                    lo=y0 + 10.0, hi=y0 + ph_draw - 6.0)
                lx = x0 + pw + 8.0
                for (ay, l1, l2, chex), ly in zip(h_callouts, placed_y):
                    col = _HexColor(chex)
                    if abs(ly - ay) > 2.5:
                        c.setStrokeColor(col)
                        c.setLineWidth(0.6)
                        c.line(x0 + pw + 1, ay, lx - 2, ly)
                    c.setFillColor(col)
                    c.setFont("Helvetica-Bold", 9)
                    c.drawString(lx, ly, _pdf_safe(l1))
                    if l2:
                        c.setFillColor(_HexColor("#444444"))
                        c.setFont("Helvetica", 9)
                        c.drawString(lx, ly - 10, _pdf_safe(l2))

            # Staggered top labels for vertical face rows (>= 9 pt).
            if v_callouts:
                v_callouts.sort(key=lambda item: item[0])
                tier_right = [-1e9, -1e9]
                for bx_line, l1, l2, chex in v_callouts:
                    s1, s2 = _pdf_safe(l1), _pdf_safe(l2)
                    w1 = c.stringWidth(s1, "Helvetica-Bold", 9)
                    w2 = c.stringWidth(s2, "Helvetica", 9)
                    half_w = max(w1, w2) / 2.0 + 4.0
                    cx = min(max(bx_line, x0 + half_w),
                             self.width - 4.0 - half_w)
                    tier = 0 if (cx - half_w >= tier_right[0] + 6.0) else 1
                    if tier == 1 and cx - half_w < tier_right[1] + 6.0:
                        cx = min(tier_right[1] + 6.0 + half_w,
                                 self.width - 4.0 - half_w)
                    tier_right[tier] = cx + half_w
                    ly = y0 + ph_draw + (14.0 if tier == 0 else 38.0)
                    col = _HexColor(chex)
                    c.setStrokeColor(col)
                    c.setLineWidth(0.7)
                    c.line(bx_line, y0 + ph_draw, bx_line, ly - 10.0)
                    c.setFillColor(col)
                    c.setFont("Helvetica-Bold", 9)
                    c.drawCentredString(cx, ly, s1)
                    c.setFillColor(_HexColor("#444444"))
                    c.setFont("Helvetica", 9)
                    c.drawCentredString(cx, ly - 10.0, s2)

            # Front-to-back position ticks + TIGHT tag (>= 9 pt).
            if pm.rows and pm.rows[0].positions:
                for idx, p in enumerate(pm.rows[0].positions):
                    if axis_h:
                        cx = x0 + p * scale
                        c.setFillColor(_HexColor("#c0392b" if idx == 0 else "#333333"))
                        c.setFont("Helvetica-Bold" if idx == 0 else "Helvetica", 9)
                        c.drawCentredString(cx, y0 - 11, f"{p:.0f}")
                        if idx == 0:
                            c.drawCentredString(cx, y0 - 20.5, "TIGHT")
                    else:
                        cy = y0 + p * scale_y
                        c.setFillColor(_HexColor("#c0392b" if idx == 0 else "#333333"))
                        c.setFont("Helvetica-Bold" if idx == 0 else "Helvetica", 9)
                        c.drawRightString(x0 - 4, cy - 3, f"{p:.0f}")
                        if idx == 0:
                            c.drawRightString(x0 - 4, cy - 12.5, "TIGHT")

    class _SceneFlowable(_Flowable):
        """Registration cross-section scene scaled for 1-page Page 2 fit at
        >= 9 pt text."""

        def __init__(self, scene: dict, avail_w: float,
                     max_scale: float = 1.48) -> None:
            super().__init__()
            self._sc = scene
            self._pad = 10.0
            self._S = min(max_scale, (avail_w - 2 * self._pad) / scene["w"])
            self._pad_b = scene.get("pad_b", 8.0) * self._S
            self.width = avail_w
            self._xoff = max(self._pad,
                             (avail_w - scene["w"] * self._S) / 2.0)
            self.height = (scene["h"] * self._S + self._pad + self._pad_b)

        def draw(self) -> None:
            c = self.canv
            S = self._S

            def X(mm: float) -> float:
                return self._xoff + mm * S

            def Y(mm: float) -> float:
                return self._pad_b + mm * S

            for p in self._sc["prims"]:
                kind = p[0]
                if kind == "rect":
                    _, x, y, w, h, fill, stroke, dashed = p
                    c.setDash(4, 3) if dashed else c.setDash()
                    c.setStrokeColor(_HexColor(stroke))
                    c.setLineWidth(0.8)
                    if fill == "none":
                        c.rect(X(x), Y(y), w * S, h * S, fill=0, stroke=1)
                    else:
                        c.setFillColor(_HexColor(fill))
                        c.rect(X(x), Y(y), w * S, h * S, fill=1, stroke=1)
                    c.setDash()
                elif kind == "line":
                    _, x1, y1, x2, y2, colour, dashed = p
                    c.setDash(4, 3) if dashed else c.setDash()
                    c.setStrokeColor(_HexColor(colour))
                    c.setLineWidth(1.0)
                    c.line(X(x1), Y(y1), X(x2), Y(y2))
                    c.setDash()
                elif kind == "text":
                    _, x, y, s, anchor = p
                    c.setFillColor(_HexColor("#222222"))
                    c.setFont("Helvetica", 9)
                    st = _pdf_safe(s)
                    if anchor == "middle":
                        c.drawCentredString(X(x), Y(y), st)
                    elif anchor == "end":
                        c.drawRightString(X(x), Y(y), st)
                    else:
                        c.drawString(X(x), Y(y), st)
                elif kind == "dim":
                    _, x1, x2, y, label = p
                    yy = Y(y)
                    c.setStrokeColor(_HexColor("#222222"))
                    c.setLineWidth(0.8)
                    c.setDash()
                    c.line(X(x1), yy, X(x2), yy)
                    for xx in (x1, x2):
                        c.line(X(xx), yy - 3, X(xx), yy + 3)
                    c.setFillColor(_HexColor("#222222"))
                    c.setFont("Helvetica-Bold", 9)
                    c.drawCentredString(X((x1 + x2) / 2), yy - 11,
                                        _pdf_safe(label))
                elif kind == "dimv":
                    _, y1, y2, x, label = p
                    xx = X(x)
                    c.setStrokeColor(_HexColor("#222222"))
                    c.setLineWidth(0.8)
                    c.setDash()
                    c.line(xx, Y(y1), xx, Y(y2))
                    for yy in (y1, y2):
                        c.line(xx - 3, Y(yy), xx + 3, Y(yy))
                    c.setFillColor(_HexColor("#222222"))
                    c.setFont("Helvetica-Bold", 9)
                    c.drawString(xx + 4, Y((y1 + y2) / 2) - 3,
                                 _pdf_safe(label))

    mirrors = _find_mirror_sources(plans)

    title_prefix = {
        "all": "Carcass & Drawer Assembly",
        "carcass": "Carcass Assembly",
        "drawers": "Drawer Box Assembly",
        "interior": "Interior Slide & Shelf-Pin Drilling",
    }[sec]

    buf = io.BytesIO()
    doc = _SimpleDocTemplate(
        buf, pagesize=PAGE, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN, bottomMargin=MARGIN,
        title=f"{title_prefix} — {project_name}")

    story: list = []
    story.append(_Paragraph(
        f"{pe(title_prefix)} — {pe(project_name)}", title_sty))
    pdf_sub = (
        f"Generated {date.today().isoformat()} · drawer-box project batch · "
        "dims in mm (in)."
        if sec == "drawers" else
        f"Generated {date.today().isoformat()} · 1-up full-width wall drilling "
        "cards · Z = runner bottom above inside floor (Z = 0) · dims in mm (in)."
        if sec == "interior" else
        f"Generated {date.today().isoformat()} · floating-tenon (Festool "
        "Domino) · dims in mm (in) · DF 500 settings in mm · all mortises "
        "measured from the FRONT edge."
    )
    story.append(_Paragraph(pe(pdf_sub), norm))
    story.append(_Spacer(1, 2 * _rl_mm))
    if dry_fit_overrides:
        story.append(_pdf_dry_fit_override_banner(dry_fit_overrides, CW))
        story.append(_Spacer(1, 2 * _rl_mm))

    # ── PART I — CARCASS ──────────────────────────────────────────────────
    if sec in ("all", "carcass") and plans:
        # Page 1: Cabinet Matrix + Shared DF 500 Setup + Centres + Consumables
        story.append(_Paragraph("Part I — Carcass Summary &amp; Shared Setup", h1))
        mat = [["Cabinet", "Qty", "W × H × D (mm)", "Joints / Dominos",
                "Notes / Mirror"]]
        for idx, p in enumerate(plans):
            dims_s = (f"{p.width:g} × {p.height:g} × {p.depth:g}"
                      if p.width > 0 else "—")
            notes = []
            if idx in mirrors:
                notes.append(f"Mirrors {plans[mirrors[idx]].cabinet_name} (L<->R)")
            if p.corner_style == "miter":
                notes.append("45° miter corners")
            if p.back_capture != "pocket":
                notes.append(f"{p.back_capture.replace('_', ' ')} back")
            elif p.back_style == "under_top":
                notes.append("under-top back")
            if p.edge_band_mode != "none":
                notes.append(f"{p.edge_band_mode.replace('_', ' ')} banding")
            mat.append([
                _Paragraph(f"<b>{pe(p.cabinet_name)}</b>", cell),
                f"×{p.copies}",
                wc(dims_s),
                wc(f"{len(p.joints)} joints · {p.tenons_per_cabinet}/cab "
                   f"({p.tenons_total} total)"),
                wc(" · ".join(notes) or "Standard butt carcass"),
            ])
        mt = _Table(mat, colWidths=[CW * f for f in (.22, .07, .20, .25, .26)])
        mt.setStyle(tbl_style())
        story.append(mt)

        prim_rows, setup_overrides = _machine_setup_groups(plans)
        story.append(_Paragraph("Shared DF 500 Machine Setup", h2))
        st_rows = [["Setting", "Value"]] + [
            [_Paragraph(f"<b>{pe(k)}</b>", cell), wc(v)] for k, v in prim_rows]
        st_tbl = _Table(st_rows, colWidths=[CW * 0.20, CW * 0.80])
        st_tbl.setStyle(tbl_style())
        story.append(st_tbl)
        if setup_overrides:
            ov_parts = [
                f"<b>{pe(cname)}:</b> " + " · ".join(
                    f"{pe(k)} = {pe(v)}" for k, v in diff)
                for cname, diff in setup_overrides
            ]
            story.append(_Spacer(1, 1.5 * _rl_mm))
            story.append(_Paragraph(
                "<b>Per-cabinet setup overrides:</b> " + "; ".join(ov_parts),
                small_note))

        span_groups: dict[tuple, list[str]] = {}
        for p in plans:
            key = (round(p.span, 1), p.per_joint, p.positions)
            span_groups.setdefault(key, []).append(p.cabinet_name)
        story.append(_Spacer(1, 1.5 * _rl_mm))
        for (sp, pj, pos), cnames in span_groups.items():
            who = f" ({', '.join(cnames)})" if len(span_groups) > 1 else ""
            story.append(_Paragraph(
                f"<b>Front-edge mortise centres{pe(who)}:</b> span "
                f"<b>{sp:.0f} mm</b> ({pe(_inch(sp))}&quot;) · "
                f"<b>{pj}</b>/joint at <b>"
                + ", ".join(f"{x:.0f}" for x in pos) + " mm</b> ("
                + ", ".join(pe(_inch(x)) for x in pos)
                + " in) — front <b>TIGHT</b>, rest slotted.", norm))

        story.append(_Paragraph("Project Consumables", h2))
        c_rows = [["Item", "Qty", "Notes"]]
        by_size: dict[str, dict] = {}
        for p in plans:
            ent = by_size.setdefault(p.size_key, {
                "size": p.size, "total": 0, "dry": 0})
            ent["total"] += p.tenons_total
            ent["dry"] = max(ent["dry"], p.dry_fit_tenons_needed)
        for sk, ent in by_size.items():
            s_obj = ent["size"]
            pack = DOMINO_PACK_QUANTITIES[sk]
            packs = (ent["total"] + pack - 1) // pack
            c_rows.append([
                wc(f"Beech Domino {sk.replace('x', '×')} "
                   f"(Festool {s_obj.part_number})"),
                str(ent["total"]),
                wc(f"{packs} pack{'s' if packs != 1 else ''} of {pack}"),
            ])
            c_rows.append([
                wc(f"PETG dry-fit tenons ({sk}) — paulengel, "
                   f"Printables #689403 ({DRY_FIT_TENON_URL})"),
                str(ent["dry"]),
                wc("one cabinet dry-fits at a time; reused across cabinets"),
            ])
        ct = _Table(c_rows, colWidths=[CW * 0.56, CW * 0.08, CW * 0.36])
        ct.setStyle(tbl_style())
        story.append(ct)

        def _pass_banner(title: str, bg_hex: str) -> "_Table":
            t = _Table([[_Paragraph(f"<b>{pe(title)}</b>", gate_hdr_sty)]],
                       colWidths=[CW])
            t.setStyle(_TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), _HexColor(bg_hex)),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]))
            return t

        def _diagram_natural(diag, target_w: float, max_h_pts: float):
            if diag is None:
                return None
            dw = max(float(diag.width), 1.0)
            dh = max(float(diag.height), 1.0)
            nat_h = target_w * (dh / dw)
            avail_h = min(max_h_pts, nat_h)
            return _make_diagram_flowable(diag, target_w, avail_h)

        # Page 2: One-Time 10 mm Registration Reference (fits 1 single page)
        reg = _project_registration(plans)
        if reg is not None:
            story.append(_PageBreak())
            story.append(_Paragraph(
                "Registration — how the two halves of a joint line up "
                "(one-time reference)", h1))
            for para in reg["intro"]:
                story.append(_Paragraph(pe(para), norm))
                story.append(_Spacer(1, 1.0 * _rl_mm))
            reg_diag = _load_registration_diagram(
                reg["case"],
                stock_thickness=reg.get("stock_thickness", 18.0),
                n_dividers=reg.get("n_dividers", 0),
            )
            reg_fl = _diagram_natural(reg_diag, CW, 195.0 * _rl_mm)
            if reg_fl is not None:
                story.append(_Spacer(1, 1.0 * _rl_mm))
                rt = _Table([[reg_fl]], colWidths=[CW])
                rt.setStyle(_TableStyle([
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ]))
                story.append(rt)
            else:
                for scene in reg["scenes"]:
                    story.append(_KeepTogether([
                        _Spacer(1, 1.2 * _rl_mm),
                        _Paragraph(f"<b>{pe(scene['title'])}</b>", norm),
                        _SceneFlowable(scene, CW, max_scale=1.42),
                    ]))

        # Per-Design Visual Assembly Sequence + Operation-Grouped 3D Domino Machining
        seen_panels: dict[tuple, str] = {}
        seen_edge_cards: dict[tuple, str] = {}
        for idx, plan in enumerate(plans):
            story.append(_PageBreak())
            copies_s = f"  [×{plan.copies}]" if plan.copies > 1 else ""
            mirror_s = (f"  [MIRRORS {plans[mirrors[idx]].cabinet_name} L<->R]"
                        if idx in mirrors else "")
            story.append(_Paragraph(
                f"{pe(plan.cabinet_name)}{pe(copies_s)}{pe(mirror_s)}", h1))

            if idx in mirrors:
                src_name = plans[mirrors[idx]].cabinet_name
                story.append(_callout_box([
                    _Paragraph(
                        pe(f"Mirrors {src_name} — follow the same visual "
                           "assembly sequence mirrored L<->R. Use the dedicated "
                           "bottom and top face-mortise cards below (exact LEFT-face "
                           "batten lines differ by the DF 500 10 mm offset)."),
                        norm),
                ], border_hex="#1b4f72", bg_hex="#eef4f8"))
                story.append(_Spacer(1, 2 * _rl_mm))
            elif plan.step_diagrams:
                story.append(_Paragraph("Visual assembly sequence", h2))
                col_w = (CW - 8.0) / 2.0
                diag_h = 148.0
                grid_rows = []
                diags = list(plan.step_diagrams)
                for i in range(0, len(diags), 2):
                    row_cells = []
                    for d in diags[i:i + 2]:
                        fl = _make_diagram_flowable(d, col_w - 8.0, diag_h)
                        cell_items: list = [
                            _Paragraph(
                                f"<b>{pe(_diag_heading(d))}</b>",
                                diag_title_sty),
                        ]
                        if fl is not None:
                            cell_items.append(fl)
                        if d.caption:
                            cell_items.append(
                                _Paragraph(pe(d.caption), diag_cap_sty))
                        row_cells.append(cell_items)
                    if len(row_cells) == 1:
                        row_cells.append("")
                    grid_rows.append(row_cells)
                gt = _Table(grid_rows, colWidths=[col_w, col_w],
                            spaceBefore=2, spaceAfter=4)
                gt.setStyle(_TableStyle([
                    ("BOX", (0, 0), (-1, -1), 0.5, _HexColor("#d0d7de")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, _HexColor("#d0d7de")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]))
                story.append(gt)

            # ── Pass 1: Edge Mortising (3D Edge-Plunge Card + Batch Schedule) ──
            schedule = _edge_mortise_schedule(plan)
            p1_cards = _build_pass1_edge_cards(plan, schedule)
            is_miter_cab = plan.corner_style == "miter"
            pos_txt = ", ".join(f"{x:.0f}" for x in plan.positions)
            has_std_butt = any(c["kind"] == "butt" for c in p1_cards)
            has_thin_butt = any(c["kind"] == "butt_thin" for c in p1_cards)
            if is_miter_cab:
                interior_note = (
                    " · 90° @ 10 mm & thin-stock t/2 interior ends)"
                    if (has_std_butt and has_thin_butt) else
                    " · 90° @ 10 mm interior ends)"
                    if has_std_butt else
                    " · 90° centred t/2 thin interior ends)"
                    if has_thin_butt else ")"
                )
                p1_title = (
                    "Pass 1 — Edge & 45° miter mortising "
                    f"(45° miter corners{interior_note}"
                )
            elif has_std_butt and has_thin_butt:
                p1_title = (
                    "Pass 1 — Edge mortising (90° @ 10 mm standard · "
                    "centred t/2 on thin stock)"
                )
            else:
                p1_ref = (
                    p1_cards[0]["ref_offset"] if p1_cards
                    else _ref_offset(plan.stock_thickness)
                )
                p1_title = (
                    f"Pass 1 — Edge mortising (fence / 0-offset plate @ {p1_ref:g} mm, 90°)"
                )
            pass1_flows: list = [
                _Spacer(1, 1.5 * _rl_mm),
                _pass_banner(p1_title, "#8e44ad" if is_miter_cab else "#2471a3"),
                _Spacer(1, 1.2 * _rl_mm),
            ]

            fresh_p1 = []
            reused_p1_srcs: list[str] = []
            for ec in p1_cards:
                if ec["key"] in seen_edge_cards:
                    src = seen_edge_cards[ec["key"]]
                    if src not in reused_p1_srcs:
                        reused_p1_srcs.append(src)
                else:
                    seen_edge_cards[ec["key"]] = plan.cabinet_name
                    fresh_p1.append(ec)

            def _compact_tbl_style() -> _TableStyle:
                return _TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), _HexColor("#2c3e50")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), _HexColor("#ffffff")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                     [_HexColor("#f5f7f9"), _HexColor("#ffffff")]),
                    ("GRID", (0, 0), (-1, -1), 0.5, _HexColor("#cccccc")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ])

            if reused_p1_srcs and not fresh_p1:
                pass1_flows.append(_Paragraph(
                    f"<b>Same Pass 1 edge-plunge setup as "
                    f"{pe(', '.join(reused_p1_srcs))}</b> — batch the panels "
                    "below on the same fence/plate setting.", norm))
                pass1_flows.append(_Spacer(1, 0.8 * _rl_mm))
            elif len(fresh_p1) >= 2:
                half_w = CW / 2.0
                grid_p1 = []
                for p1_i in range(0, len(fresh_p1), 2):
                    chunk = fresh_p1[p1_i:p1_i + 2]
                    row_cells = []
                    for ec in chunk:
                        fl = _diagram_natural(ec["diagram"], half_w - 4.0, 68.0 * _rl_mm)
                        row_cells.append([fl] if fl is not None else [
                            _Paragraph(f"<b>{pe(ec['title'])}</b>", diag_title_sty)])
                    if len(row_cells) == 1:
                        row_cells.append("")
                    grid_p1.append(row_cells)
                p1t = _Table(grid_p1, colWidths=[half_w, half_w])
                p1t.setStyle(_TableStyle([
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ]))
                pass1_flows.append(p1t)
                pass1_flows.append(_Spacer(1, 1.0 * _rl_mm))
            elif len(fresh_p1) == 1:
                ec = fresh_p1[0]
                left_w = CW * 0.48
                right_w = CW - left_w
                fl = _diagram_natural(ec["diagram"], left_w - 4.0, 68.0 * _rl_mm)
                left_cell: list = ([fl] if fl is not None else [
                    _Paragraph(f"<b>{pe(ec['title'])}</b>", diag_title_sty)])
                right_cell: list = [
                    _Paragraph("<b>Pass 1 Bench Setup</b>", diag_title_sty),
                    _Spacer(1, 1.0 * _rl_mm),
                ]
                if ec["kind"] == "miter" and plan.miter_placement is not None:
                    mp = plan.miter_placement
                    right_cell.append(_Paragraph(
                        f"<b>Fence:</b> 45° on miter face · centreline "
                        f"<b>{mp.from_heel:.1f} mm</b> from HEEL "
                        f"({mp.show_face_wall:.1f} mm show wall).", cell))
                else:
                    ec_ref = ec.get("ref_offset", _ref_offset(plan.stock_thickness))
                    right_cell.append(_Paragraph(
                        f"<b>Fence / plate:</b> 90° @ "
                        f"<b>{ec_ref:g} mm</b> "
                        "(or 0-offset Domiplate) on each panel's REF FACE.", cell))
                right_cell.append(_Spacer(1, 0.9 * _rl_mm))
                right_cell.append(_Paragraph(
                    f"<b>Cutter &amp; plunge:</b> {plan.size.tenon_thickness:g} mm · "
                    f"{plan.size.mortise_depth_per_side:g} mm deep "
                    f"({pe(plan.size_key.replace('x', '×'))} tenon).", cell))
                right_cell.append(_Spacer(1, 0.9 * _rl_mm))
                right_cell.append(_Paragraph(
                    f"<b>Centres from FRONT:</b> <b>{plan.per_joint}</b>/end at "
                    f"<b>{pe(pos_txt)} mm</b> — front <b>TIGHT</b>, rest slotted.",
                    cell))
                right_cell.append(_Spacer(1, 0.9 * _rl_mm))
                right_cell.append(_Paragraph(
                    "<b>Batch rule:</b> Cut every panel end in the table below "
                    "before removing the fence for Pass 2.", cell))
                p1t = _Table([[left_cell, right_cell]], colWidths=[left_w, right_w])
                p1t.setStyle(_TableStyle([
                    ("BOX", (1, 0), (1, 0), 0.5, _HexColor("#cbd5e1")),
                    ("BACKGROUND", (1, 0), (1, 0), _HexColor("#f8fafc")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (0, 0), 0),
                    ("RIGHTPADDING", (0, 0), (0, 0), 4),
                    ("LEFTPADDING", (1, 0), (1, 0), 7),
                    ("RIGHTPADDING", (1, 0), (1, 0), 6),
                    ("TOPPADDING", (0, 0), (0, 0), 0),
                    ("BOTTOMPADDING", (0, 0), (0, 0), 0),
                    ("TOPPADDING", (1, 0), (1, 0), 5),
                    ("BOTTOMPADDING", (1, 0), (1, 0), 5),
                ]))
                pass1_flows.append(p1t)
                pass1_flows.append(_Spacer(1, 1.0 * _rl_mm))

            if schedule:
                ed_rows = [["ID", "Panel", "Qty", "REF FACE (fence/plate)",
                            "Ends", "Panel dims"]]
                for row in schedule:
                    ed_rows.append([
                        _Paragraph(f"<b>{pe(row['part_id'])}</b>", cell),
                        _Paragraph(f"<b>{pe(row['panel'])}</b>", cell),
                        f"×{row['qty']}",
                        wc(row["ref_face"]),
                        wc(row["ends"]),
                        wc(row["dims"]),
                    ])
                edt = _Table(
                    ed_rows,
                    colWidths=[CW * f for f in (0.08, 0.23, 0.06, 0.24, 0.19, 0.20)],
                )
                edt.setStyle(_compact_tbl_style())
                pass1_flows.append(edt)
                pass1_flows.append(_Spacer(1, 1.2 * _rl_mm))

            story.append(_KeepTogether(pass1_flows))

            # ── Pass 2: Face Mortising (True-Proportion 3D Workbench Cards) ──
            face_cards, reused_face = _group_face_mortise_cards(
                plan, seen_panels, mirror_pair=(idx in mirrors))
            pass2_hdr: list = [
                _pass_banner(
                    f"Pass 2 — Face mortising — {plan.cabinet_name} "
                    "(machine on base + clamped batten, NO fence)",
                    "#c0392b",
                ),
                _Spacer(1, 1.0 * _rl_mm),
            ]
            if reused_face:
                refs = [f"<b>{pe(src)}:</b> {pe(', '.join(tags))}"
                        for src, tags in reused_face.items()]
                pass2_hdr.append(_Paragraph(
                    "<b>Identical face-mortised panels (see earlier card):</b> "
                    + " · ".join(refs), small_note))
                pass2_hdr.append(_Spacer(1, 0.8 * _rl_mm))

            face_blocks: list[list] = []
            wide_cards = [c for c in face_cards if c["is_wide"]]
            compact_cards = [c for c in face_cards if not c["is_wide"]]

            for fc in wide_cards:
                fl = _diagram_natural(fc["diagram"], CW, 108.0 * _rl_mm)
                if fl is not None:
                    c_items: list = [fl]
                    if fc["extra_notes"]:
                        c_items.append(
                            _Paragraph(pe(" · ".join(fc["extra_notes"])), small_note))
                else:
                    c_items = [
                        _Paragraph(f"<b>{pe(fc['title'])}</b>", diag_title_sty),
                        _MapFlowable(fc["pm"], CW - 10.0, 136.0),
                    ]
                    if fc["specs"]:
                        c_items.append(
                            _Paragraph(pe(" · ".join(fc["specs"])), small_note))
                wt = _Table([[c_items]], colWidths=[CW])
                wt.setStyle(_TableStyle([
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ]))
                face_blocks.append([wt, _Spacer(1, 1.2 * _rl_mm)])

            for ci in range(0, len(compact_cards), 2):
                chunk = compact_cards[ci:ci + 2]
                if len(chunk) == 2:
                    half_w = CW / 2.0
                    row_cells = []
                    for fc in chunk:
                        inner_w = half_w - 4.0
                        fl = _diagram_natural(fc["diagram"], inner_w, 90.0 * _rl_mm)
                        if fl is not None:
                            c_items = [fl]
                            if fc["extra_notes"]:
                                c_items.append(
                                    _Paragraph(pe(" · ".join(fc["extra_notes"])), small_note))
                        else:
                            c_items = [
                                _Paragraph(f"<b>{pe(fc['title'])}</b>", diag_title_sty),
                                _MapFlowable(fc["pm"], inner_w, 128.0),
                            ]
                            if fc["specs"]:
                                c_items.append(
                                    _Paragraph(pe(" · ".join(fc["specs"])), small_note))
                        row_cells.append(c_items)
                    mt2 = _Table([row_cells], colWidths=[half_w, half_w])
                    mt2.setStyle(_TableStyle([
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 2),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                        ("TOPPADDING", (0, 0), (-1, -1), 0),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                    ]))
                    face_blocks.append([mt2, _Spacer(1, 1.2 * _rl_mm)])
                else:
                    fc = chunk[0]
                    left_w = CW * 0.53
                    right_w = CW - left_w
                    diag = fc["diagram"]
                    target_w = (min(left_w - 4.0, float(diag.width) * 1.02)
                                if diag is not None else left_w - 8.0)
                    fl = _diagram_natural(diag, target_w, 90.0 * _rl_mm)
                    if fl is None:
                        fl = _MapFlowable(fc["pm"], left_w - 8.0, 128.0)
                    spec_items: list = [
                        _Paragraph(f"<b>{pe(fc['title'])}</b>", diag_title_sty),
                        _Spacer(1, 1.0 * _rl_mm),
                    ]
                    for sp in fc["specs"]:
                        spec_items.append(_Paragraph(pe(f"- {sp}"), cell))
                        spec_items.append(_Spacer(1, 0.7 * _rl_mm))
                    st_card = _Table([[fl, spec_items]], colWidths=[left_w, right_w])
                    st_card.setStyle(_TableStyle([
                        ("BOX", (1, 0), (1, 0), 0.5, _HexColor("#cbd5e1")),
                        ("BACKGROUND", (1, 0), (1, 0), _HexColor("#f8fafc")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (0, 0), 0),
                        ("RIGHTPADDING", (0, 0), (0, 0), 4),
                        ("LEFTPADDING", (1, 0), (1, 0), 7),
                        ("RIGHTPADDING", (1, 0), (1, 0), 6),
                        ("TOPPADDING", (0, 0), (0, 0), 0),
                        ("BOTTOMPADDING", (0, 0), (0, 0), 0),
                        ("TOPPADDING", (1, 0), (1, 0), 5),
                        ("BOTTOMPADDING", (1, 0), (1, 0), 5),
                    ]))
                    face_blocks.append([st_card, _Spacer(1, 1.2 * _rl_mm)])

            if face_blocks:
                story.append(_KeepTogether(pass2_hdr + face_blocks[0]))
                for blk in face_blocks[1:]:
                    story.append(_KeepTogether(blk))
            else:
                if not reused_face:
                    pass2_hdr.append(_Paragraph(
                        "No face mortises in this carcass — every joint is cut in Pass 1.",
                        small_note))
                story.append(_KeepTogether(pass2_hdr))

            # Compact non-redundant joint census strip (2 joints per row)
            j_entries = _joint_census_entries(plan)
            j_rows = [["Joint census (End -> Face)", "Joint census (End -> Face)"]]
            for i in range(0, len(j_entries), 2):
                left = _Paragraph(pe(j_entries[i]), cell)
                right = (_Paragraph(pe(j_entries[i + 1]), cell)
                         if i + 1 < len(j_entries) else "")
                j_rows.append([left, right])
            jt = _Table(j_rows, colWidths=[CW / 2.0, CW / 2.0])
            jt.setStyle(_compact_tbl_style())
            story.append(_KeepTogether([jt, _Spacer(1, 0.8 * _rl_mm)]))

        # Deduplicated Carcass Bench Sequence (once per project) + 3 Gates
        merged_steps, why_notes = _dedupe_project_steps(plans)
        story.append(_PageBreak())
        story.append(_Paragraph("Carcass Bench Sequence (once per project)", h1))
        for i, entry in enumerate(merged_steps, start=1):
            st = entry["step"]
            gate = entry["gate"]
            deltas = entry["deltas"]
            inner_w = CW - 18.0 if gate else CW
            block: list = [
                _Paragraph(
                    f"<b>Step {i} — {pe(st.title)}.</b>  {pe(st.body)}",
                    step_sty),
            ]
            for item in st.checklist:
                block.append(_ChecklistItemFlowable(item, inner_w))
            if deltas:
                d_txt = " · ".join(
                    f"<b>{pe(c)}:</b> {pe(t)}" if t else f"<b>{pe(c)}</b>"
                    for c, t in deltas)
                block.append(_Paragraph(
                    f"<b>Per-cabinet:</b> {d_txt}", small_note))
            if gate:
                is_dry = st.title.startswith("DRY FIT")
                box = _callout_box(
                    block,
                    border_hex="#c0392b" if is_dry else "#2c3e50",
                    bg_hex="#fdf3f2" if is_dry else "#f4f7fa",
                    header=gate,
                    width=CW,
                )
                story.append(_KeepTogether([box, _Spacer(1, 1.4 * _rl_mm)]))
            else:
                story.append(_KeepTogether(block + [_Spacer(1, 0.9 * _rl_mm)]))

        if why_notes:
            why_flows: list = []
            for title, why in why_notes:
                why_flows.append(_Paragraph(
                    f"<b>{pe(title)}:</b> {pe(why)}", small_note))
            story.append(_Spacer(1, 1.2 * _rl_mm))
            story.append(_KeepTogether([
                _callout_box(why_flows, border_hex="#5c6b7a", bg_hex="#fafbfc",
                             header="SHOP REFERENCE & WHY", width=CW),
            ]))

    # ── PART II — PROJECT DRAWER BOXES (ONCE PER PROJECT) ─────────────────
    if sec in ("all", "drawers") and all_boxes:
        if sec == "all":
            story.append(_PageBreak())
        story.append(_Paragraph(
            f"Part II — Drawer boxes ({len(all_boxes)} total, project batch)",
            h1))
        story.append(_Paragraph(pe(_box_table_caption(all_boxes)), norm))
        story.append(_Spacer(1, 1.2 * _rl_mm))

        # Canonical exploded drawer-box diagram (once per project)
        box_diag = _load_drawer_box_diagram(all_boxes)
        if box_diag is not None:
            fl = _make_diagram_flowable(box_diag, CW - 10, 160.0)
            if fl is not None:
                d_block: list = [
                    _Paragraph(f"<b>{pe(box_diag.title)}</b>", diag_title_sty),
                    fl,
                ]
                if box_diag.caption:
                    d_block.append(
                        _Paragraph(pe(box_diag.caption), diag_cap_sty))
                story.append(_KeepTogether(
                    [_callout_box(d_block, border_hex="#2c3e50",
                                  bg_hex="#ffffff", width=CW),
                     _Spacer(1, 1.8 * _rl_mm)]))

        # Consolidated Project Drawer-Box Cut & Check Table
        mixed_slides = len({b.slide_key for b in all_boxes}) > 1
        show_ids = any(any(b.part_ids) for b in all_boxes)
        hdr = ["Cabinet / Box", "Qty", "Sides (×2)", "Front + back",
               "Bottom", "Box (W×D/in)", "Opening"]
        if mixed_slides:
            hdr.append("Slide")
        rows = [hdr]
        for row in grouped_boxes:
            b: DrawerBoxPlan = row["box"]
            lbl = (row["labels"][0] if len(row["labels"]) == 1
                   else f"{row['labels'][0]} (+{len(row['labels']) - 1})")
            who = (f"<b>{pe(row['cabinet'])}</b><br/>{pe(lbl)}"
                   if len(plans) > 1 else pe(lbl))
            pid_s = f"<br/>{pe(b.part_ids[0])}" if (show_ids and b.part_ids[0]) else ""
            fb_id = "/".join(x for x in (b.part_ids[1], b.part_ids[2]) if x)
            pid_fb = f"<br/>{pe(fb_id)}" if (show_ids and fb_id) else ""
            pid_bot = f"<br/>{pe(b.part_ids[3])}" if (show_ids and b.part_ids[3]) else ""
            inside_s = f"<br/>in {b.box_inside_width:g}" if b.box_inside_width else ""
            r_cells = [
                _Paragraph(who, cell),
                f"×{row['qty']}",
                _Paragraph(pe(f"{b.side_length:g} × {b.side_height:g} × "
                              f"{b.stock_thickness:g}") + pid_s, cell),
                _Paragraph(pe(f"{b.front_back_length:g} × "
                              f"{b.front_back_height:g} × "
                              f"{b.stock_thickness:g}") + pid_fb, cell),
                _Paragraph(pe(f"{b.bottom_length:g} × {b.bottom_width:g} × "
                              f"{b.bottom_thickness:g}") + pid_bot, cell),
                _Paragraph(pe(f"{b.box_width:g} W × {b.box_depth:g} D")
                           + inside_s, cell),
                wc(f"{b.opening_width:g} × {b.opening_height:g}"),
            ]
            if mixed_slides:
                r_cells.append(wc(_slide_label(b.slide_key)))
            rows.append(r_cells)
        fracs = ((.19, .06, .13, .14, .13, .14, .10, .11)
                 if mixed_slides else
                 (.22, .06, .15, .16, .15, .15, .11))
        box_tbl = _Table(rows, colWidths=[CW * f for f in fracs], repeatRows=1)
        box_tbl.setStyle(tbl_style())
        story.append(box_tbl)
        story.append(_Spacer(1, 1.8 * _rl_mm))

        box_whys: list[tuple[str, str]] = []
        for i, st in enumerate(batch_box_steps, start=1):
            gate = None
            if i == 1:
                gate = "BOX GATE 1 — PRE-MACHINING BATCH GATE"
            elif st.title == "Assemble the boxes":
                gate = "BOX GATE 2 — DRY-FIT & SQUARE GATE"
            inner_w = CW - 18.0 if gate else CW
            block = [
                _Paragraph(
                    f"<b>Box step {i} — {pe(st.title)}.</b>  {pe(st.body)}",
                    step_sty),
            ]
            for item in st.checklist:
                block.append(_ChecklistItemFlowable(item, inner_w))
            if gate:
                story.append(_KeepTogether([
                    _callout_box(block, border_hex="#2c3e50",
                                 bg_hex="#f4f7fa", header=gate, width=CW),
                    _Spacer(1, 1.4 * _rl_mm),
                ]))
            else:
                story.append(_KeepTogether(block + [_Spacer(1, 1.0 * _rl_mm)]))
            if st.why:
                box_whys.append((st.title, st.why))
        if box_whys:
            wf = [_Paragraph(f"<b>{pe(t)}:</b> {pe(w)}", small_note)
                  for t, w in box_whys]
            story.append(_KeepTogether([
                _callout_box(wf, border_hex="#5c6b7a", bg_hex="#fafbfc",
                             header="DRAWER BOX REFERENCE & WHY", width=CW),
            ]))

    # ── PART III — INTERIOR SLIDE & SHELF-PIN DRILLING ────────────────────
    if sec == "interior" and interior_plans:
        safety_sty = _ParagraphStyle(
            "isafety", parent=styles["Normal"], fontSize=9.5, leading=12.5,
            textColor=_HexColor("#7f1d1d"))
        safety_txt = (
            "<b>BENCH SAFETY:</b> Slide Z = <b>bottom edge of runner</b> above "
            "inside floor (Z = 0). Movento 769 on &lt;= 13 mm sub-fronts mounts "
            "<b>0 mm FLUSH</b>; Tandem 563H mounts <b>3 mm back</b>. Use the "
            "physical runner on a Z spacer + front setback gauge as template "
            "(4-5 screws/rail; Blum 606N #6 x 5/8\" or 11.5 mm Euro; pilot "
            "&lt;= 12 mm deep). Shelf pins: <b>\u00d85 x 10 mm deep</b> with "
            "depth stop."
        )
        card_w = min(520.0, CW)
        card_h = card_w * (326.0 / 520.0)
        for p_idx, plan in enumerate(interior_plans):
            ip = plan.interior_drilling
            if p_idx > 0:
                story.append(_PageBreak())
            qty_txt = f"  (x{plan.copies})" if plan.copies > 1 else ""
            story.append(_Paragraph(
                f"{pe(plan.cabinet_name)}{pe(qty_txt)} — Interior Drilling Cards",
                h1))
            story.append(_Paragraph(pe(ip.summary_line), norm))
            story.append(_Spacer(1, 1.5 * _rl_mm))
            story.append(_callout_box(
                [_Paragraph(safety_txt, safety_sty)],
                border_hex="#b91c1c", bg_hex="#fef2f2", width=CW))
            story.append(_Spacer(1, 2.0 * _rl_mm))
            ov_fl = _make_diagram_flowable(ip.overview_diagram, min(255.0, CW * 0.5), 175.0)
            if ov_fl is not None:
                story.append(ov_fl)
                story.append(_Spacer(1, 2.0 * _rl_mm))
            cards = list(ip.wall_cards)
            if cards:
                c0 = _make_diagram_flowable(cards[0], card_w, card_h)
                if c0 is not None:
                    story.append(c0)
                for ci in range(1, len(cards), 2):
                    story.append(_PageBreak())
                    fl_a = _make_diagram_flowable(cards[ci], card_w, card_h)
                    if fl_a is not None:
                        story.append(fl_a)
                    if ci + 1 < len(cards):
                        story.append(_Spacer(1, 5.0 * _rl_mm))
                        fl_b = _make_diagram_flowable(cards[ci + 1], card_w, card_h)
                        if fl_b is not None:
                            story.append(fl_b)

    doc.build(story)
    return buf.getvalue()
