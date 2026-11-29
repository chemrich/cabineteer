"""
Placement policy and drill-hole geometry for cabinet pulls and knobs.

This module is pure Python — no CadQuery dependency.  It answers three
questions given a drawer front or door face and a selected pull:

  1. How many pulls should go on this face?
  2. Where does each pull sit, in face-local coordinates?
  3. Does the pull physically fit, and what alternatives would?

Face-local coordinates
----------------------
The origin ``(0, 0)`` is the bottom-left corner of the visible face.
    +x  increases rightward (along the face width)
    +z  increases upward  (along the face height)
Every coordinate returned by this module is in this frame.  The caller
(cabinet assembly code, CadQuery visualiser, etc.) is responsible for
transforming face-local coords into cabinet-global coords.

Dual-pull threshold
-------------------
``DUAL_PULL_THRESHOLD_MM`` (762 mm / 30″) is the face-width cutoff at which the
default placement switches from one centred pull to two pulls spaced at the
⅓ and ⅔ points of the face.  This follows the conventional cabinet-shop rule
of thumb: drawers wider than 30″ feel unbalanced opening on a single pull.
Callers can override by passing an explicit ``count`` to
:func:`pull_positions`.

Knobs are always placed singly — splitting a knob into a "dual knob" layout
is never the right answer; if the face is too wide for a single knob, choose
a pull instead.

Vertical placement
------------------
    "center"       — centre of face (default; matches kitchen-base convention)
    "upper_third"  — pull sits at ⅓ down from the top, i.e. z = 2/3 · height
                     (traditional tall-drawer placement: pulls within arm's
                     reach when drawers are stacked in a dresser)
    "lower_third"  — z = 1/3 · height; used on overhead/wall cabinets so
                     the pull is accessible without reaching the top
    "from_top"     — a FIXED distance down from the face's top edge
                     (``from_top_mm``, default ``STANDARD_FROM_TOP_MM``),
                     not a fraction of the height

The first three policies are all PROPORTIONAL: every one of them moves with
the face's height, so a stack of mixed-height fronts gets a different
distance-from-top on every drawer.  ``"from_top"`` is the only policy that
holds one number across a stack, which is what the shop convention for tall
drawers actually asks for — see the constants below.

End margin
----------
``END_MARGIN_MM`` (40 mm) is the minimum clearance between the outer edge of
the pull body and the edge of the face.  Faces with cc + 2·margin exceeding
the width will be flagged by :func:`pull_fits_face` so the caller can pick a
shorter pull or split to two pulls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from .hardware import MountStyle, PullSpec, PULLS


# ── Policy constants ─────────────────────────────────────────────────────────

DUAL_PULL_THRESHOLD_MM: float = 762.0
"""Face-width cutoff. Faces wider than this default to two pulls at ⅓/⅔."""

END_MARGIN_MM: float = 40.0
"""Minimum clearance from the pull's outer edge to the face edge."""

DUAL_PULL_MIN_GAP_MM: float = 20.0
"""Minimum clear gap between the two bodies of a dual-pull layout."""


# ── Vertical placement convention ────────────────────────────────────────────
#
# Unlike Blum's drawer-box deduction table, cabinet-hardware placement has no
# published manufacturer spec — it is shop convention, and the sources state
# it as guidance rather than as a tolerance.  The numbers below are the ones
# that recur across the mainstream placement guides (CliqStudios, Kitchen
# Cabinet Kings, Inspire Hardware, DK Hardware, Plank Hardware, 2026), kept
# here as named constants so the convention is stated ONCE and can be argued
# with, rather than appearing as a bare literal at a call site.
#
# The convention, in the order a builder applies it:
#
#   1. A drawer knob is centred horizontally and vertically.  This is the
#      default and needs no threshold.
#   2. Past a certain FACE HEIGHT, centring puts the knob too far down to
#      reach comfortably over the drawer below, and the guides switch to a
#      fixed distance measured DOWN FROM THE TOP EDGE.
#   3. Past a certain FACE WIDTH, one piece of hardware looks undersized and
#      the face takes two.
#
# What the sources do NOT agree on is exactly where (2) starts: "6 inches or
# less" is where centring is described as reliably right, and 10 inches is
# where it is described as definitely wrong.  Both are kept, because a single
# invented midpoint would be a number this codebase made up.

CENTER_COMFORTABLE_MAX_MM: float = 152.4
"""6″ — at or under this face height every source calls dead-centre right."""

CENTER_MAX_FACE_HEIGHT_MM: float = 254.0
"""10″ — above this, the guides say centring reaches too low; use ``from_top``.

Between :data:`CENTER_COMFORTABLE_MAX_MM` and this value the sources differ,
so nothing in this module treats that band as an error — it is reported as a
suggestion by :func:`recommend_vertical_policy` and nothing more.
"""

FROM_TOP_MIN_MM: float = 50.8
"""2″ — the low end of the published "down from the top" band."""

FROM_TOP_MAX_MM: float = 76.2
"""3″ — the high end of the published "down from the top" band."""

STANDARD_FROM_TOP_MM: float = 63.5
"""2½″ — the default for :data:`VerticalPolicy` ``"from_top"``.

The middle of the published 2–3″ band.  It is a DEFAULT, not a spec: the
band is what the sources actually support, and ``from_top_mm`` is a
parameter on every function that consumes it precisely so a build can sit
anywhere in that band (or outside it) deliberately.
"""

# NOTE — DUAL_PULL_THRESHOLD_MM (762 mm / 30″) above is this module's own
# long-standing cutoff and is deliberately NOT changed here.  The placement
# guides quote 24″ (609.6 mm) for "add a second knob", so the two disagree by
# 6″.  Changing the constant would move hardware counts on every existing
# design in the corpus, which is a decision for the build owner, not a
# drive-by fix inside a placement change.  The published figure is recorded
# so the disagreement is visible rather than lost:
PUBLISHED_DUAL_HARDWARE_WIDTH_MM: float = 609.6
"""24″ — the width at which the placement guides say use two knobs/pulls.

Documentation only.  :func:`recommend_pull_count` still uses
:data:`DUAL_PULL_THRESHOLD_MM`; see the note above that constant.
"""


VerticalPolicy = Literal["center", "upper_third", "lower_third", "from_top"]
"""Vertical placement options exposed to callers."""

HingeSide = Literal["left", "right"]
"""Which side of a door the hinge is mounted on.  The pull goes on the opposite (latch) side."""


# ── Return types ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PullPlacement:
    """One pull (or knob) placed on a face.

    ``center`` is the pull's geometric centre in face-local coordinates.
    ``hole_coords`` is the tuple of drill-hole centres (in face-local coords)
    the caller should use to bore mounting holes — one entry for knobs, two
    for surface/edge pulls, empty for flush pulls.
    ``pull_key`` is the catalog id of the chosen pull so BOM generators can
    trace each placement back to a SKU.
    """
    center: tuple[float, float]
    hole_coords: tuple[tuple[float, float], ...]
    pull_key: str


# ── Count selection ──────────────────────────────────────────────────────────


def recommend_pull_count(face_width_mm: float, pull: PullSpec) -> int:
    """Recommend how many pulls to place on a face of the given width.

    Rules:
      - Knobs    : always 1 (see module docstring).
      - Flush    : always 1 (a single routed recess per face).
      - Surface / edge:
          face_width ≤ DUAL_PULL_THRESHOLD_MM → 1
          face_width >  DUAL_PULL_THRESHOLD_MM → 2
    """
    if pull.mount_style in (MountStyle.KNOB, MountStyle.FLUSH):
        return 1
    if face_width_mm <= DUAL_PULL_THRESHOLD_MM:
        return 1
    return 2


# ── Fit check ────────────────────────────────────────────────────────────────


def pull_fits_face(
    face_width_mm: float,
    pull: PullSpec,
    count: int | None = None,
) -> bool:
    """Return True if the chosen pull physically fits the face.

    The guarantee is that for *any* placement we would generate, the pull's
    body stays at least ``END_MARGIN_MM`` away from the nearest face edge.

    For single-pull placements this is simply:
        face_width ≥ length_mm + 2 · END_MARGIN_MM

    For dual-pull placements at ⅓/⅔ spacing there are two independent
    constraints, and both must hold:

      1. Edge clearance — the rightmost pull's outer edge sits at
         ⅔ · face_width + length/2, which must be ≤ face_width − END_MARGIN.
         Rearranging: face_width ≥ 3 · (length/2 + END_MARGIN).
      2. No mutual overlap — the two pull centres are ⅓ · face_width apart,
         so the bodies clear each other by DUAL_PULL_MIN_GAP_MM only when
         ⅓ · face_width ≥ length + gap, i.e. face_width ≥ 3 · (length + gap).

    Constraint 2 is the binding one for any body longer than 2·END_MARGIN,
    and the earlier version omitted it — so a 316 mm pull on an 800 mm face
    passed the edge check while the two bodies overlapped at the centre.
    Both inequalities are now applied when count = 2.  (The dual-pull layout
    is the default only above DUAL_PULL_THRESHOLD_MM = 762 mm.)
    """
    if count is None:
        count = recommend_pull_count(face_width_mm, pull)

    if count <= 1:
        return face_width_mm >= pull.length_mm + 2 * END_MARGIN_MM

    # Dual-pull: require edge clearance AND mutual non-overlap.
    edge_ok    = face_width_mm >= 3.0 * (pull.length_mm / 2.0 + END_MARGIN_MM)
    overlap_ok = face_width_mm >= 3.0 * (pull.length_mm + DUAL_PULL_MIN_GAP_MM)
    return edge_ok and overlap_ok


# ── Placement math ───────────────────────────────────────────────────────────


def _vertical_z(
    face_height_mm: float,
    policy: VerticalPolicy,
    from_top_mm: Optional[float] = None,
) -> float:
    """Return the pull centre z-coordinate for a given vertical policy.

    ``from_top_mm`` applies only to ``policy="from_top"`` and defaults to
    :data:`STANDARD_FROM_TOP_MM`.  It is validated against the face it is
    being applied to rather than against the published band: a distance
    that lands on or past either edge is a hole in the wrong place (or off
    the part), which is an error, while a distance merely outside the 2–3″
    convention is a deliberate choice and passes silently.
    """
    if policy == "center":
        return face_height_mm / 2.0
    if policy == "upper_third":
        # One-third of the way down from the top → z = 2/3 · height
        return face_height_mm * 2.0 / 3.0
    if policy == "lower_third":
        return face_height_mm / 3.0
    if policy == "from_top":
        d = STANDARD_FROM_TOP_MM if from_top_mm is None else float(from_top_mm)
        if d <= 0:
            raise ValueError(
                f"from_top_mm must be > 0, got {d:g} — a hole at or above "
                "the top edge is not on the face."
            )
        if d >= face_height_mm:
            raise ValueError(
                f"from_top_mm={d:g} mm is not less than the face height "
                f"({face_height_mm:g} mm) — the hole would fall on or "
                "below the bottom edge. Centre this face instead, or "
                "reduce from_top_mm."
            )
        return face_height_mm - d
    raise ValueError(
        f"Unknown vertical policy {policy!r}. "
        f"Valid options: 'center', 'upper_third', 'lower_third', 'from_top'."
    )


def recommend_vertical_policy(face_height_mm: float) -> tuple[VerticalPolicy, str]:
    """Suggest a vertical policy for a face of this height, with the reason.

    Advisory only — nothing in this module applies it automatically, because
    which policy a build uses is a styling decision and the sources state it
    as guidance, not as a rule.  Returns ``(policy, reason)`` so a caller can
    print the reason next to the number it chose.
    """
    if face_height_mm <= CENTER_COMFORTABLE_MAX_MM:
        return "center", (
            f"face is {face_height_mm:g} mm — at or under "
            f"{CENTER_COMFORTABLE_MAX_MM:g} mm (6\"), where every placement "
            "guide calls dead-centre right"
        )
    if face_height_mm >= CENTER_MAX_FACE_HEIGHT_MM:
        return "from_top", (
            f"face is {face_height_mm:g} mm — at or over "
            f"{CENTER_MAX_FACE_HEIGHT_MM:g} mm (10\"), where centring puts "
            f"the hole {face_height_mm / 2.0:g} mm down from the top and "
            "the guides switch to a fixed distance from the top edge"
        )
    return "center", (
        f"face is {face_height_mm:g} mm — in the band between "
        f"{CENTER_COMFORTABLE_MAX_MM:g} mm (6\") and "
        f"{CENTER_MAX_FACE_HEIGHT_MM:g} mm (10\") where the sources differ; "
        "centring is the safe default but from_top is equally defensible"
    )


def door_pull_x_center(
    face_width_mm: float,
    pull: PullSpec,
    hinge_side: HingeSide,
    inset_mm: float = 50.0,
    vertical: bool = False,
) -> float:
    """Return the pull centre-x for a door face, offset from the latch edge.

    The latch edge is the side opposite the hinge.  ``inset_mm`` is the gap
    between the near end of the pull body and the latch edge (default 50 mm /
    2″, the cabinet-shop standard).

    ``vertical=True`` must match the orientation used when building the pull
    mesh — a vertically-oriented bar has a narrow horizontal footprint
    (bar_h ≈ min(proj × 0.7, 12 mm)) rather than the full ``length_mm``.

    Examples
    --------
    hinge_side="left",  vertical=False → cx = face_width - inset - length/2
    hinge_side="right", vertical=True  → cx = inset + bar_h/2
    """
    if vertical:
        proj = max(pull.projection_mm, 4.0)
        half = min(proj * 0.7, 12.0) / 2.0
    else:
        half = pull.length_mm / 2.0
    if hinge_side == "left":
        return face_width_mm - inset_mm - half
    return inset_mm + half


def door_leaf_pull_x(
    leaf_width_mm: float,
    pull: PullSpec,
    leaf: int,
    n_leaves: int,
    *,
    hinge_side: HingeSide = "left",
    inset_mm: float = 50.0,
) -> float:
    """Where a door leaf's pull centre sits across the leaf.

    THE one answer to "which x for a door", so every drill consumer asks the
    same question of the same function. A door pull is never centred — it
    sits ``inset_mm`` in from the LATCH edge (the one opposite the hinge),
    which is where a hand reaches. Combines the two facts that decide it:
    :func:`door_leaf_hinge_side` (which edge THIS leaf hinges on) and
    :func:`door_pull_is_vertical` (how the body is oriented, which sets how
    far the centre is from that near end).
    """
    hs = door_leaf_hinge_side(leaf, n_leaves, hinge_side)
    return door_pull_x_center(
        leaf_width_mm, pull, hs, inset_mm,
        vertical=door_pull_is_vertical(pull))


def door_pull_is_vertical(pull: PullSpec) -> bool:
    """Is this pull's body oriented VERTICALLY on a door leaf?

    A bar pull on a door runs up and down, so its horizontal footprint is
    the bar's small dimension; a knob has no long axis at all and its
    footprint is its own diameter either way. That is the whole content of
    ``door_pull_x_center``'s ``vertical`` flag, and it decides where the
    inset from the latch edge puts the hole.

    **The two existing callers each hard-code one answer and each is wrong
    for the other case** — ``cabinet.build_multi_bay_cabinet`` passes
    ``vertical=True`` unconditionally (right for its bars, ~10 mm off for a
    32 mm knob) and ``DoorConfig.pull_placements`` passes ``vertical=False``
    unconditionally (right for a knob, ~150 mm off for a 316 mm bar). Both
    predate this function and are deliberately NOT changed here: every door
    pull in the saved corpus is a bar, so correcting ``DoorConfig`` would
    move real placements on real projects, which is the build owner's call.
    The DRILL layer — the one whose numbers go into a show face — uses this
    instead, and therefore agrees with whichever of the two is right for the
    hardware in hand.
    """
    return not pull.is_knob


def door_leaf_hinge_side(leaf: int, n_leaves: int,
                         default: HingeSide = "left") -> HingeSide:
    """Which edge THIS leaf hinges on, so the pull goes on the other one.

    A pair hinges outward — left leaf on the left, right leaf on the right —
    so both pulls land on the meeting (latch) edges in the middle,
    regardless of the cabinet's ``door_hinge_side``, which only describes a
    single door. Written once here because the rule was previously inline in
    ``cabinet.build_multi_bay_cabinet`` only, and a second copy is how the
    render and the paper come to disagree about which side a pull is on.
    """
    if n_leaves == 2:
        return "left" if leaf == 0 else "right"
    return default


def _horizontal_centers(face_width_mm: float, count: int) -> list[float]:
    """Return x-coordinates of pull centres for the given count.

    1 pull  → at face centre
    2 pulls → at ⅓ and ⅔ of face width
    3+ pulls→ evenly distributed across the face at (i+1)/(n+1) · width
    """
    if count <= 0:
        raise ValueError(f"count must be ≥ 1, got {count}")
    if count == 1:
        return [face_width_mm / 2.0]
    if count == 2:
        return [face_width_mm / 3.0, face_width_mm * 2.0 / 3.0]
    step = face_width_mm / (count + 1)
    return [step * (i + 1) for i in range(count)]


def pull_positions(
    face_width_mm: float,
    face_height_mm: float,
    pull: PullSpec,
    pull_key: str,
    count: int = 0,
    vertical: VerticalPolicy = "center",
    x_override_mm: float | None = None,
    from_top_mm: float | None = None,
) -> list[PullPlacement]:
    """Return pull placements on a drawer face or door.

    Parameters
    ----------
    face_width_mm, face_height_mm :
        Dimensions of the visible face the pull mounts on.
    pull :
        The selected PullSpec (from :func:`hardware.get_pull`).
    pull_key :
        The catalog id — carried through into each PullPlacement for BOM.
    count :
        Number of pulls.  ``0`` (the default) defers to
        :func:`recommend_pull_count`.  Knobs ignore ``count`` above 1
        (we never split a knob into a dual layout).  Ignored when
        ``x_override_mm`` is supplied.
    vertical :
        Vertical placement — ``"center"`` (default), ``"upper_third"``,
        ``"lower_third"``, or ``"from_top"``.  See the module docstring.
    from_top_mm :
        Distance down from the face's top edge, used only when
        ``vertical="from_top"``.  ``None`` (the default) means
        :data:`STANDARD_FROM_TOP_MM`.
    x_override_mm :
        When provided, bypasses ``_horizontal_centers`` and places exactly
        one pull with its centre at this x-coordinate.  Use
        :func:`door_pull_x_center` to compute the correct value for
        latch-side door placement.

    Returns
    -------
    list[PullPlacement]
        One entry per placement, each with the pull's centre and the set of
        drill-hole coordinates for the chosen mount style.
    """
    if face_width_mm <= 0 or face_height_mm <= 0:
        raise ValueError(
            f"Face dimensions must be positive, got "
            f"{face_width_mm}×{face_height_mm} mm"
        )

    z = _vertical_z(face_height_mm, vertical, from_top_mm)

    if x_override_mm is not None:
        centres_x = [x_override_mm]
    else:
        if count <= 0:
            count = recommend_pull_count(face_width_mm, pull)
        # Knobs never split — coerce to 1 and let the caller choose a longer pull
        # if they need more gripping area.
        if pull.mount_style is MountStyle.KNOB and count > 1:
            count = 1
        centres_x = _horizontal_centers(face_width_mm, count)

    placements: list[PullPlacement] = []
    for cx in centres_x:
        hole_coords = tuple(
            (cx + dx, z) for dx in pull.hole_offsets_from_center
        )
        placements.append(PullPlacement(
            center=(cx, z),
            hole_coords=hole_coords,
            pull_key=pull_key,
        ))
    return placements


# ── Drill plan (installation) ────────────────────────────────────────────────
#
# `pull_positions` answers "where does the pull sit"; a drill plan answers
# "where do I put the bit". They are not the same document, and the
# difference is entirely DATUM: a placement is a bare (x, z) in a frame the
# module docstring defines, while a hole has to name the edge it is measured
# from, the side of the panel it is measured on, and whether the panel it is
# measured against is the finished piece or a core that still has banding to
# come. A number without those three is the shape of defect this codebase has
# repeatedly shipped, so the drill layer states all three and never re-derives
# a coordinate — it wraps `pull_positions` and adds the datum.

FACE_DRILL_DATUM: str = (
    "Face-local, measured on the FINISHED face lying show-side UP, oriented "
    "as it will hang: x from the LEFT edge, z from the BOTTOM edge. Each "
    "hole is also given from the opposite edge so either end can be the "
    "reference. Drilling from the BACK mirrors x — measure from the right "
    "edge instead, or the layout comes out reversed on an off-centre hole."
)


@dataclass(frozen=True)
class DrillHole:
    """One hole to bore, stated from every edge of the face.

    Both x datums and both z datums are carried because a bench measurement
    is taken from whichever edge is nearest or squarest, and a document that
    offers only one forces the reader to do the subtraction that a mis-typed
    face height turns into a hole in the wrong place.
    """
    x_from_left_mm: float
    x_from_right_mm: float
    z_from_bottom_mm: float
    z_from_top_mm: float
    diameter_mm: float


@dataclass(frozen=True)
class FaceDrillPlan:
    """Every hole for one physical face, with the reasoning that placed them."""
    label: str
    face_width_mm: float
    face_height_mm: float
    face_thickness_mm: float
    pull_key: str
    pull_name: str
    mount_style: str
    hardware_count: int
    vertical_policy: str
    vertical_basis: str
    from_top_mm: Optional[float]
    holes: tuple[DrillHole, ...]
    screw: Optional["object"]          # hardware.PullScrewPlan | None
    fits: bool
    suggested_policy: str
    suggestion_reason: str
    notes: tuple[str, ...] = ()

    @property
    def is_centered(self) -> bool:
        """True when every hole sits on the face's vertical mid-line.

        The property that makes a centred layout self-correcting at the
        bench: half of the height measured off the piece in hand is the
        same number from either edge, so it absorbs whatever the saw and
        the trim actually produced.
        """
        return all(
            abs(h.z_from_bottom_mm - h.z_from_top_mm) < 1e-6 for h in self.holes
        )


def drill_plan_for_face(
    face_width_mm: float,
    face_height_mm: float,
    pull: PullSpec,
    pull_key: str,
    *,
    label: str = "face",
    face_thickness_mm: float = 18.0,
    backer_thickness_mm: float = 0.0,
    count: int = 0,
    vertical: VerticalPolicy = "center",
    from_top_mm: Optional[float] = None,
    x_override_mm: Optional[float] = None,
    edge_band_mode: str = "none",
    edge_band_thickness_mm: float = 0.0,
) -> FaceDrillPlan:
    """Build the boring plan for one face.

    Delegates the geometry to :func:`pull_positions` — this function adds
    the datum, the screw, the fit verdict and the bench notes, and derives
    no coordinate of its own.

    ``backer_thickness_mm`` is the drawer box's sub-front behind an applied
    false front; it changes only the screw length, never a hole position.

    ``edge_band_mode`` / ``edge_band_thickness_mm`` exist so the plan can say
    whether the dimensions it was handed are the finished face or a core that
    still has banding to be glued on. Under ``hardwood`` banding the cutlist
    hands out CORES, and a hole centred on a core is off-centre on the
    finished part by half the band thickness per un-matched edge — so the
    plan says so rather than printing a number whose basis is ambiguous.
    """
    from .hardware import pull_screw_plan

    if count <= 0:
        count = recommend_pull_count(face_width_mm, pull)
    if pull.mount_style is MountStyle.KNOB and count > 1:
        count = 1
    if x_override_mm is not None:
        # pull_positions ignores `count` entirely under an override and
        # places exactly one. Judging the fit against 2 put a wide door
        # leaf through the dual-pull non-overlap rule and reported a
        # single latch-side pull as not fitting.
        count = 1

    placements = pull_positions(
        face_width_mm, face_height_mm, pull, pull_key,
        count=count, vertical=vertical, from_top_mm=from_top_mm,
        x_override_mm=x_override_mm,
    )

    dia = pull.bore_diameter
    holes = tuple(
        DrillHole(
            x_from_left_mm=hx,
            x_from_right_mm=face_width_mm - hx,
            z_from_bottom_mm=hz,
            z_from_top_mm=face_height_mm - hz,
            diameter_mm=dia,
        )
        for p in placements for (hx, hz) in p.hole_coords
    )

    if vertical == "center":
        basis = (
            f"centred — half of the {face_height_mm:g} mm face height. "
            "Measure the piece in your hand and halve THAT: from either "
            "edge it is the same number, so it absorbs the saw and any trim."
        )
    elif vertical == "from_top":
        d = STANDARD_FROM_TOP_MM if from_top_mm is None else float(from_top_mm)
        basis = (
            f"{d:g} mm down from the top edge — one number for every face "
            "in the stack, measured from the top edge only."
        )
    elif vertical == "upper_third":
        basis = (
            f"upper third — a PROPORTION of this face "
            f"({face_height_mm * 2.0 / 3.0:g} mm up, i.e. "
            f"{face_height_mm / 3.0:g} mm down from the top). Changes with "
            "every face height in the stack."
        )
    else:
        basis = (
            f"lower third — a PROPORTION of this face "
            f"({face_height_mm / 3.0:g} mm up). Changes with every face "
            "height in the stack."
        )

    suggested, reason = recommend_vertical_policy(face_height_mm)

    notes: list[str] = []
    if edge_band_mode == "hardwood" and edge_band_thickness_mm > 0:
        notes.append(
            f"Hardwood banding ({edge_band_thickness_mm:g} mm): these numbers "
            "are the FINISHED face. Band and flush-trim first, then measure "
            "and drill — a hole laid out on the bare core lands "
            f"{edge_band_thickness_mm / 2.0:g} mm off centre once both edges "
            "are banded."
        )
    elif edge_band_mode == "hot_melt" and edge_band_thickness_mm > 0:
        notes.append(
            f"Hot-melt banding ({edge_band_thickness_mm:g} mm) is applied "
            "AFTER cutting and grows the face on every banded edge — band "
            "first, then measure and drill."
        )

    if backer_thickness_mm > 0:
        notes.append(
            f"The screw crosses the {face_thickness_mm:g} mm face AND the "
            f"{backer_thickness_mm:g} mm drawer-box front behind it. Fit the "
            "front to the box first, clamp it in its final position, then "
            "bore through both in one pass from the show face with a "
            "backer inside the box — one operation, no transfer error, no "
            "tear-out where it shows."
        )

    return FaceDrillPlan(
        label=label,
        face_width_mm=face_width_mm,
        face_height_mm=face_height_mm,
        face_thickness_mm=face_thickness_mm,
        pull_key=pull_key,
        pull_name=pull.name,
        mount_style=pull.mount_style.value,
        hardware_count=len(placements),
        vertical_policy=vertical,
        vertical_basis=basis,
        from_top_mm=(
            (STANDARD_FROM_TOP_MM if from_top_mm is None else float(from_top_mm))
            if vertical == "from_top" else None
        ),
        holes=holes,
        screw=pull_screw_plan(pull, face_thickness_mm, backer_thickness_mm),
        fits=pull_fits_face(face_width_mm, pull, count=count),
        suggested_policy=suggested,
        suggestion_reason=reason,
        notes=tuple(notes),
    )


# ── Selection helpers ────────────────────────────────────────────────────────


def compatible_pulls(
    face_width_mm: float,
    *,
    style: Optional[str] = None,
    finish: Optional[str] = None,
    mount_style: Optional[MountStyle] = None,
    brand: Optional[str] = None,
    catalog: Optional[dict[str, PullSpec]] = None,
) -> list[tuple[str, PullSpec]]:
    """Filter the pulls catalog to items that fit the face and match criteria.

    A pull is considered compatible when:
      - it passes :func:`pull_fits_face` for a single-pull layout, AND
      - all supplied filter arguments match (case-sensitive equality).

    ``catalog`` defaults to the global :data:`hardware.PULLS`.  Pass a custom
    dict to search a subset or a test fixture.

    Returns
    -------
    list of ``(key, PullSpec)`` tuples in catalog iteration order.
    """
    source = catalog if catalog is not None else PULLS
    matches: list[tuple[str, PullSpec]] = []
    for key, pull in source.items():
        if not pull_fits_face(face_width_mm, pull, count=1):
            continue
        if style is not None and pull.style != style:
            continue
        if finish is not None and pull.finish != finish:
            continue
        if mount_style is not None and pull.mount_style is not mount_style:
            continue
        if brand is not None and pull.brand != brand:
            continue
        matches.append((key, pull))
    return matches
