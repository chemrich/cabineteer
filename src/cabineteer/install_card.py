"""Hardware installation card — where to bore for pulls and knobs.

A third bench document, beside the cutlist ("what stock to buy and how to
break it down") and the bench card ("re-cut these faces from these boards").
This one answers the only question left once the faces exist: **where does
the bit go, measured from which edge.**

Why it is its own document
--------------------------
A drilled coordinate is the least forgiving number this codebase produces.
A panel cut 1 mm small is a reveal; a hole 1 mm out is a hole 1 mm out, in
the show face, permanently. And unlike a cut dimension, a hole has no
self-evident datum: "z = 98.4" is meaningless without *from which edge, on
which side of the panel, on the finished part or the core*. Those three
facts are carried on every row here, and the geometry itself is delegated
entirely to :func:`pulls.drill_plan_for_face`, which delegates in turn to
:func:`pulls.pull_positions` — this module derives no coordinate of its own.

What is checked before anything is printed — and what is NOT
------------------------------------------------------------
Every hole position is a function of its face's height, so a wrong
top/bottom-style or face-gap assumption puts every hole in the wrong place
while looking perfectly plausible.

Two mechanisms, and it matters which does what:

* :func:`cabinet.assert_face_heights_close` runs unconditionally for every
  bay before a row is built. **Be honest about its reach here.** In
  ``bench_card`` it is load-bearing because the claims fed to it are
  HAND-TYPED (``face_height_overrides``) and can genuinely disagree with the
  live stack. Here every claim is derived from the same ``face_layout`` call
  a few lines above, so for height it is close to a tautology — what it
  really catches is a row-count or bay-index mismatch. It is kept for that,
  and because a future caller that does supply independent heights gets the
  check for free. **It cannot tell you the style you asked for is the style
  the cabinet was actually built to** — nothing in software can.

* What CAN be checked is whether the styles used differ from the ones the
  saved project records, which is exactly the condition under which this
  card describes a cabinet nobody wrote down. That is
  :func:`_style_drift_warnings`, and it warns loudly rather than raising,
  because overriding is a legitimate thing to do — a build's paperwork is
  often behind its bench decisions.

* :func:`_assert_holes_on_their_faces` is a runtime post-condition in the
  spirit of ``cutlist._assert_placements_valid``: it re-checks each hole
  against the face it was computed for, referencing no other document. A
  hole that lands off its panel, or too close to an edge to have meat
  around it, raises rather than printing. This one is not a tautology — it
  measures the output, not the input.

Pure Python: this module never touches the filesystem. ``pdf_bytes`` is
returned in memory; the MCP tool handler in ``server.py`` is the only place
that writes to disk.
"""

from dataclasses import dataclass
from datetime import date
from typing import Optional

from .cabinet import (
    CabinetConfig,
    DEFAULT_HEIGHT_TOLERANCE_MM,
    FaceHeightClaim,
    assert_face_heights_close,
    bays_from_config,
    face_layout,
    face_row_bands,
    resolve_face_styles,
)
from .cutlist import (
    _REPORTLAB_AVAILABLE,
    _inch_frac,
    _paper_size,
)
from .hardware import get_pull
from .pulls import (
    FACE_DRILL_DATUM,
    FaceDrillPlan,
    STANDARD_FROM_TOP_MM,
    door_leaf_pull_x,
    drill_plan_for_face,
)

if _REPORTLAB_AVAILABLE:  # same install, so this always succeeds when the base does
    from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
    from .cutlist import (
        _getSampleStyleSheet, _HexColor, _Paragraph, _ParagraphStyle,
        _rl_mm, _SimpleDocTemplate, _Spacer, _Table, _TableStyle,
    )


#: Least material between a bore's edge and the edge of the face. A 3/16"
#: hole 2 mm from an edge is a blow-out waiting to happen on ply, and on an
#: 18 mm face it also means the pull body is hanging off the panel.
MIN_HOLE_EDGE_MARGIN_MM: float = 6.0


@dataclass(frozen=True)
class EffectiveAssumptions:
    """The values a row was actually computed under, after resolution.

    Carried on the ROW rather than recovered from the call's arguments,
    because those arguments are mostly ``None`` — "use the cabinet's own" —
    and a page that prints ``face_gap=None`` has told the reader nothing.
    These are the resolved numbers, taken from the same helper
    ``face_layout`` resolves with.
    """
    face_gap_mm: float
    face_top_style: str
    face_bottom_style: str
    box_front_thickness_mm: float
    edge_band_mode: str


@dataclass(frozen=True)
class FaceInstallRow:
    """One physical face and the holes to bore in it."""
    cabinet: str
    bay: int
    slot: int
    leaf: int
    #: The face's position in CABINET coordinates, straight off its
    #: FacePanel — x from the carcass's left edge, z from its underside.
    #: Kept because an elevation drawn from row ORDER alone stacks a second
    #: column on top of the first and draws a door pair's two leaves one
    #: above the other: the picture stops being the cabinet.
    x_mm: float
    z_mm: float
    plan: FaceDrillPlan
    effective: EffectiveAssumptions

    @property
    def key(self) -> tuple:
        """Identity used to collapse identical cabinets into one ×N block."""
        return (
            self.bay, self.slot, self.leaf,
            round(self.plan.face_width_mm, 4),
            round(self.plan.face_height_mm, 4),
            self.plan.pull_key,
            tuple((round(h.x_from_left_mm, 4), round(h.z_from_bottom_mm, 4))
                  for h in self.plan.holes),
            # The screw is part of the instruction, not decoration: two
            # cabinets with identical fronts over 12 mm and 21 mm boxes need
            # different lengths and must NOT collapse into one "identical"
            # block that prints only the first one's.
            self.plan.screw,
        )


@dataclass(frozen=True)
class InstallCardResult:
    rows: tuple[FaceInstallRow, ...]
    cabinet_groups: tuple[tuple[tuple[str, ...], tuple[FaceInstallRow, ...]], ...]
    warnings: tuple[str, ...]
    pdf_bytes: bytes


def _assert_holes_on_their_faces(rows: "list[FaceInstallRow]") -> None:
    """Post-condition: every hole is on its own face, with meat around it.

    References no other document — it re-measures each hole against the face
    rectangle it was computed for. This is what makes the card's numbers
    trustworthy independently of whether the face heights came from the
    right style assumption: even a card that somehow got past the closure
    check cannot print a hole hanging off a panel.

    Raises ``ValueError`` naming the first bad hole.
    """
    for r in rows:
        p = r.plan
        for i, h in enumerate(p.holes):
            m = h.diameter_mm / 2.0 + MIN_HOLE_EDGE_MARGIN_MM
            for value, limit, edge in (
                (h.x_from_left_mm,   p.face_width_mm,  "left"),
                (h.x_from_right_mm,  p.face_width_mm,  "right"),
                (h.z_from_bottom_mm, p.face_height_mm, "bottom"),
                (h.z_from_top_mm,    p.face_height_mm, "top"),
            ):
                if value < m:
                    raise ValueError(
                        f"{r.cabinet} {p.label}: hole {i + 1} sits "
                        f"{value:.2f} mm from the {edge} edge of a "
                        f"{p.face_width_mm:g} x {p.face_height_mm:g} mm face — "
                        f"less than {m:.2f} mm (bore radius "
                        f"{h.diameter_mm / 2.0:.2f} + "
                        f"{MIN_HOLE_EDGE_MARGIN_MM:g} mm margin). Either the "
                        "face is too small for this hardware or the vertical "
                        "policy does not suit it."
                    )
                if value > limit:
                    raise ValueError(
                        f"{r.cabinet} {p.label}: hole {i + 1} is "
                        f"{value:.2f} mm from the {edge} edge but the face is "
                        f"only {limit:g} mm across that axis — the hole is "
                        "off the part."
                    )


def plan_install(
    project,
    cabinet_names: list,
    *,
    drawer_pull: Optional[str] = None,
    door_pull: Optional[str] = None,
    vertical: str = "center",
    from_top_mm: Optional[float] = None,
    face_kinds: tuple = ("drawer_face", "door"),
    face_gap: Optional[float] = None,
    furniture_top: Optional[bool] = None,
    face_top_style: Optional[str] = None,
    face_bottom_style: Optional[str] = None,
    face_bottom_overhang: Optional[float] = None,
    face_top_overhang: Optional[float] = None,
    closure_tolerance_mm: float = DEFAULT_HEIGHT_TOLERANCE_MM,
) -> tuple[list[FaceInstallRow], list[str]]:
    """Build the drill rows for the named cabinets. Pure — no rendering.

    ``drawer_pull`` / ``door_pull`` override the cabinets' own configured
    pull keys WITHOUT modifying the saved project, which is the whole point
    of having them: trying a knob against a build whose stored config still
    says bar pull must not require editing the project's paperwork first.

    Raises ``ValueError`` before returning anything on an unknown cabinet
    name, an unknown pull key, a face-height claim that does not close into
    the live stack, or a hole that does not sit on its face.
    """
    repeated = sorted({c for c in cabinet_names if cabinet_names.count(c) > 1})
    if repeated:
        raise ValueError(f"cabinet_names lists {repeated} more than once.")

    resolved_pairs = project.resolved()
    counts: dict[str, int] = {}
    for n, _c in resolved_pairs:
        counts[n] = counts.get(n, 0) + 1
    dupes = sorted({c for c in cabinet_names if counts.get(c, 0) > 1})
    if dupes:
        raise ValueError(
            f"Project {project.name!r} has more than one cabinet named "
            f"{dupes} — dict(project.resolved()) keeps only the LAST, so this "
            "card would draw the wrong cabinet's geometry. Rename first.")
    resolved = dict(resolved_pairs)
    unknown = [c for c in cabinet_names if c not in resolved]
    if unknown:
        raise ValueError(
            f"Unknown cabinet name(s) {unknown} — project has "
            f"{sorted(resolved)}.")

    layout_kw = dict(
        face_gap=face_gap, furniture_top=furniture_top,
        face_top_style=face_top_style, face_bottom_style=face_bottom_style,
        face_bottom_overhang=face_bottom_overhang,
        face_top_overhang=face_top_overhang,
    )

    rows: list[FaceInstallRow] = []
    warnings: list[str] = []

    for cname in cabinet_names:
        cfg: CabinetConfig = resolved[cname]
        bays = bays_from_config(cfg)
        panels = face_layout(bays, **layout_kw)
        faces = [p for p in panels if p.kind in face_kinds]

        leaf_counts: dict = {}
        for q in faces:
            if q.kind == "door":
                leaf_counts[(q.bay, q.slot)] = (
                    leaf_counts.get((q.bay, q.slot), 0) + 1)

        _top_style, _bottom_style = resolve_face_styles(
            bays[0], furniture_top=furniture_top,
            face_top_style=face_top_style, face_bottom_style=face_bottom_style)
        effective = EffectiveAssumptions(
            face_gap_mm=(face_gap if face_gap is not None else cfg.face_gap_mm),
            face_top_style=_top_style,
            face_bottom_style=_bottom_style,
            box_front_thickness_mm=float(cfg.drawer_box_thickness),
            edge_band_mode=cfg.edge_band_mode,
        )

        # Catches a row-count / bay-index mismatch, and gives a future
        # caller supplying independent heights the check for free. It is
        # NOT a style check — see the module docstring; the claims here are
        # derived from the same face_layout call above, so on height it is
        # close to a tautology and must not be advertised as more.
        for bay_idx in range(len(bays)):
            bay_faces = [p for p in faces if p.bay == bay_idx]
            if not bay_faces:
                continue
            bands = face_row_bands(bay_faces)
            claims = [
                FaceHeightClaim(part_name=f"{cname} bay{bay_idx} row {i}",
                                height_mm=hi - lo)
                for i, (lo, hi) in enumerate(bands)
            ]
            assert_face_heights_close(
                bays, claims, bay_index=bay_idx,
                tolerance_mm=closure_tolerance_mm,
                face_kinds=face_kinds, **layout_kw,
            )

        warnings.extend(
            _style_drift_warnings(cname, cfg, effective, face_gap))

        for p in sorted(faces, key=lambda q: (q.bay, q.z, q.leaf)):
            key = (drawer_pull if p.kind == "drawer_face" else door_pull)
            if key is None:
                key = (cfg.drawer_pull if p.kind == "drawer_face"
                       else cfg.door_pull)
            if not key:
                warnings.append(
                    f"{cname} bay{p.bay} slot{p.slot}: no pull selected for "
                    f"this {p.kind.replace('_', ' ')} — nothing to bore. Set "
                    "drawer_pull/door_pull, or a pull_preset on the project.")
                continue
            pull = get_pull(key)     # raises with the catalogue on a bad key

            label = _face_label(p)
            # A door pull does NOT go on the leaf's centre line — it sits an
            # inset in from the LATCH edge, the edge opposite the hinge,
            # which is where a hand actually reaches. Only drawer faces are
            # horizontally centred. The hinge-side rule is shared with the
            # 3D builder (pulls.door_leaf_hinge_side) so the card places the
            # hole on the edge the render draws it on.
            x_override = None
            if p.kind == "door":
                # Per-OPENING hinge_side wins over the cabinet default —
                # door.doors_from_cabinet_config honours it, and reading
                # only the cabinet field mirrors a right-hung door's hole
                # onto its hinge edge.
                x_override = door_leaf_pull_x(
                    p.width, pull, p.leaf,
                    leaf_counts.get((p.bay, p.slot), 1),
                    hinge_side=(_opening_hinge_side(bays, p)
                                or cfg.door_hinge_side),
                    inset_mm=cfg.door_pull_inset_mm)
            plan = drill_plan_for_face(
                p.width, p.height, pull, key,
                label=label,
                face_thickness_mm=p.thickness,
                backer_thickness_mm=(cfg.drawer_box_thickness
                                     if p.kind == "drawer_face" else 0.0),
                vertical=vertical,
                from_top_mm=from_top_mm,
                x_override_mm=x_override,
                edge_band_mode=cfg.edge_band_mode,
                edge_band_thickness_mm=cfg.edge_band_thickness_mm,
            )
            if not plan.fits:
                warnings.append(
                    f"{cname} {label}: '{key}' does not fit this "
                    f"{p.width:g} mm face — see evaluate_cabinet.")
            if plan.screw is not None and not plan.screw.fits:
                warnings.append(f"{cname} {label}: {plan.screw.notes[0]}")
            rows.append(FaceInstallRow(
                cabinet=cname, bay=p.bay, slot=p.slot, leaf=p.leaf,
                x_mm=p.x, z_mm=p.z, plan=plan, effective=effective))

    _assert_holes_on_their_faces(rows)
    return rows, warnings


def _style_drift_warnings(cname, cfg, effective, face_gap_arg) -> list:
    """Warn when this card was drawn to styles the project does not record.

    The real hazard for this document is not arithmetic — it is a card drawn
    under ``face_top_style="flush"`` for a cabinet whose saved config still
    says ``plain``, because then the numbers describe a cabinet nobody wrote
    down and the next person to regenerate gets different holes. No check can
    know which one the physical carcass matches, so this reports the
    divergence and names both sides instead of guessing.

    A warning, never a raise: overriding is legitimate and a live build's
    paperwork is routinely behind its bench decisions.
    """
    out: list = []
    if effective.face_top_style != cfg.face_top_style:
        out.append(
            f"{cname}: drawn with face_top_style="
            f"{effective.face_top_style!r}, but the saved project says "
            f"{cfg.face_top_style!r}. The heights on this card are the "
            f"{effective.face_top_style!r} ones. If that is what was built, "
            "stamp it on the project so the next regeneration agrees.")
    if effective.face_bottom_style != cfg.face_bottom_style:
        out.append(
            f"{cname}: drawn with face_bottom_style="
            f"{effective.face_bottom_style!r}, but the saved project says "
            f"{cfg.face_bottom_style!r}. Same caution.")
    if face_gap_arg is not None and face_gap_arg != cfg.face_gap_mm:
        out.append(
            f"{cname}: drawn with a {face_gap_arg:g} mm face gap, but the "
            f"saved project says {cfg.face_gap_mm:g} mm.")
    return out


def _opening_hinge_side(bays, panel):
    """This panel's own opening's ``hinge_side``, or None if it sets none."""
    try:
        op = bays[panel.bay].openings[panel.slot]
    except (IndexError, AttributeError):
        return None
    return getattr(op, "hinge_side", None)


def _face_label(panel) -> str:
    """Human label for one face, e.g. "drawer 2" or "door (left leaf)"."""
    bay = f"col {panel.bay + 1} " if panel.bay > 0 else ""
    if panel.kind == "door":
        leaf = f" ({'left' if panel.leaf == 0 else 'right'} leaf)"
        return f"{bay}door {panel.slot + 1}{leaf}"
    return f"{bay}drawer {panel.slot + 1}"


def _group_identical(rows: "list[FaceInstallRow]") -> list:
    """Collapse cabinets whose entire row set is identical into one block.

    Two towers of the same design produce the same holes; printing both is
    two chances to read the wrong column at the bench. Grouping is on the
    FULL row set, not per row, so cabinets that differ anywhere stay apart.
    """
    by_cab: dict[str, list[FaceInstallRow]] = {}
    for r in rows:
        by_cab.setdefault(r.cabinet, []).append(r)
    groups: list = []
    for cname, crows in by_cab.items():
        sig = tuple(r.key for r in crows)
        for g in groups:
            if g[0] == sig:
                g[1].append(cname)
                break
        else:
            groups.append([sig, [cname], crows])
    return [(tuple(names), tuple(crows)) for _sig, names, crows in groups]


def generate_install_card(
    project,
    cabinet_names: list,
    *,
    paper: str = "letter",
    title: str = "Hardware Installation",
    **kw,
) -> InstallCardResult:
    """Plan the boring for the named cabinets and render the bench PDF."""
    rows, warnings = plan_install(project, cabinet_names, **kw)
    groups = _group_identical(rows)
    pdf = _render_install_card_pdf(
        project_name=project.name, cabinet_names=list(cabinet_names),
        groups=groups, warnings=warnings, paper=paper, title=title,
        vertical=kw.get("vertical", "center"),
        from_top_mm=kw.get("from_top_mm"),
    )
    return InstallCardResult(
        rows=tuple(rows), cabinet_groups=tuple(groups),
        warnings=tuple(warnings), pdf_bytes=pdf)


# ── Rendering ────────────────────────────────────────────────────────────────


def _elevation_drawing(rows: "tuple[FaceInstallRow, ...]",
                       content_width: float,
                       max_height: float) -> "Drawing":
    """Front elevation of one cabinet's faces with every hole marked.

    Deliberately drawn from the ROWS, not from the cabinet config: the
    picture and the table are then two views of one list, and a hole cannot
    appear in one and not the other. Scaled to fit both axes, like
    ``bench_card._donor_piece_drawing``.
    """
    # Every face is drawn at its OWN place in the cabinet, from the x/z the
    # FacePanel gave it. Laying rows out on a cumulative axis instead put a
    # second column above the first and a door pair's leaves one above the
    # other — a picture that is not the cabinet the reader is standing at.
    span_w = max(r.x_mm + r.plan.face_width_mm for r in rows)
    span_h = max(r.z_mm + r.plan.face_height_mm for r in rows)

    scale = min(content_width / span_w, max_height / span_h)
    d = Drawing(span_w * scale, span_h * scale)

    for r in rows:
        p = r.plan
        x0, y0 = r.x_mm * scale, r.z_mm * scale
        w, h = p.face_width_mm * scale, p.face_height_mm * scale
        d.add(Rect(x0, y0, w, h,
                   fillColor=_HexColor("#EFE7CF"),
                   strokeColor=_HexColor("#8a8a8a")))
        # Label in the face's top-left corner, NOT its middle: the middle is
        # where a centred hole's horizontal cross-hair runs, and the dashed
        # line struck straight through the text.
        d.add(String(x0 + 4, y0 + h - 10,
                     p.label, fontSize=7, fillColor=_HexColor("#444444")))
        for hole in p.holes:
            hx = x0 + hole.x_from_left_mm * scale
            hy = y0 + hole.z_from_bottom_mm * scale
            # Cross-hairs run to THIS face's own edges — the two datums the
            # table quotes — not to the cabinet's.
            d.add(Line(x0, hy, hx, hy, strokeColor=_HexColor("#c0392b"),
                       strokeDashArray=[2, 2]))
            d.add(Line(hx, y0, hx, hy,
                       strokeColor=_HexColor("#c0392b"), strokeDashArray=[2, 2]))
            d.add(Circle(hx, hy, max(1.6, hole.diameter_mm * scale / 2.0),
                         fillColor=_HexColor("#c0392b"),
                         strokeColor=_HexColor("#7b241c")))
            d.add(String(hx + 4, hy + 3,
                         f"{hole.z_from_bottom_mm:g} up / "
                         f"{hole.z_from_top_mm:g} down",
                         fontSize=6, fillColor=_HexColor("#7b241c")))
    return d


def _assumptions_text(eff: "EffectiveAssumptions") -> str:
    """One sentence naming the RESOLVED values a block was drawn under."""
    return (
        f"Face heights computed with face_top_style={eff.face_top_style!r}, "
        f"face_bottom_style={eff.face_bottom_style!r}, face gap "
        f"{eff.face_gap_mm:g} mm, over a {eff.box_front_thickness_mm:g} mm "
        "drawer box front. Each height came from cabinet.face_layout under "
        "exactly these assumptions and each hole was re-checked against its "
        "own face before this page was written."
    )


def _dedupe_notes(rows: "tuple[FaceInstallRow, ...]") -> dict:
    """Map each distinct note text to the face labels that carry it.

    Insertion-ordered, so a group's notes print in the order the first face
    raised them rather than alphabetically.
    """
    out: dict = {}
    for r in rows:
        for n in r.plan.notes:
            out.setdefault(n, []).append(r.plan.label)
    return out


def _distinct_screws(rows: "tuple[FaceInstallRow, ...]") -> list:
    """Group a block's rows by the screw they need, in first-seen order.

    A drawer face is backed by the drawer box front and a door leaf is not,
    so a group holding both needs TWO screw lengths. Taking ``rows[0]`` and
    speaking for the whole block would have handed the door leaves the
    drawer's screw.
    """
    out: list = []
    for r in rows:
        s = r.plan.screw
        if s is None:
            continue
        for entry in out:
            if entry[0] == s:
                entry[1].append(r.plan.label)
                break
        else:
            out.append([s, [r.plan.label]])
    return [(s, labels) for s, labels in out]


def _render_install_card_pdf(
    *, project_name: str, cabinet_names: list, groups, warnings: list,
    paper: str, title: str, vertical: str, from_top_mm,
) -> bytes:
    if not _REPORTLAB_AVAILABLE:
        raise ImportError(
            "reportlab is required for PDF export. "
            "Install with: uv pip install reportlab")
    import io
    from xml.sax.saxutils import escape as _esc

    PAGE = _paper_size(paper)
    MARGIN = 14 * _rl_mm
    CW = PAGE[0] - 2 * MARGIN

    styles = _getSampleStyleSheet()
    title_sty = _ParagraphStyle("ict", parent=styles["Title"], fontSize=18,
                                leading=22, spaceAfter=2 * _rl_mm)
    h2 = _ParagraphStyle("ich2", parent=styles["Heading2"], fontSize=12.5,
                         leading=15, spaceBefore=4 * _rl_mm,
                         spaceAfter=1.5 * _rl_mm)
    norm = _ParagraphStyle("icn", parent=styles["Normal"], fontSize=10,
                           leading=13, spaceAfter=1 * _rl_mm)
    small = _ParagraphStyle("ics", parent=styles["Normal"], fontSize=9,
                            leading=12, textColor=_HexColor("#555555"),
                            spaceAfter=1 * _rl_mm)
    warn = _ParagraphStyle("icw", parent=styles["Normal"], fontSize=9.5,
                           leading=12.5, textColor=_HexColor("#8a2b18"),
                           spaceAfter=1 * _rl_mm)

    story = [_Paragraph(f"{_esc(project_name)} — {_esc(title)}", title_sty)]
    story.append(_Paragraph(_esc(
        f"Cabinets: {', '.join(cabinet_names)} · generated "
        f"{date.today().isoformat()} · vertical policy: {vertical}"
        + (f" ({from_top_mm if from_top_mm is not None else STANDARD_FROM_TOP_MM:g} mm "
           "from the top edge)" if vertical == "from_top" else "")), norm))
    # The RESOLVED assumptions, off the rows themselves — not the call's
    # arguments, which are mostly None meaning "the cabinet's own" and would
    # print as None here, telling the reader nothing about what was drawn.
    # Printed globally ONLY when every block agrees; otherwise each block
    # states its own, because EffectiveAssumptions is per-cabinet and one
    # cabinet's 2.5 mm gap must not be printed over another's 4.0.
    all_eff = {r.effective for _n, rws in groups for r in rws}
    if len(all_eff) == 1:
        story.append(_Paragraph(_esc(_assumptions_text(next(iter(all_eff)))),
                                small))
    elif all_eff:
        story.append(_Paragraph(_esc(
            "These cabinets were drawn under different assumptions — each "
            "block states its own below."), small))

    story.append(_Paragraph("Datum — read this before measuring", h2))
    story.append(_Paragraph(_esc(FACE_DRILL_DATUM), norm))

    for names, rows in groups:
        head = ", ".join(names)
        if len(names) > 1:
            head += f"  (×{len(names)} — identical)"
        story.append(_Paragraph(_esc(head), h2))
        if len(all_eff) > 1:
            story.append(_Paragraph(
                _esc(_assumptions_text(rows[0].effective)), small))

        data = [["Face", "Face W × H", "x from left", "up from bottom",
                 "down from top", "Bore Ø"]]
        for r in rows:
            p = r.plan
            for i, hole in enumerate(p.holes):
                data.append([
                    p.label if i == 0 else "",
                    (f"{p.face_width_mm:g} × {p.face_height_mm:g}"
                     if i == 0 else ""),
                    f"{hole.x_from_left_mm:g}",
                    f"{hole.z_from_bottom_mm:g}",
                    f"{hole.z_from_top_mm:g}",
                    f"{hole.diameter_mm:.2f}",
                ])
                data.append([
                    "", "",
                    _inch_frac(hole.x_from_left_mm),
                    _inch_frac(hole.z_from_bottom_mm),
                    _inch_frac(hole.z_from_top_mm),
                    _inch_frac(hole.diameter_mm),
                ])
        col_w = [CW * f for f in (0.22, 0.20, 0.15, 0.16, 0.15, 0.12)]
        tbl = _Table(data, colWidths=col_w, repeatRows=1)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), _HexColor("#2c3e50")),
            ("TEXTCOLOR", (0, 0), (-1, 0), _HexColor("#FFFFFF")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9.5),
            ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.3, _HexColor("#AAAAAA")),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
        ]
        # Grey imperial sub-rows, the approved bench-parts format.
        for i in range(2, len(data), 2):
            style += [("TEXTCOLOR", (0, i), (-1, i), _HexColor("#777777")),
                      ("FONTSIZE", (0, i), (-1, i), 8),
                      ("TOPPADDING", (0, i), (-1, i), 0),
                      ("LINEABOVE", (0, i), (-1, i), 0, _HexColor("#FFFFFF"))]
        tbl.setStyle(_TableStyle(style))
        story.append(tbl)
        story.append(_Spacer(1, 2 * _rl_mm))

        story.append(_elevation_drawing(rows, CW, PAGE[1] * 0.42))
        story.append(_Paragraph(_esc(
            "Front elevation — every face at its own place in the cabinet, "
            "seen from the front. Dashed lines run to the two edges the "
            "table measures from, on that face."), small))

        screws = _distinct_screws(rows)
        if screws:
            story.append(_Paragraph("Screws", h2))
            for s, labels in screws:
                who = ("Every face" if len(labels) == len(rows)
                       else ", ".join(labels))
                story.append(_Paragraph(_esc(
                    f"{who}: {s.thread} machine screw, {s.length_label} "
                    f"({s.length_mm:g} mm), {s.screws_per_pull} per pull. It "
                    f"crosses {s.stack_mm:g} mm of stock and leaves "
                    f"{s.engagement_mm:.1f} mm of thread in the pull. "
                    f"Clearance hole {s.bore_diameter_mm:.2f} mm "
                    f"({_inch_frac(s.bore_diameter_mm)})."), norm))
                for n in s.notes:
                    story.append(_Paragraph(_esc(n), small))

        # Notes that hold for every face in this group are stated ONCE and
        # attributed to "every face"; only a note that genuinely differs
        # gets a per-face line. Printing an identical paragraph five times
        # buries the one line that is specific to a particular front.
        for text, labels in _dedupe_notes(rows).items():
            who = ("Every face" if len(labels) == len(rows)
                   else ", ".join(labels))
            story.append(_Paragraph(_esc(f"{who}: {text}"), small))

        story.append(_Paragraph("How each face was placed", h2))
        shared_basis = {r.plan.vertical_policy for r in rows}
        if len(shared_basis) == 1 and rows[0].plan.vertical_policy == "center":
            story.append(_Paragraph(_esc(
                "Every hole is centred: half the face's own height, the same "
                "number measured from the top edge or the bottom. Measure the "
                "piece in your hand and halve THAT — a centred hole absorbs "
                "whatever the saw and the trim actually produced, which is "
                "why the table's z column is a cross-check and not the "
                "instruction."), norm))
        else:
            for r in rows:
                story.append(_Paragraph(
                    _esc(f"{r.plan.label} — {r.plan.vertical_basis}"), small))

        # The convention only gets a line where it disagrees with what was
        # asked for — a suggestion that matches is not information.
        for r in rows:
            if r.plan.suggested_policy != r.plan.vertical_policy:
                story.append(_Paragraph(_esc(
                    f"{r.plan.label}: convention would suggest "
                    f"'{r.plan.suggested_policy}' here — "
                    f"{r.plan.suggestion_reason}."), warn))

    if warnings:
        story.append(_Paragraph("Warnings", h2))
        for w in warnings:
            story.append(_Paragraph(_esc(w), warn))

    buf = io.BytesIO()
    doc = _SimpleDocTemplate(
        buf, pagesize=PAGE, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN, bottomMargin=MARGIN,
        title=f"Hardware Installation — {project_name}")
    doc.build(story)
    return buf.getvalue()
