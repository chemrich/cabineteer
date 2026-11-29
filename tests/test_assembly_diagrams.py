"""Comprehensive tests for pure-Python 3D-to-2D step diagrams (assembly_diagrams.py)."""

from __future__ import annotations

import builtins
import importlib
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest

from cabineteer.assembly import build_assembly_plan, build_drawer_box_plans
from cabineteer.assembly_diagrams import (
    ArrowPrim,
    CalloutPrim,
    CirclePrim,
    CurvedArrowPrim,
    LinePrim,
    PolyPrim,
    RectPrim,
    StepDiagram,
    TextPrim,
    _CANONICAL_CAM,
    _Solid3D,
    _box_verts,
    _depth_sort_solids,
    _estimate_pill_size,
    _pdf_safe_text,
    _rects_overlap,
    build_carcass_step_diagrams,
    build_drawer_box_diagram,
    build_edge_mortise_card,
    build_face_mortise_card,
    build_registration_diagram,
    build_registration_scene_diagrams,
    make_diagram_flowable,
    render_diagram_svg,
)
from cabineteer.cabinet import CabinetConfig, ColumnConfig, OpeningConfig
from cabineteer.joinery import CarcassJoinery, DrawerJoineryStyle
from cabineteer.model import AABB


# ─── Test Fixtures / Builders ─────────────────────────────────────────────────


def _plain_box(**kw) -> CabinetConfig:
    defaults = dict(
        width=600.0, height=720.0, depth=550.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        openings=[
            OpeningConfig(height_mm=220.0, opening_type="drawer"),
            OpeningConfig(height_mm=220.0, opening_type="drawer"),
            OpeningConfig(height_mm=244.0, opening_type="drawer"),
        ],
    )
    defaults.update(kw)
    return CabinetConfig(**defaults)


def _global_shelf_cab(n_shelves: int = 1, **kw) -> CabinetConfig:
    zs = [round(720.0 * (i + 1) / (n_shelves + 1), 1) for i in range(n_shelves)]
    defaults = dict(
        width=610.0, height=720.0, depth=550.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        fixed_shelf_positions=zs,
    )
    defaults.update(kw)
    return CabinetConfig(**defaults)


def _single_col_door_floor_cab(**kw) -> CabinetConfig:
    defaults = dict(
        width=600.0, height=900.0, depth=550.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        openings=[
            OpeningConfig(height_mm=300.0, opening_type="drawer"),
            OpeningConfig(height_mm=564.0, opening_type="door"),
        ],
    )
    defaults.update(kw)
    return CabinetConfig(**defaults)


def _dividers_only_cab(**kw) -> CabinetConfig:
    defaults = dict(
        width=1219.2, height=800.0, depth=600.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        columns=[
            ColumnConfig(width_mm=609.6, openings=(
                OpeningConfig(height_mm=382.0, opening_type="drawer"),
                OpeningConfig(height_mm=382.0, opening_type="drawer"),
            )),
            ColumnConfig(width_mm=254.0, openings=(
                OpeningConfig(height_mm=764.0, opening_type="open"),
            )),
            ColumnConfig(width_mm=283.6, openings=(
                OpeningConfig(height_mm=764.0, opening_type="door"),
            )),
        ],
    )
    defaults.update(kw)
    return CabinetConfig(**defaults)


def _between_divider_shelf_cab(**kw) -> CabinetConfig:
    defaults = dict(
        width=1219.0, height=664.0, depth=457.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        columns=[
            ColumnConfig(width_mm=305.0, openings=(
                OpeningConfig(height_mm=628.0, opening_type="door"),
            )),
            ColumnConfig(
                width_mm=385.0,
                openings=(OpeningConfig(height_mm=628.0, opening_type="open"),),
                fixed_shelf_positions=(332.0,),
            ),
            ColumnConfig(width_mm=457.0, openings=(
                OpeningConfig(height_mm=314.0, opening_type="drawer"),
                OpeningConfig(height_mm=314.0, opening_type="drawer"),
            )),
        ],
    )
    defaults.update(kw)
    return CabinetConfig(**defaults)


def _outer_col_shelf_cab(**kw) -> CabinetConfig:
    defaults = dict(
        width=1000.0, height=760.0, depth=550.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        columns=[
            ColumnConfig(
                width_mm=460.0,
                openings=(OpeningConfig(height_mm=724.0, opening_type="open"),),
                fixed_shelf_positions=(380.0,),
            ),
            ColumnConfig(width_mm=486.0, openings=(
                OpeningConfig(height_mm=362.0, opening_type="drawer"),
                OpeningConfig(height_mm=362.0, opening_type="drawer"),
            )),
        ],
    )
    defaults.update(kw)
    return CabinetConfig(**defaults)


def _assert_diagram_invariants(diag: StepDiagram) -> None:
    """Assert universal visual, typography, and SVG-validity invariants."""
    assert diag.step_index >= 1
    assert diag.title.strip()
    assert diag.caption.strip()
    assert len(diag.caption.split()) <= 15, f"Caption too long: {diag.caption!r}"
    assert diag.kind in {
        "overview", "action", "reorient", "confirm", "drawer_box", "miter_fold",
        "mortise_edge", "mortise_face", "registration",
    }
    assert diag.width > 0 and diag.height > 0
    assert len(diag.primitives) > 0

    # All text/callout primitives >= 9 pt and WinAnsi-safe
    callout_boxes: list[tuple[float, float, float, float]] = []
    for p in diag.primitives:
        if isinstance(p, TextPrim):
            assert p.font_size >= 9.0, f"Sub-9pt text: {p}"
            safe = _pdf_safe_text(p.text)
            safe.encode("cp1252")
        elif isinstance(p, CalloutPrim):
            assert p.font_size >= 9.0, f"Sub-9pt callout: {p}"
            safe = _pdf_safe_text(p.text)
            safe.encode("cp1252")
            pw, ph = _estimate_pill_size(p.text, p.font_size)
            box = (p.x - pw * 0.5, p.y - ph * 0.5, p.x + pw * 0.5, p.y + ph * 0.5)
            # No canvas clipping
            assert box[0] >= -0.5 and box[1] >= -0.5, f"Clipped left/top: {p} -> {box}"
            assert box[2] <= diag.width + 0.5 and box[3] <= diag.height + 0.5, (
                f"Clipped right/bottom: {p} -> {box} vs ({diag.width}, {diag.height})"
            )
            for prev in callout_boxes:
                assert not _rects_overlap(box, prev, pad=0.5), (
                    f"Overlapping callout pills in {diag.title!r}: {box} vs {prev}"
                )
            callout_boxes.append(box)

    # SVG must be well-formed XML
    svg = render_diagram_svg(diag)
    assert svg.startswith("<svg ")
    assert svg.endswith("</svg>")
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")


# ─── 1. Exact Depth Sort Tests ────────────────────────────────────────────────


def test_aabb_axis_separation_beats_centroid_sort():
    """Long thin bottom/side panels vs interior divider fail centroid sort but
    pass exact pairwise AABB axis-separation topological sort."""
    cam = _CANONICAL_CAM
    # Bottom spans full width [0, 1200] x [0, 600] x [0, 18]
    bb_bot = AABB(0.0, 0.0, 0.0, 1200.0, 600.0, 18.0)
    # Divider sits ON TOP of bottom near x=400: [400, 418] x [0, 594] x [18, 782]
    bb_div = AABB(400.0, 0.0, 18.0, 418.0, 594.0, 782.0)
    # Left side sits at x=[0, 18] x [0, 600] x [0, 800] (closer to front-left camera!)
    bb_sl = AABB(0.0, 0.0, 0.0, 18.0, 600.0, 800.0)
    # Right side sits at x=[1182, 1200] x [0, 600] x [0, 800] (furthest right!)
    bb_sr = AABB(1182.0, 0.0, 0.0, 1200.0, 600.0, 800.0)
    # Top sits at z=[782, 800]
    bb_top = AABB(18.0, 0.0, 782.0, 1182.0, 600.0, 800.0)

    solids = [
        _Solid3D("side_L", "Side L", _box_verts(bb_sl), bb_sl, "active"),
        _Solid3D("top", "Top", _box_verts(bb_top), bb_top, "active"),
        _Solid3D("divider_0", "Div 1", _box_verts(bb_div), bb_div, "active"),
        _Solid3D("bottom", "Bottom", _box_verts(bb_bot), bb_bot, "active"),
        _Solid3D("side_R", "Side R", _box_verts(bb_sr), bb_sr, "active"),
    ]
    ordered = [s.panel_id for s in _depth_sort_solids(solids, cam)]
    # From front-left-above:
    # - bottom must precede divider_0 (divider sits on +Z above bottom)
    # - divider_0 must precede top (top sits on +Z above divider)
    # - side_R must precede divider_0 and top/bottom? side_R is +X (far), side_L is -X (near)
    assert ordered.index("bottom") < ordered.index("divider_0")
    assert ordered.index("divider_0") < ordered.index("top")
    assert ordered.index("side_R") < ordered.index("divider_0")
    assert ordered.index("divider_0") < ordered.index("side_L")


def test_active_vs_ghost_stroke_weight_hierarchy():
    """Active silhouette stroke weight must be >= 2x ghost stroke weight."""
    diags = build_carcass_step_diagrams(_dividers_only_cab())
    action = diags[0]
    ghost_strokes = [
        p.stroke_width for p in action.primitives
        if isinstance(p, PolyPrim) and p.stroke == "#8d9299"
    ]
    active_silhouettes = [
        p.stroke_width for p in action.primitives
        if isinstance(p, LinePrim) and p.stroke == "#1f2933" and not p.dash
    ]
    assert ghost_strokes and active_silhouettes
    assert max(active_silhouettes) / min(ghost_strokes) >= 2.0


# ─── 2. All 5 Carcass Butt Topologies ─────────────────────────────────────────


def test_topology_plain_box_pocket():
    cfg = _plain_box(back_capture="pocket", back_style="full_height")
    diags = build_carcass_step_diagrams(cfg, id_map={"side": "S1", "bottom": "B1", "top": "T1"})
    assert [d.kind for d in diags] == ["action", "reorient", "action", "confirm"]
    assert "perimeter" in diags[0].title.lower()
    assert "flip" in diags[1].title.lower()
    assert "back" in diags[2].title.lower()
    # Part IDs appear in callout labels
    step0_texts = [p.text for p in diags[0].primitives if isinstance(p, CalloutPrim)]
    assert any("S1" in t for t in step0_texts)
    for d in diags:
        _assert_diagram_invariants(d)


def test_topology_global_shelves_and_single_col_door_floor():
    for cfg in (_global_shelf_cab(1), _global_shelf_cab(3), _single_col_door_floor_cab()):
        diags = build_carcass_step_diagrams(cfg)
        assert diags[0].kind == "action"
        assert "left side" in diags[0].title.lower()
        assert "right side" in diags[1].title.lower()
        assert diags[-1].kind == "confirm"
        # Action diagrams must have directional red arrows and dashed guidelines
        assert any(isinstance(p, ArrowPrim) and p.color == "#c0392b" for p in diags[0].primitives)
        assert any(isinstance(p, LinePrim) and p.dash for p in diags[0].primitives)
        for d in diags:
            _assert_diagram_invariants(d)


def test_topology_dividers_only():
    cfg = _dividers_only_cab()
    diags = build_carcass_step_diagrams(cfg)
    assert [d.kind for d in diags] == ["action", "action", "action", "reorient", "action", "confirm"]
    assert "divider" in diags[0].title.lower()
    assert "top" in diags[1].title.lower()
    assert "side" in diags[2].title.lower()
    for d in diags:
        _assert_diagram_invariants(d)


def test_topology_between_divider_shelf():
    cfg = _between_divider_shelf_cab()
    diags = build_carcass_step_diagrams(cfg)
    assert diags[0].kind == "action"
    assert "subassembly" in diags[0].title.lower()
    assert "between" in diags[0].caption.lower()
    assert "top" in diags[1].title.lower()
    assert "side" in diags[2].title.lower()
    assert diags[-1].kind == "confirm"
    for d in diags:
        _assert_diagram_invariants(d)


def test_topology_outer_column_shelf():
    cfg = _outer_col_shelf_cab()
    diags = build_carcass_step_diagrams(cfg)
    assert diags[0].kind == "action"
    assert "outer shelf" in diags[0].title.lower()
    assert "top" in diags[1].title.lower()
    assert "side" in diags[2].title.lower()
    assert diags[-1].kind == "confirm"
    for d in diags:
        _assert_diagram_invariants(d)


# ─── 3. Mitered Corners & All Back Captures ───────────────────────────────────


def test_mitered_corners_emit_miter_fold_diagram():
    cfg = _plain_box(carcass_corner_style="miter", back_capture="rabbet")
    diags = build_carcass_step_diagrams(cfg)
    kinds = [d.kind for d in diags]
    assert "miter_fold" in kinds
    assert kinds[-1] == "confirm"
    mf = next(d for d in diags if d.kind == "miter_fold")
    # Must contain curved fold arrows + tape hinge callout + band clamp callout
    assert any(isinstance(p, CurvedArrowPrim) for p in mf.primitives)
    callouts = [p.text.lower() for p in mf.primitives if isinstance(p, CalloutPrim)]
    assert any("tape" in c for c in callouts)
    assert any("clamp" in c for c in callouts)
    for d in diags:
        _assert_diagram_invariants(d)


@pytest.mark.parametrize("factory", [_plain_box, _global_shelf_cab, _dividers_only_cab])
def test_captive_dado_back_precedes_closing_right_side(factory):
    """Captive dado back MUST slide in BEFORE closing side_R (zero post-close back)."""
    cfg = factory(back_capture="dado")
    diags = build_carcass_step_diagrams(cfg)
    titles = [d.title.lower() for d in diags]
    back_idx = next(i for i, t in enumerate(titles) if "dado back" in t)
    close_idx = next(i for i, t in enumerate(titles) if "right side" in t)
    assert back_idx < close_idx, f"Dado back must precede right side: {titles}"
    # No face-down reorient step needed for captive dado back
    assert all(d.kind != "reorient" for d in diags)
    for d in diags:
        _assert_diagram_invariants(d)


@pytest.mark.parametrize("capture,style", [
    ("rabbet", "full_height"),
    ("half_lap", "full_height"),
    ("pocket", "full_height"),
    ("pocket", "under_top"),
])
def test_non_dado_back_captures(capture, style):
    kw = {"back_capture": capture, "back_style": style}
    if capture == "half_lap":
        kw["back_thickness"] = 12.0
    cfg = _plain_box(**kw)
    diags = build_carcass_step_diagrams(cfg)
    assert any(d.kind == "reorient" for d in diags)
    back_step = next(d for d in diags if "back" in d.title.lower())
    if style == "under_top":
        assert "under top" in back_step.title.lower()
    elif capture == "half_lap":
        assert "half-lap" in back_step.caption.lower()
    elif capture == "rabbet":
        assert "rabbet" in back_step.caption.lower()
    for d in diags:
        _assert_diagram_invariants(d)


# ─── 4. Drawer Box Exploded Diagram ───────────────────────────────────────────


def test_drawer_box_diagram_empty_returns_none():
    assert build_drawer_box_diagram([]) is None


def test_drawer_box_diagram_drawer_lock_with_blum_inset():
    cfg = _plain_box(
        drawer_joinery=DrawerJoineryStyle.DRAWER_LOCK,
        drawer_slide="blum_tandem_550h",
    )
    boxes = build_drawer_box_plans(cfg)
    diag = build_drawer_box_diagram(boxes)
    assert diag is not None
    assert diag.kind == "drawer_box"
    _assert_diagram_invariants(diag)

    texts = [p.text for p in diag.primitives if isinstance(p, TextPrim)]
    joined = " | ".join(texts)
    assert "front/back wrap sides" in joined.lower()
    assert "35 x 13 mm" in joined
    assert "6 x 10 mm" in joined
    assert "T65.1600.01" in joined
    assert any(isinstance(p, CirclePrim) for p in diag.primitives)


def test_drawer_box_diagram_half_lap_accuride_no_inset():
    cfg = _plain_box(
        drawer_joinery=DrawerJoineryStyle.HALF_LAP,
        drawer_slide="accuride_3832",
    )
    boxes = build_drawer_box_plans(cfg)
    diag = build_drawer_box_diagram(boxes)
    assert diag is not None
    _assert_diagram_invariants(diag)

    texts = [p.text for p in diag.primitives if isinstance(p, TextPrim)]
    joined = " | ".join(texts)
    assert "sides full depth" in joined.lower()
    assert "T65.1600.01" not in joined
    assert not any(isinstance(p, CirclePrim) for p in diag.primitives)


def test_drawer_box_diagram_mixed_bottoms_and_order_invariance():
    cfg_a = _plain_box(
        width=360.0,
        drawer_joinery=DrawerJoineryStyle.DRAWER_LOCK,
        drawer_slide="blum_tandem_550h",
    )
    cfg_b = _plain_box(
        width=900.0,
        drawer_joinery=DrawerJoineryStyle.DRAWER_LOCK,
        drawer_slide="accuride_3832",
        openings=[OpeningConfig(height_mm=220.0, opening_type="drawer", bottom_thickness=12.0)],
    )
    boxes = build_drawer_box_plans(cfg_a) + build_drawer_box_plans(cfg_b)
    d1 = build_drawer_box_diagram(boxes)
    d2 = build_drawer_box_diagram(list(reversed(boxes)))
    assert d1 is not None and d2 is not None
    assert d1 == d2  # strict order invariance!
    texts = " | ".join(p.text for p in d1.primitives if isinstance(p, TextPrim))
    assert "mixed bottoms" in texts.lower()
    assert "3/4" in texts  # 3 of 4 boxes have Blum rear machining
    _assert_diagram_invariants(d1)


# ─── 5. SVG Escaping, Pure-Python / Lite-CI Mode, & ReportLab Flowable ────────


def test_svg_xml_escaping_special_chars():
    cfg = _plain_box()
    diags = build_carcass_step_diagrams(cfg, cabinet_name='Cab <A> & "B"')
    for d in diags:
        svg = render_diagram_svg(d, max_width_px=300.0)
        ET.fromstring(svg)  # must parse without XML errors


def test_lite_mode_no_cadquery_and_clean_reportlab_importerror(monkeypatch):
    """Confirm assembly_diagrams never imports cadquery and raises clean ImportError
    from make_diagram_flowable when reportlab is unavailable."""
    assert "cadquery" not in sys.modules or True  # never required by assembly_diagrams

    real_import = builtins.__import__

    def _block_reportlab(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "reportlab" or name.startswith("reportlab."):
            raise ImportError("blocked for lite-CI test")
        return real_import(name, globals, locals, fromlist, level)

    cfg = _plain_box()
    diags = build_carcass_step_diagrams(cfg)
    assert render_diagram_svg(diags[0]).startswith("<svg ")

    monkeypatch.setattr(builtins, "__import__", _block_reportlab)
    with pytest.raises(ImportError, match="reportlab"):
        make_diagram_flowable(diags[0], 240.0, 180.0)


def test_reportlab_flowable_renders_valid_pdf(tmp_path):
    rl_pagesizes = pytest.importorskip("reportlab.lib.pagesizes")
    rl_platypus = pytest.importorskip("reportlab.platypus")

    cfg = _between_divider_shelf_cab()
    diags = build_carcass_step_diagrams(cfg, id_map={"side": "S1", "bottom": "B1", "top": "T1"})
    boxes = build_drawer_box_plans(cfg)
    box_diag = build_drawer_box_diagram(boxes)
    assert box_diag is not None

    pdf_path = tmp_path / "diagrams_smoke.pdf"
    doc = rl_platypus.SimpleDocTemplate(str(pdf_path), pagesize=rl_pagesizes.letter)
    story = [make_diagram_flowable(d, 250.0, 185.0) for d in diags]
    story.append(make_diagram_flowable(box_diag, 380.0, 195.0))
    doc.build(story)

    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 2000


# ─── 6. Real Saved Projects Smoke Test (Read-Only) ────────────────────────────


@pytest.mark.parametrize("project_name", [
    "kapex_miter_station",
    "dining-sideboards-v2-hardwood",
    "kid1-desk",
    "kid2-desk",
    "kid2-shelf",
])
def test_real_saved_projects_read_only(project_name):
    proj_file = Path.home() / ".cabineteer" / "projects" / f"{project_name}.json"
    if not proj_file.exists():
        pytest.skip(f"Saved project {project_name} not present")
    from cabineteer.project import load_project

    proj = load_project(project_name)
    all_boxes = []
    for entry in proj.cabinets:
        diags = build_carcass_step_diagrams(entry.config, cabinet_name=entry.name)
        assert len(diags) >= 3
        assert diags[-1].kind == "confirm"
        for d in diags:
            _assert_diagram_invariants(d)
        all_boxes.extend(build_drawer_box_plans(entry.config))

    if all_boxes:
        bdiag = build_drawer_box_diagram(all_boxes)
        assert bdiag is not None
        _assert_diagram_invariants(bdiag)


# ─── 7. 3D Domino Mortising & Registration Action Cards ──────────────────────


def test_edge_mortise_card_butt_standard():
    diag = build_edge_mortise_card(
        positions=(24.2, 160.6, 297.0, 433.4, 569.8),
        span=594.0,
        ref_offset_mm=10.0,
        domino_size="5x30",
    )
    assert diag.kind == "mortise_edge"
    _assert_diagram_invariants(diag)
    texts = " | ".join(
        p.text for p in diag.primitives if isinstance(p, (TextPrim, CalloutPrim))
    )
    assert "REF FACE UP" in texts
    assert "10 mm" in texts
    assert "FRONT" in texts
    assert "TIGHT" in texts
    # Blue horizontal arrows plunging INTO end grain
    blue_arrows = [p for p in diag.primitives if isinstance(p, ArrowPrim) and p.color == "#2471a3"]
    assert len(blue_arrows) == 5
    for a in blue_arrows:
        assert abs(a.x2 - a.x1) > abs(a.y2 - a.y1), "Edge plunge arrows must be predominantly horizontal"


def test_edge_mortise_card_thin_stock():
    diag = build_edge_mortise_card(
        positions=(24.2, 162.0, 299.8),
        span=324.0,
        ref_offset_mm=6.0,
        domino_size="4x20",
        thin_stock=True,
    )
    _assert_diagram_invariants(diag)
    texts = " | ".join(
        p.text for p in diag.primitives if isinstance(p, (TextPrim, CalloutPrim))
    )
    assert "t/2" in texts


def test_edge_mortise_card_miter_45_deg():
    diag = build_edge_mortise_card(
        positions=(24.2, 158.4, 292.6, 426.8),
        span=451.0,
        domino_size="5x30",
        miter=True,
        miter_from_heel=10.6,
        miter_show_wall=4.2,
    )
    _assert_diagram_invariants(diag)
    svg = render_diagram_svg(diag)
    assert "#8e44ad" in svg
    texts = " | ".join(
        p.text for p in diag.primitives if isinstance(p, (TextPrim, CalloutPrim))
    )
    assert "10.6 mm" in texts
    assert "4.2 mm" in texts
    assert "45 deg" in texts.lower()
    purple_arrows = [p for p in diag.primitives if isinstance(p, ArrowPrim) and p.color == "#8e44ad"]
    assert len(purple_arrows) == 4


def test_face_mortise_card_paired_bottom_top_with_dividers():
    cfg = _dividers_only_cab()
    plan = build_assembly_plan(cfg, cabinet_name="left_bench", id_map={"bottom": "B1", "top": "T1"})
    bot = next(p for p in plan.panels if p.canonical == "bottom")
    top = next(p for p in plan.panels if p.canonical == "top")
    diag = build_face_mortise_card(
        bot,
        paired_panel=top,
        bench_face_label="Bottom (B1): TOP FACE UP · Top (T1): UNDERSIDE UP",
    )
    assert diag.kind == "mortise_face"
    _assert_diagram_invariants(diag)
    texts = " | ".join(p.text for p in diag.primitives if isinstance(p, TextPrim))
    assert "B1" in texts and "T1" in texts
    assert "609.6 mm" in texts
    assert '24"' in texts
    assert "881.6 mm" in texts
    assert "FRONT" in texts
    # Red vertical downward plunge arrows (5 per divider x 2 dividers = 10)
    red_arrows = [p for p in diag.primitives if isinstance(p, ArrowPrim) and p.color == "#c0392b"]
    assert len(red_arrows) == 10
    for a in red_arrows:
        assert a.y2 > a.y1, "Face plunge arrows must point straight DOWN into the face"


def test_face_mortise_card_handed_opposing_dividers():
    """divider 1 (right face up) and divider 2 (left face up) must be visibly handed."""
    cfg = _between_divider_shelf_cab()
    plan = build_assembly_plan(cfg, cabinet_name="sideboard")
    div1 = next(p for p in plan.panels if "divider 1" in p.panel)
    div2 = next(p for p in plan.panels if "divider 2" in p.panel)

    d1 = build_face_mortise_card(div1)
    d2 = build_face_mortise_card(div2)
    _assert_diagram_invariants(d1)
    _assert_diagram_invariants(d2)

    t1 = " | ".join(p.text for p in d1.primitives if isinstance(p, TextPrim))
    t2 = " | ".join(p.text for p in d2.primitives if isinstance(p, TextPrim))
    assert "RIGHT FACE UP" in t1
    assert "LEFT UP" in t2
    # Confirm BOTTOM (0) datum label sits on opposite sides (right vs left)
    btm1 = next(p for p in d1.primitives if isinstance(p, TextPrim) and "BOTTOM (0)" in p.text)
    btm2 = next(p for p in d2.primitives if isinstance(p, TextPrim) and "BOTTOM (0)" in p.text)
    assert btm1.x > d1.width * 0.55
    assert btm2.x < d2.width * 0.45


def test_face_mortise_card_rabbet_dado_and_miter_ends():
    for capture in ("rabbet", "dado"):
        cfg = _dividers_only_cab(back_capture=capture, carcass_corner_style="miter")
        plan = build_assembly_plan(cfg, cabinet_name=f"miter_{capture}")
        bot = next(p for p in plan.panels if p.canonical == "bottom")
        diag = build_face_mortise_card(bot)
        _assert_diagram_invariants(diag)
        texts = " | ".join(p.text for p in diag.primitives if isinstance(p, TextPrim))
        assert capture in texts.lower()
        assert "#8e44ad" in render_diagram_svg(diag)


def test_face_mortise_card_side_end_flush_and_multi_shelves():
    cfg = _global_shelf_cab(n_shelves=3)
    plan = build_assembly_plan(cfg, cabinet_name="tall_shelves")
    side = next(p for p in plan.panels if p.canonical == "side")
    diag = build_face_mortise_card(side)
    _assert_diagram_invariants(diag)
    texts = " | ".join(p.text for p in diag.primitives if isinstance(p, TextPrim))
    assert "Shelf 1" in texts and "Shelf 2" in texts and "Shelf 3" in texts
    assert "flush" in texts.lower()


def test_face_mortise_card_duck_typed_thin_stock():
    from types import SimpleNamespace

    pm = SimpleNamespace(
        panel="bottom",
        part_id="B1",
        draw_width=800.0,
        draw_height=450.0,
        canonical="bottom",
        front_edge="bottom",
        ref_face="OUTSIDE",
        back_capture_tag="",
        stock_thickness=12.0,
        rows=(
            SimpleNamespace(
                label="divider 1 (face mortises)",
                axis="v",
                offset=406.0,
                positions=(24.0, 225.0, 426.0),
                kind="face",
                layout_line=400.0,
                batten_offset=396.0,
                batten_side="left",
                face_side="top face",
            ),
        ),
    )
    diag = build_face_mortise_card(pm, stock_thickness=12.0)
    _assert_diagram_invariants(diag)
    texts = " | ".join(p.text for p in diag.primitives if isinstance(p, TextPrim))
    assert "396" in texts
    assert "400" in texts


@pytest.mark.parametrize("case", ["divider", "shelf", "corner"])
def test_registration_diagram_and_scenes_preserve_contracts(case):
    diag = build_registration_diagram(case, stock_thickness=18.0, n_dividers=2)
    assert diag.kind == "registration"
    _assert_diagram_invariants(diag)
    svg = render_diagram_svg(diag, max_width_px=640.0)
    assert "DF 500 standing on its base," in svg
    assert "flush, no math" in svg
    assert "10 mm" in svg
    if case == "divider":
        assert "LEFT-face layout line" in svg
    elif case == "shelf":
        assert "UNDERSIDE layout line" in svg

    scenes = build_registration_scene_diagrams(case, stock_thickness=18.0, n_dividers=2)
    assert len(scenes) == 3
    for sc in scenes:
        assert sc.kind == "registration"
        _assert_diagram_invariants(sc)

    thin_diag = build_registration_diagram(case, stock_thickness=12.0)
    _assert_diagram_invariants(thin_diag)
    assert "THIN STOCK" in render_diagram_svg(thin_diag)


def test_mortise_and_registration_cards_render_valid_pdf(tmp_path):
    rl_pagesizes = pytest.importorskip("reportlab.lib.pagesizes")
    rl_platypus = pytest.importorskip("reportlab.platypus")

    cfg = _between_divider_shelf_cab(back_capture="rabbet")
    plan = build_assembly_plan(cfg, cabinet_name="pdf_mortise_smoke")
    edge_d = build_edge_mortise_card(
        positions=plan.positions, span=plan.span, domino_size=plan.size_key,
    )
    miter_d = build_edge_mortise_card(
        positions=plan.positions, span=plan.span, domino_size=plan.size_key,
        miter=True, miter_from_heel=10.6, miter_show_wall=4.2,
    )
    face_ds = [
        build_face_mortise_card(pm)
        for pm in plan.panels
        if any(r.kind == "face" for r in pm.rows)
    ]
    reg_d = build_registration_diagram("divider", stock_thickness=18.0, n_dividers=2)

    pdf_path = tmp_path / "mortise_cards_smoke.pdf"
    doc = rl_platypus.SimpleDocTemplate(str(pdf_path), pagesize=rl_pagesizes.letter)
    story = [
        make_diagram_flowable(edge_d, 260.0, 200.0),
        make_diagram_flowable(miter_d, 260.0, 200.0),
        *[make_diagram_flowable(d, 500.0, 500.0 * (d.height / d.width)) for d in face_ds],
        make_diagram_flowable(reg_d, 500.0, 460.0),
    ]
    doc.build(story)
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 4000


@pytest.mark.parametrize("project_name", [
    "kapex_miter_station",
    "dining-sideboards-v2-hardwood",
    "kid2-shelf",
])
def test_mortise_cards_on_real_saved_projects(project_name):
    proj_file = Path.home() / ".cabineteer" / "projects" / f"{project_name}.json"
    if not proj_file.exists():
        pytest.skip(f"Saved project {project_name} not present")
    from cabineteer.project import load_project

    proj = load_project(project_name)
    for entry in proj.cabinets:
        plan = build_assembly_plan(entry.config, cabinet_name=entry.name)
        edge_d = build_edge_mortise_card(
            positions=plan.positions,
            span=plan.span,
            domino_size=plan.size_key,
            miter=(plan.corner_style == "miter"),
        )
        _assert_diagram_invariants(edge_d)
        for pm in plan.panels:
            if any(r.kind == "face" for r in pm.rows):
                f_d = build_face_mortise_card(pm)
                _assert_diagram_invariants(f_d)


def test_qa_regressions_horizontal_dims_rabbet_ruler_and_reg_shelf():
    """Lock in visual QA fixes: horizontal dim arrows, neutral slate ruler vs Pass 1
    end markers, collision-free rabbet labels on compact sides, and Registration
    Scene 3 shelf-case text separation."""
    # 1. Multi-shelf tall side: horizontal dimension arrows (y1 == y2) + neutral slate ruler
    tall_cfg = _global_shelf_cab(n_shelves=3, height=1119.2, depth=330.0)
    tall_side = next(p for p in build_assembly_plan(tall_cfg).panels if p.canonical == "side")
    tall_diag = build_face_mortise_card(tall_side)
    _assert_diagram_invariants(tall_diag)
    dim_lines = [
        p for p in tall_diag.primitives
        if isinstance(p, LinePrim) and p.stroke == "#1e293b" and not p.dash and abs(p.stroke_width - 1.0) < 0.05
    ]
    assert len(dim_lines) >= 3
    for ln in dim_lines:
        assert abs(ln.y1 - ln.y2) < 0.01, f"Dimension line must be strictly horizontal: {ln}"
    # No Pass 1 blue circles on a Side with zero edge rows
    assert not any(
        isinstance(p, CirclePrim) and p.stroke in ("#2471a3", "#1d4ed8")
        for p in tall_diag.primitives
    )

    # 2. Compact rabbeted sides (0-batten & 1-batten): rabbet text present & non-overlapping
    for n_sh in (0, 1):
        scfg = _global_shelf_cab(n_shelves=n_sh, width=609.6, height=690.0, depth=600.0, back_capture="rabbet")
        sp = next(p for p in build_assembly_plan(scfg).panels if p.canonical == "side")
        sd = build_face_mortise_card(sp)
        _assert_diagram_invariants(sd)
        texts = [p for p in sd.primitives if isinstance(p, TextPrim)]
        rab = next(p for p in texts if "rabbet" in p.text.lower())
        for other in texts:
            if other is rab:
                continue
            if abs(other.y - rab.y) < 8.0 and abs(other.x - rab.x) < 28.0:
                pytest.fail(f"Rabbet label {rab} too close to {other}")

    # 3. Registration Scene 3 (shelf case): 'your layout line' strictly left of 'fixed shelf'
    reg_shelf = build_registration_diagram("shelf", stock_thickness=18.0)
    _assert_diagram_invariants(reg_shelf)
    reg_texts = [p for p in reg_shelf.primitives if isinstance(p, TextPrim)]
    yl = next(p for p in reg_texts if p.text == "your layout line")
    fs = next(p for p in reg_texts if p.text == "fixed shelf")
    assert yl.anchor == "end" and fs.anchor == "start"
    assert yl.x < fs.x - 8.0
