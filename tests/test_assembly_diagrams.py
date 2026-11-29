"""Comprehensive tests for pure-Python 3D-to-2D step diagrams (assembly_diagrams.py)."""

from __future__ import annotations

import ast
import builtins
import importlib
from pathlib import Path
import subprocess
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
    _short_mortise_row_tag,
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
    """Confirm assembly_diagrams never imports cadquery/reportlab at top level
    and raises clean ImportError from make_diagram_flowable when reportlab is unavailable."""
    src_path = Path(__file__).resolve().parents[1] / "src" / "cabineteer" / "assembly_diagrams.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_top = {"cadquery", "reportlab", "opcut", "rectpack"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_top
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_top

    # Real subprocess lite check: block cadquery/reportlab/opcut/rectpack and confirm
    # assembly_diagrams imports cleanly and renders SVG with zero optional dependencies.
    lite_script = (
        "import sys\n"
        "BLOCKED = {'cadquery', 'reportlab', 'opcut', 'rectpack'}\n"
        "class _Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'blocked {name}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "from cabineteer.assembly_diagrams import build_carcass_step_diagrams, render_diagram_svg\n"
        "from cabineteer.cabinet import CabinetConfig\n"
        "from cabineteer.joinery import CarcassJoinery\n"
        "assert not (BLOCKED & set(sys.modules))\n"
        "diags = build_carcass_step_diagrams(CabinetConfig(width=600, height=720, depth=500, carcass_joinery=CarcassJoinery.FLOATING_TENON))\n"
        "assert render_diagram_svg(diags[0]).startswith('<svg ')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", lite_script],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert proc.returncode == 0, f"Subprocess lite-import check failed: {proc.stderr}"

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


# ─── 8. PR #109 Review Regression Tests (C1, C2, M3, M4, M5, Minor) ──────────


def test_c1_top_underside_up_is_physically_flipped():
    """Top laid UNDERSIDE UP with FRONT toward viewer MUST have flip_x=True:
    CABINET LEFT (0) on bench-RIGHT, CABINET RIGHT on bench-LEFT, batten right."""
    cfg = _dividers_only_cab()
    plan = build_assembly_plan(cfg, cabinet_name="left_bench", id_map={"bottom": "B1", "top": "T1"})
    bot = next(p for p in plan.panels if p.canonical == "bottom")
    top = next(p for p in plan.panels if p.canonical == "top")

    d_bot = build_face_mortise_card(bot)
    d_top = build_face_mortise_card(top)
    _assert_diagram_invariants(d_bot)
    _assert_diagram_invariants(d_top)

    top_texts = [p for p in d_top.primitives if isinstance(p, TextPrim)]
    top_joined = " | ".join(p.text for p in top_texts)
    assert "UNDERSIDE UP (FLIPPED)" in top_joined
    assert "batten right" in top_joined
    assert "batten left" not in top_joined

    cab_left = next(p for p in top_texts if "CABINET LEFT (0)" in p.text)
    cab_right = next(p for p in top_texts if "CABINET RIGHT" in p.text)
    assert cab_left.x > d_top.width * 0.55
    assert cab_right.x < d_top.width * 0.45

    # Bottom remains unflipped with LEFT END (0) on bench-LEFT and batten left
    bot_texts = [p for p in d_bot.primitives if isinstance(p, TextPrim)]
    bot_joined = " | ".join(p.text for p in bot_texts)
    assert "TOP FACE UP" in bot_joined
    assert "batten left" in bot_joined
    bot_zero = next(p for p in bot_texts if "LEFT END (0)" in p.text)
    assert bot_zero.x < d_bot.width * 0.45


def test_c2_handed_sides_and_unhanded_side_only_tags():
    """Handed left/right side cards reflect physically and filter opposite-side-only
    rows; unhanded fallback preserves [L ONLY] and [R ONLY] in tags & pills."""
    cfg = CabinetConfig(
        width=1200.0, height=800.0, depth=500.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        columns=[
            ColumnConfig(
                width_mm=380.0,
                openings=(OpeningConfig(height_mm=764.0, opening_type="open"),),
                fixed_shelf_positions=(320.0,),
            ),
            ColumnConfig(
                width_mm=380.0,
                openings=(OpeningConfig(height_mm=764.0, opening_type="open"),),
            ),
            ColumnConfig(
                width_mm=368.0,
                openings=(OpeningConfig(height_mm=764.0, opening_type="door"),),
                fixed_shelf_positions=(480.0,),
            ),
        ],
    )
    plan = build_assembly_plan(cfg, cabinet_name="asym_sides")
    side = next(p for p in plan.panels if p.canonical == "side")

    assert _short_mortise_row_tag("col 1 shelf 1 (left side only)") == "C1 Shelf 1 [L ONLY]"
    assert _short_mortise_row_tag("col 3 shelf 1 (right side only)") == "C3 Shelf 1 [R ONLY]"

    # Right side: flip_x=False, BOTTOM (0) on bench-LEFT, batten left, excludes col 1 shelf
    d_right = build_face_mortise_card(side, side_hand="right")
    _assert_diagram_invariants(d_right)
    rt = [p for p in d_right.primitives if isinstance(p, TextPrim)]
    rt_joined = " | ".join(p.text for p in rt)
    assert "RIGHT SIDE · INNER UP" in rt_joined
    assert "batten left" in rt_joined
    assert "C3 Shelf 1" in rt_joined
    assert "C1 Shelf 1" not in rt_joined
    r_btm = next(p for p in rt if "BTM (0)" in p.text or "BOTTOM (0)" in p.text)
    assert r_btm.x < d_right.width * 0.45

    # Left side: flip_x=True, BOTTOM (0) on bench-RIGHT, batten right, excludes col 3 shelf
    d_left = build_face_mortise_card(side, side_hand="left")
    _assert_diagram_invariants(d_left)
    lt = [p for p in d_left.primitives if isinstance(p, TextPrim)]
    lt_joined = " | ".join(p.text for p in lt)
    assert "LEFT SIDE · INNER UP" in lt_joined
    assert "batten right" in lt_joined
    assert "C1 Shelf 1" in lt_joined
    assert "C3 Shelf 1" not in lt_joined
    l_btm = next(p for p in lt if "BTM (0)" in p.text or "BOTTOM (0)" in p.text)
    assert l_btm.x > d_left.width * 0.55

    # Unhanded fallback: preserves [L ONLY] and [R ONLY] in rear tags AND dimension pills
    d_both = build_face_mortise_card(side)
    _assert_diagram_invariants(d_both)
    bt_texts = [p.text for p in d_both.primitives if isinstance(p, TextPrim)]
    assert any("C1 Shelf 1 [L ONLY]" in t for t in bt_texts)
    assert any("C3 Shelf 1 [R ONLY]" in t for t in bt_texts)
    assert any("slot" in t and "[L ONLY]" in t for t in bt_texts)
    assert any("slot" in t and "[R ONLY]" in t for t in bt_texts)


def test_m3_dual_face_divider_split_and_combined_fallback():
    """Dual-face dividers render cleanly per face via only_face_side, and the
    combined fallback excludes opposite-face rows from wrong-datum tiers."""
    cfg = CabinetConfig(
        width=900.0, height=760.0, depth=480.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        columns=[
            ColumnConfig(
                width_mm=420.0,
                openings=(OpeningConfig(height_mm=724.0, opening_type="open"),),
                fixed_shelf_positions=(380.0,),
            ),
            ColumnConfig(
                width_mm=426.0,
                openings=(OpeningConfig(height_mm=724.0, opening_type="open"),),
                fixed_shelf_positions=(380.0, 560.0),
            ),
        ],
    )
    plan = build_assembly_plan(cfg, cabinet_name="dual_div")
    div = next(p for p in plan.panels if p.canonical == "column_divider")

    # Split per face
    d_l = build_face_mortise_card(div, only_face_side="left face")
    d_r = build_face_mortise_card(div, only_face_side="right face")
    _assert_diagram_invariants(d_l)
    _assert_diagram_invariants(d_r)

    tl = [p for p in d_l.primitives if isinstance(p, TextPrim)]
    tr = [p for p in d_r.primitives if isinstance(p, TextPrim)]
    assert any("LEFT FACE UP" in p.text for p in tl)
    assert any("RIGHT FACE UP" in p.text for p in tr)
    assert any("C1 Shelf 1" in p.text for p in tl)
    assert not any("C2 Shelf 1" in p.text for p in tl)
    assert any("C2 Shelf 1" in p.text for p in tr)
    assert not any("C1 Shelf 1" in p.text for p in tr)
    assert next(p for p in tl if "BOTTOM (0)" in p.text).x < d_l.width * 0.45
    assert next(p for p in tr if "BOTTOM (0)" in p.text).x > d_r.width * 0.55

    # Combined fallback: only 1 horizontal dim tier (for primary left face), plus amber FLIP note, no overlapping rear tags
    d_comb = build_face_mortise_card(div)
    _assert_diagram_invariants(d_comb)
    dim_lines = [
        p for p in d_comb.primitives
        if isinstance(p, LinePrim) and p.stroke == "#1e293b" and not p.dash and abs(p.stroke_width - 1.0) < 0.05
    ]
    assert len(dim_lines) == 1, f"Opposite-face row must not emit wrong-datum tier: {dim_lines}"
    ct = [p for p in d_comb.primitives if isinstance(p, TextPrim)]
    assert any("Other face (FLIP to right face)" in p.text for p in ct)
    t_c1 = next(p for p in ct if p.text == "C1 Shelf 1")
    t_c2 = next(p for p in ct if "C2 Shelf 1 (FLIP: right face)" in p.text)
    t_c2b = next(p for p in ct if "C2 Shelf 2 (FLIP: right face)" in p.text)
    for ta, tb in ((t_c1, t_c2), (t_c1, t_c2b), (t_c2, t_c2b)):
        wa = len(ta.text) * ta.font_size * 0.55
        wb = len(tb.text) * tb.font_size * 0.55
        ba = (ta.x - wa * 0.5, ta.y - 9.0, ta.x + wa * 0.5, ta.y + 2.0)
        bb = (tb.x - wb * 0.5, tb.y - 9.0, tb.x + wb * 0.5, tb.y + 2.0)
        assert not _rects_overlap(ba, bb, pad=1.0), f"Rear tags overlapped: {ta} vs {tb}"


def test_m4_miter_includes_global_horiz_and_inner_panels():
    """Mitered carcasses with global shelves/door floors or dividers include
    them in both pre-fold and miter_fold diagrams."""
    # 1. Plain miter baseline polygon count inside miter_fold
    plain_mf = next(
        d for d in build_carcass_step_diagrams(_plain_box(carcass_corner_style="miter"))
        if d.kind == "miter_fold"
    )
    plain_polys = sum(1 for p in plain_mf.primitives if isinstance(p, PolyPrim))

    # 2. Miter + global fixed shelf
    sh_cfg = _global_shelf_cab(1, carcass_corner_style="miter")
    sh_diags = build_carcass_step_diagrams(sh_cfg)
    assert sh_diags[0].kind == "action"
    assert "left side" in sh_diags[0].title.lower()
    sh_mf = next(d for d in sh_diags if d.kind == "miter_fold")
    assert sum(1 for p in sh_mf.primitives if isinstance(p, PolyPrim)) > plain_polys
    for d in sh_diags:
        _assert_diagram_invariants(d)

    # 3. Miter + single-column door floor
    fl_cfg = _single_col_door_floor_cab(carcass_corner_style="miter")
    fl_diags = build_carcass_step_diagrams(fl_cfg)
    assert fl_diags[0].kind == "action"
    assert "floor" in fl_diags[0].title.lower()
    fl_mf = next(d for d in fl_diags if d.kind == "miter_fold")
    assert sum(1 for p in fl_mf.primitives if isinstance(p, PolyPrim)) > plain_polys
    for d in fl_diags:
        _assert_diagram_invariants(d)

    # 4. Miter + dividers + shelf: inner panels persist inside miter_fold
    div_cfg = _outer_col_shelf_cab(carcass_corner_style="miter")
    div_diags = build_carcass_step_diagrams(div_cfg)
    assert div_diags[0].kind == "action"
    div_mf = next(d for d in div_diags if d.kind == "miter_fold")
    assert sum(1 for p in div_mf.primitives if isinstance(p, PolyPrim)) > plain_polys
    for d in div_diags:
        _assert_diagram_invariants(d)


def test_m5_thin_stock_side_end_spacer_labels():
    """Thin stock (< 15 mm) side end rows print 'spacer 4 mm PAST end · slot 6'
    instead of 'flush 6'."""
    cfg = CabinetConfig(
        width=600.0, height=700.0, depth=450.0,
        side_thickness=12.0, bottom_thickness=12.0, top_thickness=12.0, shelf_thickness=12.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        fixed_shelf_positions=(350.0,),
    )
    plan = build_assembly_plan(cfg, cabinet_name="thin_12")
    side = next(p for p in plan.panels if p.canonical == "side")
    for hand in ("left", "right", ""):
        diag = build_face_mortise_card(side, side_hand=hand)
        _assert_diagram_invariants(diag)
        joined = " | ".join(p.text for p in diag.primitives if isinstance(p, TextPrim))
        assert "spacer 4 mm PAST end · slot 6" in joined
        assert "spacer 4 mm PAST end · slot 694" in joined
        assert "flush 6" not in joined
        assert "flush 694" not in joined


def test_stopped_side_rear_rabbet_hatch():
    """Passing back_capture_stop_margin > 0 stops the side rear rabbet/dado
    cutaway polygon inside both panel ends."""
    cfg = _plain_box(back_capture="rabbet")
    side = next(p for p in build_assembly_plan(cfg).panels if p.canonical == "side")
    d_full = build_face_mortise_card(side, back_capture_stop_margin=0.0)
    d_stop = build_face_mortise_card(side, back_capture_stop_margin=24.0)
    _assert_diagram_invariants(d_full)
    _assert_diagram_invariants(d_stop)

    poly_full = next(p for p in d_full.primitives if isinstance(p, PolyPrim) and p.fill == "#dfd2b5")
    poly_stop = next(p for p in d_stop.primitives if isinstance(p, PolyPrim) and p.fill == "#dfd2b5")
    span_full = max(x for x, _ in poly_full.points) - min(x for x, _ in poly_full.points)
    span_stop = max(x for x, _ in poly_stop.points) - min(x for x, _ in poly_stop.points)
    assert span_stop < span_full - 4.0


def test_drawer_box_diagram_mixed_lap_and_mixed_back_machining_order_invariant():
    """Mixed front-lapping + side-lapping boxes emit a MIXED corner lap subtitle,
    and mixed back_machining specs are strictly order-invariant."""
    from types import SimpleNamespace

    cfg_lock = _plain_box(
        drawer_joinery=DrawerJoineryStyle.DRAWER_LOCK,
        drawer_slide="blum_tandem_550h",
        openings=[OpeningConfig(height_mm=220.0, opening_type="drawer")],
    )
    cfg_hl = _plain_box(
        drawer_joinery=DrawerJoineryStyle.HALF_LAP,
        drawer_slide="accuride_3832",
        openings=[OpeningConfig(height_mm=220.0, opening_type="drawer")],
    )
    boxes = build_drawer_box_plans(cfg_lock) + build_drawer_box_plans(cfg_hl)
    d1 = build_drawer_box_diagram(boxes)
    d2 = build_drawer_box_diagram(list(reversed(boxes)))
    assert d1 is not None and d1 == d2
    _assert_diagram_invariants(d1)
    joined = " | ".join(p.text for p in d1.primitives if isinstance(p, TextPrim))
    assert "MIXED corner lap" in joined

    # Distinct back_machining specs must be strictly order-invariant
    b_a = SimpleNamespace(
        laps_front=True, joinery="drawer_lock", bottom_thickness=6.0,
        dado_depth=6.0, dado_inset=13.0, lip=3.2, engagement=0.0,
        back_machining=SimpleNamespace(
            notch_min_width_mm=35.0, notch_height_mm=13.0,
            hook_bore_diameter_mm=6.0, hook_bore_depth_mm=10.0,
            template_part="T65.1600.01",
        ),
    )
    b_b = SimpleNamespace(
        laps_front=True, joinery="drawer_lock", bottom_thickness=6.0,
        dado_depth=6.0, dado_inset=13.0, lip=3.2, engagement=0.0,
        back_machining=SimpleNamespace(
            notch_min_width_mm=33.0, notch_height_mm=14.0,
            hook_bore_diameter_mm=6.0, hook_bore_depth_mm=12.0,
            template_part="ALT.JIG",
        ),
    )
    dm1 = build_drawer_box_diagram([b_a, b_b])
    dm2 = build_drawer_box_diagram([b_b, b_a])
    assert dm1 is not None and dm1 == dm2
    _assert_diagram_invariants(dm1)
    m_texts = " | ".join(p.text for p in dm1.primitives if isinstance(p, TextPrim))
    assert "mixed" in m_texts.lower()


def test_pdf_safe_text_unified_winansi_and_fallback():
    """Unified _pdf_safe_text maps minus, arrows, checkboxes, bullets, approx,
    and replaces unsupported CJK/emoji cleanly for cp1252/Helvetica."""
    assert _pdf_safe_text("L↔R → ← ↑ ↓ ≥ ≤ − ≈") == "L<->R -> <- ^ v >= <= - ~"
    assert _pdf_safe_text("☐ ☑ ✓ ✗ • ● ○ ■ ◗ ▭") == "[ ] [x] [x] x * * o # * []"
    assert _pdf_safe_text('5⅝″') == '55/8"'
    cjk_emoji = _pdf_safe_text("Cabinet 日本 🪚 OK")
    cjk_emoji.encode("cp1252")  # must never raise UnicodeEncodeError
    assert "Cabinet" in cjk_emoji and "OK" in cjk_emoji
    assert "?" in cjk_emoji


def test_qa_multi_tier_pill_no_overlap_compact_subtitle_and_rabbet_batten_clearance():
    """Lock in visual QA fixes:
    1. Multi-shelf wide side (3 shelves, side_hand='right' & 'left'): zero overlap among bottom dim pills.
    2. Compact handed side with bench_face_label: subtitle never collides with top-right badge.
    3. BACK: rabbet label clears rear grey batten boxes cleanly.
    """
    # 1. kid2-shelf step-tall geometry: 1119.2 x 330 x 18 mm, 3 shelves (275.3, 550.6, 825.9)
    tall_cfg = CabinetConfig(
        width=600.0, height=1119.2, depth=330.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        fixed_shelf_positions=(275.3, 550.6, 825.9),
    )
    tall_side = next(p for p in build_assembly_plan(tall_cfg).panels if p.canonical == "side")
    for hand in ("right", "left"):
        d = build_face_mortise_card(tall_side, side_hand=hand)
        _assert_diagram_invariants(d)
        pill_rects = [
            (p.x, p.y, p.x + p.w, p.y + p.h)
            for p in d.primitives
            if isinstance(p, RectPrim) and p.fill == "#ffffff" and p.stroke == "#334155"
        ]
        assert len(pill_rects) == 3
        for i in range(len(pill_rects)):
            for j in range(i + 1, len(pill_rects)):
                assert not _rects_overlap(pill_rects[i], pill_rects[j], pad=1.0), (
                    f"Bottom dim pills overlapped on {hand} side: {pill_rects[i]} vs {pill_rects[j]}"
                )

    # 2. Compact 2-up handed side with bench_face_label duplicating badge
    kc_cfg = _global_shelf_cab(n_shelves=1, width=600.0, height=690.0, depth=600.0)
    kc_side = next(p for p in build_assembly_plan(kc_cfg).panels if p.canonical == "side")
    for hand, lbl in (("left", "Left side · INNER UP"), ("right", "Right side · INNER UP")):
        d = build_face_mortise_card(kc_side, side_hand=hand, bench_face_label=lbl)
        _assert_diagram_invariants(d)
        badge_rect = next(
            p for p in d.primitives
            if isinstance(p, RectPrim) and p.y == 6.0 and p.h == 15.0
        )
        sub_prim = next(
            p for p in d.primitives
            if isinstance(p, TextPrim) and abs(p.y - 26.8) < 0.5
        )
        sub_right = sub_prim.x + len(sub_prim.text) * 4.9
        assert sub_right < badge_rect.x - 4.0, (
            f"Subtitle {sub_prim.text!r} (right={sub_right}) collides with badge x={badge_rect.x}"
        )

    # 3. Rabbeted asymmetric side: BACK: rabbet label present and clear of grey batten rear boxes
    asym_cfg = CabinetConfig(
        width=1200.0, height=800.0, depth=500.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        back_capture="rabbet",
        columns=[
            ColumnConfig(width_mm=380.0, openings=(OpeningConfig(height_mm=764.0, opening_type="open"),), fixed_shelf_positions=(320.0,)),
            ColumnConfig(width_mm=380.0, openings=(OpeningConfig(height_mm=764.0, opening_type="open"),)),
            ColumnConfig(width_mm=368.0, openings=(OpeningConfig(height_mm=764.0, opening_type="door"),), fixed_shelf_positions=(320.0,)),
        ],
    )
    asym_plan = build_assembly_plan(asym_cfg)
    asym_side = next(p for p in asym_plan.panels if p.canonical == "side")
    d_l = build_face_mortise_card(asym_side, side_hand="left", back_capture_stop_margin=12.0)
    _assert_diagram_invariants(d_l)
    bk = next(p for p in d_l.primitives if isinstance(p, TextPrim) and "rabbet" in p.text.lower())
    # Verify rabbet text does not overlap any batten polygon top-most vertices
    batten_polys = [p for p in d_l.primitives if isinstance(p, PolyPrim) and p.fill in ("#cbd5e1", "#94a3b8", "#64748b")]
    assert batten_polys
    bk_w = len(bk.text) * 5.4
    bk_box = (bk.x - bk_w * 0.5, bk.y - 9.0, bk.x + bk_w * 0.5, bk.y + 2.0)
    for bp in batten_polys:
        xs = [pt[0] for pt in bp.points]
        ys = [pt[1] for pt in bp.points]
        pbox = (min(xs), min(ys), max(xs), max(ys))
        assert not _rects_overlap(bk_box, pbox, pad=0.5), f"BACK label {bk} clipped batten {pbox}"

    # 4. Compact rabbeted Left side (kapex_center geometry): rabbet text stays clear of grey batten
    kc_rab = _global_shelf_cab(n_shelves=1, width=600.0, height=690.0, depth=600.0, back_capture="rabbet")
    kc_rab_side = next(p for p in build_assembly_plan(kc_rab).panels if p.canonical == "side")
    d_kc_l = build_face_mortise_card(kc_rab_side, side_hand="left", back_capture_stop_margin=12.0)
    _assert_diagram_invariants(d_kc_l)
    bk_kc = next(p for p in d_kc_l.primitives if isinstance(p, TextPrim) and "rabbet" in p.text.lower())
    kc_bat_polys = [
        p for p in d_kc_l.primitives
        if isinstance(p, PolyPrim) and p.fill in ("#cbd5e1", "#94a3b8", "#64748b")
    ]
    assert kc_bat_polys
    bk_kc_w = len(bk_kc.text) * 5.2
    bk_kc_box = (bk_kc.x - bk_kc_w * 0.5, bk_kc.y - 9.0, bk_kc.x + bk_kc_w * 0.5, bk_kc.y + 2.0)
    # Check against horizontal slices of batten polygon edges (no text center inside batten X span at bk_kc.y)
    bat_xs_at_y = []
    for bp in kc_bat_polys:
        pts = bp.points
        for i in range(len(pts)):
            p0, p1 = pts[i], pts[(i + 1) % len(pts)]
            if (p0[1] <= bk_kc.y <= p1[1]) or (p1[1] <= bk_kc.y <= p0[1]):
                if abs(p1[1] - p0[1]) > 1e-6:
                    t = (bk_kc.y - p0[1]) / (p1[1] - p0[1])
                    bat_xs_at_y.append(p0[0] + t * (p1[0] - p0[0]))
    if bat_xs_at_y:
        assert bk_kc_box[2] < min(bat_xs_at_y) - 1.0 or bk_kc_box[0] > max(bat_xs_at_y) + 1.0, (
            f"Interior rabbet label {bk_kc} clipped grey batten X-span [{min(bat_xs_at_y)}, {max(bat_xs_at_y)}]"
        )

    # 5. Flipped Top with divider near CABINET LEFT (0) (right_bench geometry): leader must not cross CABINET LEFT (0)
    rb_cfg = CabinetConfig(
        width=1219.2, height=800.0, depth=600.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        back_capture="rabbet",
        columns=[
            ColumnConfig(width_mm=283.6, openings=(OpeningConfig(height_mm=764.0, opening_type="door"),)),
            ColumnConfig(width_mm=254.0, openings=(OpeningConfig(height_mm=764.0, opening_type="open"),)),
            ColumnConfig(width_mm=609.6, openings=(OpeningConfig(height_mm=764.0, opening_type="door"),)),
        ],
    )
    rb_top = next(p for p in build_assembly_plan(rb_cfg).panels if p.canonical == "top")
    d_rb_top = build_face_mortise_card(rb_top, mirror_pair=True)
    _assert_diagram_invariants(d_rb_top)
    cab_l = next(p for p in d_rb_top.primitives if isinstance(p, TextPrim) and "CABINET LEFT (0)" in p.text)
    cab_l_box = (cab_l.x - len(cab_l.text) * 5.2, cab_l.y - 9.0, cab_l.x, cab_l.y + 2.0)
    leaders = [
        p for p in d_rb_top.primitives
        if isinstance(p, LinePrim) and p.stroke == "#64748b" and abs(p.stroke_width - 0.65) < 0.05
    ]
    for ln in leaders:
        for k in range(1, 7):
            t = k / 7.0
            px = ln.x1 + (ln.x2 - ln.x1) * t
            py = ln.y1 + (ln.y2 - ln.y1) * t
            assert not (cab_l_box[0] <= px <= cab_l_box[2] and cab_l_box[1] <= py <= cab_l_box[3]), (
                f"Leader {ln} crossed CABINET LEFT (0) box {cab_l_box}"
            )
