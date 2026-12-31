"""Tests for section='interior' 1-up wall drilling cards (slides, shelf pins, fixed shelves)."""
from __future__ import annotations

import json
import pytest

from cabineteer.assembly import (
    build_assembly_plan,
    generate_assembly_html,
    generate_assembly_pdf,
)
from cabineteer.assembly_diagrams import (
    InteriorDrillingPlan,
    build_interior_drilling_plan,
    build_wall_drilling_card,
    render_diagram_svg,
)
from cabineteer.cabinet import CabinetConfig, ColumnConfig, OpeningConfig
from cabineteer.cli import build_parser
from cabineteer.joinery import DrawerJoineryStyle
from cabineteer.model import compile_cabinet


def _multi_bay_bench(*, box_thickness: float = 12.0, mirror: bool = False) -> CabinetConfig:
    """3-bay bench: 609.6 Movento/563H | 254 563H | 283.6 open cubby (or mirrored)."""
    wide_ops = [
        OpeningConfig(opening_type="drawer", height_mm=273.0, slide_key="blum_movento_769"),
        OpeningConfig(opening_type="drawer", height_mm=179.0, slide_key="blum_movento_769"),
        OpeningConfig(opening_type="drawer", height_mm=104.0, slide_key="blum_tandem_plus_563h"),
        OpeningConfig(opening_type="drawer", height_mm=104.0, slide_key="blum_tandem_plus_563h"),
        OpeningConfig(opening_type="drawer", height_mm=104.0, slide_key="blum_tandem_plus_563h"),
    ]
    narrow_ops = [
        OpeningConfig(opening_type="drawer", height_mm=h, slide_key="blum_tandem_plus_563h")
        for h in (273.0, 179.0, 104.0, 104.0, 104.0)
    ]
    cubby_ops = [OpeningConfig(opening_type="open", height_mm=764.0)]
    cols = [
        ColumnConfig(width_mm=609.6, openings=wide_ops),
        ColumnConfig(width_mm=254.0, openings=narrow_ops),
        ColumnConfig(width_mm=283.6, openings=cubby_ops),
    ]
    if mirror:
        cols = list(reversed(cols))
    return CabinetConfig(
        width=1219.2,
        height=800.0,
        depth=600.0,
        side_thickness=18.0,
        bottom_thickness=18.0,
        top_thickness=18.0,
        back_thickness=6.0,
        drawer_box_thickness=box_thickness,
        drawer_joinery=DrawerJoineryStyle.QQQ,
        adj_shelf_holes=True,
        columns=cols,
    )


def _fixed_shelf_door_drawer(*, adj_shelf_holes: bool = True) -> CabinetConfig:
    """Single-bay cabinet: door bay with Domino-fixed shelf at z_outer=285 + top drawer."""
    return CabinetConfig(
        width=609.6,
        height=690.0,
        depth=600.0,
        side_thickness=18.0,
        bottom_thickness=18.0,
        top_thickness=18.0,
        back_thickness=6.0,
        drawer_box_thickness=12.0,
        drawer_joinery=DrawerJoineryStyle.QQQ,
        adj_shelf_holes=adj_shelf_holes,
        fixed_shelf_positions=[285.0],
        openings=[
            OpeningConfig(opening_type="door_pair", height_mm=551.0),
            OpeningConfig(opening_type="drawer", height_mm=103.0, slide_key="blum_tandem_plus_563h"),
        ],
    )


def test_multi_bay_bench_drilling_plan_staggers_both_dividers():
    cfg = _multi_bay_bench(box_thickness=12.0, mirror=False)
    ac = compile_cabinet(cfg)
    plan = build_interior_drilling_plan(
        cfg,
        cabinet_name="left_bench",
        id_map={"side": "S1", "column_divider": "CD1"},
        assembled=ac,
    )
    assert isinstance(plan, InteriorDrillingPlan)
    # 3 bays -> 4 walls -> 6 active inside faces (W1, W2-L, W2-R, W3-L, W3-R, W4)
    assert len(plan.wall_cards) == 6
    titles = [c.title for c in plan.wall_cards]
    assert "[Part S1]" in titles[0] and "W1:" in titles[0]
    assert "[Part CD1]" in titles[1] and "W2-L:" in titles[1]
    assert "W2-R:" in titles[2]
    assert "W3-L:" in titles[3]
    assert "W3-R:" in titles[4]
    assert "[Part S1]" in titles[5] and "W4:" in titles[5]

    # Verify Movento 769 FLUSH (0 mm) on 12 mm sub-fronts & bottom-of-slide Z heights
    w1_svg = render_diagram_svg(plan.wall_cards[0], max_width_px=760.0)
    assert "0 mm FLUSH" in w1_svg
    assert "0 mm (floor)" in w1_svg
    assert "273 mm" in w1_svg
    assert "452 mm" in w1_svg
    assert "556 mm" in w1_svg
    assert "660 mm" in w1_svg
    assert "Z = RUNNER BOTTOM" in w1_svg

    # Both W2-R (slides vs slides) AND W3-L (slides vs Y=37 shelf pins) must stagger
    w2r_svg = render_diagram_svg(plan.wall_cards[2], max_width_px=760.0)
    w3l_svg = render_diagram_svg(plan.wall_cards[3], max_width_px=760.0)
    assert "STAGGER vs W2-L" in w2r_svg
    assert "STAGGER vs Y=37 PINS" in w3l_svg

    # Cubby cards use proper Ø5 x 10 mm deep (never 'O5 x 10') and outer side calls out 43 outer
    w3r_svg = render_diagram_svg(plan.wall_cards[4], max_width_px=760.0)
    w4_svg = render_diagram_svg(plan.wall_cards[5], max_width_px=760.0)
    assert "\u00d85 x 10 mm deep" in w3r_svg
    assert "O5 x 10" not in w3r_svg
    assert "43 outer" in w4_svg


def test_movento_thick_subfront_uses_3mm_setback():
    cfg = _multi_bay_bench(box_thickness=16.0, mirror=False)
    plan = build_interior_drilling_plan(cfg, cabinet_name="thick_box")
    assert plan is not None
    w1_svg = render_diagram_svg(plan.wall_cards[0], max_width_px=760.0)
    assert "0 mm FLUSH" not in w1_svg
    assert "Movento 769 (3 mm back)" in w1_svg


def test_mirrored_bench_swaps_staggered_faces_automatically():
    cfg = _multi_bay_bench(box_thickness=12.0, mirror=True)
    plan = build_interior_drilling_plan(cfg, cabinet_name="right_bench")
    assert plan is not None
    assert len(plan.wall_cards) == 6
    # On mirrored bench: Bay 0 = cubby, Bay 1 = 254 narrow, Bay 2 = 609.6 wide
    # So W2-R staggers vs Y=37 pins, and W3-L staggers vs W3-R
    w2r_svg = render_diagram_svg(plan.wall_cards[2], max_width_px=760.0)
    w3l_svg = render_diagram_svg(plan.wall_cards[3], max_width_px=760.0)
    assert "STAGGER vs Y=37 PINS" in w2r_svg
    assert "STAGGER vs W3-R" in w3l_svg


def test_fixed_shelf_suppresses_shelf_pins_and_uses_inside_floor_datum():
    cfg = _fixed_shelf_door_drawer()
    ac = compile_cabinet(cfg)
    plan = build_interior_drilling_plan(
        cfg, cabinet_name="kapex_center", id_map={"side": "S2"}, assembled=ac,
    )
    assert plan is not None
    assert len(plan.wall_cards) == 2
    assert "fixed shelf + 1 drawer(s)" in plan.summary_line
    left_svg = render_diagram_svg(plan.wall_cards[0], max_width_px=760.0)
    right_svg = render_diagram_svg(plan.wall_cards[1], max_width_px=760.0)
    assert "FIXED DOMINO SHELF (NO PINS)" in left_svg
    assert "267 mm" in left_svg  # 285 - 18 bottom_thickness = 267 mm inside-floor datum
    assert "551 mm" in left_svg  # top drawer runner bottom
    assert "SHELF PIN GRID" not in left_svg
    assert "FRONT is on RIGHT" in right_svg


def test_empty_cabinet_returns_none_and_raises_on_render():
    cfg = CabinetConfig(
        width=600.0,
        height=700.0,
        depth=400.0,
        adj_shelf_holes=False,
        fixed_shelf_positions=[],
        openings=[OpeningConfig(opening_type="open", height_mm=664.0)],
    )
    assert build_interior_drilling_plan(cfg, cabinet_name="empty_box") is None
    ap = build_assembly_plan(cfg, cabinet_name="empty_box")
    assert ap.interior_drilling is None
    with pytest.raises(ValueError, match="No interior drawer slides"):
        generate_assembly_html([ap], "Empty", section="interior")


def test_generate_assembly_html_and_pdf_section_interior():
    cfg_l = _multi_bay_bench(mirror=False)
    cfg_c = _fixed_shelf_door_drawer()
    plans = [
        build_assembly_plan(cfg_l, cabinet_name="left_bench"),
        build_assembly_plan(cfg_c, cabinet_name="kapex_center"),
    ]
    html = generate_assembly_html(
        plans, "kapex_test", section="interior", dry_fit_overrides=["test_code"],
    )
    assert "Interior Slide & Shelf-Pin Drilling" in html
    assert "BENCH SAFETY:" in html
    assert "ACKNOWLEDGED DRY-FIT OVERRIDES:" in html
    assert "left_bench" in html and "kapex_center" in html
    assert "<svg " in html

    try:
        pdf_bytes = generate_assembly_pdf(
            plans, "kapex_test", section="interior", dry_fit_overrides=["test_code"],
        )
    except ImportError:
        pytest.skip("reportlab not installed (lite mode)")
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000


def test_cli_accepts_section_interior():
    parser = build_parser()
    ns = parser.parse_args(["assembly", "demo_proj", "--section", "interior"])
    assert ns.section == "interior"


def test_mcp_generate_assembly_instructions_section_interior(tmp_path, monkeypatch):
    import asyncio
    from cabineteer import project as proj_mod
    from cabineteer import server as srv_mod

    monkeypatch.setenv("CABINETEER_DATA_DIR", str(tmp_path))
    p = proj_mod.CabinetProject(
        name="test_interior_proj",
        cabinets=[
            proj_mod.ProjectCabinet(name="bench", config=_multi_bay_bench()),
            proj_mod.ProjectCabinet(name="center", config=_fixed_shelf_door_drawer(adj_shelf_holes=False)),
        ],
    )
    proj_mod.save_project(p)

    loop = asyncio.new_event_loop()
    try:
        res = loop.run_until_complete(srv_mod._tool_generate_assembly_instructions({
            "project_name": "test_interior_proj",
            "section": "interior",
            "format": "html",
            "dry_run": False,
        }))
    finally:
        loop.close()
    raw = res[0].text if isinstance(res, list) else res
    data = json.loads(raw)
    assert data.get("ok", True) is not False
    assert data["section"] == "interior"
    html_path = data["files"]["html"]
    assert html_path.endswith("test_interior_proj_interior_drilling.html")
    content = open(html_path, encoding="utf-8").read()
    assert "Interior Slide & Shelf-Pin Drilling" in content
