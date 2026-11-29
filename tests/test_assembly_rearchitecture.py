"""Tests for the visual-first assembly instruction rearchitecture.

Covers:
1. Enriched data model (MortiseRow layout_line/batten_offset/batten_side/face_side,
   PanelMortiseMap front_edge/ref_face/back_capture_tag, AssemblyStep.why,
   AssemblyPlan.step_diagrams & metadata).
2. Exact DF 500 batten math (standard >= 15 mm vs thin < 15 mm) and the 2 mm
   L<->R mirror trap.
3. All 5 physical carcass glue-up topologies + captive dado back.
4. Self-sufficient SVG/PDF mortise maps (FRONT, REF FACE, TIGHT, BATTEN, slot,
   back-capture indicator).
5. Project-level deduplication (one-time Registration, mirror-pair handling,
   deduplicated bench sequence with 3 Gawande gates + Per-cabinet deltas +
   Shop Reference & Why, Part II batch drawer boxes).
6. Section split ("all" | "carcass" | "drawers") across assembly.py, server.py,
   and cli.py, plus server.py id_map box part IDs and differing-drawer signature fix.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

from cabineteer.assembly import (
    AssemblyPlan,
    _find_mirror_sources,
    _is_mirror_pair,
    _panel_svg,
    _pdf_safe,
    build_assembly_plan,
    generate_assembly_html,
)
from cabineteer.cabinet import CabinetConfig, ColumnConfig, OpeningConfig
from cabineteer.joinery import CarcassJoinery, DrawerJoineryStyle


def _kapex_plans() -> list[AssemblyPlan]:
    """Synthetic replica of the 3-cabinet kapex_miter_station geometry
    (left_bench, kapex_center, right_bench — exact L<->R mirror pair + center)."""
    left_cfg = CabinetConfig(
        width=1219.2, height=800.0, depth=600.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        back_capture="rabbet", leg_count=4,
        drawer_box_thickness=12.0, drawer_box_prefinished=True,
        columns=[
            ColumnConfig(width_mm=609.6, openings=(
                OpeningConfig(height_mm=273.0, opening_type="drawer", slide_key="blum_movento_769"),
                OpeningConfig(height_mm=179.0, opening_type="drawer", slide_key="blum_movento_769"),
                OpeningConfig(height_mm=104.0, opening_type="drawer"),
            )),
            ColumnConfig(width_mm=254.0, openings=(
                OpeningConfig(height_mm=273.0, opening_type="drawer"),
                OpeningConfig(height_mm=179.0, opening_type="drawer"),
                OpeningConfig(height_mm=104.0, opening_type="drawer"),
            )),
            ColumnConfig(width_mm=283.6, openings=(
                OpeningConfig(height_mm=764.0, opening_type="door"),
            )),
        ],
    )
    center_cfg = CabinetConfig(
        width=609.6, height=690.0, depth=600.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        back_capture="rabbet", leg_count=4,
        drawer_box_thickness=12.0, drawer_box_prefinished=True,
        fixed_shelf_positions=(285.0,),
        openings=(
            OpeningConfig(height_mm=103.0, opening_type="drawer"),
            OpeningConfig(height_mm=551.0, opening_type="door"),
        ),
    )
    right_cfg = CabinetConfig(
        width=1219.2, height=800.0, depth=600.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        back_capture="rabbet", leg_count=4,
        drawer_box_thickness=12.0, drawer_box_prefinished=True,
        columns=[
            ColumnConfig(width_mm=283.6, openings=(
                OpeningConfig(height_mm=764.0, opening_type="door"),
            )),
            ColumnConfig(width_mm=254.0, openings=(
                OpeningConfig(height_mm=273.0, opening_type="drawer"),
                OpeningConfig(height_mm=179.0, opening_type="drawer"),
                OpeningConfig(height_mm=104.0, opening_type="drawer"),
            )),
            ColumnConfig(width_mm=609.6, openings=(
                OpeningConfig(height_mm=273.0, opening_type="drawer", slide_key="blum_movento_769"),
                OpeningConfig(height_mm=179.0, opening_type="drawer", slide_key="blum_movento_769"),
                OpeningConfig(height_mm=104.0, opening_type="drawer"),
            )),
        ],
    )
    return [
        build_assembly_plan(left_cfg, cabinet_name="left_bench"),
        build_assembly_plan(center_cfg, cabinet_name="kapex_center"),
        build_assembly_plan(right_cfg, cabinet_name="right_bench"),
    ]


class TestEnrichedDataModelAndBattenMath:
    def test_kapex_batten_and_slot_math_respects_mirror_trap(self):
        left, center, right = _kapex_plans()

        # left_bench bottom: dividers at 609.6 and 881.6; slots at +10 mm.
        l_bot = next(p for p in left.panels if p.canonical == "bottom")
        l_divs = [r for r in l_bot.rows if r.kind == "face"]
        assert [(r.layout_line, r.batten_offset, round(r.offset, 1)) for r in l_divs] == [
            (609.6, 609.6, 619.6),
            (881.6, 881.6, 891.6),
        ]
        assert all(r.batten_side == "left" for r in l_divs)
        assert l_bot.front_edge == "bottom"
        assert l_bot.ref_face == "OUTSIDE"
        assert "rabbet" in l_bot.back_capture_tag

        # right_bench bottom: exact LEFT-face batten lines 283.6 & 555.6;
        # slots 293.6 & 565.6 (NOT naive mirrored slot 1183.2 - 619.6 = 563.6!).
        r_bot = next(p for p in right.panels if p.canonical == "bottom")
        r_divs = [r for r in r_bot.rows if r.kind == "face"]
        assert [(r.layout_line, r.batten_offset, round(r.offset, 1)) for r in r_divs] == [
            (283.6, 283.6, 293.6),
            (555.6, 555.6, 565.6),
        ]

        # kapex_center shelf on side: layout_line = 285.0, batten = 285.0, slot = 295.0.
        c_side = next(p for p in center.panels if p.canonical == "side")
        c_sh = next(r for r in c_side.rows if "shelf" in r.label)
        assert c_sh.layout_line == pytest.approx(285.0)
        assert c_sh.batten_offset == pytest.approx(285.0)
        assert c_sh.offset == pytest.approx(295.0)
        assert c_sh.batten_side == "below"
        assert c_side.front_edge == "left"
        assert c_side.ref_face == "INNER FACE"

    def test_divider_shelf_batten_math(self):
        cfg = CabinetConfig(
            width=800, height=700, depth=457,
            columns=[
                ColumnConfig(width_mm=373, openings=(), fixed_shelf_positions=(320.0,)),
                ColumnConfig(width_mm=373, openings=()),
            ],
        )
        plan = build_assembly_plan(cfg)
        div = next(p for p in plan.panels if p.canonical == "column_divider")
        row = next(r for r in div.rows if r.kind == "face")
        assert row.layout_line == pytest.approx(320.0 - 18.0)
        assert row.batten_offset == pytest.approx(320.0 - 18.0)
        assert row.offset == pytest.approx(320.0 - 18.0 + 10.0)
        assert row.batten_side == "below"
        assert row.face_side == "left face"
        assert div.ref_face == "LEFT FACE"

    def test_thin_stock_batten_shifts_short_of_layout_line(self):
        cfg = CabinetConfig(
            width=800, height=700, depth=457,
            side_thickness=12.0, top_thickness=12.0, bottom_thickness=12.0,
            shelf_thickness=12.0,
            fixed_shelf_positions=(300.0,),
        )
        plan = build_assembly_plan(cfg)
        side = next(p for p in plan.panels if p.canonical == "side")
        sh = next(r for r in side.rows if "shelf" in r.label)
        assert sh.layout_line == pytest.approx(300.0)
        # 12 mm stock: t/2 = 6 mm, so batten shifts 10 - 6 = 4 mm short -> 296 mm.
        assert sh.batten_offset == pytest.approx(296.0)
        assert sh.offset == pytest.approx(306.0)

    def test_step_diagrams_and_plan_metadata_populated(self):
        left, center, _right = _kapex_plans()
        assert len(left.step_diagrams) >= 4
        assert len(center.step_diagrams) >= 4
        assert left.back_capture == "rabbet"
        assert left.width == pytest.approx(1219.2)
        assert left.height == pytest.approx(800.0)
        assert left.depth == pytest.approx(600.0)
        assert left.drawer_box_prefinished is True
        assert any(s.why for s in left.steps)


class TestGlueUpTopologies:
    @staticmethod
    def _glue_text(cfg: CabinetConfig) -> str:
        plan = build_assembly_plan(cfg)
        st = next(s for s in plan.steps if s.title.startswith("Glue up"))
        return " ".join((st.title, st.body) + tuple(st.checklist))

    def test_1_plain_box_one_stage(self):
        txt = self._glue_text(CabinetConfig(width=800, height=700, depth=457))
        assert "ONE stage" in txt
        assert "STAGE 1" not in txt
        assert "never onto the tenon" in txt and "swells" in txt

    def test_2_side_to_side_shelf_lays_left_side_flat(self):
        txt = self._glue_text(CabinetConfig(
            width=600, height=700, depth=500, fixed_shelf_positions=(300.0,)))
        assert "STAGE 1" in txt and "STAGE 2" in txt
        assert "left side flat" in txt
        assert "lower right side" in txt

    def test_2b_single_col_door_floor_uses_side_down_staging(self):
        cfg = CabinetConfig(
            width=600, height=760, depth=500,
            openings=(
                OpeningConfig(height_mm=250.0, opening_type="drawer"),
                OpeningConfig(height_mm=474.0, opening_type="door"),
            ),
        )
        txt = self._glue_text(cfg)
        assert "STAGE 1" in txt and "STAGE 2" in txt
        assert "left side flat" in txt

    def test_3_dividers_only(self):
        cfg = CabinetConfig(
            width=900, height=760, depth=500,
            columns=[
                ColumnConfig(width_mm=423.0, openings=()),
                ColumnConfig(width_mm=423.0, openings=()),
            ],
        )
        txt = self._glue_text(cfg)
        assert "STAGE 1" in txt and "STAGE 2" in txt
        assert "Glue dividers into BOTTOM" in txt
        assert "bring both sides" in txt

    def test_4_between_divider_shelf_subassembly_first(self):
        cfg = CabinetConfig(
            width=1200, height=760, depth=500,
            columns=[
                ColumnConfig(width_mm=376.0, openings=()),
                ColumnConfig(width_mm=376.0, openings=(), fixed_shelf_positions=(350.0,)),
                ColumnConfig(width_mm=376.0, openings=()),
            ],
        )
        txt = self._glue_text(cfg)
        assert "STAGE 1" in txt and "STAGE 2" in txt
        assert "between its bounding dividers FIRST" in txt

    def test_5_outer_column_shelf(self):
        cfg = CabinetConfig(
            width=800, height=700, depth=457,
            columns=[
                ColumnConfig(width_mm=373.0, openings=(), fixed_shelf_positions=(320.0,)),
                ColumnConfig(width_mm=373.0, openings=()),
            ],
        )
        txt = self._glue_text(cfg)
        assert "STAGE 1" in txt and "STAGE 2" in txt
        assert "into divider faces" in txt
        assert "outer shelf/floor ends" in txt

    def test_captive_dado_back_explicit_in_glue_up(self):
        cfg = CabinetConfig(
            width=800, height=700, depth=457,
            back_capture="dado",
            columns=[
                ColumnConfig(width_mm=373.0, openings=()),
                ColumnConfig(width_mm=373.0, openings=()),
            ],
        )
        txt = self._glue_text(cfg)
        assert "BEFORE closing the final side" in txt
        assert "cannot go in afterwards" in txt


class TestSelfSufficientMapsAndMirrorDedup:
    def test_panel_svg_contains_all_self_sufficient_cues(self):
        left, _center, _right = _kapex_plans()
        bot = next(p for p in left.panels if p.canonical == "bottom")
        svg = _panel_svg(bot)
        assert "FRONT" in svg
        assert "REF FACE: OUTSIDE" in svg
        assert "TIGHT" in svg
        assert "609.6 mm" in svg
        assert "881.6 mm" in svg
        assert "slot 619.6" in svg
        assert "slot 891.6" in svg
        assert "rabbet 6×6" in svg

    def test_mirror_pair_detected_and_deduplicated_safely(self):
        plans = _kapex_plans()
        assert _is_mirror_pair(plans[0], plans[2]) is True
        assert _is_mirror_pair(plans[0], plans[1]) is False
        assert _find_mirror_sources(plans) == {2: 0}

        html = generate_assembly_html(plans, "kapex_test")
        # Registration printed ONCE per project (not 3x).
        assert html.count("Registration — how the two halves") == 1
        # Mirror callout present and right_bench still prints its exact batten lines.
        assert "Mirrors left_bench" in html
        assert "283.6 mm" in html and "555.6 mm" in html
        assert "slot 293.6" in html and "slot 565.6" in html
        # Bench sequence printed ONCE with 3 Gawande gates & Shop Reference.
        assert html.count("Carcass Bench Sequence") == 1
        assert "GATE 1" in html
        assert "GATE 2" in html
        assert "GATE 3" in html
        assert "Shop Reference &amp; Why" in html
        # Part II drawer boxes printed ONCE with 1 batch sequence.
        assert html.count("Part II — Drawer boxes") == 1
        assert html.count("Box step 1") == 1

    def test_pdf_page_budget_and_winansi_safety(self):
        pytest.importorskip("reportlab")
        from cabineteer.assembly import generate_assembly_pdf

        plans = _kapex_plans()
        pdf_all = generate_assembly_pdf(plans, "kapex_test", section="all")
        pdf_car = generate_assembly_pdf(plans, "kapex_test", section="carcass")
        pdf_drw = generate_assembly_pdf(plans, "kapex_test", section="drawers")

        n_all = len(re.findall(rb"/Type\s*/Page\b", pdf_all))
        n_car = len(re.findall(rb"/Type\s*/Page\b", pdf_car))
        n_drw = len(re.findall(rb"/Type\s*/Page\b", pdf_drw))
        assert n_all <= 12, f"Expected <= 12 pages for kapex_all, got {n_all}"
        assert n_car <= 10, f"Expected <= 10 pages for kapex_carcass, got {n_car}"
        assert n_drw <= 3, f"Expected <= 3 pages for kapex_drawers, got {n_drw}"
        # _pdf_safe converts all non-WinAnsi symbols cleanly.
        assert _pdf_safe("L↔R → ≥ 10 ☐ ● ○") == "L<->R -> >= 10 [ ] * o"


class TestSectionsServerAndCli:
    def test_section_split_in_html_and_pdf(self):
        plans = _kapex_plans()
        car_html = generate_assembly_html(plans, "p", section="carcass")
        assert "Part I — Carcass" in car_html
        assert "Part II — Drawer boxes" not in car_html

        drw_html = generate_assembly_html(plans, "p", section="drawers")
        assert "Part II — Drawer boxes" in drw_html
        assert "Part I — Carcass" not in drw_html

        with pytest.raises(ValueError, match="section"):
            generate_assembly_html(plans, "p", section="invalid")

        plain = [build_assembly_plan(CabinetConfig(width=600, height=700, depth=450))]
        with pytest.raises(ValueError, match="No drawer boxes"):
            generate_assembly_html(plain, "p", section="drawers")

    def test_server_section_filenames_box_ids_and_distinct_drawer_stacks(
        self, tmp_path, monkeypatch
    ):
        from cabineteer import project as pmod
        from cabineteer.server import (
            _tool_design_project,
            _tool_generate_assembly_instructions,
        )

        monkeypatch.setattr(pmod, "project_dir", lambda: tmp_path / "proj")
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        # Two identical carcasses with DIFFERENT drawer stacks must NOT collapse
        # and drop the second cabinet's drawer boxes.
        cabinets = [
            {"name": "cab_a", "config": {
                "width": 600, "height": 760, "depth": 500,
                "carcass_joinery": "floating_tenon",
                "drawer_config": [[362, "drawer"], [362, "drawer"]],
            }},
            {"name": "cab_b", "config": {
                "width": 600, "height": 760, "depth": 500,
                "carcass_joinery": "floating_tenon",
                "drawer_config": [[200, "drawer"], [262, "drawer"], [262, "drawer"]],
            }},
        ]
        def _run(coro):
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(coro)
            finally:
                loop.close()

        _run(_tool_design_project({"name": "sec_test", "cabinets": cabinets}))

        # section="all" -> _assembly.html
        res_all = _run(_tool_generate_assembly_instructions({
            "project_name": "sec_test", "format": "html", "section": "all"}))
        p_all = json.loads(res_all[0].text)
        assert p_all["section"] == "all"
        assert len(p_all["designs"]) == 2
        assert p_all["files"]["html"].endswith("sec_test_assembly.html")

        # section="carcass" -> _carcass_assembly.html
        res_car = _run(_tool_generate_assembly_instructions({
            "project_name": "sec_test", "format": "html", "section": "carcass"}))
        p_car = json.loads(res_car[0].text)
        assert p_car["section"] == "carcass"
        assert p_car["files"]["html"].endswith("sec_test_carcass_assembly.html")

        # section="drawers" -> _drawer_boxes.html with cutlist box part IDs (DS/DF/DB)
        res_drw = _run(_tool_generate_assembly_instructions({
            "project_name": "sec_test", "format": "html", "section": "drawers"}))
        p_drw = json.loads(res_drw[0].text)
        assert p_drw["section"] == "drawers"
        assert p_drw["files"]["html"].endswith("sec_test_drawer_boxes.html")
        drw_html = Path(p_drw["files"]["html"]).read_text(encoding="utf-8")
        assert "5 total" in drw_html
        assert re.search(r"D[SFB]\d+|BB\d+", drw_html), "Expected drawer-box cutlist part IDs"

    def test_server_box_part_ids_distinguish_heights_and_bottom_thicknesses(
        self, tmp_path, monkeypatch
    ):
        """Regression for verifier #13 bug 2: different side heights and
        same-outline 12 mm vs 6 mm bottoms must get distinct cutlist IDs."""
        from cabineteer import project as pmod
        from cabineteer.server import (
            _tool_design_project,
            _tool_generate_assembly_instructions,
        )

        monkeypatch.setattr(pmod, "project_dir", lambda: tmp_path / "proj")
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        # Wide 560 mm column: 300 mm tall opening gets 12 mm heavy bottom,
        # 104 mm shallow opening gets 6 mm bottom — identical bottom L×W!
        cabinets = [{
            "name": "mixed_bot", "config": {
                "width": 596, "height": 760, "depth": 560,
                "carcass_joinery": "floating_tenon",
                "drawer_box_thickness": 12.0,
                "columns": [{
                    "width_mm": 560,
                    "openings": [
                        [300, "drawer"],
                        [180, "drawer"],
                        [104, "drawer"],
                    ],
                }],
            },
        }]

        def _run(coro):
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(coro)
            finally:
                loop.close()

        _run(_tool_design_project({"name": "mix_id", "cabinets": cabinets}))
        res = _run(_tool_generate_assembly_instructions({
            "project_name": "mix_id", "format": "html", "section": "drawers"}))
        payload = json.loads(res[0].text)
        html = Path(payload["files"]["html"]).read_text(encoding="utf-8")
        # Extract all DB<n> IDs in the drawer table; expect >= 3 distinct side
        # heights and >= 2 distinct bottom IDs (12 mm vs 6 mm).
        ids = sorted(set(re.findall(r"DB\d+", html)))
        assert len(ids) >= 8, f"Expected distinct side/front/back/bottom IDs, got {ids}"

    def test_cli_assembly_section_flag(self, monkeypatch):
        from cabineteer import cli

        captured = {}

        def fake_run_tool(name, args, *, drop_none=True):
            captured["name"] = name
            captured["args"] = {k: v for k, v in args.items() if v is not None} if drop_none else dict(args)
            return 0

        monkeypatch.setattr(cli, "_run_tool", fake_run_tool)
        rc = cli.main(["assembly", "my_proj", "--section", "drawers"])
        assert rc == 0
        assert captured["name"] == "generate_assembly_instructions"
        assert captured["args"] == {"project_name": "my_proj", "section": "drawers"}

        captured.clear()
        rc2 = cli.main(["assembly", "my_proj"])
        assert rc2 == 0
        assert captured["args"] == {"project_name": "my_proj"}


class TestOperationGroupedMortising:
    """Verify Pass 1 (Edge Mortising) + Pass 2 (3D Face Mortising) layout."""

    def test_edge_schedule_keeps_all_edge_only_part_ids_and_skips_edge_only_face_cards(self):
        from cabineteer.assembly import (
            _edge_mortise_schedule,
            _group_face_mortise_cards,
        )

        cfg = CabinetConfig(
            width=609.6, height=690.0, depth=600.0,
            carcass_joinery=CarcassJoinery.FLOATING_TENON,
            fixed_shelf_positions=(285.0,),
        )
        id_map = {"side": "S1", "bottom": "B1", "top": "T1", "shelf_1": "SH1"}
        plan = build_assembly_plan(cfg, cabinet_name="center", id_map=id_map)

        sched = _edge_mortise_schedule(plan)
        assert [r["part_id"] for r in sched] == ["B1", "T1", "SH1"]
        assert [r["ref_face"] for r in sched] == ["OUTSIDE", "OUTSIDE", "UNDERSIDE"]

        # Only `side` has face rows; bottom/top/shelf are edge-only and get NO face card.
        cards, reused = _group_face_mortise_cards(plan, {})
        assert reused == {}
        assert len(cards) == 1
        assert cards[0]["pm"].canonical == "side"
        assert cards[0]["diagram"] is not None

        html = generate_assembly_html([plan], "center_test")
        assert "Pass 1 — Edge mortising" in html
        assert "Pass 2 — Face mortising" in html
        for pid in ("S1", "B1", "T1", "SH1"):
            assert pid in html

    def test_identical_bottom_and_top_combine_into_one_paired_3d_card(self):
        from cabineteer.assembly import _can_pair_bottom_top, _group_face_mortise_cards

        left, _center, right = _kapex_plans()
        l_bot = next(p for p in left.panels if p.canonical == "bottom")
        l_top = next(p for p in left.panels if p.canonical == "top")
        assert _can_pair_bottom_top(l_bot, l_top) is True

        seen: dict = {}
        l_cards, l_reused = _group_face_mortise_cards(left, seen)
        assert l_reused == {}
        # 1 paired bottom+top + 1 side = 2 cards (column divider is edge-only!)
        assert len(l_cards) == 2
        paired = next(c for c in l_cards if c["paired_pm"] is not None)
        assert "TOP FACE UP" in paired["bench_face_label"]
        assert "UNDERSIDE UP" in paired["bench_face_label"]
        assert paired["is_wide"] is True

        # right_bench reuses side from left_bench and emits ONE paired bottom+top card.
        r_cards, r_reused = _group_face_mortise_cards(right, seen, mirror_pair=True)
        assert "left_bench" in r_reused
        assert len(r_cards) == 1
        assert r_cards[0]["paired_pm"] is not None

    def test_differing_under_top_pocket_keeps_bottom_and_top_separate(self):
        from cabineteer.assembly import _can_pair_bottom_top, _group_face_mortise_cards

        cfg = CabinetConfig(
            width=900, height=700, depth=500,
            back_capture="pocket", back_style="under_top",
            columns=[
                ColumnConfig(width_mm=423.0, openings=()),
                ColumnConfig(width_mm=423.0, openings=()),
            ],
        )
        plan = build_assembly_plan(cfg, "under_top_cab")
        bot = next(p for p in plan.panels if p.canonical == "bottom")
        top = next(p for p in plan.panels if p.canonical == "top")
        assert _can_pair_bottom_top(bot, top) is False
        cards, _ = _group_face_mortise_cards(plan, {})
        bt_cards = [c for c in cards if c["pm"].canonical in ("bottom", "top")]
        assert len(bt_cards) == 2
        assert all(c["paired_pm"] is None for c in bt_cards)

    def test_miter_cabinet_pass1_and_non_redundant_joint_census(self):
        from cabineteer.assembly import _joint_census_entries

        # Mitered 2-col: both 45 deg miter and 90 deg butt interior ends.
        cfg = CabinetConfig(
            width=1219.2, height=663.6, depth=457.0,
            carcass_corner_style="miter",
            columns=[
                ColumnConfig(width_mm=582.6, openings=()),
                ColumnConfig(width_mm=582.6, openings=()),
            ],
        )
        plan = build_assembly_plan(cfg, "miter_2col")
        entries = _joint_census_entries(plan)
        assert any("45° miter face" in e for e in entries)
        assert any("(end) → bottom (face)" in e for e in entries)
        # Zero duplicate `bottom <-> left side (bottom -> left side)` phrasing.
        assert all("(bottom ->" not in e for e in entries)

        html = generate_assembly_html([plan], "miter_proj")
        assert "#8e44ad" in html
        assert "45° miter face" in html
        assert "Pass 1 — Edge &amp; 45° miter mortising" in html

        # Pure 4-panel miter box (no dividers/shelves): zero face mortises.
        pure_miter = build_assembly_plan(
            CabinetConfig(width=800, height=700, depth=457, carcass_corner_style="miter"),
            "pure_miter",
        )
        pm_html = generate_assembly_html([pure_miter], "pm_proj")
        assert "No face mortises in this carcass" in pm_html

    def test_page2_registration_uses_modern_diagram_and_keeps_contracts(self):
        plans = _kapex_plans()
        html = generate_assembly_html(plans, "reg_proj")
        assert html.count("Registration — how the two halves") == 1
        assert "DF 500 standing on its base," in html
        assert "flush, no math" in html
        assert "LEFT-face layout line" in html
        assert "10 mm in BOTH parts" in html
