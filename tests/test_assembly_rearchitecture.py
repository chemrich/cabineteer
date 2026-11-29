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
        # C1 separates Bottom (TOP FACE UP) & Top (UNDERSIDE UP, flipped) and
        # C2 emits handed Left/Right side cards for kapex_center -> <= 14 all / <= 12 carcass.
        assert n_all <= 14, f"Expected <= 14 pages for kapex_all, got {n_all}"
        assert n_car <= 12, f"Expected <= 12 pages for kapex_carcass, got {n_car}"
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

        # section="drawers" -> _drawer_boxes.html with exact cutlist DB<n> parity
        import csv
        from cabineteer.server import _tool_generate_project_cutlist
        res_cut = _run(_tool_generate_project_cutlist({
            "project_name": "sec_test"}))
        cut_payload = json.loads(res_cut[0].text)
        with Path(cut_payload["files"]["csv"]).open(encoding="utf-8", newline="") as f:
            expected_db_ids = sorted({
                row["ID"] for row in csv.DictReader(f)
                if str(row.get("ID", "")).startswith("DB")
            })
        assert expected_db_ids, "Expected DB<n> drawer-box part IDs in cutlist CSV"

        res_drw = _run(_tool_generate_assembly_instructions({
            "project_name": "sec_test", "format": "html", "section": "drawers"}))
        p_drw = json.loads(res_drw[0].text)
        assert p_drw["section"] == "drawers"
        assert p_drw["files"]["html"].endswith("sec_test_drawer_boxes.html")
        drw_html = Path(p_drw["files"]["html"]).read_text(encoding="utf-8")
        assert "5 total" in drw_html
        found_db_ids = sorted(set(re.findall(r"DB\d+", drw_html)))
        assert found_db_ids == expected_db_ids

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
        # Because `side` carries a mid-panel shelf row, C2 emits TWO handed side cards (L + R).
        cards, reused = _group_face_mortise_cards(plan, {})
        assert reused == {}
        assert len(cards) == 2
        assert [c["side_hand"] for c in cards] == ["left", "right"]
        assert all(c["pm"].canonical == "side" for c in cards)
        assert all(c["diagram"] is not None for c in cards)

        html = generate_assembly_html([plan], "center_test")
        assert "Pass 1 — Edge mortising" in html
        assert "Pass 2 — Face mortising" in html
        for pid in ("S1", "B1", "T1", "SH1"):
            assert pid in html

    def test_bottom_and_top_stay_separate_handed_cards_never_paired(self):
        from cabineteer.assembly import _can_pair_bottom_top, _group_face_mortise_cards

        left, _center, right = _kapex_plans()
        l_bot = next(p for p in left.panels if p.canonical == "bottom")
        l_top = next(p for p in left.panels if p.canonical == "top")
        # C1: bottom (TOP FACE UP) and top (UNDERSIDE UP, flipped) must NEVER pair!
        assert _can_pair_bottom_top(l_bot, l_top) is False

        seen: dict = {}
        l_cards, l_reused = _group_face_mortise_cards(left, seen)
        assert l_reused == {}
        # Separate bottom + separate top + 1 plain end-flush side = 3 cards.
        assert len(l_cards) == 3
        assert all(c["paired_pm"] is None for c in l_cards)
        assert {c["canonical"] for c in l_cards} == {"bottom", "top", "side"}

        # right_bench reuses plain end-flush side from left_bench and emits
        # TWO separate cards (bottom + top) with zero pairing.
        r_cards, r_reused = _group_face_mortise_cards(right, seen, mirror_pair=True)
        assert "left_bench" in r_reused
        assert len(r_cards) == 2
        assert {c["canonical"] for c in r_cards} == {"bottom", "top"}
        assert all(c["paired_pm"] is None for c in r_cards)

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


class TestPR109ReviewRegressions:
    """Comprehensive regression suite covering C1-C3, M1-M9, and Minor/Nit fixes."""

    @staticmethod
    def _run(coro):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    def test_c2_handed_left_and_right_side_cards_for_asymmetric_shelves(self):
        from cabineteer.assembly import _group_face_mortise_cards

        cfg = CabinetConfig(
            width=1200, height=800, depth=450,
            back_capture="rabbet",
            columns=[
                ColumnConfig(width_mm=350, openings=(
                    OpeningConfig(height_mm=200, opening_type="drawer"),
                    OpeningConfig(height_mm=564, opening_type="door"),
                )),
                ColumnConfig(width_mm=400, openings=(), fixed_shelf_positions=(400.0,)),
                ColumnConfig(width_mm=378, openings=(), fixed_shelf_positions=(320.0,)),
            ],
        )
        plan = build_assembly_plan(cfg, "asym_cab")
        cards, _ = _group_face_mortise_cards(plan, {})
        side_cards = [c for c in cards if c["canonical"] == "side"]
        assert len(side_cards) == 2
        left_card = next(c for c in side_cards if c["side_hand"] == "left")
        right_card = next(c for c in side_cards if c["side_hand"] == "right")
        assert "Left side · INNER UP" in left_card["bench_face_label"]
        assert "Right side · INNER UP" in right_card["bench_face_label"]
        # Left side sees col 1 door floor, NOT col 3 shelf; right side sees col 3 shelf, NOT col 1 floor.
        left_specs = " ".join(left_card["specs"])
        right_specs = " ".join(right_card["specs"])
        assert "col 1 door floor" in left_specs
        assert "col 3 shelf" not in left_specs
        assert "col 3 shelf" in right_specs
        assert "col 1 door floor" not in right_specs
        # Machined rabbet back records engagement for stopped side hatch.
        assert plan.back_capture_engagement == pytest.approx(6.0)

    def test_c3_server_by_signature_never_collapses_distinct_cabinets(
        self, tmp_path, monkeypatch
    ):
        from cabineteer import project as pmod
        from cabineteer.server import (
            _tool_design_project,
            _tool_generate_assembly_instructions,
        )

        monkeypatch.setattr(pmod, "project_dir", lambda: tmp_path / "proj")
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        base = {
            "width": 600, "height": 760, "depth": 500,
            "carcass_joinery": "floating_tenon",
            "drawer_config": [[362, "drawer"], [362, "drawer"]],
        }
        cases = [
            ("prefinished", {**base, "drawer_box_prefinished": False},
             {**base, "drawer_box_prefinished": True}),
            ("drawer_joinery", {**base, "drawer_joinery": "qqq"},
             {**base, "drawer_joinery": "half_lap"}),
            ("edge_band", {**base, "edge_band_mode": "none"},
             {**base, "edge_band_mode": "hardwood", "edge_band_thickness_mm": 3.2}),
            ("top_thick", {**base, "top_thickness": 18.0},
             {**base, "top_thickness": 15.0}),
            ("back_cap", {**base, "back_capture": "rabbet", "back_thickness": 12.0},
             {**base, "back_capture": "half_lap", "back_thickness": 12.0}),
        ]
        for tag, cfg_a, cfg_b in cases:
            pname = f"sig_{tag}"
            self._run(_tool_design_project({
                "name": pname,
                "cabinets": [
                    {"name": "cab_a", "config": cfg_a},
                    {"name": "cab_b", "config": cfg_b},
                ],
            }))
            res = self._run(_tool_generate_assembly_instructions({
                "project_name": pname, "format": "html", "section": "all"}))
            payload = json.loads(res[0].text)
            assert len(payload["designs"]) == 2, (
                f"{tag}: distinct cabinets wrongly collapsed into {payload['designs']}"
            )

        # Identical cabinets STILL collapse cleanly to copies=2.
        self._run(_tool_design_project({
            "name": "sig_identical",
            "cabinets": [
                {"name": "cab_1", "config": base},
                {"name": "cab_2", "config": base},
            ],
        }))
        res_id = self._run(_tool_generate_assembly_instructions({
            "project_name": "sig_identical", "format": "html", "section": "all"}))
        p_id = json.loads(res_id[0].text)
        assert len(p_id["designs"]) == 1
        assert p_id["designs"][0]["copies"] == 2

    def test_m1_mixed_drawer_box_joinery_lips_prefinished_and_inside_filter(self):
        from cabineteer.assembly import (
            _box_table_caption,
            _build_box_steps,
            _project_drawer_boxes,
        )

        cfg_lock = CabinetConfig(
            width=600, height=760, depth=500,
            drawer_joinery=DrawerJoineryStyle.DRAWER_LOCK,
            drawer_box_thickness=12.0,
            drawer_box_prefinished=True,
            openings=(OpeningConfig(height_mm=200.0, opening_type="drawer",
                                    slide_key="blum_tandem_plus_563h"),),
        )
        cfg_qqq = CabinetConfig(
            width=600, height=760, depth=500,
            drawer_joinery=DrawerJoineryStyle.QQQ,
            drawer_box_thickness=12.0,
            drawer_box_prefinished=False,
            openings=(OpeningConfig(height_mm=200.0, opening_type="drawer",
                                    slide_key="accuride_3832"),),
        )
        p_lock = build_assembly_plan(cfg_lock, "cab_lock")
        p_qqq = build_assembly_plan(cfg_qqq, "cab_qqq")

        grouped, all_boxes, steps = _project_drawer_boxes([p_lock, p_qqq])
        # Distinct joinery/slide must NOT collapse into one bucket.
        assert len(grouped) == 2

        cap = _box_table_caption(all_boxes)
        cap_rev = _box_table_caption(list(reversed(all_boxes)))
        assert cap == cap_rev
        assert "MIXED corners" in cap
        assert "front-lapping" in cap and "side-lapping" in cap
        assert "0 mm" not in cap

        step_txt = " ".join(
            " ".join((s.title, s.body) + tuple(s.checklist)) for s in steps
        )
        assert "0 mm lip" not in step_txt
        assert "MIXED raw & pre-finished" in step_txt
        assert "MIXED corner styles" in step_txt
        assert "(2 box heights)" in step_txt
        single_txt = " ".join(p_lock.box_steps[0].checklist)
        assert "(1 box height)" in single_txt
        assert "box heights" not in single_txt

        # Multiple distinct front lips (e.g. 2 mm + 3.2 mm) must BOTH appear.
        import dataclasses
        b_lip2 = dataclasses.replace(p_lock.drawer_boxes[0], lip=2.0)
        b_lip32 = dataclasses.replace(p_lock.drawer_boxes[0], lip=3.2)
        lip_steps = _build_box_steps([b_lip2, b_lip32, p_qqq.drawer_boxes[0]], cfg_lock)
        lip_txt = " ".join(s.body for s in lip_steps)
        assert "2 mm and 3.2 mm lip" in lip_txt
        assert "0 mm lip" not in lip_txt

        # Order invariance on mixed batch steps.
        class _P:
            drawer_box_prefinished = "mixed"
        fwd = [" ".join((s.title, s.body) + tuple(s.checklist))
               for s in _build_box_steps(all_boxes, _P())]
        rev = [" ".join((s.title, s.body) + tuple(s.checklist))
               for s in _build_box_steps(list(reversed(all_boxes)), _P())]
        assert fwd == rev

        # "Runners constrain INSIDE width" must exclude side-mount boxes.
        lock_box = p_lock.drawer_boxes[0]
        qqq_box = p_qqq.drawer_boxes[0]
        assert lock_box.clearance_reference == "inside"
        assert qqq_box.clearance_reference == "outside"
        assert f"{lock_box.box_inside_width:g} inside" in step_txt
        assert f"{qqq_box.box_inside_width:g} inside" not in step_txt

    def test_m2_under_top_pocket_back_never_mentions_grooves(self):
        cfg = CabinetConfig(
            width=900, height=760, depth=500,
            back_capture="pocket",
            back_style="under_top",
            fixed_shelf_positions=(380.0,),
        )
        plan = build_assembly_plan(cfg, "kid2_shelf_like")
        all_step_txt = " ".join(
            " ".join((s.title, s.body) + tuple(s.checklist))
            for s in plan.steps
        )
        assert "groove" not in all_step_txt.lower()
        html = generate_assembly_html([plan], "kid2_test")
        assert "grooves" not in html.lower()

        # Captive dado glue-up matches 3D order: left side -> back -> right side.
        dado_cfg = CabinetConfig(
            width=900, height=760, depth=500,
            back_capture="dado",
            columns=[
                ColumnConfig(width_mm=423.0, openings=()),
                ColumnConfig(width_mm=423.0, openings=()),
            ],
        )
        dado_plan = build_assembly_plan(dado_cfg, "dado_cab")
        glue = next(s for s in dado_plan.steps if s.title.startswith("Glue up"))
        glue_txt = " ".join(glue.checklist)
        assert "seat left side" in glue_txt
        assert "bottom, left-side, and top grooves" in glue_txt
        assert "close right side" in glue_txt

    def test_m3_dual_face_divider_emits_two_handed_cards(self):
        from cabineteer.assembly import _group_face_mortise_cards

        cfg = CabinetConfig(
            width=900, height=760, depth=450,
            columns=[
                ColumnConfig(width_mm=423.0, openings=(), fixed_shelf_positions=(350.0,)),
                ColumnConfig(width_mm=423.0, openings=(), fixed_shelf_positions=(350.0,)),
            ],
        )
        plan = build_assembly_plan(cfg, "dual_div")
        cards, _ = _group_face_mortise_cards(plan, {})
        div_cards = [c for c in cards if c["canonical"] == "column_divider"]
        assert len(div_cards) == 2
        assert [c["only_face_side"] for c in div_cards] == ["left face", "right face"]
        assert [c["bench_face_label"] for c in div_cards] == ["LEFT FACE UP", "RIGHT FACE UP"]

    def test_m5_thin_stock_spacer_specs_and_mixed_pass1_butt_cards(self):
        from cabineteer.assembly import (
            _build_pass1_edge_cards,
            _edge_mortise_schedule,
            _face_card_specs,
        )

        # 12 mm thin-stock cabinet: side end rows print spacer guidance, NOT "flush".
        thin_cfg = CabinetConfig(
            width=600, height=700, depth=450,
            side_thickness=12.0, top_thickness=12.0, bottom_thickness=12.0,
            shelf_thickness=12.0,
        )
        thin_plan = build_assembly_plan(thin_cfg, "thin_cab")
        side_pm = next(p for p in thin_plan.panels if p.canonical == "side")
        specs = " ".join(_face_card_specs(side_pm))
        assert "spacer 4 mm past end -> slot 6 mm" in specs
        assert "flush (" not in specs

        # Mixed 18 mm carcass + 12 mm fixed shelf: TWO separate Pass 1 butt cards!
        mix_cfg = CabinetConfig(
            width=600, height=760, depth=500,
            shelf_thickness=12.0, fixed_shelf_positions=(380.0,),
        )
        mix_plan = build_assembly_plan(mix_cfg, "mix_butt")
        sched = _edge_mortise_schedule(mix_plan)
        p1 = _build_pass1_edge_cards(mix_plan, sched)
        assert [c["kind"] for c in p1] == ["butt", "butt_thin"]
        assert [c["ref_offset"] for c in p1] == [10.0, 6.0]
        html = generate_assembly_html([mix_plan], "mix_butt_proj")
        assert "10 mm standard" in html and "thin stock" in html

    def test_m6_server_null_args_and_drawers_on_pocket_screw_cabinets(
        self, tmp_path, monkeypatch
    ):
        from cabineteer import project as pmod
        from cabineteer.server import (
            _tool_design_project,
            _tool_generate_assembly_instructions,
            _tool_generate_project_cutlist,
        )

        monkeypatch.setattr(pmod, "project_dir", lambda: tmp_path / "proj")
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        # Project with pocket_screw cabinet (2 drawers) + floating_tenon cabinet (0 drawers).
        self._run(_tool_design_project({
            "name": "mixed_joinery",
            "cabinets": [
                {"name": "cab_pocket", "config": {
                    "width": 600, "height": 760, "depth": 500,
                    "carcass_joinery": "pocket_screw",
                    "drawer_config": [[362, "drawer"], [362, "drawer"]],
                }},
                {"name": "cab_domino", "config": {
                    "width": 600, "height": 760, "depth": 500,
                    "carcass_joinery": "floating_tenon",
                    "drawer_config": [[724, "open"]],
                }},
            ],
        }))

        # Explicit None for section/format/paper falls back cleanly without ValueError.
        res_null = self._run(_tool_generate_assembly_instructions({
            "project_name": "mixed_joinery",
            "section": None, "format": None, "paper": None,
        }))
        p_null = json.loads(res_null[0].text)
        assert p_null["section"] == "all"
        assert "html" in p_null["files"]

        # section="drawers" includes pocket_screw cabinet's drawer boxes with exact DB<n> parity!
        import csv
        res_cut = self._run(_tool_generate_project_cutlist({
            "project_name": "mixed_joinery"}))
        cut_csv = Path(json.loads(res_cut[0].text)["files"]["csv"])
        with cut_csv.open(encoding="utf-8", newline="") as f:
            expected_db = sorted({
                row["ID"] for row in csv.DictReader(f)
                if str(row.get("ID", "")).startswith("DB")
            })
        assert expected_db

        res_drw = self._run(_tool_generate_assembly_instructions({
            "project_name": "mixed_joinery",
            "format": "html",
            "section": "drawers",
        }))
        p_drw = json.loads(res_drw[0].text)
        assert p_drw["section"] == "drawers"
        html = Path(p_drw["files"]["html"]).read_text(encoding="utf-8")
        assert "2 total" in html
        assert sorted(set(re.findall(r"DB\d+", html))) == expected_db

    def test_m7_machine_setup_groups_order_invariant(self):
        from cabineteer.assembly import _machine_setup_groups

        miter = build_assembly_plan(
            CabinetConfig(width=800, height=700, depth=450, carcass_corner_style="miter"),
            "cab_miter",
        )
        butt = build_assembly_plan(
            CabinetConfig(width=800, height=700, depth=450, carcass_corner_style="butt"),
            "cab_butt",
        )
        p_mb, ov_mb = _machine_setup_groups([miter, butt])
        p_bm, ov_bm = _machine_setup_groups([butt, miter])
        assert p_mb == p_bm
        assert ov_mb == ov_bm
        assert len(ov_mb) == 1
        assert ov_mb[0][0] == "cab_miter"
        ov_keys = {k for k, _ in ov_mb[0][1]}
        assert "Miter corners" in ov_keys and "Miter placement" in ov_keys

    def test_m8_is_mirror_pair_respects_divider_index_on_4col(self):
        cfg_a = CabinetConfig(
            width=1090, height=760, depth=500,
            columns=[
                ColumnConfig(width_mm=200, openings=()),
                ColumnConfig(width_mm=250, openings=(), fixed_shelf_positions=(350.0,)),
                ColumnConfig(width_mm=350, openings=()),
                ColumnConfig(width_mm=200, openings=()),
            ],
        )
        cfg_false = CabinetConfig(
            width=1090, height=760, depth=500,
            columns=[
                ColumnConfig(width_mm=200, openings=()),
                ColumnConfig(width_mm=350, openings=(), fixed_shelf_positions=(350.0,)),
                ColumnConfig(width_mm=250, openings=()),
                ColumnConfig(width_mm=200, openings=()),
            ],
        )
        cfg_true = CabinetConfig(
            width=1090, height=760, depth=500,
            columns=[
                ColumnConfig(width_mm=200, openings=()),
                ColumnConfig(width_mm=350, openings=()),
                ColumnConfig(width_mm=250, openings=(), fixed_shelf_positions=(350.0,)),
                ColumnConfig(width_mm=200, openings=()),
            ],
        )
        pa = build_assembly_plan(cfg_a, "a")
        pf = build_assembly_plan(cfg_false, "f")
        pt = build_assembly_plan(cfg_true, "t")
        assert _is_mirror_pair(pa, pf) is False
        assert _is_mirror_pair(pa, pt) is True

    def test_m9_door_floor_updates_thicknesses_and_face_mortised_thicknesses(self):
        cfg = CabinetConfig(
            width=600, height=760, depth=500,
            side_thickness=12.0, shelf_thickness=12.0,
            openings=(
                OpeningConfig(height_mm=250.0, opening_type="drawer"),
                OpeningConfig(height_mm=474.0, opening_type="door"),
            ),
        )
        plan = build_assembly_plan(cfg, "thin_floor")
        assert 12.0 in plan.panel_thicknesses
        assert 12.0 in plan.face_mortised_thicknesses

        cfg_thin_floor_18_side = CabinetConfig(
            width=600, height=760, depth=500,
            side_thickness=18.0, top_thickness=18.0, bottom_thickness=18.0,
            shelf_thickness=12.0,
            openings=(
                OpeningConfig(height_mm=250.0, opening_type="drawer"),
                OpeningConfig(height_mm=474.0, opening_type="door"),
            ),
        )
        plan2 = build_assembly_plan(cfg_thin_floor_18_side, "mixed_floor")
        assert 12.0 in plan2.panel_thicknesses
        assert 18.0 in plan2.face_mortised_thicknesses

    def test_minor_nits_deltas_punctuation_and_pdf_unicode_sanitization(self):
        from cabineteer.assembly import _dedupe_project_steps, _project_registration

        # Glue-up replacement delta + DRY FIT size_key delta.
        plans = _kapex_plans()
        merged, _ = _dedupe_project_steps(plans)
        glue_entry = next(e for e in merged if e["step"].title == "Glue up in stages")
        assert any("Replaces Stage 1/2 above:" in txt for _c, txt in glue_entry["deltas"])

        p5 = build_assembly_plan(CabinetConfig(width=600, height=760, depth=500, side_thickness=18.0), "c5")
        p8 = build_assembly_plan(CabinetConfig(width=600, height=760, depth=500, side_thickness=25.0), "c8")
        m_sz, _ = _dedupe_project_steps([p5, p8])
        dry_entry = next(e for e in m_sz if e["step"].title.startswith("DRY FIT"))
        assert any(f"({p8.size_key})" in txt for _c, txt in dry_entry["deltas"])

        # _project_registration scopes thin-stock thickness to selected plan.
        p_div = build_assembly_plan(
            CabinetConfig(
                width=900, height=760, depth=500,
                columns=[ColumnConfig(width_mm=423, openings=()),
                         ColumnConfig(width_mm=423, openings=())],
            ),
            "div_18",
        )
        p_thin = build_assembly_plan(
            CabinetConfig(width=600, height=760, depth=500,
                          side_thickness=12.0, top_thickness=12.0, bottom_thickness=12.0),
            "thin_12",
        )
        reg = _project_registration([p_div, p_thin])
        assert reg is not None and reg["case"] == "divider"
        assert reg["stock_thickness"] == pytest.approx(18.0)

        # Glue-up punctuation clean when both between_divs and outer_col shelves exist.
        cfg_3c = CabinetConfig(
            width=1200, height=760, depth=500,
            columns=[
                ColumnConfig(width_mm=376, openings=(), fixed_shelf_positions=(300.0,)),
                ColumnConfig(width_mm=376, openings=(), fixed_shelf_positions=(350.0,)),
                ColumnConfig(width_mm=376, openings=()),
            ],
        )
        p3c = build_assembly_plan(cfg_3c, "c3")
        g3c = next(s for s in p3c.steps if s.title == "Glue up in stages")
        assert ". and cap" not in " ".join(g3c.checklist)
        assert "(check square), seat" in " ".join(g3c.checklist)

        # _pdf_safe unifies Unicode/minus sanitization and renders cleanly in PDF.
        assert _pdf_safe("10 − 6 = 4 · ↓ ✗ • ≈ Ω") == "10 - 6 = 4 · v x * ~ ?"
        pytest.importorskip("reportlab")
        from cabineteer.assembly import generate_assembly_pdf
        pdf_bytes = generate_assembly_pdf(
            [p5], "Proj − ↓ ✗ • ≈ Ω", section="carcass"
        )
        assert pdf_bytes.startswith(b"%PDF")
