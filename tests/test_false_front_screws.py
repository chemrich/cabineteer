"""Tests for stack-aware false-front mounting screw selection and BOM lines.

Regression for PR #101: ``drawer_front_screw_lines_for_cabinet_config`` used to
hardcode #8 × 1-1/4" (31.75 mm) screws, which poked 2 mm through the show face
on Charlie's 12 mm drawer-box front + 18 mm false front (30 mm stack).
"""

import math
import pytest

from cabineteer.cabinet import CabinetConfig
from cabineteer.cutlist import (
    consolidate_hardware_lines,
    drawer_front_screw_lines_for_cabinet_config,
    hardware_bom_for_cabinet_config,
)
from cabineteer.hardware import (
    DRAWER_FRONT_SCREW_MIN_CLEARANCE_MM,
    STOCKED_DRAWER_FRONT_SCREWS,
    drawer_front_screw_plan,
    price_for,
)


class TestDrawerFrontScrewPlan:
    """Physical predicates and stocked-length selection for false-front screws."""

    @pytest.mark.parametrize("box_front_t", [12.0, 15.0, 18.0])
    @pytest.mark.parametrize("face_t", [12.0, 15.0, 18.0])
    def test_physical_clearance_and_penetration_predicate(self, box_front_t, face_t):
        """Across all 12/15/18 mm stock pairs, the chosen screw must penetrate
        the false front and stay strictly shy of the show surface by more than
        min_clearance, and must be the longest stocked screw that does so."""
        min_clearance = DRAWER_FRONT_SCREW_MIN_CLEARANCE_MM
        plan = drawer_front_screw_plan(box_front_t, face_t, min_clearance_mm=min_clearance)

        # Physical predicate: screw tip stays shy of the show surface.
        assert plan.length_mm < box_front_t + face_t - min_clearance
        # Physical predicate: screw actually exits the box sub-front into the face.
        assert plan.length_mm > box_front_t

        assert plan.stack_mm == pytest.approx(box_front_t + face_t)
        assert plan.penetration_mm == pytest.approx(plan.length_mm - box_front_t)
        assert plan.clearance_mm == pytest.approx((box_front_t + face_t) - plan.length_mm)
        assert plan.clearance_mm >= min_clearance

        # Maximality: no longer stocked screw also satisfies the clearance bound.
        longer_safe = [
            s for s in STOCKED_DRAWER_FRONT_SCREWS
            if s.length_mm > plan.length_mm
            and s.length_mm <= box_front_t + face_t - min_clearance
        ]
        assert longer_safe == []

    def test_charlie_12mm_box_plus_18mm_face_picks_1_inch(self):
        """12 + 18 = 30 mm stack → #8 × 1" (25.4 mm), 13.4 mm bite, 4.6 mm shy."""
        plan = drawer_front_screw_plan(12.0, 18.0)
        assert plan.imperial_label == '1"'
        assert plan.length_mm == pytest.approx(25.4)
        assert plan.sku == "screw-8x25-panhead-100pk"
        assert plan.penetration_mm == pytest.approx(13.4)
        assert plan.clearance_mm == pytest.approx(4.6)

    def test_15mm_box_plus_18mm_face_picks_1_inch_not_1_1_4(self):
        """15 + 18 = 33 mm: 1-1/4" (31.75 mm) leaves only 1.25 mm (< 3 mm),
        so 1" (25.4 mm) is chosen with 10.4 mm bite and 7.6 mm clearance."""
        plan = drawer_front_screw_plan(15.0, 18.0)
        assert plan.imperial_label == '1"'
        assert plan.length_mm == pytest.approx(25.4)
        assert plan.penetration_mm == pytest.approx(10.4)
        assert plan.clearance_mm == pytest.approx(7.6)

    def test_18mm_box_plus_18mm_face_picks_1_1_4_inch(self):
        """18 + 18 = 36 mm stack → #8 × 1-1/4" (31.75 mm), 13.75 mm bite, 4.25 mm shy."""
        plan = drawer_front_screw_plan(18.0, 18.0)
        assert plan.imperial_label == '1-1/4"'
        assert plan.length_mm == pytest.approx(31.75)
        assert plan.sku == "screw-8x32-panhead-100pk"
        assert plan.penetration_mm == pytest.approx(13.75)
        assert plan.clearance_mm == pytest.approx(4.25)

    def test_thick_face_steps_up_to_1_1_2_inch(self):
        """18 mm box + 25 mm (1") solid face = 43 mm → #8 × 1-1/2" (38.1 mm)."""
        plan = drawer_front_screw_plan(18.0, 25.0)
        assert plan.imperial_label == '1-1/2"'
        assert plan.length_mm == pytest.approx(38.1)
        assert plan.sku == "screw-8x38-panhead-100pk"
        assert plan.clearance_mm == pytest.approx(4.9)

    def test_stocked_table_ordered_and_every_sku_priced(self):
        lengths = [s.length_mm for s in STOCKED_DRAWER_FRONT_SCREWS]
        assert lengths == sorted(lengths)
        assert len(set(lengths)) == len(lengths)
        skus = [s.sku for s in STOCKED_DRAWER_FRONT_SCREWS]
        assert len(set(skus)) == len(skus)
        for spec in STOCKED_DRAWER_FRONT_SCREWS:
            assert price_for(spec.sku) > 0.0, f"{spec.sku} missing from PRICE_LIST"

    def test_infeasible_thin_stack_raises(self):
        """12 mm box + 6 mm face = 18 mm cannot fit even 5/8" (15.875 mm) with 3 mm clearance."""
        with pytest.raises(ValueError, match="No stocked #8 false-front screw"):
            drawer_front_screw_plan(12.0, 6.0)

    def test_clearance_exceeding_face_thickness_raises(self):
        with pytest.raises(ValueError, match="No stocked #8 false-front screw"):
            drawer_front_screw_plan(12.0, 18.0, min_clearance_mm=18.0)

    @pytest.mark.parametrize("bad", [0.0, -5.0, math.nan, math.inf])
    def test_invalid_thickness_raises(self, bad):
        with pytest.raises(ValueError):
            drawer_front_screw_plan(bad, 18.0)
        with pytest.raises(ValueError):
            drawer_front_screw_plan(12.0, bad)

    def test_negative_clearance_raises(self):
        with pytest.raises(ValueError):
            drawer_front_screw_plan(12.0, 18.0, min_clearance_mm=-1.0)


class TestDrawerFrontScrewBOM:
    """BOM generation via drawer_front_screw_lines_for_cabinet_config."""

    def test_no_drawers_returns_empty(self):
        cfg = CabinetConfig(openings=[(684.0, "door")])
        assert drawer_front_screw_lines_for_cabinet_config(cfg) == []

    def test_12mm_cabinet_emits_1_inch_screw_line(self):
        cfg = CabinetConfig(
            drawer_box_thickness=12.0,
            openings=[(150.0, "drawer"), (150.0, "drawer"), (150.0, "drawer")],
        )
        lines = drawer_front_screw_lines_for_cabinet_config(cfg)
        assert len(lines) == 1
        line = lines[0]
        assert line.sku == "screw-8x25-panhead-100pk"
        assert line.category == "fastener"
        assert line.name == '#8 × 1" Pan Head Screw (false front)'
        assert line.pieces_needed == 6
        assert line.pack_quantity == 100
        assert line.unit_price == pytest.approx(7.50)
        assert "12+18 mm stack" in line.notes
        assert "13.4 mm bite" in line.notes
        assert "4.6 mm shy of show face" in line.notes

    def test_18mm_cabinet_emits_1_1_4_inch_screw_line(self):
        cfg = CabinetConfig(
            drawer_box_thickness=18.0,
            openings=[(200.0, "drawer"), (200.0, "drawer")],
        )
        lines = drawer_front_screw_lines_for_cabinet_config(cfg)
        assert len(lines) == 1
        assert lines[0].sku == "screw-8x32-panhead-100pk"
        assert lines[0].name == '#8 × 1-1/4" Pan Head Screw (false front)'
        assert lines[0].pieces_needed == 4

    def test_face_thickness_override_forwarded_through_hardware_bom(self):
        cfg = CabinetConfig(
            drawer_box_thickness=12.0,
            openings=[(200.0, "drawer")],
        )
        bom = hardware_bom_for_cabinet_config(cfg, face_thickness=12.0)
        screw_lines = [l for l in bom if l.sku.startswith("screw-8x")]
        assert len(screw_lines) == 1
        assert screw_lines[0].sku == "screw-8x19-panhead-100pk"
        assert '3/4"' in screw_lines[0].name

    def test_mixed_thicknesses_different_skus_emit_separate_lines(self):
        """A multi-column cabinet with 12+18 in bay 0 and 18+18 in bay 1 emits
        two distinct screw lines: #8 × 1" and #8 × 1-1/4"."""
        cfg = CabinetConfig(width=1000.0, drawer_box_thickness=12.0)
        columns_raw = [
            {
                "width_mm": 473.0,
                "drawer_box_thickness": 12.0,
                "openings": [[200, "drawer"], [200, "drawer"]],
            },
            {
                "width_mm": 473.0,
                "drawer_box_thickness": 18.0,
                "openings": [[200, "drawer"]],
            },
        ]
        lines = drawer_front_screw_lines_for_cabinet_config(cfg, columns_raw)
        assert [l.sku for l in lines] == [
            "screw-8x25-panhead-100pk",
            "screw-8x32-panhead-100pk",
        ]
        assert lines[0].pieces_needed == 4
        assert lines[1].pieces_needed == 2

    def test_mixed_thicknesses_same_sku_consolidate_with_both_stacks_noted(self):
        """12+18 and 15+18 both pick #8 × 1", so they share one BOM line while
        noting both stacks and their distinct bite/clearance values."""
        cfg = CabinetConfig(width=1000.0, drawer_box_thickness=12.0)
        columns_raw = [
            {
                "width_mm": 473.0,
                "drawer_box_thickness": 12.0,
                "openings": [[200, "drawer"], [200, "drawer"]],
            },
            {
                "width_mm": 473.0,
                "drawer_box_thickness": 15.0,
                "openings": [[200, "drawer"]],
            },
        ]
        lines = drawer_front_screw_lines_for_cabinet_config(cfg, columns_raw)
        assert len(lines) == 1
        assert lines[0].sku == "screw-8x25-panhead-100pk"
        assert lines[0].pieces_needed == 6
        assert "2× 12+18 mm stack" in lines[0].notes
        assert "1× 15+18 mm stack" in lines[0].notes

    def test_multi_cabinet_consolidation_keeps_distinct_lengths_separate(self):
        cab12 = CabinetConfig(drawer_box_thickness=12.0, openings=[(200.0, "drawer")] * 3)
        cab18 = CabinetConfig(drawer_box_thickness=18.0, openings=[(200.0, "drawer")] * 2)
        merged = consolidate_hardware_lines(
            drawer_front_screw_lines_for_cabinet_config(cab12)
            + drawer_front_screw_lines_for_cabinet_config(cab18)
        )
        by_sku = {l.sku: l for l in merged}
        assert set(by_sku) == {"screw-8x25-panhead-100pk", "screw-8x32-panhead-100pk"}
        assert by_sku["screw-8x25-panhead-100pk"].pieces_needed == 6
        assert by_sku["screw-8x32-panhead-100pk"].pieces_needed == 4
