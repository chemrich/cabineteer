"""Tests for Blum undermount drawer-back machining (PR #102).

Source: Blum "TANDEM plus BLUMOTION 563H/563 Installation Instructions",
INST-TDM563H-563 05.16, page 2 ("Drawer back preparation"):
  - two rear bottom notches: >= 35 mm wide x 13 mm tall (one at each bottom end)
  - two Ø 6 x 10 mm angled hook bores, located with Blum template T65.1600.01
"""

from __future__ import annotations

import pytest

from cabineteer.assembly import (
    _back_machining_step,
    _build_box_steps,
    build_assembly_plan,
    build_drawer_box_plans,
    generate_assembly_html,
)
from cabineteer.cabinet import build_cabinet_config
from cabineteer.cutlist import consolidate_bom, drawer_back_machining_note
from cabineteer.hardware import (
    BLUM_UNDERMOUNT_BACK_MACHINING,
    SLIDES,
    DrawerBackMachining,
    DrawerSlideSpec,
    SlideMountLocation,
    SlideType,
    get_slide,
)
from cabineteer.server import _raw_panels_for_cabinet


def _step_text(step) -> str:
    return " ".join((step.title, step.body) + tuple(step.checklist))


def _drawer_cfg(**kw):
    base = dict(
        width=600,
        height=760,
        depth=560,
        side_thickness=18,
        bottom_thickness=18,
        top_thickness=18,
        back_thickness=6,
        drawer_box_thickness=12,
        drawer_joinery="drawer_lock",
        carcass_joinery="floating_tenon",
        drawer_config=[[200, "drawer"], [200, "drawer"], [324, "drawer"]],
    )
    base.update(kw)
    return build_cabinet_config(base)


class TestSlideSpecBackMachining:
    """Published figures live on Blum undermounts; None on side-mount / unsourced."""

    @pytest.mark.parametrize("key", [k for k in SLIDES if k.startswith("blum_")])
    def test_every_blum_undermount_carries_published_back_machining(self, key):
        slide = get_slide(key)
        bm = slide.back_machining
        assert bm is not None
        assert bm == BLUM_UNDERMOUNT_BACK_MACHINING
        assert bm.notch_min_width_mm == pytest.approx(35.0)
        assert bm.notch_height_mm == pytest.approx(13.0)
        assert bm.notch_height_mm == pytest.approx(slide.bottom_recess)
        assert bm.hook_bore_diameter_mm == pytest.approx(6.0)
        assert bm.hook_bore_depth_mm == pytest.approx(10.0)
        assert bm.template_part == "T65.1600.01"

    def test_side_mount_has_no_back_machining(self):
        assert get_slide("accuride_3832").back_machining is None

    @pytest.mark.parametrize("key", [k for k in SLIDES if k.startswith("salice_")])
    def test_unsourced_salice_slides_have_no_back_machining(self, key):
        assert get_slide(key).back_machining is None


class TestCutlistBackMachiningNotes:
    """Drawer-box back rows carry the machining clause; fronts & side-mounts do not."""

    @pytest.mark.parametrize("key", [k for k in SLIDES if k.startswith("blum_")])
    def test_blum_drawer_back_row_states_notches_bores_and_template(self, key):
        cfg = _drawer_cfg(drawer_slide=key)
        _c, _t, box, _f = _raw_panels_for_cabinet(cfg, None)

        backs = [p for p in box if p.name == "drawer_box_back"]
        fronts = [p for p in box if p.name == "drawer_box_front"]
        sides = [p for p in box if p.name == "drawer_box_side"]
        assert backs and fronts and sides

        for p in backs:
            assert "35" in p.notes and "13 mm" in p.notes
            assert "6 × 10 mm" in p.notes
            assert "T65.1600.01" in p.notes
            assert "rear bottom notches" in p.notes
            assert "angled hook bores" in p.notes

        for p in fronts + sides:
            assert "T65.1600.01" not in p.notes
            assert "rear bottom notches" not in p.notes
            assert "hook bores" not in p.notes

    @pytest.mark.parametrize("key", ["accuride_3832", "salice_futura"])
    def test_side_mount_and_unsourced_backs_omit_machining_note(self, key):
        cfg = _drawer_cfg(drawer_slide=key)
        _c, _t, box, _f = _raw_panels_for_cabinet(cfg, None)
        backs = [p for p in box if p.name == "drawer_box_back"]
        assert backs
        for p in backs:
            assert "T65.1600.01" not in p.notes
            assert "rear bottom notches" not in p.notes
            assert "hook bores" not in p.notes

    def test_note_reads_from_the_slide_object_not_hardcoded_constants(self):
        """P4: changing the slide's back_machining numbers changes the note."""
        synthetic = DrawerSlideSpec(
            name="Synthetic Runner",
            manufacturer="Test",
            slide_type=SlideType.UNDERMOUNT,
            mount_location=SlideMountLocation.BOTTOM,
            min_side_clearance=19.5,
            max_side_clearance=22.5,
            nominal_side_clearance=21.0,
            min_top_clearance=6.0,
            min_bottom_clearance=14.0,
            bottom_recess=17.0,
            back_machining=DrawerBackMachining(
                notch_min_width_mm=42.0,
                notch_height_mm=17.0,
                hook_bore_diameter_mm=8.0,
                hook_bore_depth_mm=12.0,
                template_part="T99.9999",
            ),
            available_lengths=(450,),
            max_load_kg=30,
            min_drawer_height=68,
            max_drawer_width=0,
            rear_bracket_inset=2.0,
            front_bracket_inset=2.0,
        )
        note = drawer_back_machining_note(synthetic)
        assert "Synthetic Runner" in note
        assert "42 × 17 mm" in note
        assert "8 × 12 mm" in note
        assert "T99.9999" in note
        assert "T65.1600.01" not in note

    def test_consolidation_keeps_machining_note_once(self):
        cfg = _drawer_cfg(drawer_slide="blum_tandem_plus_563h")
        _c, _t, box, _f = _raw_panels_for_cabinet(cfg, None)
        merged = consolidate_bom(box)
        backs = [p for p in merged if p.name == "drawer_box_back"]
        assert backs
        for p in backs:
            assert p.notes.count("T65.1600.01") == 1


class TestAssemblyBackMachiningStep:
    """Drawer-box assembly steps include back prep for Blum and omit for side-mount."""

    def test_blum_assembly_plan_has_back_machining_step_before_slides(self):
        cfg = _drawer_cfg(drawer_slide="blum_tandem_plus_563h")
        plan = build_assembly_plan(cfg)
        titles = [s.title for s in plan.box_steps]
        assert "Machine the drawer backs for the runners" in titles
        mach_idx = titles.index("Machine the drawer backs for the runners")
        slides_idx = titles.index("Fit the slides")
        assert mach_idx < slides_idx

        text = _step_text(plan.box_steps[mach_idx])
        assert "35 mm wide × 13 mm tall" in text
        assert "Ø 6 × 10 mm" in text
        assert "T65.1600.01" in text
        assert "Every drawer back in this run" in text

        html = generate_assembly_html([plan], "t")
        assert "T65.1600.01" in html
        assert "Machine the drawer backs for the runners" in html

    @pytest.mark.parametrize("key", ["accuride_3832", "salice_futura"])
    def test_side_mount_and_unsourced_assembly_plans_omit_back_machining_step(self, key):
        cfg = _drawer_cfg(drawer_slide=key)
        plan = build_assembly_plan(cfg)
        assert all(b.back_machining is None for b in plan.drawer_boxes)
        all_text = " ".join(_step_text(s) for s in plan.box_steps)
        assert "Machine the drawer backs" not in all_text
        assert "T65.1600.01" not in all_text
        assert "hook bores" not in all_text

    def test_mixed_slide_run_scopes_step_and_is_order_invariant(self):
        cols = [
            {
                "width_mm": 564.0,
                "openings": [
                    [300.0, "drawer", {"slide_key": "blum_tandem_plus_563h"}],
                    [424.0, "drawer", {"slide_key": "accuride_3832"}],
                ],
            }
        ]
        cfg = _drawer_cfg(columns=cols, drawer_config=[])
        boxes = build_drawer_box_plans(cfg)
        assert len(boxes) == 2
        assert boxes[0].back_machining == BLUM_UNDERMOUNT_BACK_MACHINING
        assert boxes[1].back_machining is None

        assert _back_machining_step(boxes) == _back_machining_step(list(reversed(boxes)))

        joined = " ".join(_step_text(s) for s in _build_box_steps(boxes, cfg))
        assert "1 of 2 drawer backs" in joined
        assert "Blum Tandem Plus 563H" in joined
        assert "T65.1600.01" in joined
