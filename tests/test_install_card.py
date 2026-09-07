"""The hardware install card: closure against face_layout, and the guards.

The card's whole risk profile is that a hole coordinate LOOKS fine when the
face height it came from was computed under the wrong assumption — the
2026-09-04 bench-card incident, one document later and with a permanent
consequence instead of a re-cut. So the tests here are, in order of weight:

  1. **Closure against the geometry source** — every face on the card is the
     same rectangle ``cabinet.face_layout`` produces for that cabinet, and
     every hole is inside it. Not "the card equals a remembered number".
  2. **The guards actually raise** — a mismatched override, a hole off its
     part, and a hole with no meat around it must all stop the document
     before it renders, not warn on it.
  3. **The real B and C numbers**, pinned. These are the ones that go into
     show faces; they are checked against a live ``face_layout`` call in
     ``test_bc_faces_match_face_layout`` rather than being trusted, so the
     pin is a regression guard and not a second source of truth.
"""

import dataclasses

import pytest

from cabineteer.cabinet import bays_from_config, face_layout
from cabineteer.install_card import (
    MIN_HOLE_EDGE_MARGIN_MM,
    EffectiveAssumptions,
    FaceInstallRow,
    _assert_holes_on_their_faces,
    _dedupe_notes,
    _group_identical,
    plan_install,
)
from cabineteer.project import build_project
from cabineteer.pulls import drill_plan_for_face
from cabineteer.hardware import get_pull

KNOB = "generic-knob-bsn-32"

#: B (kid1-desk) and C (kid2-desk) as saved, reduced to what drives a face
#: stack. Built inline rather than loaded from ~/.cabineteer so the suite
#: never depends on — or touches — Charlie's real project store.
B_TOWER = {
    "width": 381, "height": 1168, "depth": 457,
    "side_thickness": 18, "bottom_thickness": 18, "top_thickness": 18,
    "back_thickness": 6, "drawer_box_thickness": 12, "face_gap_mm": 2.5,
    "openings": [[296, "drawer"], [296, "drawer"], [180, "drawer"],
                 [180, "drawer"], [180, "drawer"]],
}
C_PEDESTAL = {
    "width": 381, "height": 389, "depth": 457,
    "side_thickness": 18, "bottom_thickness": 18, "top_thickness": 18,
    "back_thickness": 6, "drawer_box_thickness": 12, "face_gap_mm": 2.5,
    "openings": [[133, "drawer"], [110, "drawer"], [110, "drawer"]],
}

#: Charlie's bench decisions: B flush top over a deliberately-plain bottom
#: (its bottom face is already cut), C flush at both ends.
B_STYLES = dict(face_top_style="flush", face_bottom_style="plain")
C_STYLES = dict(face_top_style="flush", face_bottom_style="flush")

B_HEIGHTS = (294.75, 293.5, 177.5, 177.5, 196.75)
C_HEIGHTS = (149.75, 107.5, 126.75)


def _project(name, cabinets):
    return build_project({
        "name": name,
        "cabinets": [{"name": n, "config": dict(c)} for n, c in cabinets],
    })


def _b_project():
    return _project("install_card_b",
                    [("tower-left", B_TOWER), ("tower-right", B_TOWER)])


def _c_project():
    return _project("install_card_c", [("pedestal", C_PEDESTAL)])


# ── 1. Closure against the geometry source ───────────────────────────────


class TestCardClosesIntoFaceLayout:
    @pytest.mark.parametrize("payload,styles", [
        (B_TOWER, B_STYLES), (C_PEDESTAL, C_STYLES),
        (B_TOWER, {}), (C_PEDESTAL, dict(face_top_style="cap")),
        (B_TOWER, dict(face_top_style="plain", face_bottom_style="plain")),
    ])
    def test_every_carded_face_is_a_face_layout_face(self, payload, styles):
        proj = _project("closure", [("cab", payload)])
        rows, _ = plan_install(proj, ["cab"], drawer_pull=KNOB, **styles)
        _, cfg = proj.resolved()[0]
        live = [p for p in face_layout(bays_from_config(cfg), **styles)
                if p.kind == "drawer_face"]
        assert len(rows) == len(live)
        for r, p in zip(rows, sorted(live, key=lambda q: (q.bay, q.z, q.leaf))):
            assert r.plan.face_width_mm == pytest.approx(p.width)
            assert r.plan.face_height_mm == pytest.approx(p.height)
            assert r.plan.face_thickness_mm == pytest.approx(p.thickness)

    @pytest.mark.parametrize("policy", ["center", "upper_third",
                                        "lower_third", "from_top"])
    def test_every_hole_lies_inside_its_own_face(self, policy):
        rows, _ = plan_install(_b_project(), ["tower-left"], drawer_pull=KNOB,
                               vertical=policy, from_top_mm=60.0, **B_STYLES)
        for r in rows:
            for h in r.plan.holes:
                assert 0 < h.x_from_left_mm < r.plan.face_width_mm
                assert 0 < h.z_from_bottom_mm < r.plan.face_height_mm
                # and the two datums close on the face, not on a constant
                assert (h.z_from_bottom_mm + h.z_from_top_mm
                        == pytest.approx(r.plan.face_height_mm))

    def test_holes_agree_with_the_shared_drill_layer(self):
        # The card must not re-derive a coordinate any more than the
        # design_pulls payload does — both go through drill_plan_for_face.
        rows, _ = plan_install(_c_project(), ["pedestal"],
                               drawer_pull=KNOB, **C_STYLES)
        for r in rows:
            direct = drill_plan_for_face(
                r.plan.face_width_mm, r.plan.face_height_mm,
                get_pull(KNOB), KNOB)
            assert ([(h.x_from_left_mm, h.z_from_bottom_mm)
                     for h in r.plan.holes]
                    == [(h.x_from_left_mm, h.z_from_bottom_mm)
                        for h in direct.holes])


class TestRealBenchNumbers:
    def test_bc_faces_match_face_layout(self):
        # Pins B_HEIGHTS / C_HEIGHTS to the LIVE stack, so the constants the
        # next test uses can never quietly become a second source of truth.
        for payload, styles, expected in (
            (B_TOWER, B_STYLES, B_HEIGHTS), (C_PEDESTAL, C_STYLES, C_HEIGHTS)
        ):
            proj = _project("pin", [("cab", payload)])
            _, cfg = proj.resolved()[0]
            live = [p.height for p in
                    sorted((q for q in face_layout(bays_from_config(cfg), **styles)
                            if q.kind == "drawer_face"), key=lambda q: q.z)]
            assert live == pytest.approx(list(expected))

    def test_b_centred_holes(self):
        rows, warns = plan_install(_b_project(), ["tower-left", "tower-right"],
                                   drawer_pull=KNOB, **B_STYLES)
        # B's fixture carries the class-default styles, so asking for the
        # bench decision is a genuine divergence and MUST be reported —
        # this is the one hazard software can actually detect here.
        assert all("face_top_style" in w or "face_bottom_style" in w
                   for w in warns)
        assert len(rows) == 10          # two towers, five faces each
        for r in rows:
            (h,) = r.plan.holes
            assert h.x_from_left_mm == pytest.approx(190.5)
            assert h.z_from_bottom_mm == pytest.approx(
                r.plan.face_height_mm / 2)
        assert ([r.plan.face_height_mm for r in rows[:5]]
                == pytest.approx(list(B_HEIGHTS)))
        assert ([r.plan.holes[0].z_from_bottom_mm for r in rows[:5]]
                == pytest.approx([147.375, 146.75, 88.75, 88.75, 98.375]))

    def test_c_centred_holes(self):
        rows, warns = plan_install(_c_project(), ["pedestal"],
                                   drawer_pull=KNOB, **C_STYLES)
        assert all("style" in w for w in warns)
        assert ([r.plan.holes[0].z_from_bottom_mm for r in rows]
                == pytest.approx([74.875, 53.75, 63.375]))

    def test_b_screw_is_sized_to_the_real_stack(self):
        rows, _ = plan_install(_b_project(), ["tower-left"],
                               drawer_pull=KNOB, **B_STYLES)
        s = rows[0].plan.screw
        assert s.stack_mm == pytest.approx(30.0)   # 18 face + 12 box front
        assert s.length_label == '1-1/2"'

    def test_b_tall_fronts_are_flagged_against_the_convention(self):
        # The card must say when what was asked for differs from the
        # published guidance rather than silently obeying.
        rows, _ = plan_install(_b_project(), ["tower-left"],
                               drawer_pull=KNOB, **B_STYLES)
        flagged = [r.plan.label for r in rows
                   if r.plan.suggested_policy != r.plan.vertical_policy]
        assert flagged == ["drawer 1", "drawer 2"]

    def test_c_is_not_flagged(self):
        rows, _ = plan_install(_c_project(), ["pedestal"],
                               drawer_pull=KNOB, **C_STYLES)
        assert all(r.plan.suggested_policy == r.plan.vertical_policy
                   for r in rows)


class TestEffectiveAssumptionsAreResolved:
    def test_reports_the_resolved_gap_not_the_none_that_was_passed(self):
        rows, _ = plan_install(_b_project(), ["tower-left"],
                               drawer_pull=KNOB, **B_STYLES)
        eff = rows[0].effective
        assert eff.face_gap_mm == 2.5           # the cabinet's own, not None
        assert eff.face_top_style == "flush"
        assert eff.face_bottom_style == "plain"
        assert eff.box_front_thickness_mm == 12.0

    def test_an_explicit_gap_wins(self):
        rows, _ = plan_install(_b_project(), ["tower-left"], drawer_pull=KNOB,
                               face_gap=4.0, **B_STYLES)
        assert rows[0].effective.face_gap_mm == 4.0

    def test_legacy_furniture_top_resolves_to_the_two_styles(self):
        rows, _ = plan_install(_b_project(), ["tower-left"],
                               drawer_pull=KNOB, furniture_top=True)
        assert rows[0].effective.face_top_style == "cap"
        assert rows[0].effective.face_bottom_style == "flush"


# ── 2. The guards ────────────────────────────────────────────────────────


class TestGuardsRaiseBeforeAnythingIsProduced:
    def test_a_from_top_distance_off_the_face_raises(self):
        with pytest.raises(ValueError, match="not less than the face height"):
            plan_install(_c_project(), ["pedestal"], drawer_pull=KNOB,
                         vertical="from_top", from_top_mm=200.0, **C_STYLES)

    def test_a_hole_with_no_meat_around_it_raises(self):
        # 12 mm from the top on a face is inside the panel but has less
        # than a bore radius plus margin behind it.
        with pytest.raises(ValueError, match="from the top edge"):
            plan_install(_c_project(), ["pedestal"], drawer_pull=KNOB,
                         vertical="from_top", from_top_mm=2.0, **C_STYLES)

    def test_unknown_cabinet_raises(self):
        with pytest.raises(ValueError, match="Unknown cabinet"):
            plan_install(_b_project(), ["nope"], drawer_pull=KNOB)

    def test_a_repeated_cabinet_name_raises(self):
        with pytest.raises(ValueError, match="more than once"):
            plan_install(_b_project(), ["tower-left", "tower-left"],
                         drawer_pull=KNOB)

    def test_unknown_pull_key_raises_with_the_catalogue(self):
        with pytest.raises(KeyError, match="Unknown pull"):
            plan_install(_b_project(), ["tower-left"], drawer_pull="nope-9")

    def test_no_pull_anywhere_warns_rather_than_drawing_nothing_silently(self):
        rows, warns = plan_install(_b_project(), ["tower-left"], **B_STYLES)
        assert rows == []
        assert any("no pull selected" in w for w in warns)

    def test_post_condition_catches_a_hole_off_the_part(self):
        # Constructed directly, bypassing the placement math — this proves
        # the post-condition is a real second check and not a restatement
        # of the code that produced the coordinates.
        good = drill_plan_for_face(381.0, 200.0, get_pull(KNOB), KNOB)
        bad_hole = dataclasses.replace(good.holes[0], z_from_bottom_mm=500.0)
        bad = dataclasses.replace(good, holes=(bad_hole,))
        eff = EffectiveAssumptions(2.5, "flush", "plain", 12.0, "none")
        with pytest.raises(ValueError, match="off the part"):
            _assert_holes_on_their_faces(
                [FaceInstallRow("c", 0, 0, 0, 0.0, 0.0, bad, eff)])

    def test_margin_constant_is_what_the_post_condition_uses(self):
        good = drill_plan_for_face(381.0, 200.0, get_pull(KNOB), KNOB)
        eff = EffectiveAssumptions(2.5, "flush", "plain", 12.0, "none")
        radius = good.holes[0].diameter_mm / 2.0
        # Exactly on the limit passes; a hair inside it does not.
        for z, ok in ((radius + MIN_HOLE_EDGE_MARGIN_MM, True),
                      (radius + MIN_HOLE_EDGE_MARGIN_MM - 0.01, False)):
            hole = dataclasses.replace(
                good.holes[0], z_from_bottom_mm=z, z_from_top_mm=200.0 - z)
            rows = [FaceInstallRow(
                "c", 0, 0, 0, 0.0, 0.0,
                dataclasses.replace(good, holes=(hole,)), eff)]
            if ok:
                _assert_holes_on_their_faces(rows)
            else:
                with pytest.raises(ValueError):
                    _assert_holes_on_their_faces(rows)


# ── 3. Presentation helpers ──────────────────────────────────────────────


class TestGrouping:
    def test_identical_towers_collapse(self):
        rows, _ = plan_install(_b_project(), ["tower-left", "tower-right"],
                               drawer_pull=KNOB, **B_STYLES)
        groups = _group_identical(rows)
        assert len(groups) == 1
        assert groups[0][0] == ("tower-left", "tower-right")

    def test_cabinets_that_differ_anywhere_stay_apart(self):
        other = dict(B_TOWER)
        other["openings"] = [[296, "drawer"], [296, "drawer"], [180, "drawer"],
                             [180, "drawer"], [180, "drawer"]]
        other["width"] = 400
        proj = _project("mixed", [("a", B_TOWER), ("b", other)])
        rows, _ = plan_install(proj, ["a", "b"], drawer_pull=KNOB, **B_STYLES)
        assert len(_group_identical(rows)) == 2

    def test_dedupe_notes_keeps_one_entry_per_distinct_text(self):
        rows, _ = plan_install(_b_project(), ["tower-left"],
                               drawer_pull=KNOB, **B_STYLES)
        notes = _dedupe_notes(tuple(rows))
        # Every face carries the same bore-through-both note; it is one key
        # with every label attached, not five identical paragraphs.
        assert len(notes) == 1
        (labels,) = notes.values()
        assert len(labels) == len(rows)


class TestPdf:
    def test_pdf_renders_and_groups_are_reported(self):
        pytest.importorskip("reportlab")
        from cabineteer.install_card import generate_install_card
        r = generate_install_card(_b_project(), ["tower-left", "tower-right"],
                                  drawer_pull=KNOB, **B_STYLES)
        assert r.pdf_bytes.startswith(b"%PDF")
        assert len(r.cabinet_groups) == 1
        assert len(r.rows) == 10

    def test_pdf_renders_for_a_from_top_layout_too(self):
        pytest.importorskip("reportlab")
        from cabineteer.install_card import generate_install_card
        r = generate_install_card(_b_project(), ["tower-left"],
                                  drawer_pull=KNOB, vertical="from_top",
                                  **B_STYLES)
        assert r.pdf_bytes.startswith(b"%PDF")

    def test_pdf_renders_for_a_two_hole_bar_pull(self):
        pytest.importorskip("reportlab")
        from cabineteer.install_card import generate_install_card
        r = generate_install_card(_c_project(), ["pedestal"],
                                  drawer_pull="topknobs-bsn-96", **C_STYLES)
        assert r.pdf_bytes.startswith(b"%PDF")
        assert all(len(row.plan.holes) == 2 for row in r.rows)


DOOR_CAB = {
    "width": 900, "height": 720, "depth": 500,
    "side_thickness": 18, "bottom_thickness": 18, "top_thickness": 18,
    "back_thickness": 6, "drawer_box_thickness": 12, "face_gap_mm": 2.5,
    "columns": [
        {"width_mm": 400, "openings": [[300, "drawer"], [366, "drawer"]]},
        {"width_mm": 400, "openings": [[666, "door_pair"]]},
    ],
}


class TestDoorLeavesGoOnTheLatchEdge:
    """A door pull is NOT centred — it sits an inset in from the edge
    opposite the hinge, which is where a hand reaches. Only drawer faces
    are horizontally centred, and getting this wrong puts the knob in the
    middle of the door."""

    def _rows(self):
        proj = _project("doors", [("cab", DOOR_CAB)])
        rows, _ = plan_install(proj, ["cab"], drawer_pull=KNOB,
                               door_pull=KNOB)
        return {r.plan.label: r for r in rows}

    def test_drawer_faces_are_centred_but_doors_are_not(self):
        rows = self._rows()
        d = rows["drawer 1"].plan.holes[0]
        assert d.x_from_left_mm == pytest.approx(d.x_from_right_mm)
        leaf = rows["col 2 door 1 (left leaf)"].plan.holes[0]
        assert leaf.x_from_left_mm != pytest.approx(leaf.x_from_right_mm)

    def test_a_pairs_leaves_mirror_about_the_meeting_edge(self):
        rows = self._rows()
        lo = rows["col 2 door 1 (left leaf)"].plan.holes[0]
        hi = rows["col 2 door 1 (right leaf)"].plan.holes[0]
        # Both hinge OUTWARD, so both pulls land on the inner (meeting)
        # edges: one leaf's distance-from-right is the other's from-left.
        assert lo.x_from_right_mm == pytest.approx(hi.x_from_left_mm)
        assert lo.x_from_left_mm == pytest.approx(hi.x_from_right_mm)

    def test_the_inset_is_measured_to_the_hardware_not_its_centre(self):
        rows = self._rows()
        r = rows["col 2 door 1 (left leaf)"]
        pull = get_pull(KNOB)
        # door_pull_x_center puts the pull's near END at the inset, so the
        # CENTRE sits one half-body further in.
        assert (r.plan.holes[0].x_from_right_mm
                == pytest.approx(50.0 + pull.length_mm / 2))

    def test_a_single_door_follows_the_cabinets_hinge_side(self):
        for side, nearer in (("left", "x_from_right_mm"),
                             ("right", "x_from_left_mm")):
            cab = dict(DOOR_CAB)
            cab["door_hinge_side"] = side
            cab["columns"] = [{"width_mm": 400, "openings": [[666, "door"]]}]
            proj = _project(f"single-{side}", [("cab", cab)])
            rows, _ = plan_install(proj, ["cab"], door_pull=KNOB)
            h = rows[0].plan.holes[0]
            other = ("x_from_left_mm" if nearer == "x_from_right_mm"
                     else "x_from_right_mm")
            # The pull is nearer the LATCH edge, i.e. the one opposite
            # the hinge.
            assert getattr(h, nearer) < getattr(h, other)

    def test_doors_and_drawers_get_different_screws(self):
        # A drawer face is backed by the box front; a door leaf is one
        # panel. A card that took rows[0] would hand the leaves the
        # drawer's screw.
        proj = _project("doorscrew", [("cab", DOOR_CAB)])
        rows, _ = plan_install(proj, ["cab"], drawer_pull=KNOB, door_pull=KNOB)
        stacks = {r.plan.label: r.plan.screw.stack_mm for r in rows}
        assert stacks["drawer 1"] == pytest.approx(30.0)   # 18 + 12
        assert stacks["col 2 door 1 (left leaf)"] == pytest.approx(18.0)
        from cabineteer.install_card import _distinct_screws
        assert len(_distinct_screws(tuple(rows))) == 2

    def test_pdf_renders_with_both_kinds_of_face(self):
        pytest.importorskip("reportlab")
        from cabineteer.install_card import generate_install_card
        r = generate_install_card(_project("mixpdf", [("cab", DOOR_CAB)]),
                                  ["cab"], drawer_pull=KNOB, door_pull=KNOB)
        assert r.pdf_bytes.startswith(b"%PDF")


class TestHingeSideRuleIsShared:
    def test_pair_leaves_hinge_outward_regardless_of_cabinet_setting(self):
        from cabineteer.pulls import door_leaf_hinge_side
        for default in ("left", "right"):
            assert door_leaf_hinge_side(0, 2, default) == "left"
            assert door_leaf_hinge_side(1, 2, default) == "right"

    def test_a_single_leaf_takes_the_cabinets_side(self):
        from cabineteer.pulls import door_leaf_hinge_side
        assert door_leaf_hinge_side(0, 1, "right") == "right"
        assert door_leaf_hinge_side(0, 1, "left") == "left"


class TestStyleDriftIsReported:
    """The one hazard this document can actually detect: it was drawn to a
    style the saved project does not record, so a regeneration would produce
    different holes. Warned, never raised — overriding is legitimate, and a
    live build's paperwork is routinely behind its bench decisions."""

    def _pinned(self):
        cab = dict(B_TOWER)
        cab["face_top_style"] = "plain"
        cab["face_bottom_style"] = "plain"
        return _project("drift", [("tower", cab)])

    def test_matching_styles_warn_about_nothing(self):
        _rows, warns = plan_install(
            self._pinned(), ["tower"], drawer_pull=KNOB,
            face_top_style="plain", face_bottom_style="plain")
        assert warns == []

    def test_omitting_the_styles_warns_about_nothing(self):
        _rows, warns = plan_install(self._pinned(), ["tower"],
                                    drawer_pull=KNOB)
        assert warns == []

    def test_a_top_style_override_names_both_sides(self):
        _rows, warns = plan_install(self._pinned(), ["tower"],
                                    drawer_pull=KNOB,
                                    face_top_style="flush")
        assert len(warns) == 1
        assert "'flush'" in warns[0] and "'plain'" in warns[0]

    def test_a_gap_override_is_reported_too(self):
        _rows, warns = plan_install(self._pinned(), ["tower"],
                                    drawer_pull=KNOB,
                                    face_top_style="plain",
                                    face_bottom_style="plain",
                                    face_gap=4.0)
        assert len(warns) == 1 and "2.5" in warns[0] and "4" in warns[0]

    def test_a_matching_explicit_gap_does_not_warn(self):
        _rows, warns = plan_install(self._pinned(), ["tower"],
                                    drawer_pull=KNOB,
                                    face_top_style="plain",
                                    face_bottom_style="plain",
                                    face_gap=2.5)
        assert warns == []

    def test_drift_warns_it_does_not_raise(self):
        # A card must still be produced — the override may well be right.
        rows, warns = plan_install(self._pinned(), ["tower"],
                                   drawer_pull=KNOB, face_top_style="flush")
        assert len(rows) == 5 and warns
