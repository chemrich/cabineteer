"""Where the bit goes: vertical policy, drill datum, and screw length.

Written CLOSURE-first, per the dimensional-closure net's finding that 72%
of this codebase's dimensional assertions were constants copied out of the
implementation. The load-bearing tests here assert *relationships that
reference no constant*:

  - a hole's two z datums sum to its face height, and its two x datums sum
    to its face width, for every policy at every size (so a datum can never
    drift from the face it is measured on);
  - a screw's engagement plus the stack it crosses is exactly its length;
  - ``from_top`` gives ONE distance-from-top across a mixed-height stack
    while every proportional policy gives a different one per face — which
    is the entire reason the policy exists.

The constants that ARE pinned are pinned deliberately: Charlie's real
18 mm-face-over-12 mm-box stack, and the published 2-3" band, because those
are facts about the shop and the sources rather than about the code.
"""

import pytest

from cabineteer.hardware import (
    KNOB_SCREW_THREAD,
    MIN_THREAD_ENGAGEMENT_MM,
    PULL_SCREW_STOCK_LENGTHS_MM,
    STANDARD_PULL_BORE_MM,
    TARGET_THREAD_ENGAGEMENT_MM,
    MountStyle,
    get_pull,
    pull_screw_plan,
)
from cabineteer.pulls import (
    CENTER_COMFORTABLE_MAX_MM,
    CENTER_MAX_FACE_HEIGHT_MM,
    FROM_TOP_MAX_MM,
    FROM_TOP_MIN_MM,
    STANDARD_FROM_TOP_MM,
    _vertical_z,
    drill_plan_for_face,
    pull_positions,
    recommend_vertical_policy,
)

KNOB = get_pull("generic-knob-bsn-32")
BAR = get_pull("topknobs-bsn-96")

#: The five B-tower (kid1-desk) face heights under flush-top/plain-bottom,
#: and C's (kid2-desk) three under flush/flush. Not re-derived here — these
#: are checked against cabinet.face_layout in test_install_card.py; this
#: module only needs a realistic mixed-height stack.
B_FACES = (294.75, 293.5, 177.5, 177.5, 196.75)
C_FACES = (149.75, 107.5, 126.75)


# ── Vertical policy ──────────────────────────────────────────────────────


class TestFromTopPolicy:
    def test_z_is_measured_down_from_the_top(self):
        assert _vertical_z(300.0, "from_top", 63.5) == pytest.approx(236.5)

    def test_default_distance_is_the_standard(self):
        assert (_vertical_z(300.0, "from_top")
                == pytest.approx(300.0 - STANDARD_FROM_TOP_MM))

    def test_standard_sits_inside_the_published_band(self):
        # The default must be a value the sources actually support, not a
        # midpoint this codebase invented outside their range.
        assert FROM_TOP_MIN_MM <= STANDARD_FROM_TOP_MM <= FROM_TOP_MAX_MM

    @pytest.mark.parametrize("h", B_FACES + C_FACES)
    def test_one_distance_from_top_across_a_mixed_stack(self, h):
        # THE point of the policy: the distance from the top is the input,
        # so it is identical on every face regardless of height.
        z = _vertical_z(h, "from_top", 50.0)
        assert h - z == pytest.approx(50.0)

    def test_proportional_policies_do_not_hold_one_distance(self):
        # The contrast that motivates from_top: upper_third's distance from
        # the top varies with every face height in the same stack.
        drops = {round(h - _vertical_z(h, "upper_third"), 4) for h in B_FACES}
        assert len(drops) > 1

    def test_centre_is_the_same_from_either_edge(self):
        for h in B_FACES:
            z = _vertical_z(h, "center")
            assert z == pytest.approx(h - z)

    def test_off_the_bottom_edge_raises(self):
        with pytest.raises(ValueError, match="not less than the face height"):
            _vertical_z(100.0, "from_top", 100.0)

    def test_non_positive_raises(self):
        with pytest.raises(ValueError, match="must be > 0"):
            _vertical_z(300.0, "from_top", 0.0)

    def test_unknown_policy_names_from_top_among_the_options(self):
        with pytest.raises(ValueError, match="from_top"):
            _vertical_z(300.0, "middle")          # type: ignore[arg-type]

    def test_pull_positions_plumbs_the_distance(self):
        (p,) = pull_positions(381.0, 294.75, KNOB, "k", vertical="from_top",
                              from_top_mm=63.5)
        assert p.center[1] == pytest.approx(294.75 - 63.5)


class TestRecommendVerticalPolicy:
    def test_short_face_recommends_centre(self):
        policy, why = recommend_vertical_policy(CENTER_COMFORTABLE_MAX_MM)
        assert policy == "center" and "6" in why

    def test_tall_face_recommends_from_top(self):
        policy, why = recommend_vertical_policy(CENTER_MAX_FACE_HEIGHT_MM)
        assert policy == "from_top" and "10" in why

    def test_the_undecided_band_defaults_to_centre_and_says_so(self):
        mid = (CENTER_COMFORTABLE_MAX_MM + CENTER_MAX_FACE_HEIGHT_MM) / 2
        policy, why = recommend_vertical_policy(mid)
        assert policy == "center"
        assert "differ" in why      # the sources disagree here; say so

    def test_bs_tall_fronts_are_flagged_cs_are_not(self):
        # The real reason this advisory exists: B's two bottom fronts are
        # past every published threshold, C's are all under.
        assert recommend_vertical_policy(294.75)[0] == "from_top"
        assert all(recommend_vertical_policy(h)[0] == "center" for h in C_FACES)


# ── Drill datum ──────────────────────────────────────────────────────────


class TestDrillDatumCloses:
    @pytest.mark.parametrize("h", B_FACES + C_FACES)
    @pytest.mark.parametrize("policy", ["center", "upper_third",
                                        "lower_third", "from_top"])
    @pytest.mark.parametrize("pull", [KNOB, BAR], ids=["knob", "bar"])
    def test_both_datums_sum_to_the_face(self, h, policy, pull):
        # Closure, not a constant: whatever the geometry, a hole's distance
        # from one edge plus its distance from the other IS the face. A
        # datum that drifts from its own face fails here at every size.
        plan = drill_plan_for_face(381.0, h, pull, "k", vertical=policy,
                                   from_top_mm=40.0)
        for hole in plan.holes:
            assert (hole.x_from_left_mm + hole.x_from_right_mm
                    == pytest.approx(381.0))
            assert (hole.z_from_bottom_mm + hole.z_from_top_mm
                    == pytest.approx(h))

    def test_holes_match_pull_positions_exactly(self):
        # The drill layer must ADD the datum, never re-derive a coordinate.
        placements = pull_positions(381.0, 294.75, BAR, "k")
        plan = drill_plan_for_face(381.0, 294.75, BAR, "k")
        expected = [c for p in placements for c in p.hole_coords]
        got = [(h.x_from_left_mm, h.z_from_bottom_mm) for h in plan.holes]
        assert got == [tuple(e) for e in expected]

    def test_centered_flag_is_true_only_when_centred(self):
        assert drill_plan_for_face(381.0, 294.75, KNOB, "k").is_centered
        assert not drill_plan_for_face(
            381.0, 294.75, KNOB, "k", vertical="from_top").is_centered

    def test_knob_gets_one_hole_bar_gets_two_at_its_cc(self):
        knob_plan = drill_plan_for_face(381.0, 200.0, KNOB, "k")
        bar_plan = drill_plan_for_face(381.0, 200.0, BAR, "b")
        assert len(knob_plan.holes) == 1
        assert len(bar_plan.holes) == 2
        spread = (bar_plan.holes[1].x_from_left_mm
                  - bar_plan.holes[0].x_from_left_mm)
        assert spread == pytest.approx(BAR.cc_mm)

    def test_bore_defaults_to_the_8_32_clearance(self):
        assert KNOB.bore_diameter == pytest.approx(STANDARD_PULL_BORE_MM)
        assert drill_plan_for_face(
            381.0, 200.0, KNOB, "k").holes[0].diameter_mm == pytest.approx(
                STANDARD_PULL_BORE_MM)

    def test_backer_produces_the_bore_through_both_note(self):
        plan = drill_plan_for_face(381.0, 200.0, KNOB, "k",
                                   face_thickness_mm=18.0,
                                   backer_thickness_mm=12.0)
        assert any("in one pass" in n for n in plan.notes)
        # ...and states BOTH thicknesses it is talking about, rather than
        # asserting a stack it did not name.
        assert any("18" in n and "12" in n for n in plan.notes)

    def test_hardwood_banding_says_the_dims_are_finished(self):
        plan = drill_plan_for_face(381.0, 200.0, KNOB, "k",
                                   edge_band_mode="hardwood",
                                   edge_band_thickness_mm=3.2)
        assert any("FINISHED" in n for n in plan.notes)

    def test_no_banding_adds_no_banding_note(self):
        plan = drill_plan_for_face(381.0, 200.0, KNOB, "k")
        assert not any("band" in n.lower() for n in plan.notes)


# ── Screws ───────────────────────────────────────────────────────────────


class TestPullScrewPlan:
    @pytest.mark.parametrize("face,backer", [
        (18.0, 12.0), (18.0, 0.0), (19.0, 15.0), (12.0, 12.0), (25.0, 18.0),
    ])
    def test_engagement_plus_stack_is_the_length(self, face, backer):
        plan = pull_screw_plan(KNOB, face, backer)
        assert plan.stack_mm == pytest.approx(face + backer)
        assert (plan.stack_mm + plan.engagement_mm
                == pytest.approx(plan.length_mm))

    def test_chosen_length_is_one_that_can_be_bought(self):
        for face in (12.0, 18.0, 19.0, 25.0):
            plan = pull_screw_plan(KNOB, face, 12.0)
            assert plan.length_mm in PULL_SCREW_STOCK_LENGTHS_MM

    def test_charlies_stack_wants_a_one_and_a_half_inch_screw(self):
        # 18 mm face over a 12 mm box front. The screw that ships with the
        # hardware is 1" (25.4 mm) and does not reach the pull at all.
        plan = pull_screw_plan(KNOB, 18.0, 12.0)
        assert plan.stack_mm == pytest.approx(30.0)
        assert plan.length_label == '1-1/2"'
        assert plan.engagement_mm == pytest.approx(8.1, abs=0.01)
        assert plan.fits
        assert plan.thread == KNOB_SCREW_THREAD
        assert 25.4 < plan.stack_mm, "the 1\" stock screw must not reach"

    def test_a_fitting_plan_clears_the_minimum_engagement(self):
        for face in (12.0, 15.0, 18.0, 19.0, 25.0):
            for backer in (0.0, 12.0, 15.0, 18.0):
                plan = pull_screw_plan(KNOB, face, backer)
                if plan.fits:
                    assert plan.engagement_mm >= MIN_THREAD_ENGAGEMENT_MM

    def test_target_engagement_is_preferred_when_available(self):
        plan = pull_screw_plan(KNOB, 18.0, 0.0)
        assert plan.engagement_mm >= TARGET_THREAD_ENGAGEMENT_MM

    def test_unreachable_stack_reports_rather_than_rounding_up(self):
        plan = pull_screw_plan(KNOB, 18.0, 70.0)
        assert not plan.fits
        assert plan.length_mm == max(PULL_SCREW_STOCK_LENGTHS_MM)
        assert any("longest stocked" in n for n in plan.notes)

    def test_screws_per_pull_follows_hole_count(self):
        assert pull_screw_plan(KNOB, 18.0, 12.0).screws_per_pull == 1
        assert pull_screw_plan(BAR, 18.0, 12.0).screws_per_pull == 2

    def test_flush_pull_has_no_screw(self):
        flush = next((p for p in __import__(
            "cabineteer.hardware", fromlist=["PULLS"]).PULLS.values()
            if p.mount_style is MountStyle.FLUSH), None)
        if flush is None:
            pytest.skip("no flush pull in the catalog")
        assert pull_screw_plan(flush, 18.0, 12.0) is None

    def test_unsourced_tapped_depth_says_so_instead_of_guessing(self):
        # Same convention as the Salice bottom_recess: absent data is
        # reported as absent, never defaulted into a silent number.
        assert KNOB.thread_depth_mm is None
        plan = pull_screw_plan(KNOB, 18.0, 12.0)
        assert any("not in the catalog" in n for n in plan.notes)

    def test_a_known_tapped_depth_flags_bottoming_out(self):
        import dataclasses
        shallow = dataclasses.replace(KNOB, thread_depth_mm=5.0)
        plan = pull_screw_plan(shallow, 18.0, 12.0)
        assert any("BOTTOM OUT" in n for n in plan.notes)
