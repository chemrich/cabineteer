"""Tests for the Tier 1 AssembledCabinet IR, drawer_box_placement, and verify_assembly.

Covers:
1. Parity between ``compile_cabinet`` and ``_raw_panels_for_cabinet`` across the
   dimensional-closure matrix, all 26 presets, and all saved projects in
   ``~/.cabineteer/projects/`` (read-only).
2. Reachability manifest asserting every code in ``TIER1_ISSUE_CODES`` is
   triggered by an explicit test case.
3. Physical mutation tests (D10 shelf-through-divider, #91 undersized undermount
   box, short bottom butt gap, overlapping faces/doors, inset door hitting a
   y=0 fixed shelf, miter corner invariants, and [drawer, door, drawer]
   placement closure).
4. Pure-Python DAG isolation and < 5 ms/cabinet warm performance.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from pathlib import Path
import subprocess
import sys
import time
from collections import Counter

import pytest

from cabineteer.cabinet import (
    CabinetConfig,
    ColumnConfig,
    drawer_box_placement,
    drawer_box_placements,
    to_opening,
)
from cabineteer.joinery import CarcassJoinery, DrawerJoineryStyle
from cabineteer.model import (
    AABB,
    ALL_ISSUE_CODES,
    PROJECT_ISSUE_CODES,
    TIER1_ISSUE_CODES,
    TIER2_ISSUE_CODES,
    AssembledCabinet,
    AssembledProject,
    DryFitIssue,
    MachiningFeature,
    Mate,
    MeasuredOverlay,
    Panel3D,
    compile_cabinet,
    compile_project,
    verify_assembly,
    verify_project,
)
from cabineteer.presets import PRESETS
from cabineteer.project import project_from_dict
from cabineteer.server import _raw_panels_for_cabinet
from tests.test_dimensional_closure import IDS as MATRIX_IDS, MATRIX


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _base_cfg(**kw) -> CabinetConfig:
    args = dict(
        width=800.0,
        height=720.0,
        depth=457.0,
        side_thickness=18.0,
        bottom_thickness=18.0,
        top_thickness=18.0,
        back_thickness=6.0,
        shelf_thickness=18.0,
        drawer_box_thickness=12.0,
        drawer_slide="blum_tandem_plus_563h",
        drawer_joinery=DrawerJoineryStyle.DRAWER_LOCK,
        drawer_corner_lip_mm=2.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        face_top_style="plain",
        face_bottom_style="plain",
        openings=[(133.0, "drawer"), (110.0, "drawer"), (110.0, "drawer")],
    )
    args.update(kw)
    return CabinetConfig(**args)


def _replace_panel(
    assembled: AssembledCabinet,
    panel_id: str,
    **changes,
) -> AssembledCabinet:
    """Return a copy of ``assembled`` with one panel mutated via dataclasses.replace."""
    new_panels = tuple(
        dataclasses.replace(p, **changes) if p.id == panel_id else p
        for p in assembled.panels
    )
    return dataclasses.replace(assembled, panels=new_panels)


def _replace_feature(
    assembled: AssembledCabinet,
    feature_id: str,
    **changes,
) -> AssembledCabinet:
    """Return a copy of ``assembled`` with one feature mutated via dataclasses.replace."""
    new_feats = tuple(
        dataclasses.replace(f, **changes) if f.id == feature_id else f
        for f in assembled.features
    )
    return dataclasses.replace(assembled, features=new_feats)


def _panel_multiset_from_ir(assembled: AssembledCabinet) -> Counter:
    """Expand Panel3D items into a multiset comparable with _raw_panels_for_cabinet."""
    counts: Counter = Counter()
    for p in assembled.panels:
        key = (
            p.canonical,
            round(p.core_dims[0], 1),
            round(p.core_dims[1], 1),
            round(p.core_dims[2], 1),
            p.material,
            p.grain,
        )
        counts[key] += 1
    return counts


def _panel_multiset_from_raw(
    cfg: CabinetConfig, columns_raw: list | None = None
) -> Counter:
    """Expand _raw_panels_for_cabinet 4-tuple into the same comparable multiset."""
    raw_carcass, raw_6mm, raw_box, raw_faces = _raw_panels_for_cabinet(cfg, columns_raw)
    counts: Counter = Counter()
    for group in (raw_carcass, raw_6mm, raw_box, raw_faces):
        for cp in group:
            key = (
                cp.name,
                round(cp.length, 1),
                round(cp.width, 1),
                round(cp.thickness, 1),
                cp.material,
                cp.grain_direction,
            )
            counts[key] += cp.quantity
    return counts


def _assert_axis_map_matches_bbox(assembled: AssembledCabinet) -> None:
    """Every Panel3D's bbox extents must equal its finished_dims via axis_map."""
    axis_idx = {"x": 0, "y": 1, "z": 2}
    for p in assembled.panels:
        sz = p.bbox.size
        for dim_val, axis_name in zip(p.finished_dims, p.axis_map):
            actual = sz[axis_idx[axis_name]]
            assert abs(actual - dim_val) < 1e-6, (
                f"Panel '{p.id}': axis_map {p.axis_map} maps finished dim "
                f"{dim_val} to {axis_name}={actual}"
            )


def _load_saved_project_cabinets() -> list[tuple[str, CabinetConfig]]:
    """Read-only load of all cabinets from ~/.cabineteer/projects/*.json."""
    proj_dir = pathlib.Path.home() / ".cabineteer" / "projects"
    if not proj_dir.is_dir():
        return []
    out: list[tuple[str, CabinetConfig]] = []
    for f in sorted(proj_dir.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        proj = project_from_dict(data)
        for entry in proj.cabinets:
            out.append((f"{f.stem}/{entry.name}", entry.config))
    return out


SAVED_CABINETS = _load_saved_project_cabinets()


# ─── 1. Parity tests ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", MATRIX, ids=MATRIX_IDS)
def test_parity_dimensional_closure_matrix(case):
    """compile_cabinet matches _raw_panels_for_cabinet across the closure matrix."""
    asm = compile_cabinet(case.cfg, case.columns_raw)
    _assert_axis_map_matches_bbox(asm)
    assert _panel_multiset_from_ir(asm) == _panel_multiset_from_raw(
        case.cfg, case.columns_raw
    )
    issues = verify_assembly(asm)
    if case.id == "2col_uneven_door_over_drawer":
        # Two half-overlay (9.5 mm) doors meeting on an 18 mm divider overlap by 1.0 mm.
        assert len(issues) == 1
        assert issues[0].code == "panel_overlap"
        assert set(issues[0].panel_ids) == {"bay0_door1_0", "bay1_door2_0"}
        assert issues[0].measured == pytest.approx(1.0)
    elif case.id == "shelf+columns":
        # Symmetric shelves at z=120 on an 18 mm divider emit opposing_divider_mortise warnings, 0 errors.
        assert all(i.severity == "warning" and i.code == "opposing_divider_mortise" for i in issues)
        assert len(issues) >= 1
    else:
        assert issues == [], f"{case.id} unexpected dry-fit issues: {issues}"


@pytest.mark.parametrize("preset_name", sorted(PRESETS.keys()))
def test_parity_all_presets(preset_name):
    """compile_cabinet matches _raw_panels_for_cabinet across all 26 presets."""
    cfg = PRESETS[preset_name].config
    asm = compile_cabinet(cfg)
    _assert_axis_map_matches_bbox(asm)
    assert _panel_multiset_from_ir(asm) == _panel_multiset_from_raw(cfg, None)


@pytest.mark.skipif(not SAVED_CABINETS, reason="no saved projects in ~/.cabineteer/projects")
@pytest.mark.parametrize(
    "cab_id,cfg",
    SAVED_CABINETS,
    ids=[cid for cid, _ in SAVED_CABINETS],
)
def test_parity_saved_projects_readonly(cab_id, cfg):
    """compile_cabinet matches _raw_panels_for_cabinet across all saved projects."""
    asm = compile_cabinet(cfg)
    _assert_axis_map_matches_bbox(asm)
    assert _panel_multiset_from_ir(asm) == _panel_multiset_from_raw(cfg, None)


# ─── 2. Reachability manifest for TIER1_ISSUE_CODES ───────────────────────────


def _trigger_panel_overlap() -> AssembledCabinet:
    """D10: cabinet-wide fixed shelf colliding with a column divider."""
    cfg = _base_cfg(
        width=800.0,
        openings=[],
        fixed_shelf_positions=[350.0],
        columns=[
            ColumnConfig(width_mm=373.0, openings=(to_opening([684.0, "open"]),)),
            ColumnConfig(width_mm=373.0, openings=(to_opening([684.0, "open"]),)),
        ],
    )
    return compile_cabinet(cfg)


def _trigger_butt_contact_gap() -> AssembledCabinet:
    """Short bottom panel leaving a 2 mm gap against side_R."""
    asm = compile_cabinet(_base_cfg())
    bot = asm.panel_by_id("bottom")
    assert bot is not None
    short_bb = AABB(bot.bbox.x0, bot.bbox.y0, bot.bbox.z0, bot.bbox.x1 - 2.0, bot.bbox.y1, bot.bbox.z1)
    return _replace_panel(asm, "bottom", bbox=short_bb)


def _trigger_joint_overlap_mismatch() -> AssembledCabinet:
    """Rabbeted back shifted 3 mm out of its expected overlap box."""
    asm = compile_cabinet(_base_cfg(back_capture="rabbet"))
    back = asm.panel_by_id("back")
    assert back is not None
    shifted = AABB(back.bbox.x0, back.bbox.y0 - 3.0, back.bbox.z0, back.bbox.x1, back.bbox.y1 - 3.0, back.bbox.z1)
    return _replace_panel(asm, "back", bbox=shifted)


def _trigger_joint_spec_invariant() -> AssembledCabinet:
    """Drawer-lock lip so large that bottom groove cuts into it (t_fb - groove < lip)."""
    return compile_cabinet(_base_cfg(
        drawer_joinery=DrawerJoineryStyle.DRAWER_LOCK,
        drawer_box_thickness=12.0,
        drawer_corner_lip_mm=8.0,
    ))


def _trigger_drawer_side_clearance() -> AssembledCabinet:
    """#91 bug: undermount drawer box built 2*side_t (24 mm) too narrow."""
    asm = compile_cabinet(_base_cfg())
    sl = asm.panel_by_id("bay0_slot0_drawer_side_L")
    sr = asm.panel_by_id("bay0_slot0_drawer_side_R")
    assert sl is not None and sr is not None
    # Shift both sides inward by 12 mm (side_t) each -> box 24 mm too narrow.
    sl_bb = AABB(sl.bbox.x0 + 12.0, sl.bbox.y0, sl.bbox.z0, sl.bbox.x1 + 12.0, sl.bbox.y1, sl.bbox.z1)
    sr_bb = AABB(sr.bbox.x0 - 12.0, sr.bbox.y0, sr.bbox.z0, sr.bbox.x1 - 12.0, sr.bbox.y1, sr.bbox.z1)
    asm = _replace_panel(asm, sl.id, bbox=sl_bb)
    return _replace_panel(asm, sr.id, bbox=sr_bb)


def _trigger_drawer_depth_clearance() -> AssembledCabinet:
    """Drawer box extended past the cabinet's interior depth."""
    asm = compile_cabinet(_base_cfg())
    bk = asm.panel_by_id("bay0_slot0_drawer_back")
    assert bk is not None
    deep_bb = AABB(bk.bbox.x0, bk.bbox.y0 + 100.0, bk.bbox.z0, bk.bbox.x1, bk.bbox.y1 + 100.0, bk.bbox.z1)
    return _replace_panel(asm, bk.id, bbox=deep_bb)


def _trigger_face_stack_tiling() -> AssembledCabinet:
    """Face 1 shifted up by 3 mm, breaking the face_gap_mm vertical tiling."""
    asm = compile_cabinet(_base_cfg())
    f1 = asm.panel_by_id("bay0_face1")
    assert f1 is not None
    bad_bb = AABB(f1.bbox.x0, f1.bbox.y0, f1.bbox.z0 + 3.0, f1.bbox.x1, f1.bbox.y1, f1.bbox.z1 + 3.0)
    return _replace_panel(asm, f1.id, bbox=bad_bb)


TIER1_TRIGGERS = {
    "panel_overlap": _trigger_panel_overlap,
    "butt_contact_gap": _trigger_butt_contact_gap,
    "joint_overlap_mismatch": _trigger_joint_overlap_mismatch,
    "joint_spec_invariant": _trigger_joint_spec_invariant,
    "drawer_side_clearance": _trigger_drawer_side_clearance,
    "drawer_depth_clearance": _trigger_drawer_depth_clearance,
    "face_stack_tiling": _trigger_face_stack_tiling,
}


def test_tier1_reachability_manifest_complete():
    """Every code in TIER1_ISSUE_CODES must have a trigger in TIER1_TRIGGERS."""
    assert set(TIER1_TRIGGERS.keys()) == TIER1_ISSUE_CODES


@pytest.mark.parametrize("code", sorted(TIER1_ISSUE_CODES))
def test_tier1_code_is_reachable(code):
    """Every registered Tier 1 issue code fires on its minimal trigger input."""
    asm = TIER1_TRIGGERS[code]()
    issues = verify_assembly(asm)
    codes = {i.code for i in issues}
    assert code in codes, f"Expected '{code}' in {codes}; issues={issues}"


# ─── 3. Physical mutation tests ───────────────────────────────────────────────


def test_mutation_d10_shelf_through_divider():
    """D10: cabinet-wide fixed shelf intersecting a divider is caught as panel_overlap."""
    asm = _trigger_panel_overlap()
    issues = verify_assembly(asm)
    overlaps = [i for i in issues if i.code == "panel_overlap"]
    assert any(set(i.panel_ids) == {"shelf_1", "divider_0"} for i in overlaps)


def test_mutation_91_undersized_undermount_box():
    """#91: undermount box 2*side_t too narrow is caught non-circularly from bboxes."""
    asm = _trigger_drawer_side_clearance()
    issues = verify_assembly(asm)
    side_issues = [i for i in issues if i.code == "drawer_side_clearance"]
    assert len(side_issues) >= 1
    assert side_issues[0].severity == "error"
    assert side_issues[0].measured is not None
    assert side_issues[0].measured > 22.5  # Blum 563H max_side_clearance


def test_mutation_short_bottom_butt_contact():
    """Short bottom panel is caught by butt_contact_gap with exact gap measurement."""
    asm = _trigger_butt_contact_gap()
    issues = verify_assembly(asm)
    gaps = [i for i in issues if i.code == "butt_contact_gap"]
    assert any(
        set(i.panel_ids) == {"side_R", "bottom"} and abs((i.measured or 0.0) - 2.0) < 1e-6
        for i in gaps
    )


def test_mutation_overlapping_faces_and_doors():
    """Full-overlay door beside a drawer column on an 18 mm divider collides by 6 mm."""
    cfg = _base_cfg(
        width=900.0,
        openings=[],
        door_hinge="blum_clip_top_blumotion_110_full",
        columns=[
            ColumnConfig(width_mm=423.0, openings=(to_opening([684.0, "drawer"]),)),
            ColumnConfig(width_mm=423.0, openings=(to_opening([684.0, "door"]),)),
        ],
    )
    asm = compile_cabinet(cfg)
    issues = verify_assembly(asm)
    overlaps = [i for i in issues if i.code == "panel_overlap"]
    assert any(
        set(i.panel_ids) == {"bay0_face0", "bay1_door0_0"}
        and abs((i.measured or 0.0) - 6.0) < 1e-6
        for i in overlaps
    )


def test_mutation_inset_door_hits_y0_fixed_shelf():
    """Charlie's call #2: inset door at y∈[0,t] hitting a y=0 fixed shelf is an error."""
    cfg = _base_cfg(
        width=600.0,
        height=720.0,
        openings=[(684.0, "door")],
        door_hinge="blum_clip_top_blumotion_110_inset",
        fixed_shelf_positions=[350.0],
    )
    asm = compile_cabinet(cfg)
    door = asm.panel_by_id("bay0_door0_0")
    assert door is not None
    # Inset door must sit physically at y ∈ [0, door_t]
    assert door.bbox.y0 == pytest.approx(0.0)
    assert door.bbox.y1 == pytest.approx(18.0)

    issues = verify_assembly(asm)
    overlaps = [i for i in issues if i.code == "panel_overlap"]
    assert any(
        set(i.panel_ids) == {"shelf_1", "bay0_door0_0"} and i.severity == "error"
        for i in overlaps
    )

    # Setting the shelf back behind the inset door (y0 = 20.0) clears the overlap!
    shelf = asm.panel_by_id("shelf_1")
    assert shelf is not None
    setback_shelf = AABB(
        shelf.bbox.x0, 20.0, shelf.bbox.z0,
        shelf.bbox.x1, shelf.bbox.y1, shelf.bbox.z1,
    )
    asm_clear = _replace_panel(asm, "shelf_1", bbox=setback_shelf)
    overlaps_clear = [
        i for i in verify_assembly(asm_clear)
        if i.code == "panel_overlap" and "bay0_door0_0" in i.panel_ids
    ]
    assert overlaps_clear == []


def test_drawer_over_floored_door_stack_closure():
    """[drawer, door, drawer] placement accounts for door floor and closes cleanly."""
    # Interior height = 720 - 18 - 18 = 684.
    # Slot 0: drawer 150 (z: 18..168)
    # Door floor under slot 1: 18 mm (z: 168..186)
    # Slot 1: door 300 (z: 186..486)
    # Slot 2: drawer 216 (z: 486..702)
    # Sum: 150 + 18 + 300 + 216 = 684 == interior_height!
    cfg = _base_cfg(
        width=600.0,
        height=720.0,
        openings=[(150.0, "drawer"), (300.0, "door"), (216.0, "drawer")],
        door_hinge="blum_clip_top_blumotion_110_full",
    )
    pl0 = drawer_box_placement(cfg, 0)
    pl2 = drawer_box_placement(cfg, 2)
    assert pl0.opening_z == pytest.approx(18.0)
    assert pl2.opening_z == pytest.approx(18.0 + 150.0 + 18.0 + 300.0)
    assert pl2.z == pytest.approx(pl2.opening_z + pl2.drawer_config.slide.min_bottom_clearance)

    all_pls = drawer_box_placements(cfg)
    assert [(b, p.slot) for b, p in all_pls] == [(0, 0), (0, 2)]

    asm = compile_cabinet(cfg)
    assert verify_assembly(asm) == []

    # Verify slot 2 drawer box sits cleanly above the door floor (z=168..186)
    fl = asm.panel_by_id("floor_0")
    s2 = asm.panel_by_id("bay0_slot2_drawer_side_L")
    assert fl is not None and s2 is not None
    assert fl.bbox.z0 == pytest.approx(168.0)
    assert fl.bbox.z1 == pytest.approx(186.0)
    assert s2.bbox.z0 > fl.bbox.z1 + 300.0


def test_miter_corner_mates_and_invariants():
    """Mitered cabinet emits miter_corner mates, passes clean, and catches unequal thickness."""
    cfg = _base_cfg(carcass_corner_style="miter")
    asm = compile_cabinet(cfg)
    miter_mates = [m for m in asm.mates if m.kind == "miter_corner"]
    assert len(miter_mates) == 4
    assert verify_assembly(asm) == []

    # Mutate top panel to bevel_ends=False -> joint_spec_invariant
    asm_no_bevel = _replace_panel(asm, "top", bevel_ends=False)
    assert any(i.code == "joint_spec_invariant" for i in verify_assembly(asm_no_bevel))

    # Unequal thickness on miter -> joint_spec_invariant
    cfg_unequal = _base_cfg(carcass_corner_style="miter", top_thickness=24.0)
    asm_unequal = compile_cabinet(cfg_unequal)
    assert any(i.code == "joint_spec_invariant" for i in verify_assembly(asm_unequal))


def test_dado_rabbet_verified_joinery_false_with_caveat():
    """Legacy DADO_RABBET sets verified_joinery=False and stamps a caveat."""
    cfg = _base_cfg(
        carcass_joinery=CarcassJoinery.DADO_RABBET,
        width=800.0,
        openings=[],
        columns=[
            ColumnConfig(width_mm=373.0, openings=(to_opening([133.0, "drawer"]),)),
            ColumnConfig(width_mm=373.0, openings=(to_opening([684.0, "open"]),)),
        ],
    )
    asm = compile_cabinet(cfg)
    assert asm.verified_joinery is False
    assert len(asm.caveats) >= 1
    assert verify_assembly(asm) == []


@pytest.mark.parametrize("capture", ("rabbet", "dado", "half_lap"))
def test_dado_rabbet_with_non_pocket_back_capture_no_false_positive(capture):
    """DADO_RABBET + non-pocket back_capture skips carcass-back overlap checks."""
    cfg = _base_cfg(
        carcass_joinery=CarcassJoinery.DADO_RABBET,
        back_capture=capture,
        back_thickness=12.0 if capture == "half_lap" else 6.0,
    )
    asm = compile_cabinet(cfg)
    assert asm.verified_joinery is False
    assert verify_assembly(asm) == []


def test_qqq_rabbet_and_bottom_groove_wall_invariants():
    """Joinery-spec invariants catch thin QQQ front/back, thin rabbet walls, and deep bottom grooves."""
    # Rabbet too deep into 18 mm side (18 - 14 = 4 mm < 6 mm min wall)
    cfg_thin_wall = _base_cfg(back_capture="rabbet", back_rabbet_depth=14.0)
    asm_thin = compile_cabinet(cfg_thin_wall)
    assert any(i.code == "joint_spec_invariant" for i in verify_assembly(asm_thin))

    # QQQ with mutated front/back thinner than side
    asm_qqq = compile_cabinet(_base_cfg(drawer_joinery=DrawerJoineryStyle.QQQ))
    assert verify_assembly(asm_qqq) == []
    sf = asm_qqq.panel_by_id("bay0_slot0_drawer_front")
    assert sf is not None
    thin_sf = AABB(sf.bbox.x0, sf.bbox.y0, sf.bbox.z0, sf.bbox.x1, sf.bbox.y0 + 8.0, sf.bbox.z1)
    asm_qqq_bad = _replace_panel(asm_qqq, sf.id, bbox=thin_sf)
    assert any(i.code == "joint_spec_invariant" for i in verify_assembly(asm_qqq_bad))

    # Drawer bottom penetrating 10 mm into 12 mm side (leaves 2 mm < 3 mm wall)
    asm_bot = compile_cabinet(_base_cfg())
    bot = asm_bot.panel_by_id("bay0_slot0_drawer_bottom")
    assert bot is not None
    over_bot = AABB(
        bot.bbox.x0 - 4.0, bot.bbox.y0, bot.bbox.z0,
        bot.bbox.x1 + 4.0, bot.bbox.y1, bot.bbox.z1,
    )
    asm_bot_bad = _replace_panel(asm_bot, bot.id, bbox=over_bot)
    codes = {i.code for i in verify_assembly(asm_bot_bad)}
    assert "joint_spec_invariant" in codes
    assert "joint_overlap_mismatch" in codes


# ─── 4. Immutability, DAG purity & performance ────────────────────────────────


def test_ir_dataclasses_are_frozen():
    """Core IR dataclasses and MeasuredOverlay are genuinely immutable."""
    asm = compile_cabinet(_base_cfg(), measured=MeasuredOverlay(face_thickness_mm=18.2))
    assert asm.measured is not None
    assert asm.measured.face_thickness_mm == 18.2
    with pytest.raises(dataclasses.FrozenInstanceError):
        asm.verified_joinery = False  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        asm.panels[0].id = "mutated"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        asm.measured.face_thickness_mm = 19.0  # type: ignore[misc]


def test_model_dag_purity_and_lite_mode_gate():
    """model.py never imports downstream modules or cadquery, and runs in lite mode."""
    # 1. Runtime check: importing cabineteer.model must not pull in downstream modules.
    code = (
        "import sys, importlib.abc, importlib.util\n"
        "BLOCKED = {'cadquery', 'opcut', 'rectpack', 'reportlab'}\n"
        "class _Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'blocked in lite mode: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import cabineteer.model as m\n"
        "from cabineteer.cabinet import CabinetConfig\n"
        "forbidden = {'cabineteer.cutlist', 'cabineteer.assembly', "
        "'cabineteer.server', 'cabineteer.evaluation', 'cabineteer.project', 'cadquery'}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'Forbidden modules imported: {loaded}'\n"
        "asm = m.compile_cabinet(CabinetConfig(openings=[(150, 'drawer'), (300, 'door')]))\n"
        "assert isinstance(m.verify_assembly(asm), list)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # 2. Static AST check: model.py itself never references forbidden modules.
    import ast
    model_path = pathlib.Path(__file__).resolve().parents[1] / "src" / "cabineteer" / "model.py"
    tree = ast.parse(model_path.read_text(encoding="utf-8"))
    forbidden_names = {"cutlist", "assembly", "server", "evaluation", "project", "cadquery"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not (set(alias.name.split(".")) & forbidden_names), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not (set(node.module.split(".")) & forbidden_names), node.module


def test_verify_assembly_performance_under_5ms():
    """Warm compile_cabinet + verify_assembly runs in < 5 ms per cabinet across the full matrix."""
    # Warm-up pass
    for c in MATRIX:
        verify_assembly(compile_cabinet(c.cfg, c.columns_raw))

    t0 = time.perf_counter()
    for c in MATRIX:
        verify_assembly(compile_cabinet(c.cfg, c.columns_raw))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_cab_ms = elapsed_ms / len(MATRIX)
    assert per_cab_ms < 5.0, (
        f"compile_cabinet + verify_assembly took {per_cab_ms:.2f} ms/cab (limit 5.0 ms/cab)"
    )


# ─── 5. Tier 2 Reachability Manifest & Mutation Tests (PR 1b) ─────────────────


def _trigger_feature_out_of_bounds() -> AssembledCabinet:
    """G3: shelf pin row extends past top of a 500 mm tall cabinet."""
    return compile_cabinet(_base_cfg(
        height=500.0,
        openings=[(464.0, "open")],
        adj_shelf_holes=True,
        shelf_pin_start_z=80.0,
        shelf_pin_end_z=640.0,
    ))


def _trigger_bore_blow_through() -> AssembledCabinet:
    """#101: #8 x 1-1/4" (31.75 mm) false-front screw pokes through 12 + 18 = 30 mm stack."""
    asm = compile_cabinet(_base_cfg())
    ff = next(f for f in asm.features if f.kind == "false_front_screw")
    # 31.75 mm screw through 12 mm box front penetrates 19.75 mm into 18 mm face -> -1.75 mm wall
    pen = 31.75 - 12.0
    bad_bb = AABB(ff.bbox.x0, ff.bbox.y1 - pen, ff.bbox.z0, ff.bbox.x1, ff.bbox.y1, ff.bbox.z1)
    return _replace_feature(asm, ff.id, bbox=bad_bb, depth_mm=pen)


def _trigger_edge_mortise_thin_wall() -> AssembledCabinet:
    """Wide 14 mm Domino edge mortise in an 18 mm bottom leaves < 2 mm side wall."""
    asm = compile_cabinet(_base_cfg())
    edge = next(
        f for f in asm.features
        if f.kind == "domino_mortise" and f.get_meta("mortise_role") == "edge"
    )
    # Expand Z slot to [0.5, 17.5] inside 18 mm bottom -> 0.5 mm side wall (< 2.0 mm).
    bad_bb = AABB(edge.bbox.x0, edge.bbox.y0, 0.5, edge.bbox.x1, edge.bbox.y1, 17.5)
    return _replace_feature(asm, edge.id, bbox=bad_bb)


def _trigger_tenon_exceeds_mortises() -> AssembledCabinet:
    """D14: 40 mm tenon in two 15 mm mortises (15 + 15 = 30 < 40 mm)."""
    asm = compile_cabinet(_base_cfg())
    edge = next(
        f for f in asm.features
        if f.kind == "domino_mortise" and f.get_meta("mortise_role") == "edge"
    )
    new_meta = tuple(
        ("tenon_length", 40.0) if k == "tenon_length" else (k, v)
        for k, v in edge.meta
    )
    return _replace_feature(asm, edge.id, meta=new_meta)


def _trigger_pull_screw_reach() -> AssembledCabinet:
    """Short 1" (25.4 mm) pull screw across 18 + 12 = 30 mm drawer stack cannot reach pull."""
    asm = compile_cabinet(_base_cfg(drawer_pull="topknobs-blk-128"))
    ps = next(f for f in asm.features if f.kind == "pull_screw")
    new_meta = tuple(
        ("screw_length_mm", 25.4) if k == "screw_length_mm" else (k, v)
        for k, v in ps.meta
    )
    return _replace_feature(asm, ps.id, depth_mm=25.4, meta=new_meta)


def _trigger_pull_screw_bottom_out() -> AssembledCabinet:
    """Long pull screw engagement exceeds pull's tapped thread_depth_mm."""
    asm = compile_cabinet(_base_cfg(drawer_pull="topknobs-blk-128"))
    ps = next(f for f in asm.features if f.kind == "pull_screw")
    new_meta = tuple(
        ("thread_depth_mm", 6.0) if k == "thread_depth_mm"
        else ("screw_length_mm", 44.45) if k == "screw_length_mm"
        else (k, v)
        for k, v in ps.meta
    )
    return _replace_feature(asm, ps.id, depth_mm=44.45, meta=new_meta)


def _trigger_opposing_divider_mortise() -> AssembledCabinet:
    """Symmetric shelves on an 18 mm interior divider leave 18 - 15 - 15 = -12 mm core wall."""
    cfg = _base_cfg(
        width=800.0,
        openings=[],
        columns=[
            ColumnConfig(
                width_mm=373.0,
                openings=(to_opening([684.0, "open"]),),
                fixed_shelf_positions=(300.0,),
            ),
            ColumnConfig(
                width_mm=373.0,
                openings=(to_opening([684.0, "open"]),),
                fixed_shelf_positions=(300.0,),
            ),
        ],
    )
    return compile_cabinet(cfg)


def _trigger_shelf_pin_obstruction() -> AssembledCabinet:
    """Shelf pins drilled through a drawer runner zone and under a fixed shelf."""
    return compile_cabinet(_base_cfg(
        height=690.0,
        depth=600.0,
        openings=[(551.0, "door_pair"), (103.0, "drawer")],
        fixed_shelf_positions=[285.0],
        adj_shelf_holes=True,
        shelf_pin_start_z=80.0,
        shelf_pin_end_z=640.0,
    ))


def _trigger_feature_collision() -> AssembledCabinet:
    """Pull bore colliding with a door's 35 mm hinge cup."""
    asm = compile_cabinet(_base_cfg(
        openings=[(684.0, "door")],
        door_pull="topknobs-blk-128",
    ))
    cup = next(f for f in asm.features if f.kind == "hinge_cup")
    pb = next(f for f in asm.features if f.kind == "pull_bore")
    # Move pull bore dead into the hinge cup's center.
    cx = (cup.bbox.x0 + cup.bbox.x1) * 0.5
    cz = (cup.bbox.z0 + cup.bbox.z1) * 0.5
    bad_bb = AABB(cx - 2.5, pb.bbox.y0, cz - 2.5, cx + 2.5, pb.bbox.y1, cz + 2.5)
    return _replace_feature(asm, pb.id, bbox=bad_bb)


TIER2_TRIGGERS = {
    "feature_out_of_bounds": _trigger_feature_out_of_bounds,
    "bore_blow_through": _trigger_bore_blow_through,
    "edge_mortise_thin_wall": _trigger_edge_mortise_thin_wall,
    "tenon_exceeds_mortises": _trigger_tenon_exceeds_mortises,
    "pull_screw_reach": _trigger_pull_screw_reach,
    "pull_screw_bottom_out": _trigger_pull_screw_bottom_out,
    "opposing_divider_mortise": _trigger_opposing_divider_mortise,
    "shelf_pin_obstruction": _trigger_shelf_pin_obstruction,
    "feature_collision": _trigger_feature_collision,
}

def _trigger_worktop_collision() -> AssembledProject:
    """G4: worktop slab lowered into the top of a pedestal cabinet."""
    from cabineteer.project import CabinetProject, ProjectCabinet, WorktopSpec

    ped = _base_cfg(width=381.0, height=500.0, depth=457.0, openings=[(133.0, "drawer")])
    proj = CabinetProject(
        name="bad_worktop",
        cabinets=(ProjectCabinet(name="pedestal", config=ped),),
        worktop=WorktopSpec(
            width_mm=1200.0,
            depth_mm=475.0,
            thickness_mm=18.0,
            surface_height_mm=550.0,  # 100 mm feet -> z_top=450, z_bot=432 inside 500 mm cab
            x_offset_mm=0.0,
            y_offset_mm=-18.0,
            leg_count=0,
        ),
    )
    return compile_project(proj)


def _trigger_worktop_leg_collision() -> AssembledProject:
    """G4: worktop leg landing inside the left pedestal footprint."""
    from cabineteer.project import CabinetProject, ProjectCabinet, WorktopSpec

    ped = _base_cfg(width=381.0, height=389.0, depth=457.0, openings=[(133.0, "drawer")])
    proj = CabinetProject(
        name="bad_worktop_leg",
        cabinets=(ProjectCabinet(name="pedestal", config=ped),),
        worktop=WorktopSpec(
            width_mm=1219.2,
            depth_mm=475.0,
            thickness_mm=18.0,
            surface_height_mm=508.0,  # clears pedestal top (z_bot=390 > 389)
            x_offset_mm=0.0,
            y_offset_mm=-18.0,
            leg_count=4,              # corners puts left legs at x=60 inside [0, 381] pedestal
            leg_placement="corners",
        ),
    )
    return compile_project(proj)


PROJECT_TRIGGERS = {
    "worktop_collision": _trigger_worktop_collision,
    "worktop_leg_collision": _trigger_worktop_leg_collision,
}

ALL_TRIGGERS = {**TIER1_TRIGGERS, **TIER2_TRIGGERS, **PROJECT_TRIGGERS}


def test_all_issue_codes_reachability_manifest_complete():
    """Every code in ALL_ISSUE_CODES (Tier 1 + Tier 2 + project) has a trigger in ALL_TRIGGERS."""
    assert ALL_ISSUE_CODES == (TIER1_ISSUE_CODES | TIER2_ISSUE_CODES | PROJECT_ISSUE_CODES)
    assert set(TIER2_TRIGGERS.keys()) == TIER2_ISSUE_CODES
    assert set(PROJECT_TRIGGERS.keys()) == PROJECT_ISSUE_CODES
    assert set(ALL_TRIGGERS.keys()) == ALL_ISSUE_CODES


@pytest.mark.parametrize("code", sorted(PROJECT_ISSUE_CODES))
def test_project_code_is_reachable(code):
    """Every registered project-level issue code fires on its minimal trigger input."""
    ap = PROJECT_TRIGGERS[code]()
    issues = verify_project(ap)
    codes = {i.code for i in issues}
    assert code in codes, f"Expected '{code}' in {codes}; issues={issues}"


@pytest.mark.parametrize("code", sorted(TIER2_ISSUE_CODES))
def test_tier2_code_is_reachable(code):
    """Every registered Tier 2 issue code fires on its minimal trigger input."""
    asm = TIER2_TRIGGERS[code]()
    issues = verify_assembly(asm)
    codes = {i.code for i in issues}
    assert code in codes, f"Expected '{code}' in {codes}; issues={issues}"


def test_mutation_101_false_front_screw_blow_through():
    """#101: #8 x 1-1/4" screw on 12 mm box + 18 mm face triggers bore_blow_through error."""
    asm = _trigger_bore_blow_through()
    issues = [i for i in verify_assembly(asm) if i.code == "bore_blow_through"]
    assert len(issues) == 1
    assert issues[0].severity == "error"
    assert issues[0].measured is not None and issues[0].measured < 0.0
    assert issues[0].limit == pytest.approx(3.0)


def test_mutation_kapex_center_shelf_pin_obstructions():
    """kapex_center: shelf pins z=592/624 in drawer zone and z=304 under shelf 285-303 are warnings."""
    asm = _trigger_shelf_pin_obstruction()
    issues = verify_assembly(asm)
    obs = [i for i in issues if i.code == "shelf_pin_obstruction"]
    assert obs, "Expected shelf_pin_obstruction warnings"
    assert all(i.severity == "warning" for i in obs)
    # Pin z=304 overlaps fixed shelf 285..303; pins z=592 & z=624 fall in drawer runner envelope.
    msgs = "\n".join(i.message for i in obs)
    assert "304.0" in msgs
    assert "592.0" in msgs
    assert "624.0" in msgs
    # Runner-envelope obstructions carry unsourced=True because slide screw coords are unsourced.
    runner_obs = [i for i in obs if "runner envelope" in i.message]
    assert runner_obs and all(i.unsourced for i in runner_obs)


def test_mutation_g3_shelf_pin_exits_short_cabinet_top():
    """G3: shelf pin above top of short cabinet triggers feature_out_of_bounds error."""
    asm = _trigger_feature_out_of_bounds()
    oob = [i for i in verify_assembly(asm) if i.code == "feature_out_of_bounds"]
    assert len(oob) >= 1
    assert all(i.severity == "error" for i in oob)
    assert any("shelf_pin" in i.message for i in oob)


def test_mutation_d14_tenon_exceeds_mortises():
    """D14: tenon longer than combined mortise depths triggers tenon_exceeds_mortises error."""
    asm = _trigger_tenon_exceeds_mortises()
    d14 = [i for i in verify_assembly(asm) if i.code == "tenon_exceeds_mortises"]
    assert len(d14) == 1
    assert d14[0].severity == "error"
    assert d14[0].measured == pytest.approx(30.0)
    assert d14[0].limit == pytest.approx(40.0)


def test_mutation_edge_mortise_thin_side_wall():
    """Edge mortise leaving < 2 mm side wall triggers edge_mortise_thin_wall error."""
    asm = _trigger_edge_mortise_thin_wall()
    thin = [i for i in verify_assembly(asm) if i.code == "edge_mortise_thin_wall"]
    assert len(thin) == 1
    assert thin[0].severity == "error"
    assert thin[0].measured == pytest.approx(0.5)
    assert thin[0].limit == pytest.approx(2.0)


def test_mutation_opposing_divider_mortise_is_warning_not_error():
    """Charlie's decision #1: opposing 18 mm divider mortises emit warning, never error."""
    asm = _trigger_opposing_divider_mortise()
    issues = verify_assembly(asm)
    opp = [i for i in issues if i.code == "opposing_divider_mortise"]
    assert len(opp) >= 2
    assert all(i.severity == "warning" for i in opp)
    assert all(i.severity != "error" for i in issues)


def test_system32_hinge_plate_coincident_with_shelf_pin_passes_and_partial_overlap_errors():
    """Exact System-32 coincidence (<= 0.5 mm) passes; partial overlap triggers feature_collision."""
    # On height=716, door spans z=18..698 (door_h=680, hinge span=480 = 15*32 mm).
    # Plate pilots land at z=102, 134 and z=582, 614 (all at y=37 mm).
    # Starting shelf pins at z=102 (102 + 32*k) coincides with ALL 4 pilots within 0.0 mm!
    cfg_aligned = _base_cfg(
        height=716.0,
        openings=[(680.0, "door")],
        adj_shelf_holes=True,
        shelf_pin_start_z=102.0,
        shelf_pin_end_z=620.0,
    )
    asm_ok = compile_cabinet(cfg_aligned)
    assert verify_assembly(asm_ok) == []

    # Shift shelf pin start by 3 mm (z=105): pilots at 102/134/582/614 partially overlap pins!
    cfg_partial = _base_cfg(
        height=716.0,
        openings=[(680.0, "door")],
        adj_shelf_holes=True,
        shelf_pin_start_z=105.0,
        shelf_pin_end_z=620.0,
    )
    asm_bad = compile_cabinet(cfg_partial)
    collisions = [i for i in verify_assembly(asm_bad) if i.code == "feature_collision"]
    assert len(collisions) == 4
    assert all(i.severity == "error" for i in collisions)


def test_mutation_off_face_pull_bore():
    """Off-face pull bore triggers feature_out_of_bounds error."""
    asm = compile_cabinet(_base_cfg(drawer_pull="topknobs-blk-128"))
    pb = next(f for f in asm.features if f.kind == "pull_bore")
    # Shift pull bore past the right edge of its host face.
    host = asm.panel_by_id(pb.host_panel_id)
    assert host is not None
    bad_bb = AABB(
        host.bbox.x1 + 5.0, pb.bbox.y0, pb.bbox.z0,
        host.bbox.x1 + 10.0, pb.bbox.y1, pb.bbox.z1,
    )
    asm_bad = _replace_feature(asm, pb.id, bbox=bad_bb)
    oob = [
        i for i in verify_assembly(asm_bad)
        if i.code == "feature_out_of_bounds" and pb.id in i.feature_ids
    ]
    assert len(oob) == 1
    assert oob[0].severity == "error"


def test_tier2_domino_sizing_and_blum_notches_metadata():
    """Domino sizing uses carcass_domino_size_for_thickness (5x30 on 18 mm) and Blum notches are sourced."""
    # Even though CabinetConfig.domino_spec defaults to 8x40, 18 mm stock must use 5x30!
    asm = compile_cabinet(_base_cfg(side_thickness=18.0))
    doms = [f for f in asm.features if f.kind == "domino_mortise"]
    assert doms and all(f.get_meta("domino_size") == "5x30" for f in doms)

    # Non-floating-tenon joinery emits zero Domino mortises.
    asm_dado = compile_cabinet(_base_cfg(carcass_joinery=CarcassJoinery.DADO_RABBET))
    assert not any(f.kind == "domino_mortise" for f in asm_dado.features)

    # Mitered cabinet skips exterior corner mortises and records a caveat.
    asm_miter = compile_cabinet(_base_cfg(carcass_corner_style="miter"))
    assert not any(f.kind == "domino_mortise" for f in asm_miter.features)
    assert any("Mitered" in c for c in asm_miter.caveats)

    # Blum 563H emits 2 sourced rear notches per drawer + unsourced runner envelopes.
    notches = [f for f in asm.features if f.kind == "blum_rear_notch"]
    assert len(notches) == 6  # 3 drawers x 2 notches
    assert all(f.sourced and f.source_ref == "Blum INST-TDM563H-563 05.16 p2" for f in notches)
    envs = [f for f in asm.features if f.kind == "runner_envelope"]
    assert len(envs) == 6  # 3 drawers x 2 walls
    assert all(not f.sourced for f in envs)


# ─── PR 2a: Cutlist IR Projection Tests ───────────────────────────────────────


def test_raw_panels_routes_through_compile_cabinet(monkeypatch):
    """_raw_panels_for_cabinet calls compile_cabinet and projects CutlistPanels from its Panel3Ds."""
    import cabineteer.server as srv

    calls: list[tuple[CabinetConfig, list | None]] = []
    real_compile = srv.compile_cabinet

    def _spy_compile(cfg, columns=None, **kw):
        calls.append((cfg, columns))
        return real_compile(cfg, columns, **kw)

    monkeypatch.setattr(srv, "compile_cabinet", _spy_compile)

    cfg = _base_cfg(
        width=900.0,
        height=720.0,
        openings=[],
        face_top_style="cap",
        columns=[
            ColumnConfig(
                width_mm=423.0,
                openings=(to_opening([150.0, "drawer"]), to_opening([534.0, "door"])),
                fixed_shelf_positions=(350.0,),
            ),
            ColumnConfig(
                width_mm=423.0,
                openings=(to_opening([684.0, "door"]),),
            ),
        ],
    )
    raw_carcass, raw_6mm, raw_box, raw_faces = srv._raw_panels_for_cabinet(cfg, None)
    assert len(calls) == 1
    assert calls[0][0] is cfg
    assert calls[0][1] is not None and len(calls[0][1]) == 2
    assert any(p.name == "column_divider" and p.quantity == 1 for p in raw_carcass)
    assert any(p.name == "top_front_cap" for p in raw_faces)
    assert any(p.name == "door" for p in raw_faces)
    assert any(p.name == "drawer_box_bottom" for p in raw_6mm)
    assert any(p.name == "drawer_box_side" and p.quantity == 2 for p in raw_box)

    # Prove dimensions actually flow from the IR Panel3D.core_dims (not recomputed):
    # mutate side_L/side_R, back, drawer_box_side, and false_front core_dims in the IR
    # and confirm _raw_panels_for_cabinet returns the mutated numbers.
    def _mutated_compile(c, columns=None, **kw):
        asm = real_compile(c, columns, **kw)
        new_panels = []
        for p in asm.panels:
            if p.canonical == "side":
                new_panels.append(dataclasses.replace(p, core_dims=(777.0, 444.0, 18.0)))
            elif p.canonical == "back":
                new_panels.append(dataclasses.replace(p, core_dims=(666.0, 555.0, 6.0)))
            elif p.canonical == "drawer_box_side":
                new_panels.append(dataclasses.replace(p, core_dims=(333.34, 111.16, 12.0)))
            elif p.canonical == "false_front":
                new_panels.append(dataclasses.replace(p, core_dims=(412.34, 148.76, 18.0)))
            else:
                new_panels.append(p)
        return dataclasses.replace(asm, panels=tuple(new_panels))

    monkeypatch.setattr(srv, "compile_cabinet", _mutated_compile)
    c2, b2, x2, f2 = srv._raw_panels_for_cabinet(cfg, None)
    side_row = next(p for p in c2 if p.name == "side")
    assert (side_row.length, side_row.width, side_row.quantity) == (777.0, 444.0, 2)
    back_row = next(p for p in b2 if p.name == "back")
    assert (back_row.length, back_row.width) == (666.0, 555.0)
    box_side = next(p for p in x2 if p.name == "drawer_box_side")
    assert (box_side.length, box_side.width, box_side.quantity) == (333.3, 111.2, 2)
    ff_row = next(p for p in f2 if p.name == "false_front")
    assert (ff_row.length, ff_row.width) == (412.3, 148.8)


def test_cutlist_projection_contracts_preserved():
    """Verify PR 2a invariants: raw_6mm heavy bottoms, grain, door swap+grouping, banding, <=0 guard."""
    # 1. Heavy 12 mm drawer bottom still routes to raw_6mm with grain_direction == "".
    cfg_heavy = _base_cfg(
        width=900.0,
        openings=[to_opening({"height_mm": 200.0, "opening_type": "drawer", "bottom_thickness": 12.0})],
        edge_band_mode="none",
    )
    c, b, x, f = _raw_panels_for_cabinet(cfg_heavy, None)
    bot_rows = [p for p in b if p.name == "drawer_box_bottom"]
    assert len(bot_rows) == 1
    assert bot_rows[0].thickness == 12.0
    assert bot_rows[0].grain_direction == ""
    assert all(p.grain_direction == "" for p in b + x)
    assert all(p.grain_direction == "length" for p in c + f)
    assert all(p.edge_band == [] for p in c + b + x + f)

    # 2. Pair doors: length=height, width=width, quantity=2; hardwood banding shrinks core & keeps markers.
    cfg_door = _base_cfg(
        width=900.0,
        height=720.0,
        openings=[to_opening({"height_mm": 684.0, "opening_type": "door", "num_doors": 2})],
        edge_band_mode="hardwood",
        edge_band_thickness_mm=2.0,
    )
    c_hw, _b_hw, _x_hw, f_hw = _raw_panels_for_cabinet(cfg_door, None)
    doors = [p for p in f_hw if p.name == "door"]
    assert len(doors) == 1
    assert doors[0].quantity == 2
    assert doors[0].length > doors[0].width  # vertical grain: length=height, width=leaf_width
    assert doors[0].edge_band == ["all"]
    assert any(p.edge_band == ["front"] for p in c_hw)

    # 3. <= 0 mm face guard raises ValueError for both false front and door leaf.
    cfg_tiny_ff = _base_cfg(
        openings=[(2.0, "drawer"), (100.0, "drawer")],
        face_gap_mm=10.0,
    )
    with pytest.raises(ValueError, match="false front for opening 0 in column 0"):
        _raw_panels_for_cabinet(cfg_tiny_ff, None)

    cfg_tiny_door = _base_cfg(
        openings=[(2.0, "door"), (100.0, "drawer")],
        face_gap_mm=10.0,
    )
    with pytest.raises(ValueError, match="door leaf for opening 0 in column 0"):
        _raw_panels_for_cabinet(cfg_tiny_door, None)


# ─── PR 2b / 2c: Dry-Fit Print Gate & Acknowledge Overrides ────────────────────


_DRY_FIT_KEYS = {
    "mode", "passed", "blocked", "error_count", "warning_count",
    "acknowledged", "unacknowledged_error_codes", "issues", "caveats",
}
_DRY_FIT_ISSUE_KEYS = {
    "severity", "code", "message", "project", "cabinet",
    "panel_ids", "feature_ids", "measured", "limit", "unsourced",
}


def _pdf_stream_text(pdf_bytes: bytes) -> str:
    """Extract ASCII text from reportlab PDF streams (plain, Flate, or ASCII85+Flate)."""
    import base64
    import re
    import zlib

    chunks: list[str] = [pdf_bytes.decode("latin-1", errors="ignore")]
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.DOTALL):
        raw = m.group(1).strip()
        candidates = [raw]
        try:
            candidates.append(base64.a85decode(raw, adobe=True))
        except Exception:
            pass
        for cand in candidates:
            try:
                chunks.append(zlib.decompress(cand).decode("latin-1", errors="ignore"))
            except zlib.error:
                chunks.append(cand.decode("latin-1", errors="ignore"))
    return "\n".join(chunks)


def _run_coro(coro):
    """Run an async tool coroutine without clearing the thread's default event loop."""
    import asyncio

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def test_generate_cutlist_dry_fit_clean_and_dry_run_parity(monkeypatch, tmp_path):
    """generate_cutlist enforces dry_fit, compiles once, and keeps dry_run non-writing."""
    import cabineteer.server as srv

    monkeypatch.setenv("HOME", str(tmp_path))

    compile_calls = 0
    real_compile = srv.compile_cabinet

    def _spy_compile(cfg, columns=None, **kw):
        nonlocal compile_calls
        compile_calls += 1
        return real_compile(cfg, columns, **kw)

    monkeypatch.setattr(srv, "compile_cabinet", _spy_compile)

    base_args = {
        "name": "clean_cab",
        "width": 800,
        "height": 720,
        "depth": 457,
        "carcass_joinery": "floating_tenon",
        "drawer_joinery": "drawer_lock",
        "drawer_corner_lip_mm": 2.0,
        "face_top_style": "plain",
        "face_bottom_style": "plain",
        "openings": [[133, "drawer"], [110, "drawer"], [110, "drawer"]],
        "format": "csv",
    }

    res_dry = _run_coro(srv._tool_generate_cutlist({**base_args, "dry_run": True}))
    assert compile_calls == 1
    data_dry = json.loads(res_dry[0].text)
    assert data_dry["blocked"] is False
    assert data_dry["files"] == {}
    assert not (tmp_path / ".cabineteer" / "cutlists").exists()
    df_dry = data_dry["dry_fit"]
    assert set(df_dry.keys()) == _DRY_FIT_KEYS
    assert df_dry["mode"] == "dry_run"
    assert df_dry["passed"] is True
    assert df_dry["blocked"] is False
    assert df_dry["error_count"] == 0
    assert df_dry["acknowledged"] == []
    assert df_dry["unacknowledged_error_codes"] == []
    assert isinstance(df_dry["warning_count"], int)
    assert isinstance(df_dry["caveats"], list)

    res_real = _run_coro(srv._tool_generate_cutlist({**base_args, "dry_run": False}))
    assert compile_calls == 2
    data_real = json.loads(res_real[0].text)
    assert data_real["blocked"] is False
    df_real = data_real["dry_fit"]
    assert df_real["mode"] == "enforced"
    assert df_real["passed"] is True
    assert df_real["blocked"] is False
    assert df_real["issues"] == df_dry["issues"]
    assert data_real["files"]
    html = Path(data_real["files"]["layout"]).read_text(encoding="utf-8")
    assert "ACKNOWLEDGED DRY-FIT OVERRIDES" not in html
    if "pdf" in data_real["files"]:
        assert "ACKNOWLEDGED DRY-FIT OVERRIDES" not in _pdf_stream_text(
            Path(data_real["files"]["pdf"]).read_bytes()
        )
    if "parts_pdf" in data_real["files"]:
        assert "ACKNOWLEDGED DRY-FIT OVERRIDES" not in _pdf_stream_text(
            Path(data_real["files"]["parts_pdf"]).read_bytes()
        )


def test_generate_cutlist_fail_closed_gate_and_acknowledge_override(monkeypatch, tmp_path):
    """Fail-closed gate blocks unacknowledged errors, never blocks dry_run, and stamps overrides."""
    import cabineteer.server as srv

    monkeypatch.setenv("HOME", str(tmp_path))

    # 2-column cabinet with full-overlay door_pair + door on an 18 mm divider:
    # triggers TWO distinct error codes (panel_overlap + feature_collision).
    invalid_args = {
        "name": "two_error_cab",
        "width": 1200,
        "height": 762,
        "depth": 500,
        "carcass_joinery": "floating_tenon",
        "columns": [
            {
                "width_mm": 570,
                "drawer_config": [
                    [200, "drawer"],
                    [506, "door_pair"],
                ],
            },
            {
                "width_mm": 576,
                "drawer_config": [[706, "door"]],
            },
        ],
        "format": "csv",
    }

    # 1. dry_run=False, no acknowledge -> blocked, zero files written.
    res_blocked = _run_coro(srv._tool_generate_cutlist({**invalid_args, "dry_run": False}))
    data_blocked = json.loads(res_blocked[0].text)
    assert data_blocked["blocked"] is True
    assert data_blocked["files"] == {}
    assert "Dry-fit check blocked cutlist generation" in data_blocked["error"]
    assert "acknowledge=" in data_blocked["error"]
    assert not (tmp_path / ".cabineteer").exists()

    df_blocked = data_blocked["dry_fit"]
    assert set(df_blocked.keys()) == _DRY_FIT_KEYS
    assert df_blocked["mode"] == "enforced"
    assert df_blocked["passed"] is False
    assert df_blocked["blocked"] is True
    assert df_blocked["error_count"] >= 2
    assert df_blocked["acknowledged"] == []
    assert set(df_blocked["unacknowledged_error_codes"]) == {
        "feature_collision",
        "panel_overlap",
    }
    for iss in df_blocked["issues"]:
        assert set(iss.keys()) == _DRY_FIT_ISSUE_KEYS
        assert iss["project"] == ""
        assert iss["cabinet"] == "two_error_cab"

    # 2. dry_run=True -> NEVER blocks, returns full BOM/sheet summary, zero files written.
    res_dry = _run_coro(srv._tool_generate_cutlist({**invalid_args, "dry_run": True}))
    data_dry = json.loads(res_dry[0].text)
    assert data_dry["blocked"] is False
    assert data_dry["dry_run"] is True
    assert data_dry["files"] == {}
    assert "sheet_goods" in data_dry and data_dry["sheet_goods"]
    assert "panels_summary" in data_dry and data_dry["panels_summary"]
    assert "cost_estimate" in data_dry
    assert not (tmp_path / ".cabineteer").exists()
    df_dry = data_dry["dry_fit"]
    assert df_dry["mode"] == "dry_run"
    assert df_dry["passed"] is False
    assert df_dry["blocked"] is False
    assert set(df_dry["unacknowledged_error_codes"]) == {
        "feature_collision",
        "panel_overlap",
    }

    # 3. Partial acknowledge (missing feature_collision) -> still blocked, zero files written.
    res_partial = _run_coro(srv._tool_generate_cutlist({
        **invalid_args,
        "dry_run": False,
        "acknowledge": ["panel_overlap"],
    }))
    data_partial = json.loads(res_partial[0].text)
    assert data_partial["blocked"] is True
    assert data_partial["files"] == {}
    assert not (tmp_path / ".cabineteer").exists()
    df_partial = data_partial["dry_fit"]
    assert df_partial["blocked"] is True
    assert df_partial["acknowledged"] == ["panel_overlap"]
    assert df_partial["unacknowledged_error_codes"] == ["feature_collision"]

    # 4. Full acknowledge -> succeeds, writes files, stamps HTML & PDFs.
    res_ack = _run_coro(srv._tool_generate_cutlist({
        **invalid_args,
        "dry_run": False,
        "acknowledge": ["panel_overlap", "feature_collision"],
    }))
    data_ack = json.loads(res_ack[0].text)
    assert data_ack["blocked"] is False
    assert data_ack["files"]
    df_ack = data_ack["dry_fit"]
    assert df_ack["mode"] == "enforced"
    assert df_ack["passed"] is False
    assert df_ack["blocked"] is False
    assert df_ack["acknowledged"] == ["feature_collision", "panel_overlap"]
    assert df_ack["unacknowledged_error_codes"] == []

    html = Path(data_ack["files"]["layout"]).read_text(encoding="utf-8")
    assert "ACKNOWLEDGED DRY-FIT OVERRIDES" in html
    assert "feature_collision" in html
    assert "panel_overlap" in html

    if "pdf" in data_ack["files"]:
        pdf_text = _pdf_stream_text(Path(data_ack["files"]["pdf"]).read_bytes())
        assert "ACKNOWLEDGED DRY-FIT OVERRIDES" in pdf_text
        assert "feature_collision" in pdf_text
        assert "panel_overlap" in pdf_text
    if "parts_pdf" in data_ack["files"]:
        parts_text = _pdf_stream_text(Path(data_ack["files"]["parts_pdf"]).read_bytes())
        assert "ACKNOWLEDGED DRY-FIT OVERRIDES" in parts_text
        assert "feature_collision" in parts_text
        assert "panel_overlap" in parts_text


def test_generate_cutlist_warnings_only_succeeds_without_override_banner(monkeypatch, tmp_path):
    """Clean cabinet with warnings only (0 errors) succeeds without blocking or override banner."""
    import cabineteer.server as srv

    monkeypatch.setenv("HOME", str(tmp_path))

    # 2-column cabinet with symmetric per-column shelves at the same height on
    # an 18 mm divider produces opposing Domino mortise warnings (0 errors).
    args = {
        "name": "warn_only_cab",
        "width": 800,
        "height": 720,
        "depth": 457,
        "carcass_joinery": "floating_tenon",
        "columns": [
            {
                "width_mm": 373,
                "drawer_config": [[684, "open"]],
                "fixed_shelf_positions": [340.0],
            },
            {
                "width_mm": 373,
                "drawer_config": [[684, "open"]],
                "fixed_shelf_positions": [340.0],
            },
        ],
        "format": "csv",
        "dry_run": False,
    }
    res = _run_coro(srv._tool_generate_cutlist(args))
    data = json.loads(res[0].text)
    assert data["blocked"] is False
    assert data["files"]
    df = data["dry_fit"]
    assert df["mode"] == "enforced"
    assert df["passed"] is True
    assert df["blocked"] is False
    assert df["error_count"] == 0
    assert df["warning_count"] >= 1
    assert df["acknowledged"] == []

    html = Path(data["files"]["layout"]).read_text(encoding="utf-8")
    assert "ACKNOWLEDGED DRY-FIT OVERRIDES" not in html
    if "pdf" in data["files"]:
        assert "ACKNOWLEDGED DRY-FIT OVERRIDES" not in _pdf_stream_text(
            Path(data["files"]["pdf"]).read_bytes()
        )


def test_generate_project_cutlist_fail_closed_batch_and_acknowledge(monkeypatch, tmp_path):
    """Multi-project batch cutlist enforces fail-closed gate, dry_run non-blocking, and override stamps."""
    import cabineteer.server as srv
    from cabineteer.project import save_project

    monkeypatch.setenv("HOME", str(tmp_path))

    clean_proj = project_from_dict({
        "name": "proj_clean",
        "cabinets": [{
            "name": "left",
            "config": {
                "width": 600, "height": 720, "depth": 457,
                "carcass_joinery": "floating_tenon",
                "drawer_joinery": "drawer_lock",
                "drawer_corner_lip_mm": 2.0,
                "face_top_style": "plain",
                "face_bottom_style": "plain",
                "openings": [[133, "drawer"], [110, "drawer"], [110, "drawer"]],
            },
        }],
    })
    bad_proj = project_from_dict({
        "name": "proj_bad",
        "cabinets": [
            {
                "name": "inset_cab",
                "config": {
                    "width": 600, "height": 720, "depth": 457,
                    "carcass_joinery": "floating_tenon",
                    "door_hinge": "blum_clip_top_blumotion_110_inset",
                    "openings": [[684, "door"]],
                    "fixed_shelf_positions": [350.0],
                },
            },
            {
                "name": "legacy_cab",
                "config": {
                    "width": 600, "height": 720, "depth": 457,
                    "carcass_joinery": "dado_rabbet",
                    "openings": [[684, "door"]],
                },
            },
        ],
    })
    save_project(clean_proj)
    save_project(bad_proj)

    compile_calls = 0
    real_compile = srv.compile_cabinet

    def _spy_compile(cfg, columns=None, **kw):
        nonlocal compile_calls
        compile_calls += 1
        return real_compile(cfg, columns, **kw)

    monkeypatch.setattr(srv, "compile_cabinet", _spy_compile)

    # 1. dry_run=True: compiles each cabinet once, reports errors, never blocks, writes no cutlists.
    res_dry = _run_coro(srv._tool_generate_project_cutlist({
        "project_names": ["proj_clean", "proj_bad"],
        "format": "csv",
        "dry_run": True,
    }))
    assert compile_calls == 3  # 1 in proj_clean + 2 in proj_bad; no double compile
    data_dry = json.loads(res_dry[0].text)
    assert data_dry["blocked"] is False
    assert data_dry["files"] == {}
    assert not (tmp_path / ".cabineteer" / "cutlists").exists()
    df_dry = data_dry["dry_fit"]
    assert set(df_dry.keys()) == _DRY_FIT_KEYS
    assert df_dry["mode"] == "dry_run"
    assert df_dry["passed"] is False
    assert df_dry["blocked"] is False
    assert df_dry["error_count"] >= 1
    assert any("DADO_RABBET" in c for c in df_dry["caveats"])

    err_issues = [i for i in df_dry["issues"] if i["severity"] == "error"]
    assert err_issues
    assert all(i["project"] == "proj_bad" and i["cabinet"] == "inset_cab" for i in err_issues)
    assert any(i["code"] == "panel_overlap" for i in err_issues)
    for iss in df_dry["issues"]:
        assert set(iss.keys()) == _DRY_FIT_ISSUE_KEYS

    # 2. dry_run=False without acknowledge: blocked, zero cutlist files written.
    res_blocked = _run_coro(srv._tool_generate_project_cutlist({
        "project_names": ["proj_clean", "proj_bad"],
        "format": "csv",
        "dry_run": False,
    }))
    assert compile_calls == 6
    data_blocked = json.loads(res_blocked[0].text)
    assert data_blocked["blocked"] is True
    assert data_blocked["files"] == {}
    assert "Dry-fit check blocked cutlist generation" in data_blocked["error"]
    assert data_blocked["dry_fit"]["blocked"] is True
    assert data_blocked["dry_fit"]["unacknowledged_error_codes"] == ["panel_overlap"]
    assert not (tmp_path / ".cabineteer" / "cutlists").exists()

    # 3. dry_run=False with matching acknowledge: succeeds and stamps HTML & PDFs.
    res_ack = _run_coro(srv._tool_generate_project_cutlist({
        "project_names": ["proj_clean", "proj_bad"],
        "format": "csv",
        "dry_run": False,
        "acknowledge": ["panel_overlap"],
    }))
    assert compile_calls == 9
    data_ack = json.loads(res_ack[0].text)
    assert data_ack["blocked"] is False
    assert data_ack["files"]
    assert data_ack["dry_fit"]["mode"] == "enforced"
    assert data_ack["dry_fit"]["blocked"] is False
    assert data_ack["dry_fit"]["acknowledged"] == ["panel_overlap"]
    assert data_ack["dry_fit"]["unacknowledged_error_codes"] == []

    html = Path(data_ack["files"]["layout"]).read_text(encoding="utf-8")
    assert "ACKNOWLEDGED DRY-FIT OVERRIDES" in html
    assert "panel_overlap" in html
    if "pdf" in data_ack["files"]:
        assert "ACKNOWLEDGED DRY-FIT OVERRIDES" in _pdf_stream_text(
            Path(data_ack["files"]["pdf"]).read_bytes()
        )
    if "parts_pdf" in data_ack["files"]:
        assert "ACKNOWLEDGED DRY-FIT OVERRIDES" in _pdf_stream_text(
            Path(data_ack["files"]["parts_pdf"]).read_bytes()
        )


def test_parse_acknowledge_validation():
    """_parse_acknowledge rejects bare strings and non-string/empty entries."""
    import cabineteer.server as srv

    assert srv._parse_acknowledge(None) == []
    assert srv._parse_acknowledge([]) == []
    assert srv._parse_acknowledge([" panel_overlap ", "panel_overlap"]) == ["panel_overlap"]
    with pytest.raises(ValueError, match="list of dry-fit error code strings"):
        srv._parse_acknowledge("panel_overlap")
    with pytest.raises(ValueError, match="non-empty strings"):
        srv._parse_acknowledge([""])
    with pytest.raises(ValueError, match="non-empty strings"):
        srv._parse_acknowledge([123])


# ─── PR 3: Assembly IR projection & generate_assembly_instructions gate ──────


def test_build_assembly_plan_routes_through_compile_cabinet_and_matches_carcass_dims(monkeypatch):
    """build_assembly_plan projects from AssembledCabinet, reuses pre-compiled IR,
    preserves non-tenon ValueError, and matches carcass_panel_dims with 0 diffs."""
    import cabineteer.assembly_diagrams as asm_diag
    import cabineteer.model as mdl
    from cabineteer.assembly import build_assembly_plan
    from cabineteer.cabinet import carcass_panel_dims

    calls = 0
    real_compile = mdl.compile_cabinet

    def _spy_compile(cfg, columns=None, **kw):
        nonlocal calls
        calls += 1
        return real_compile(cfg, columns, **kw)

    monkeypatch.setattr(mdl, "compile_cabinet", _spy_compile)
    monkeypatch.setattr(asm_diag, "compile_cabinet", _spy_compile)

    # 1. Non-tenon joinery raises ValueError without compiling.
    dado_cfg = _base_cfg(carcass_joinery=CarcassJoinery.DADO_RABBET)
    with pytest.raises(ValueError, match="floating-tenon"):
        build_assembly_plan(dado_cfg)
    assert calls == 0

    # 2. Multi-column cabinet with fixed shelves, door floor, drawers, and rabbet back.
    cfg = _base_cfg(
        width=900.0,
        height=760.0,
        depth=500.0,
        carcass_joinery=CarcassJoinery.FLOATING_TENON,
        back_capture="rabbet",
        edge_band_mode="hardwood",
        edge_band_thickness_mm=3.0,
        openings=[],
        columns=[
            ColumnConfig(
                width_mm=423.0,
                openings=(
                    to_opening([240.0, "drawer"]),
                    to_opening([240.0, "drawer"]),
                    to_opening([244.0, "door"]),
                ),
            ),
            ColumnConfig(
                width_mm=423.0,
                openings=(to_opening([724.0, "open"]),),
                fixed_shelf_positions=(360.0,),
            ),
        ],
    )

    plan_fresh = build_assembly_plan(cfg, cabinet_name="test_cab")
    assert calls == 1

    # Passing pre-compiled AssembledCabinet skips a second compile_cabinet call.
    asm = real_compile(cfg)
    plan_reused = build_assembly_plan(cfg, cabinet_name="test_cab", assembled=asm)
    assert calls == 1
    assert plan_reused == plan_fresh

    # Panel map outlines match carcass_panel_dims finished dims with 0 diffs.
    dims_by_kind: dict[str, list] = {}
    for p in carcass_panel_dims(cfg):
        dims_by_kind.setdefault(p.kind, []).append(p)

    by_canon = {pm.canonical: pm for pm in plan_fresh.panels}
    assert by_canon["side"].draw_width == pytest.approx(dims_by_kind["side"][0].width)
    assert by_canon["side"].draw_height == pytest.approx(dims_by_kind["side"][0].length)
    assert by_canon["bottom"].draw_width == pytest.approx(dims_by_kind["bottom"][0].length)
    assert by_canon["bottom"].draw_height == pytest.approx(dims_by_kind["bottom"][0].width)
    assert by_canon["top"].draw_width == pytest.approx(dims_by_kind["top"][0].length)
    assert by_canon["top"].draw_height == pytest.approx(dims_by_kind["top"][0].width)
    assert by_canon["column_divider"].draw_width == pytest.approx(dims_by_kind["divider"][0].width)
    assert by_canon["column_divider"].draw_height == pytest.approx(dims_by_kind["divider"][0].length)
    assert by_canon["shelf"].draw_width == pytest.approx(dims_by_kind["shelf"][0].length)
    assert by_canon["shelf"].draw_height == pytest.approx(dims_by_kind["shelf"][0].width)
    assert by_canon["floor"].draw_width == pytest.approx(dims_by_kind["floor"][0].length)
    assert by_canon["floor"].draw_height == pytest.approx(dims_by_kind["floor"][0].width)

    # Domino mortise positions match Tier 2 domino_mortise features.
    domino_ys = tuple(sorted({
        round((f.bbox.y0 + f.bbox.y1) / 2.0, 1)
        for f in asm.features
        if f.kind == "domino_mortise"
    }))
    assert plan_fresh.positions == domino_ys

    # Drawer boxes preserve Blum back_machining matching blum_rear_notch features.
    assert len(plan_fresh.drawer_boxes) == 2
    assert all(b.back_machining is not None for b in plan_fresh.drawer_boxes)
    notch_hosts = {f.host_panel_id for f in asm.features if f.kind == "blum_rear_notch"}
    assert len(notch_hosts) == 2


def test_generate_assembly_instructions_fail_closed_dry_run_acknowledge_and_skip(
    monkeypatch, tmp_path
):
    """generate_assembly_instructions enforces fail-closed dry-fit gate, dry_run zero-write,
    partial/full acknowledge with HTML+PDF override banners, single-compile reuse,
    and non-tenon cabinet skip semantics."""
    import cabineteer.assembly_diagrams as asm_diag
    import cabineteer.model as mdl
    import cabineteer.server as srv
    from cabineteer.project import save_project

    monkeypatch.setenv("HOME", str(tmp_path))

    # Project with 1 floating-tenon cabinet that has TWO error codes:
    # - panel_overlap: inset door at y in [0, 18] colliding with fixed shelf at y=0
    # - feature_collision: hinge_plate_pilot colliding with domino_mortise / shelf_pin
    # Plus 1 dado_rabbet cabinet that must be skipped cleanly without failing the project.
    # Let's trigger bore_blow_through (12 mm sides with 15 mm Domino plunge) AND
    # panel_overlap (inset door + fixed shelf at y=0) on the floating-tenon cabinet.
    proj = project_from_dict({
        "name": "asm_gate_proj",
        "cabinets": [
            {
                "name": "bad_tenon",
                "config": {
                    "width": 600,
                    "height": 720,
                    "depth": 457,
                    "side_thickness": 12.0,
                    "carcass_joinery": "floating_tenon",
                    "door_hinge": "blum_clip_top_blumotion_110_inset",
                    "openings": [[684, "door"]],
                    "fixed_shelf_positions": [350.0],
                },
            },
            {
                "name": "legacy_dado",
                "config": {
                    "width": 600,
                    "height": 720,
                    "depth": 457,
                    "carcass_joinery": "dado_rabbet",
                    "openings": [[684, "door"]],
                },
            },
        ],
    })
    save_project(proj)

    compile_calls = 0
    real_compile = srv.compile_cabinet

    def _spy_compile(cfg, columns=None, **kw):
        nonlocal compile_calls
        compile_calls += 1
        return real_compile(cfg, columns, **kw)

    monkeypatch.setattr(srv, "compile_cabinet", _spy_compile)
    monkeypatch.setattr(mdl, "compile_cabinet", _spy_compile)
    monkeypatch.setattr(asm_diag, "compile_cabinet", _spy_compile)

    asm_dir = tmp_path / ".cabineteer" / "assembly"

    # 1. Blocked (default dry_run=False, no acknowledge): zero files written, no dir created.
    res_blocked = _run_coro(srv._tool_generate_assembly_instructions({
        "project_name": "asm_gate_proj",
        "format": "both",
    }))
    assert compile_calls == 2  # once per cabinet in project (no double compile)
    data_blocked = json.loads(res_blocked[0].text)
    assert data_blocked["blocked"] is True
    assert data_blocked["files"] == {}
    assert "Dry-fit check blocked assembly instruction generation" in data_blocked["error"]
    assert any("legacy_dado" in s for s in data_blocked["skipped"])
    assert not asm_dir.exists()
    df_b = data_blocked["dry_fit"]
    assert set(df_b.keys()) == _DRY_FIT_KEYS
    assert df_b["mode"] == "enforced"
    assert df_b["passed"] is False
    assert df_b["blocked"] is True
    assert set(df_b["unacknowledged_error_codes"]) == {
        "bore_blow_through",
        "panel_overlap",
    }

    # 2. dry_run=True: non-blocking, zero disk writes, full design & dry_fit report.
    res_dry = _run_coro(srv._tool_generate_assembly_instructions({
        "project_name": "asm_gate_proj",
        "format": "both",
        "dry_run": True,
    }))
    assert compile_calls == 4
    data_dry = json.loads(res_dry[0].text)
    assert data_dry["blocked"] is False
    assert data_dry["dry_run"] is True
    assert data_dry["files"] == {}
    assert len(data_dry["designs"]) == 1
    assert any("legacy_dado" in s for s in data_dry["skipped"])
    assert not asm_dir.exists()
    df_d = data_dry["dry_fit"]
    assert df_d["mode"] == "dry_run"
    assert df_d["passed"] is False
    assert df_d["blocked"] is False
    assert set(df_d["unacknowledged_error_codes"]) == {
        "bore_blow_through",
        "panel_overlap",
    }

    # 3. Partial acknowledge: still blocked, zero disk writes.
    res_partial = _run_coro(srv._tool_generate_assembly_instructions({
        "project_name": "asm_gate_proj",
        "format": "both",
        "acknowledge": ["panel_overlap"],
    }))
    assert compile_calls == 6
    data_partial = json.loads(res_partial[0].text)
    assert data_partial["blocked"] is True
    assert data_partial["files"] == {}
    assert not asm_dir.exists()
    df_p = data_partial["dry_fit"]
    assert df_p["blocked"] is True
    assert df_p["acknowledged"] == ["panel_overlap"]
    assert df_p["unacknowledged_error_codes"] == ["bore_blow_through"]

    # 4. Full acknowledge: succeeds, writes HTML + PDF, stamps override banner on both.
    res_ack = _run_coro(srv._tool_generate_assembly_instructions({
        "project_name": "asm_gate_proj",
        "format": "both",
        "acknowledge": ["panel_overlap", "bore_blow_through"],
    }))
    assert compile_calls == 8
    data_ack = json.loads(res_ack[0].text)
    assert data_ack["blocked"] is False
    assert "html" in data_ack["files"]
    assert any("legacy_dado" in s for s in data_ack["skipped"])
    df_a = data_ack["dry_fit"]
    assert df_a["mode"] == "enforced"
    assert df_a["passed"] is False
    assert df_a["blocked"] is False
    assert df_a["acknowledged"] == ["bore_blow_through", "panel_overlap"]
    assert df_a["unacknowledged_error_codes"] == []

    html = Path(data_ack["files"]["html"]).read_text(encoding="utf-8")
    assert "ACKNOWLEDGED DRY-FIT OVERRIDES" in html
    assert "bore_blow_through" in html
    assert "panel_overlap" in html

    if "pdf" in data_ack["files"]:
        pdf_text = _pdf_stream_text(Path(data_ack["files"]["pdf"]).read_bytes())
        assert "ACKNOWLEDGED DRY-FIT OVERRIDES" in pdf_text
        assert "bore_blow_through" in pdf_text
        assert "panel_overlap" in pdf_text


def test_generate_assembly_instructions_clean_project_no_override_banner(monkeypatch, tmp_path):
    """Clean floating-tenon project with skipped non-tenon sibling succeeds with no override banner."""
    import cabineteer.server as srv
    from cabineteer.project import save_project

    monkeypatch.setenv("HOME", str(tmp_path))

    proj = project_from_dict({
        "name": "asm_clean_proj",
        "cabinets": [
            {
                "name": "clean_tenon",
                "config": {
                    "width": 600,
                    "height": 720,
                    "depth": 457,
                    "carcass_joinery": "floating_tenon",
                    "drawer_joinery": "drawer_lock",
                    "drawer_corner_lip_mm": 2.0,
                    "face_top_style": "plain",
                    "face_bottom_style": "plain",
                    "openings": [[133, "drawer"], [110, "drawer"], [110, "drawer"]],
                },
            },
            {
                "name": "skipped_dado",
                "config": {
                    "width": 600,
                    "height": 720,
                    "depth": 457,
                    "carcass_joinery": "dado_rabbet",
                    "openings": [[684, "door"]],
                },
            },
        ],
    })
    save_project(proj)

    res = _run_coro(srv._tool_generate_assembly_instructions({
        "project_name": "asm_clean_proj",
        "format": "both",
    }))
    data = json.loads(res[0].text)
    assert data["blocked"] is False
    assert "html" in data["files"]
    assert any("skipped_dado" in s for s in data["skipped"])
    assert data["dry_fit"]["passed"] is True
    assert data["dry_fit"]["blocked"] is False
    assert data["dry_fit"]["acknowledged"] == []

    html = Path(data["files"]["html"]).read_text(encoding="utf-8")
    assert "ACKNOWLEDGED DRY-FIT OVERRIDES" not in html
    if "pdf" in data["files"]:
        pdf_text = _pdf_stream_text(Path(data["files"]["pdf"]).read_bytes())
        assert "ACKNOWLEDGED DRY-FIT OVERRIDES" not in pdf_text


# ─── PR 4a: Evaluator Wiring & AssembledProject (D10, G3, G4) ────────────────


def test_evaluate_cabinet_catches_d10_shelf_through_divider():
    """PR 4a (D10): evaluate_cabinet flags a cabinet-wide shelf intersecting a divider."""
    from cabineteer.evaluation import Severity, evaluate_cabinet

    cfg = _base_cfg(
        width=800.0,
        height=720.0,
        depth=457.0,
        openings=[],
        columns=[
            ColumnConfig(width_mm=373.0, openings=(to_opening([684, "open"]),)),
            ColumnConfig(width_mm=373.0, openings=(to_opening([684, "open"]),)),
        ],
        fixed_shelf_positions=[300.0],
    )
    issues = evaluate_cabinet(cfg)
    hits = [
        i for i in issues
        if i.check == "dry_fit.panel_overlap" and i.severity == Severity.ERROR
    ]
    assert hits, f"Expected dry_fit.panel_overlap error for D10, got {issues}"
    assert any("divider_0" in (i.part_a, i.part_b) for i in hits)


def test_evaluate_cabinet_catches_g3_shelf_pin_out_of_bounds():
    """PR 4a (G3): evaluate_cabinet flags shelf pins extending past a short cabinet."""
    from cabineteer.evaluation import Severity, evaluate_cabinet

    cfg = _base_cfg(
        width=600.0,
        height=400.0,
        depth=457.0,
        openings=[(364.0, "open")],
        adj_shelf_holes=True,
        shelf_pin_start_z=80.0,
        shelf_pin_end_z=640.0,  # exceeds 400 mm cabinet height
    )
    issues = evaluate_cabinet(cfg)
    hits = [
        i for i in issues
        if i.check == "dry_fit.feature_out_of_bounds" and i.severity == Severity.ERROR
    ]
    assert hits, f"Expected dry_fit.feature_out_of_bounds error for G3, got {issues}"


def test_evaluate_cabinet_catches_inset_door_hitting_fixed_shelf():
    """PR 4a: evaluate_cabinet flags an inset door colliding with a y=0 fixed shelf."""
    from cabineteer.evaluation import Severity, evaluate_cabinet

    cfg = _base_cfg(
        width=600.0,
        height=720.0,
        depth=457.0,
        openings=[(684.0, "door")],
        door_hinge="blum_clip_top_blumotion_110_inset",
        fixed_shelf_positions=[350.0],
    )
    issues = evaluate_cabinet(cfg)
    hits = [
        i for i in issues
        if i.check == "dry_fit.panel_overlap" and i.severity == Severity.ERROR
    ]
    assert hits, f"Expected dry_fit.panel_overlap for inset door vs y=0 shelf, got {issues}"


def test_compile_project_foot_height_inference_and_override():
    """compile_project resolves foot_height_mm from LegSpec, supports override, and notes caveats."""
    from cabineteer.project import CabinetProject, ProjectCabinet, WorktopSpec

    ped = _base_cfg(
        width=381.0,
        height=389.0,
        depth=457.0,
        leg_key="richelieu_176138106",  # 100 mm
        openings=[(133.0, "drawer"), (110.0, "drawer"), (110.0, "drawer")],
    )
    proj = CabinetProject(
        name="foot_test",
        cabinets=(ProjectCabinet(name="ped", config=ped),),
        worktop=WorktopSpec(
            width_mm=1219.2,
            depth_mm=475.0,
            thickness_mm=18.0,
            surface_height_mm=508.0,
            x_offset_mm=0.0,
            y_offset_mm=-18.0,
            leg_count=2,
            leg_placement="right_end",
        ),
    )

    ap_inferred = compile_project(proj)
    assert ap_inferred.foot_height_mm == pytest.approx(100.0)
    assert ap_inferred.caveats, "Expected caveat when foot_height_mm is inferred"
    assert ap_inferred.worktop_bbox is not None
    assert ap_inferred.worktop_bbox.z0 == pytest.approx(390.0)
    assert ap_inferred.worktop_bbox.z1 == pytest.approx(408.0)
    assert len(ap_inferred.worktop_leg_bboxes) == 2
    assert all(lb.z0 == pytest.approx(-100.0) and lb.z1 == pytest.approx(390.0)
               for lb in ap_inferred.worktop_leg_bboxes)

    ap_explicit = compile_project(proj, foot_height_mm=100.0)
    assert ap_explicit.foot_height_mm == pytest.approx(100.0)
    assert ap_explicit.caveats == ()

    # Zero legs -> foot_height_mm == 0.0
    ped_no_legs = _base_cfg(width=381.0, height=389.0, depth=457.0, leg_count=0,
                            openings=[(133.0, "drawer")])
    proj_no_legs = CabinetProject(
        name="no_legs",
        cabinets=(ProjectCabinet(name="ped", config=ped_no_legs),),
    )
    ap_no_legs = compile_project(proj_no_legs)
    assert ap_no_legs.foot_height_mm == pytest.approx(0.0)


def test_verify_project_catches_g4_worktop_and_leg_collisions():
    """PR 4a (G4): verify_project flags worktop slab and worktop leg collisions."""
    wt_issues = verify_project(_trigger_worktop_collision())
    wt_hits = [i for i in wt_issues if i.code == "worktop_collision"]
    assert wt_hits and all(i.severity == "error" for i in wt_hits)
    assert all(i.project == "bad_worktop" and i.cabinet == "pedestal" for i in wt_hits)

    leg_issues = verify_project(_trigger_worktop_leg_collision())
    leg_hits = [i for i in leg_issues if i.code == "worktop_leg_collision"]
    assert leg_hits and all(i.severity == "error" for i in leg_hits)
    assert all(i.project == "bad_worktop_leg" and i.cabinet == "pedestal" for i in leg_hits)
    # Worktop itself clears the pedestal top (z_bot=390 > 389), so no worktop_collision.
    assert not any(i.code == "worktop_collision" for i in leg_issues)


@pytest.mark.skipif(
    not (Path.home() / ".cabineteer" / "projects" / "kid1-desk.json").exists(),
    reason="kid1-desk.json not present in ~/.cabineteer/projects",
)
def test_verify_project_kid1_desk_clean_with_kneehole_gap():
    """Real saved kid1-desk passes verify_project with 0 errors when placed with 48\" kneehole gap."""
    raw = json.loads(
        (Path.home() / ".cabineteer" / "projects" / "kid1-desk.json").read_text(encoding="utf-8")
    )
    proj = project_from_dict(raw)
    ap = compile_project(proj, gap_mm=1219.2)
    issues = verify_project(ap)
    errors = [i for i in issues if i.severity == "error"]
    assert errors == [], f"Unexpected errors on kid1-desk: {errors}"


@pytest.mark.skipif(
    not (Path.home() / ".cabineteer" / "projects" / "kid2-desk.json").exists(),
    reason="kid2-desk.json not present in ~/.cabineteer/projects",
)
def test_verify_project_kid2_desk_clean():
    """Real saved kid2-desk passes verify_project with 0 errors."""
    raw = json.loads(
        (Path.home() / ".cabineteer" / "projects" / "kid2-desk.json").read_text(encoding="utf-8")
    )
    proj = project_from_dict(raw)
    ap = compile_project(proj)
    issues = verify_project(ap)
    errors = [i for i in issues if i.severity == "error"]
    assert errors == [], f"Unexpected errors on kid2-desk: {errors}"


def test_tool_evaluate_project_surfaces_worktop_and_leg_collisions():
    """_tool_evaluate_project surfaces dry_fit.worktop_collision and dry_fit.worktop_leg_collision."""
    import cabineteer.server as srv

    bad_payload = {
        "name": "eval_proj_g4",
        "cabinets": [
            {
                "name": "pedestal",
                "config": {
                    "width": 381,
                    "height": 389,
                    "depth": 457,
                    "carcass_joinery": "floating_tenon",
                    "drawer_joinery": "drawer_lock",
                    "drawer_slide": "blum_tandem_plus_563h",
                    "drawer_box_thickness": 12,
                    "face_top_style": "plain",
                    "face_bottom_style": "plain",
                    "leg_key": "richelieu_176138106",
                    "openings": [[133, "drawer"], [110, "drawer"], [110, "drawer"]],
                },
            },
        ],
        "worktop": {
            "width_mm": 1219.2,
            "depth_mm": 475.0,
            "thickness_mm": 18.0,
            "surface_height_mm": 450.0,  # z_bot=332 inside 389 pedestal -> worktop_collision
            "x_offset_mm": 0.0,
            "y_offset_mm": -18.0,
            "leg_count": 4,              # left legs inside pedestal -> worktop_leg_collision
            "leg_placement": "corners",
        },
    }
    res = _run_coro(srv._tool_evaluate_project({"project": bad_payload}))
    data = json.loads(res[0].text)
    assert data["summary"]["pass"] is False
    checks = {i["check"] for i in data["project_issues"]}
    assert "dry_fit.worktop_collision" in checks
    assert "dry_fit.worktop_leg_collision" in checks

    # Fix slab height and move legs to right_end -> passes cleanly!
    good_payload = json.loads(json.dumps(bad_payload))
    good_payload["worktop"]["surface_height_mm"] = 508.0
    good_payload["worktop"]["leg_count"] = 2
    good_payload["worktop"]["leg_placement"] = "right_end"
    res_ok = _run_coro(srv._tool_evaluate_project({"project": good_payload}))
    data_ok = json.loads(res_ok[0].text)
    assert data_ok["summary"]["pass"] is True
    assert not any(i["check"].startswith("dry_fit.") for i in data_ok["project_issues"])


# ─── PR 4b: CadQuery 3D builder projection from AssembledCabinet.panels ──────


def test_acyclic_dag_cabinet_lazy_model_import_and_pure_model():
    """cabinet.py only imports model lazily; model.py never imports cadquery."""
    import ast

    src_dir = Path(__file__).resolve().parent.parent / "src" / "cabineteer"

    cab_tree = ast.parse((src_dir / "cabinet.py").read_text(encoding="utf-8"))
    for node in cab_tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "cabineteer.model" and not alias.name.endswith(".model")
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "model" and node.module != "cabineteer.model"

    mod_tree = ast.parse((src_dir / "model.py").read_text(encoding="utf-8"))
    for node in ast.walk(mod_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "cadquery" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module and "cadquery" in node.module)


def _walk_cq_world_bboxes(assy, cq_mod):
    """Return ``{full_path: (xmin, ymin, zmin, xmax, ymax, zmax)}`` for every solid."""
    out: dict[str, tuple[float, float, float, float, float, float]] = {}

    def _walk(node, loc, prefix):
        for child in node.children:
            cloc = child.loc if child.loc is not None else cq_mod.Location()
            world = (loc * cloc) if loc is not None else cloc
            path = f"{prefix}/{child.name}" if prefix else child.name
            if child.obj is not None:
                dx, dy, dz = world.toTuple()[0]
                bb = None
                for solid in child.obj.solids().vals():
                    b = solid.BoundingBox()
                    cur = (b.xmin + dx, b.ymin + dy, b.zmin + dz,
                           b.xmax + dx, b.ymax + dy, b.zmax + dz)
                    if bb is None:
                        bb = cur
                    else:
                        bb = (
                            min(bb[0], cur[0]), min(bb[1], cur[1]), min(bb[2], cur[2]),
                            max(bb[3], cur[3]), max(bb[4], cur[4]), max(bb[5], cur[5]),
                        )
                if bb is not None:
                    out[path] = bb
            _walk(child, world, path)

    _walk(assy, None, "")
    return out


def _pr4b_cases():
    from cabineteer.cabinet import CabinetConfig, bays_from_config
    from cabineteer.joinery import CarcassJoinery, DrawerJoineryStyle

    def _c(**kw):
        defaults = dict(
            width=800.0,
            height=720.0,
            depth=457.0,
            side_thickness=18.0,
            bottom_thickness=18.0,
            top_thickness=18.0,
            back_thickness=6.0,
            shelf_thickness=18.0,
            drawer_box_thickness=12.0,
            drawer_slide="blum_tandem_plus_563h",
            drawer_joinery=DrawerJoineryStyle.DRAWER_LOCK,
            drawer_corner_lip_mm=2.0,
            carcass_joinery=CarcassJoinery.FLOATING_TENON,
            face_top_style="cap",
            face_bottom_style="flush",
            openings=[(133.0, "drawer"), (110.0, "drawer"), (110.0, "drawer")],
        )
        defaults.update(kw)
        return CabinetConfig(**defaults)

    uneven_cols = [
        {
            "width_mm": 380.0,
            "openings": [[150, "drawer"], [534, "door"]],
            "fixed_shelf_positions": [380.0],
        },
        {
            "width_mm": 366.0,
            "openings": [[150, "drawer"], [150, "drawer"], [384, "door"]],
            "fixed_shelf_positions": [500.0],
        },
    ]

    return [
        pytest.param([_c()], {}, id="single_bay_drawers_cap"),
        pytest.param(
            bays_from_config(
                _c(
                    width=800.0,
                    openings=[],
                    door_hinge="blum_clip_top_blumotion_110_half",
                ),
                uneven_cols,
            ),
            {},
            id="multi_bay_shelves_floors_doors_drawers",
        ),
        pytest.param(
            [
                _c(
                    width=600.0,
                    openings=[(684.0, "door_pair")],
                    door_hinge="blum_clip_top_blumotion_110_inset",
                    face_top_style="plain",
                    face_bottom_style="plain",
                )
            ],
            {},
            id="inset_door_pair",
        ),
        pytest.param(
            [_c(back_capture="dado", back_style="under_top", back_thickness=12.0)],
            {"face_top_style": "flush", "face_bottom_style": "plain"},
            id="dado_back_flush_override",
        ),
        pytest.param(
            [_c(back_capture="half_lap", back_thickness=12.0)],
            {},
            id="half_lap_back",
        ),
        pytest.param(
            [_c(carcass_corner_style="miter")],
            {},
            id="miter_corner_caveat",
        ),
    ]


@pytest.mark.parametrize("bay_configs,builder_kw", _pr4b_cases())
def test_build_multi_bay_cabinet_compiles_ir_once_and_matches_panel_bboxes(
    bay_configs, builder_kw, monkeypatch
):
    """build_multi_bay_cabinet calls compile_cabinet once and every 3D solid
    matches its Panel3D.bbox (except the documented D12 miter top/bottom caveat).
    """
    cq = pytest.importorskip("cadquery")

    import cabineteer.model as model_mod
    from cabineteer.cabinet import (
        _IR_CARCASS_RENDER_NAMES,
        _IR_DRAWER_RENDER_NAMES,
        bay_x_offsets,
        build_multi_bay_cabinet,
    )

    calls: list[model_mod.AssembledCabinet] = []
    orig_compile = model_mod.compile_cabinet

    def _spy_compile(*args, **kwargs):
        res = orig_compile(*args, **kwargs)
        calls.append(res)
        return res

    monkeypatch.setattr(model_mod, "compile_cabinet", _spy_compile)

    assy, _parts = build_multi_bay_cabinet(
        bay_configs,
        include_drawers=True,
        include_faces=True,
        include_feet=False,
        **builder_kw,
    )

    assert len(calls) == 1, f"Expected compile_cabinet called once, got {len(calls)}"
    assembled = calls[0]
    world_boxes = _walk_cq_world_bboxes(assy, cq)

    # Count door leaves per (bay, slot) for single vs pair naming.
    door_counts: dict[tuple[int, int], int] = {}
    for p in assembled.panels:
        if p.role == "door" and p.bay is not None and p.slot is not None:
            door_counts[(p.bay, p.slot)] = door_counts.get((p.bay, p.slot), 0) + 1

    _, total_width = bay_x_offsets(bay_configs)
    side_t = float(bay_configs[0].side_thickness)

    div_idx = 0
    shelf_idx = 0
    floor_idx = 0
    matched_paths: set[str] = set()

    for p in assembled.panels:
        if p.id in _IR_CARCASS_RENDER_NAMES:
            path = _IR_CARCASS_RENDER_NAMES[p.id]
        elif p.role == "carcass" and p.canonical == "column_divider":
            path = f"divider_{div_idx}"
            div_idx += 1
        elif p.role == "carcass" and p.canonical.startswith("shelf"):
            path = f"shelf_{shelf_idx}"
            shelf_idx += 1
        elif p.role == "carcass" and p.canonical == "floor":
            path = f"floor_{floor_idx}"
            floor_idx += 1
        elif p.role == "face":
            path = f"bay{p.bay}_face{p.slot}"
        elif p.role == "door":
            n_leaves = door_counts[(p.bay, p.slot)]
            path = (
                f"bay{p.bay}_door{p.slot}_{p.leaf}"
                if n_leaves > 1
                else f"bay{p.bay}_door{p.slot}"
            )
        elif p.role == "drawer_box":
            child_name = _IR_DRAWER_RENDER_NAMES[(p.canonical, p.leaf)]
            path = f"bay{p.bay}_drawer{p.slot}/{child_name}"
        else:
            raise AssertionError(f"Unhandled IR panel in render parity test: {p}")

        assert path in world_boxes, f"Missing 3D node {path!r} (have {sorted(world_boxes)})"
        matched_paths.add(path)
        actual = world_boxes[path]

        if p.bevel_ends and p.id in ("bottom", "top"):
            # D12 miter caveat: 3D keeps butt-length between sides to avoid
            # 148k mm³ corner collisions until 45° bevels are modelled.
            expected = (
                side_t, p.bbox.y0, p.bbox.z0,
                total_width - side_t, p.bbox.y1, p.bbox.z1,
            )
        else:
            expected = (
                p.bbox.x0, p.bbox.y0, p.bbox.z0,
                p.bbox.x1, p.bbox.y1, p.bbox.z1,
            )

        assert actual == pytest.approx(expected, abs=0.05), (
            f"{path} ({p.id}): 3D bbox {actual} != IR bbox {expected}"
        )

    assert matched_paths == set(world_boxes.keys()), (
        f"Unexpected extra 3D solids: {set(world_boxes.keys()) - matched_paths}"
    )
