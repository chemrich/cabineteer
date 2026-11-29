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
    TIER1_ISSUE_CODES,
    AssembledCabinet,
    DryFitIssue,
    Mate,
    MeasuredOverlay,
    Panel3D,
    compile_cabinet,
    verify_assembly,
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
    """Warm verify_assembly runs in < 5 ms per cabinet across the full matrix."""
    compiled = [compile_cabinet(c.cfg, c.columns_raw) for c in MATRIX]
    # Warm-up pass
    for asm in compiled:
        verify_assembly(asm)

    t0 = time.perf_counter()
    for asm in compiled:
        verify_assembly(asm)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_cab_ms = elapsed_ms / len(compiled)
    assert per_cab_ms < 5.0, (
        f"verify_assembly took {per_cab_ms:.2f} ms/cab (limit 5.0 ms/cab)"
    )
