"""Tests for output_name and dry_run guards on generate_project_cutlist (and generate_cutlist)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from cabineteer import project as pmod
from cabineteer.server import (
    _tool_design_project,
    _tool_generate_cutlist,
    _tool_generate_project_cutlist,
    call_tool,
    list_tools,
)


def _run(coro):
    # Match the existing test_server_*.py convention: asyncio.run() closes the
    # default loop, breaking later test files that call asyncio.get_event_loop().
    return asyncio.get_event_loop().run_until_complete(coro)


def _sample_project(name: str = "sideboard") -> dict:
    return {
        "name": name,
        "shared": {
            "side_thickness": 18,
            "drawer_slide": "blum_tandem_550h",
            "carcass_joinery": "floating_tenon",
        },
        "cabinets": [
            {
                "name": "left",
                "config": {
                    "width": 800,
                    "height": 760,
                    "depth": 480,
                    "openings": [[150, "drawer"], [574, "door_pair"]],
                },
            },
            {
                "name": "right",
                "config": {
                    "width": 800,
                    "height": 760,
                    "depth": 480,
                    "openings": [[150, "drawer"], [574, "door_pair"]],
                },
            },
        ],
    }


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """Redirect HOME and project_dir into tmp_path so ~/.cabineteer/ is never touched."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(pmod, "project_dir", lambda: tmp_path / ".cabineteer" / "projects")
    return tmp_path


class TestOutputName:
    def test_custom_output_name_writes_only_to_named_folder_and_leaves_project_untouched(
        self, isolated_home
    ):
        # Save a project and seed its live cutlist directory with sentinel paperwork.
        _run(_tool_design_project(_sample_project("sideboard")))
        live_dir = isolated_home / ".cabineteer" / "cutlists" / "sideboard"
        live_dir.mkdir(parents=True)
        sentinel = live_dir / "sideboard_cutlist.csv"
        sentinel.write_text("LIVE SHOP PAPERWORK — DO NOT OVERWRITE\n", encoding="utf-8")

        raw = _run(
            _tool_generate_project_cutlist(
                {
                    "project_name": "sideboard",
                    "output_name": "sideboard_probe",
                    "optimizer": "strip",
                }
            )
        )
        data = json.loads(raw[0].text)

        assert data["project"] == "sideboard"
        assert data["output_name"] == "sideboard_probe"
        assert data["files"], "expected output files to be written"

        probe_dir = isolated_home / ".cabineteer" / "cutlists" / "sideboard_probe"
        assert probe_dir.is_dir()
        for fpath in data["files"].values():
            p = Path(fpath)
            assert p.parent == probe_dir
            assert p.name.startswith("sideboard_probe_")
            assert p.is_file()

        # Live folder must be completely untouched.
        assert list(live_dir.iterdir()) == [sentinel]
        assert sentinel.read_text(encoding="utf-8") == "LIVE SHOP PAPERWORK — DO NOT OVERWRITE\n"

    def test_omitted_output_name_defaults_to_project_folder(self, isolated_home):
        raw = _run(
            _tool_generate_project_cutlist(
                {
                    "project": _sample_project("credenza"),
                    "optimizer": "strip",
                }
            )
        )
        data = json.loads(raw[0].text)

        assert data["project"] == "credenza"
        assert "output_name" not in data
        expected_dir = isolated_home / ".cabineteer" / "cutlists" / "credenza"
        assert expected_dir.is_dir()
        for fpath in data["files"].values():
            assert Path(fpath).parent == expected_dir

    def test_batch_mode_honours_output_name(self, isolated_home):
        _run(_tool_design_project(_sample_project("proj_a")))
        _run(_tool_design_project(_sample_project("proj_b")))

        raw = _run(
            _tool_generate_project_cutlist(
                {
                    "project_names": ["proj_a", "proj_b"],
                    "output_name": "batch_probe",
                    "optimizer": "strip",
                }
            )
        )
        data = json.loads(raw[0].text)

        assert data["output_name"] == "batch_probe"
        probe_dir = isolated_home / ".cabineteer" / "cutlists" / "batch_probe"
        assert probe_dir.is_dir()
        for fpath in data["files"].values():
            assert Path(fpath).parent == probe_dir
        assert not (isolated_home / ".cabineteer" / "cutlists" / "proj_a").exists()
        assert not (isolated_home / ".cabineteer" / "cutlists" / "proj_b").exists()
        assert not (isolated_home / ".cabineteer" / "cutlists" / "proj_a-proj_b").exists()

    @pytest.mark.parametrize(
        "bad_name",
        [
            "../evil",
            "../../tmp/pwned",
            "sub/dir",
            "sub\\dir",
            ".hidden",
            "",
            "x" * 101,
        ],
    )
    def test_path_traversal_and_unsafe_output_name_rejected(self, isolated_home, bad_name):
        with pytest.raises(ValueError, match="Invalid output_name"):
            _run(
                _tool_generate_project_cutlist(
                    {
                        "project": _sample_project("sideboard"),
                        "output_name": bad_name,
                        "optimizer": "strip",
                    }
                )
            )
        assert not (isolated_home / ".cabineteer" / "cutlists").exists()

    def test_traversal_output_name_surfaces_as_tool_error(self, isolated_home):
        res = _run(
            call_tool(
                "generate_project_cutlist",
                {
                    "project": _sample_project("sideboard"),
                    "output_name": "../../tmp/pwned",
                    "optimizer": "strip",
                },
            )
        )
        assert res[0].text.startswith("ERROR: ")
        assert "Invalid output_name" in res[0].text
        assert not (isolated_home / ".cabineteer" / "cutlists").exists()

    def test_traversal_output_name_rejected_even_in_dry_run(self, isolated_home):
        with pytest.raises(ValueError, match="Invalid output_name"):
            _run(
                _tool_generate_project_cutlist(
                    {
                        "project": _sample_project("sideboard"),
                        "output_name": "../escape",
                        "dry_run": True,
                        "optimizer": "strip",
                    }
                )
            )


class TestDryRun:
    def test_project_cutlist_dry_run_writes_zero_files_and_matches_live_summary(
        self, isolated_home
    ):
        payload = _sample_project("sideboard")
        cutlists_root = isolated_home / ".cabineteer" / "cutlists"

        dry_raw = _run(
            _tool_generate_project_cutlist(
                {
                    "project": payload,
                    "dry_run": True,
                    "optimizer": "strip",
                }
            )
        )
        dry = json.loads(dry_raw[0].text)

        # Zero directories or files created on disk.
        assert not cutlists_root.exists()
        assert dry["dry_run"] is True
        assert dry["files"] == {}
        assert dry["panel_count"] > 0
        assert dry["sheet_goods"]
        assert dry["panels_summary"]
        assert dry["hardware_bom"]
        assert dry["sheets_used"] >= 1
        assert "cost_estimate" in dry
        assert "cutlist_json" in dry
        assert "cutlist_csv" in dry

        # Compare against a real run — BOM and sheet optimization must match.
        live_raw = _run(
            _tool_generate_project_cutlist(
                {
                    "project": payload,
                    "output_name": "sideboard_live_check",
                    "optimizer": "strip",
                }
            )
        )
        live = json.loads(live_raw[0].text)
        assert "dry_run" not in live
        assert live["files"]
        for key in (
            "panel_count",
            "sheet_goods",
            "panels_summary",
            "hardware_bom",
            "cost_estimate",
            "sheets_used",
            "waste_pct",
            "cutlist_json",
            "cutlist_csv",
        ):
            assert dry[key] == live[key], f"dry_run mismatch on {key}"

    def test_project_cutlist_dry_run_preserves_existing_live_folder(self, isolated_home):
        live_dir = isolated_home / ".cabineteer" / "cutlists" / "sideboard"
        live_dir.mkdir(parents=True)
        sentinel = live_dir / "sideboard_cutlist.csv"
        sentinel.write_text("KEEP ME\n", encoding="utf-8")

        dry_raw = _run(
            _tool_generate_project_cutlist(
                {
                    "project": _sample_project("sideboard"),
                    "dry_run": True,
                    "optimizer": "strip",
                }
            )
        )
        dry = json.loads(dry_raw[0].text)

        assert dry["dry_run"] is True
        assert dry["files"] == {}
        assert list(live_dir.iterdir()) == [sentinel]
        assert sentinel.read_text(encoding="utf-8") == "KEEP ME\n"

    def test_generate_cutlist_dry_run_parity(self, isolated_home):
        cutlists_root = isolated_home / ".cabineteer" / "cutlists"

        raw = _run(
            _tool_generate_cutlist(
                {
                    "width": 600,
                    "height": 720,
                    "depth": 500,
                    "name": "probe_cab",
                    "dry_run": True,
                    "optimizer": "strip",
                }
            )
        )
        data = json.loads(raw[0].text)

        assert not cutlists_root.exists()
        assert data["dry_run"] is True
        assert data["files"] == {}
        assert data["panel_count"] > 0
        assert data["sheet_goods"]
        assert data["sheets_used"] >= 1


class TestToolSchemas:
    def test_schemas_expose_output_name_and_dry_run(self):
        tools = {t.name: t for t in _run(list_tools())}
        proj_props = tools["generate_project_cutlist"].inputSchema["properties"]
        assert proj_props["output_name"]["type"] == "string"
        assert proj_props["dry_run"]["type"] == "boolean"
        assert proj_props["dry_run"]["default"] is False

        cab_props = tools["generate_cutlist"].inputSchema["properties"]
        assert cab_props["dry_run"]["type"] == "boolean"
        assert cab_props["dry_run"]["default"] is False
