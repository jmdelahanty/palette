"""The scratch-only smoke fixture for walking mask re-approval in the labeling app."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import zarr

from fisheye.labeling.assignment_store import DEFAULT_STORE_PATH, LabelingStore
from fisheye.labeling.web_keypoint_mask_reapproval import TASK_SCOPE_KEY
from fisheye.training.mask_derivation_currency import OUTDATED, check_mask_derivation
from tests.unit.fisheye.native_mask_head_fixtures import build_native_store

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/make_outdated_mask_derived_smoke_fixture.py"


def _module():
    spec = importlib.util.spec_from_file_location("make_outdated_mask_derived_smoke_fixture", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _env(tmp_path):
    return {
        "PALETTE_DISABLE_REGISTRY_WRITES": "1",
        "PALETTE_REGISTRY_PATH": str(tmp_path / "no_registry.sqlite"),
    }


def test_fixture_makes_a_mask_head_version_outdated_through_the_app(tmp_path):
    fixture = _module()
    archive = build_native_store(tmp_path / "copy_training.zarr", with_pose=False)
    store_path = tmp_path / "spare_port.sqlite"
    summary = fixture.make_fixture(
        archive=archive, mask_run="masks", version="smoke1", labeling_store=store_path,
        user="alice", channel="swim_bladder", rows=[0, 2], scratch_root=tmp_path,
        approve=True, environ=_env(tmp_path),
    )
    assert summary["mask_derivation"]["status"] == OUTDATED
    assert [r["roi_idx"] for r in summary["mask_derivation"]["outdated_rows"]] == [0, 2]
    assert summary["mask_derivation"]["head_source"] == "masks"
    assert summary["apply_result"]["tail_refresh_status"] == "not_supported_mask_head_source"
    assert summary["apply_result"]["tail_refresh_mask_revision"] == 1
    (offered,) = summary["apply_result"]["tail_refresh_tasks"]
    run = summary["keypoint_run"].split("/")[1]
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert check_mask_derivation(root, run).status == OUTDATED
    assert root[summary["keypoint_run"]].attrs["keypoint_review_status"]["state"] == "approved"
    assert not (tmp_path / "no_registry.sqlite").exists()
    store = LabelingStore(store_path)
    task = store.get_task(offered["task_id"])
    assert task["scope"]["target_roi_indices"] == [0, 2] and TASK_SCOPE_KEY in task["scope"]
    assert task["task_assignee_user"] == "alice"
    assert all(s["closed_at_utc"] for s in store.list_sessions())
    store.close()


@pytest.mark.parametrize(
    "archive", ["/groups/johnson/johnsonlab/jeremy/recordings/x/y_training.zarr", "/nvme1/x_training.zarr"]
)
def test_fixture_refuses_live_store_paths(tmp_path, archive):
    fixture = _module()
    with pytest.raises(fixture.SmokeFixtureRefused, match="scratch copy"):
        fixture.check_scratch_inputs(Path(archive), tmp_path / "s.sqlite", _env(tmp_path))


def test_fixture_refuses_registry_access_and_the_live_labeling_store(tmp_path):
    fixture = _module()
    archive = build_native_store(tmp_path / "copy_training.zarr", with_pose=False)
    with pytest.raises(fixture.SmokeFixtureRefused, match="PALETTE_DISABLE_REGISTRY_WRITES"):
        fixture.check_scratch_inputs(archive, tmp_path / "s.sqlite", {"PALETTE_REGISTRY_PATH": "/nonexistent"})
    existing = tmp_path / "registry.sqlite"
    existing.write_bytes(b"")
    with pytest.raises(fixture.SmokeFixtureRefused, match="does not exist"):
        fixture.check_scratch_inputs(
            archive, tmp_path / "s.sqlite",
            {"PALETTE_DISABLE_REGISTRY_WRITES": "1", "PALETTE_REGISTRY_PATH": str(existing)},
        )
    with pytest.raises(fixture.SmokeFixtureRefused, match="live labeling store"):
        fixture.check_scratch_inputs(archive, Path(DEFAULT_STORE_PATH), _env(tmp_path))
    assert fixture.main([
        str(archive), "--mask-run", "masks", "--version", "v", "--user", "alice",
        "--labeling-store", str(Path(DEFAULT_STORE_PATH)),
    ]) == 2


def test_fixture_left_unapproved_opens_no_task(tmp_path):
    fixture = _module()
    archive = build_native_store(tmp_path / "copy_training.zarr", with_pose=False)
    summary = fixture.make_fixture(
        archive=archive, mask_run="masks", version="smoke2", labeling_store=tmp_path / "s.sqlite",
        user="alice", rows=[1], scratch_root=tmp_path, approve=False, environ=_env(tmp_path),
    )
    assert summary["mask_derivation"]["status"] == OUTDATED
    assert summary["apply_result"]["tail_refresh_tasks"] is None
