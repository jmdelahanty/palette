"""The read-only subject-mask bundle listing, on real published bundles.

Bundles are published through the real recording publisher (stage-1 and
stage-2 fixtures).  Downstream runs are minimal groups carrying only the
attributes the listing reads (a subject-shape, an eye-angle and an
assignment-keypoint rebinding run); the listing never opens their arrays.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import pytest
import zarr

from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_FAMILY,
    activate_subject_mask_bundle,
)
from fisheye.utils import list_subject_mask_bundles as listing_module
from fisheye.utils.list_subject_mask_bundles import (
    NOT_RECORDED_PRE_V6,
    format_listing,
    list_subject_mask_bundles,
)
from tests.unit.fisheye import test_subject_mask_bundle_shared_members as sm
from tests.unit.fisheye import test_subject_mask_recording_bundle_reference_mode as rm


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("bundle_listing")
    first = sm._prepared_draft(base / "first", swap_refined_eyes=False)  # noqa: SLF001
    second = sm._prepared_draft(  # noqa: SLF001
        base / "second", swap_refined_eyes=True, record_eye_assignment=True
    )
    one = sm._analysis(base / "first" / "analysis.zarr")  # noqa: SLF001
    sm._recording_publication(  # noqa: SLF001
        first, analysis=one, suffix="001", raw_run="raw_shared",
        outputs=base / "outputs_001",
    )
    activate_subject_mask_bundle(analysis_zarr=one, bundle_id="bundle_001")

    shared = base / "shared" / "analysis.zarr"
    shutil.copytree(one, shared)
    rm._reference_publication(  # noqa: SLF001
        second, archive=shared, suffix="002", outputs=base / "outputs_002"
    )
    superseded = base / "superseded" / "analysis.zarr"
    shutil.copytree(shared, superseded)
    activate_subject_mask_bundle(analysis_zarr=superseded, bundle_id="bundle_002")

    # Pre-v6: the same predictions imported again under another raw run name.
    renamed = base / "renamed" / "analysis.zarr"
    shutil.copytree(one, renamed)
    sm._recording_publication(  # noqa: SLF001
        second, analysis=renamed, suffix="002", raw_run="raw_second",
        outputs=base / "outputs_renamed",
    )
    return {"one": one, "shared": shared, "superseded": superseded, "renamed": renamed}


def _copy(store: Path, tmp_path: Path) -> Path:
    destination = tmp_path / "analysis.zarr"
    shutil.copytree(store, destination)
    return destination


def _bundles(listing: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        bundle["bundle_id"]: bundle
        for group in listing["prediction_sets"]
        for bundle in group["bundles"]
    }


@pytest.fixture
def no_zarr(monkeypatch: pytest.MonkeyPatch) -> None:
    """The listing reads zarr.json files only: no Zarr API, so no arrays."""

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the listing opened a Zarr node")

    for name in ("open", "open_group", "open_array", "open_consolidated"):
        monkeypatch.setattr(zarr, name, forbidden)


def test_one_bundle(stores: dict[str, Path], no_zarr: None) -> None:
    listing = list_subject_mask_bundles(stores["one"])

    assert listing["recording_identity"] == "crop_manifest_test"
    assert listing["root_authority"]["bundle_id"] == "bundle_001"
    assert listing["bundle_count"] == 1
    [group] = listing["prediction_sets"]
    [bundle] = group["bundles"]
    assert group["raw_run_ids"] == ["raw_shared"]
    assert bundle["active"] is True
    assert bundle["manifest_schema_version"] == 4
    assert bundle["manifest_valid"] is True
    assert bundle["status"] == "complete"
    assert bundle["completed_at_utc"]
    assert bundle["derivation"] == NOT_RECORDED_PRE_V6
    assert [member["role"] for member in bundle["members"]] == [
        "raw",
        "refined",
        "quality",
        "presentation_cache",
    ]
    assert all(member["acquisition"] == "imported" for member in bundle["members"])
    assert all(not member["acquisition_recorded"] for member in bundle["members"])
    assert all(member["persisted_manifest_matches"] for member in bundle["members"])
    assert bundle["prediction_set"] == group["raw_logical_content_digest"]


def test_two_bundles_sharing_raw_group_as_one_prediction_set(
    stores: dict[str, Path], no_zarr: None
) -> None:
    listing = list_subject_mask_bundles(stores["shared"])

    [group] = listing["prediction_sets"]
    assert group["raw_run_ids"] == ["raw_shared"]
    bundles = _bundles(listing)
    assert list(bundles) == ["bundle_001", "bundle_002"]
    assert bundles["bundle_001"]["active"] is True
    second = bundles["bundle_002"]
    assert second["active"] is False
    assert second["activation_note"] == "inactive; never activated"
    assert second["manifest_schema_version"] == 6
    raw = second["members"][0]
    assert (raw["role"], raw["run_id"], raw["acquisition"]) == (
        "raw",
        "raw_shared",
        "referenced",
    )
    assert raw["acquisition_recorded"] is True
    assert {member["acquisition"] for member in second["members"][1:]} == {
        "imported"
    }
    derivation = second["derivation"]
    assert derivation["source"] == "bundle_manifest_v6_derivation_summary"
    assert derivation["finalization_method"] == "smart_finalize_subject_masks_v1"
    assert derivation["eye_assignment"]["eye_left"]["assignment_method"] == (
        sm.EYE_ASSIGNMENT_METHOD
    )
    assert bundles["bundle_001"]["derivation"] == NOT_RECORDED_PRE_V6
    text = format_listing(listing)
    assert "bundle bundle_002 [inactive]" in text
    assert "raw_shared  referenced" in text
    assert f"eye_left: assignment method {sm.EYE_ASSIGNMENT_METHOD}" in text


def test_superseded_bundle_is_inactive_by_the_root_authority(
    stores: dict[str, Path], no_zarr: None
) -> None:
    listing = list_subject_mask_bundles(stores["superseded"])

    assert listing["root_authority"]["bundle_id"] == "bundle_002"
    bundles = _bundles(listing)
    assert bundles["bundle_002"]["active"] is True
    first = bundles["bundle_001"]
    # Its readiness flag is still set (sticky); the root authority decides.
    assert first["readiness_flag_sticky"] is True
    assert first["active"] is False
    assert first["activation_note"] == (
        "inactive; readiness flag set (previously activated)"
    )


def test_pre_v6_bundles_with_identical_raw_content_group_together(
    stores: dict[str, Path], no_zarr: None
) -> None:
    listing = list_subject_mask_bundles(stores["renamed"])

    [group] = listing["prediction_sets"]
    assert group["raw_run_ids"] == ["raw_second", "raw_shared"]
    bundles = _bundles(listing)
    assert {bundle["manifest_schema_version"] for bundle in bundles.values()} == {4}
    assert bundles["bundle_002"]["members"][0]["run_id"] == "raw_second"
    assert bundles["bundle_002"]["members"][0]["acquisition"] == "imported"


def test_pre_v6_derivation_is_read_from_the_sidecar_only_on_request(
    stores: dict[str, Path], no_zarr: None
) -> None:
    listing = list_subject_mask_bundles(stores["renamed"], read_sidecar=True)

    bundles = _bundles(listing)
    first = bundles["bundle_001"]["derivation"]
    second = bundles["bundle_002"]["derivation"]
    assert first["source"] == second["source"] == "refined_sidecar"
    assert first["finalization_method"] == "smart_finalize_subject_masks_v1"
    assert second["eye_assignment"]["eye_right"]["assignment_method"] == (
        sm.EYE_ASSIGNMENT_METHOD
    )
    assert first["eye_assignment"] != second["eye_assignment"]


def _group(path: Path, attributes: dict[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "zarr.json").write_text(
        json.dumps(
            {
                "zarr_format": 3,
                "node_type": "group",
                "attributes": attributes,
            }
        ),
        encoding="utf-8",
    )


def test_downstream_runs_and_direct_metadata(
    stores: dict[str, Path], tmp_path: Path, no_zarr: None
) -> None:
    archive = _copy(stores["shared"], tmp_path)
    shapes = archive / "analysis" / "subject_shape_runs"
    _group(archive / "analysis", {})
    _group(shapes, {"latest": "shape_b", "latest_complete": "shape_b"})
    _group(
        shapes / "shape_a",
        {
            "source_subject_mask_bundle_id": "bundle_001",
            "palette_run_completion_status": "complete",
        },
    )
    _group(
        shapes / "shape_b",
        {
            "source_subject_mask_bundle_id": "bundle_002",
            "palette_run_completion_status": "complete",
        },
    )
    angles = archive / "analysis" / "eye_angle_runs"
    _group(angles, {})
    _group(
        angles / "angles_b",
        {
            "source_subject_shape_run": "shape_b",
            "palette_run_completion_status": "complete",
        },
    )
    rebinding = archive / "subject_mask_assignment_keypoint_rebinding_runs"
    _group(rebinding, {})
    _group(
        rebinding / "rebinding_a",
        {
            "palette_run_completion_status": "complete",
            "run_manifest": {
                "payload": {"subject_mask_source": {"bundle_id": "bundle_001"}}
            },
        },
    )
    _group(
        shapes / "shape_orphan",
        {"source_subject_mask_bundle_id": "bundle_gone"},
    )
    # A direct edit not yet consolidated: the listing reports the direct
    # value, never the stale consolidated one.
    bundle_metadata = archive / SUBJECT_MASK_BUNDLE_FAMILY / "bundle_002" / "zarr.json"
    document = json.loads(bundle_metadata.read_text(encoding="utf-8"))
    document["attributes"]["status"] = "edited_directly"
    bundle_metadata.write_text(json.dumps(document), encoding="utf-8")

    listing = list_subject_mask_bundles(archive)

    bundles = _bundles(listing)
    assert bundles["bundle_002"]["status"] == "edited_directly"
    first = {(run["family"], run["run_id"]) for run in bundles["bundle_001"]["downstream"]}
    assert first == {
        ("analysis/subject_shape_runs", "shape_a"),
        ("subject_mask_assignment_keypoint_rebinding_runs", "rebinding_a"),
    }
    second = {
        (run["family"], run["run_id"]): run for run in bundles["bundle_002"]["downstream"]
    }
    assert set(second) == {
        ("analysis/subject_shape_runs", "shape_b"),
        ("analysis/eye_angle_runs", "angles_b"),
    }
    assert second[("analysis/subject_shape_runs", "shape_b")]["family_selectors"] == [
        "latest",
        "latest_complete",
    ]
    assert list(listing["downstream_naming_unknown_bundles"]) == ["bundle_gone"]
    text = format_listing(listing)
    assert "analysis/eye_angle_runs/angles_b (complete; source_subject_shape_run=shape_b)" in text


def test_cli_text_and_json(
    stores: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert listing_module.main([str(stores["shared"]), "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["schema_id"] == "palette.subject_mask.bundle_listing"
    assert document["bundle_count"] == 2
    assert listing_module.main([str(stores["shared"])]) == 0
    text = capsys.readouterr().out
    assert text.startswith("Analysis store: ")
    assert "Prediction set 1: raw logical content" in text
