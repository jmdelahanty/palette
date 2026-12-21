"""Stand-alone technical activation of an already-published subject-mask bundle.

Bundles are published inactive through the existing publishers (the shared
candidate publisher and the recording publisher), then activated through the
new command.  Consumers are the real analysis availability resolver and the
subject-shape bundle source loader, unpatched.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import zarr

from fisheye.analysis_workflows.availability import discover_stage_availability
from fisheye.cluster.subject_masks import activate_recording_bundle as command
from fisheye.shared.zarr.benchmark_runtime import sha256_array
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR,
    SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR,
    activate_subject_mask_bundle,
    publish_subject_mask_bundle_candidate,
)
from fisheye.shared.zarr.subject_mask_core_publication import (
    publish_selector_ineligible_subject_mask_core_snapshot,
)
from fisheye.shared.zarr.subject_mask_quality_publication import (
    publish_selector_ineligible_subject_mask_quality_snapshot,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SubjectMaskQualitySourceReference,
)
from fisheye.shared.zarr.subject_shape_bundle_source import (
    load_subject_shape_bundle_source,
)
from fisheye.shared.zarr_run_completion import RUN_COMPLETION_STATUS_ATTR
from tests.unit.fisheye import test_subject_mask_bundle_publication as small
from tests.unit.fisheye import test_subject_mask_recording_bundle_publication as rec


def _publish_members(tmp_path: Path, suffix: str):
    raw, refined, crop = small._surfaces()
    source_manifest = {
        "schema_id": "palette.subject_mask.bundle_test_source",
        "schema_version": 1,
        "run_id": f"source_{suffix}",
    }
    raw_pub = publish_selector_ineligible_subject_mask_core_snapshot(
        raw,
        source_crop_arrays=crop,
        source_manifest=source_manifest,
        n_frames=4,
        components=small._components(),
        destination=tmp_path / f"raw_{suffix}.zarr",
        run_id=f"raw_{suffix}",
        kind="raw_probability_uint8",
        source_run_path=f"subject_mask_shard_runs/source_{suffix}",
        created_by="pytest",
    )
    refined_pub = publish_selector_ineligible_subject_mask_core_snapshot(
        refined,
        source_crop_arrays=crop,
        source_manifest=source_manifest,
        n_frames=4,
        components=small._components(),
        destination=tmp_path / f"refined_{suffix}.zarr",
        run_id=f"refined_{suffix}",
        kind="refined_dense_core",
        source_run_path=f"refined_subject_mask_shard_runs/source_{suffix}",
        created_by="pytest",
    )
    paths = (
        "masks_roi",
        "instance_key",
        "source_crop_row_ids",
        "source_acquisition_frame_index",
        "frame_row_offsets",
        "available_channels",
    )
    source = SubjectMaskQualitySourceReference(
        run_name=f"refined_{suffix}",
        manifest_digest=canonical_json_sha256(refined_pub.manifest),
        dense_array_values_sha256=sha256_array(refined["masks_roi"]),
        component_registry_digest=canonical_json_sha256(
            small._components().as_manifest()
        ),
        source_array_values_sha256={p: sha256_array(refined[p]) for p in paths},
    )
    quality_root = tmp_path / f"quality_{suffix}"
    quality_pub = publish_selector_ineligible_subject_mask_quality_snapshot(
        refined,
        n_frames=4,
        components=small._components(),
        source=source,
        source_manifest=refined_pub.manifest,
        destination=quality_root / "quality.zarr",
        run_id=f"quality_{suffix}",
        shadow_root=quality_root,
        source_compute_block_bytes=512,
        created_by="pytest",
    )
    return raw_pub, refined_pub, quality_pub


def _publish(archive: Path, tmp_path: Path, suffix: str) -> str:
    raw, refined, quality = _publish_members(tmp_path, suffix)
    bundle_id = f"bundle_{suffix}"
    publish_subject_mask_bundle_candidate(
        analysis_zarr=archive,
        recording_identity="recording_001",
        raw_snapshot_root=raw.output_path,
        raw_run_id=raw.run_id,
        refined_snapshot_root=refined.output_path,
        refined_run_id=refined.run_id,
        quality_snapshot_root=quality.output_path,
        quality_run_id=quality.run_id,
        bundle_id=bundle_id,
    )
    return bundle_id


@pytest.fixture()
def archive(tmp_path: Path) -> Path:
    path = small._analysis_archive(tmp_path)
    _publish(path, tmp_path, "001")
    return path


def _root(path: Path) -> zarr.Group:
    return zarr.open_group(str(path), mode="r", use_consolidated=False)


def test_plan_is_read_only_and_apply_activates_with_planner_provenance(
    archive: Path, tmp_path: Path
) -> None:
    before = copy.deepcopy(dict(_root(archive).attrs))
    planned = command.activate_recording_bundle(
        analysis_zarr=archive, bundle_id="bundle_001", apply=False
    )
    assert planned["status"] == "planned"
    assert planned["changed"] is False
    assert dict(_root(archive).attrs) == before

    result_json = tmp_path / "activation.json"
    assert (
        command.main(
            [
                "--analysis-zarr",
                str(archive),
                "--bundle-id",
                "bundle_001",
                "--result-json",
                str(result_json),
                "--apply",
                "--actor-kind",
                "planner_job",
                "--plan-id",
                "clipped_plan_x",
                "--job-key",
                "subject_mask_bundle_activation:t",
            ]
        )
        == 0
    )
    result = json.loads(result_json.read_text(encoding="utf-8"))
    assert result["status"] == "activated"
    assert result["actor"] == {
        "kind": "planner_job",
        "plan_id": "clipped_plan_x",
        "job_key": "subject_mask_bundle_activation:t",
    }
    assert result["activation_kind"] == (
        "technical_bundle_selection_not_reviewed_acceptance"
    )
    assert result["consolidated_metadata_verified"] is True
    consolidated = zarr.open_group(str(archive), mode="r", use_consolidated=True)
    assert consolidated.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR] == result["authority"]
    assert consolidated.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR] == 1


def test_rerun_on_the_active_bundle_is_idempotent(archive: Path) -> None:
    command.activate_recording_bundle(
        analysis_zarr=archive, bundle_id="bundle_001", apply=True
    )
    before = copy.deepcopy(dict(_root(archive).attrs))

    again = command.activate_recording_bundle(
        analysis_zarr=archive, bundle_id="bundle_001", apply=True
    )

    assert again["status"] == "already_active"
    assert again["changed"] is False
    assert dict(_root(archive).attrs) == before


def test_wrong_bundle_id_refuses(archive: Path) -> None:
    with pytest.raises(command.SubjectMaskBundleActivationRefused, match="does not exist"):
        command.activate_recording_bundle(
            analysis_zarr=archive, bundle_id="bundle_999", apply=True
        )
    with pytest.raises(ValueError, match="safe nonempty"):
        command.activate_recording_bundle(
            analysis_zarr=archive, bundle_id="../bundle_001", apply=True
        )
    with pytest.raises(ValueError, match="plan id"):
        command.activate_recording_bundle(
            analysis_zarr=archive,
            bundle_id="bundle_001",
            apply=True,
            actor_kind="planner_job",
        )


def test_incomplete_bundle_refuses_and_changes_nothing(archive: Path) -> None:
    writable = zarr.open_group(str(archive), mode="a", use_consolidated=False)
    writable["subject_mask_bundle_runs/bundle_001"].attrs[
        RUN_COMPLETION_STATUS_ATTR
    ] = "running"
    before = copy.deepcopy(dict(_root(archive).attrs))

    with pytest.raises(RuntimeError, match="not complete"):
        command.activate_recording_bundle(
            analysis_zarr=archive, bundle_id="bundle_001", apply=True
        )
    assert dict(_root(archive).attrs) == before
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR not in before


def test_tampered_manifest_refuses(archive: Path) -> None:
    writable = zarr.open_group(str(archive), mode="a", use_consolidated=False)
    group = writable["subject_mask_bundle_runs/bundle_001"]
    manifest = copy.deepcopy(dict(group.attrs["run_manifest"]))
    manifest["payload"]["recording_identity"] = "another_recording"
    group.attrs["run_manifest"] = manifest

    with pytest.raises(RuntimeError, match="Invalid subject-mask bundle"):
        command.activate_recording_bundle(
            analysis_zarr=archive, bundle_id="bundle_001", apply=True
        )
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR not in _root(archive).attrs


def test_replacement_follows_the_existing_function_contract(
    archive: Path, tmp_path: Path
) -> None:
    """The existing function replaces an active bundle (generation + 1).

    The command exposes that replacement only when the caller names the
    currently active bundle, and refuses to reselect a superseded bundle.
    """

    second = _publish(archive, tmp_path, "002")
    command.activate_recording_bundle(
        analysis_zarr=archive, bundle_id="bundle_001", apply=True
    )

    with pytest.raises(command.SubjectMaskBundleActivationRefused, match="is active"):
        command.activate_recording_bundle(
            analysis_zarr=archive, bundle_id=second, apply=True
        )
    with pytest.raises(command.SubjectMaskBundleActivationRefused, match="is active"):
        command.activate_recording_bundle(
            analysis_zarr=archive,
            bundle_id=second,
            apply=True,
            replace_active_bundle="bundle_999",
        )
    replaced = command.activate_recording_bundle(
        analysis_zarr=archive,
        bundle_id=second,
        apply=True,
        replace_active_bundle="bundle_001",
    )
    assert replaced["status"] == "activated"
    assert replaced["replaced"] == "bundle_001"
    root = _root(archive)
    assert root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR]["bundle_id"] == second
    assert root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR] == 2

    with pytest.raises(command.SubjectMaskBundleActivationRefused, match="superseded"):
        command.activate_recording_bundle(
            analysis_zarr=archive,
            bundle_id="bundle_001",
            apply=True,
            replace_active_bundle=second,
        )


# Manifests carry publication timestamps, so digests differ between two
# independent publications; compare everything else and bind each envelope's
# digests to its own archive's manifests.
_VOLATILE = ("activated_at_utc", "activation_owner_uuid", "bundle_manifest_digest")


def _commit_shape(authority: dict) -> dict:
    shape = {k: v for k, v in authority.items() if k not in _VOLATILE}
    shape["members"] = {
        role: {k: v for k, v in member.items() if "digest" not in k}
        for role, member in authority["members"].items()
    }
    return shape


def _assert_same_commit_shape(authority: dict, archive: Path) -> None:
    root = _root(archive)
    bundle = root[authority["bundle_path"]]
    manifest = bundle.attrs["run_manifest"]
    assert authority["bundle_manifest_digest"] == manifest["payload_digest"]
    assert authority["members"] == manifest["payload"]["members"]
    assert root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR] == 1


def test_command_commit_matches_direct_function_commit(tmp_path: Path) -> None:
    """Same envelope as the publisher's --activate path (the same function)."""

    direct_archive = small._analysis_archive(tmp_path / "direct")
    _publish(direct_archive, tmp_path / "direct", "001")
    command_archive = small._analysis_archive(tmp_path / "command")
    _publish(command_archive, tmp_path / "command", "001")

    direct = activate_subject_mask_bundle(
        analysis_zarr=direct_archive, bundle_id="bundle_001"
    )
    via_command = command.activate_recording_bundle(
        analysis_zarr=command_archive, bundle_id="bundle_001", apply=True
    )["authority"]

    _assert_same_commit_shape(direct, direct_archive)
    _assert_same_commit_shape(via_command, command_archive)
    assert _commit_shape(direct) == _commit_shape(via_command)


# --- Real recording publisher -> command -> real consumers ------------------


def _published_recording_bundle(tmp_path: Path, *, activate: bool) -> Path:
    draft = rec._draft(
        tmp_path,
        raw_parent="subject_mask_shard_runs",
        raw_slices={"raw_clip_a": slice(0, 2), "raw_clip_b": slice(2, 4)},
        refined_slices={"refined_clip_a": slice(0, 2), "refined_clip_b": slice(2, 4)},
    )
    rec._install_crop_v2(draft)
    rec._upgrade_workers_to_coordinate_science_v2(draft)
    analysis = tmp_path / "analysis_coordinate_v4.zarr"
    root = zarr.open_group(str(analysis), mode="w", zarr_format=3)
    root.attrs["recording_id"] = "crop_manifest_test"
    rec._install_source_camera_authorities(root, archive_path=analysis)
    rec._install_crop_v2(analysis)
    result = rec.publish_recording_subject_mask_bundle(
        analysis_zarr=analysis,
        draft_zarr=draft,
        crop_run="crop_001",
        raw_draft_parent="subject_mask_shard_runs",
        raw_draft_run="raw_clip_a",
        raw_draft_runs=("raw_clip_b", "raw_clip_a"),
        refined_draft_run="refined_clip_a",
        refined_draft_runs=("refined_clip_b", "refined_clip_a"),
        raw_run="raw_coordinate_v4",
        refined_run="refined_coordinate_v4",
        quality_run="quality_coordinate_v4",
        bundle_id="bundle_coordinate_v4",
        local_output_root=tmp_path / "coordinate_outputs",
        quality_scratch_root=tmp_path / "coordinate_quality_scratch",
        expected_work_units=tuple(
            {
                "work_unit_id": f"pytest_collection:clip_{2 * index}",
                "work_unit_index": index,
                "source_clip_id": f"clip_{2 * index}",
                "source_clip_index": index,
                "frame_start": 2 * index,
                "frame_stop": 2 * index + 2,
                "row_start": 2 * index,
                "row_stop": 2 * index + 2,
            }
            for index in range(2)
        ),
        activate=activate,
    )
    assert result["status"] == "complete"
    return analysis


def test_inactive_recording_bundle_reaches_consumers_after_command(
    tmp_path: Path,
) -> None:
    analysis = _published_recording_bundle(tmp_path, activate=False)
    before = discover_stage_availability(analysis, "refined_subject_masks")
    assert before.run_name != "bundle/bundle_coordinate_v4"

    result = command.activate_recording_bundle(
        analysis_zarr=analysis,
        bundle_id="bundle_coordinate_v4",
        apply=True,
        actor_kind="planner_job",
        plan_id="clipped_plan_fixture",
    )

    assert result["status"] == "activated"
    after = discover_stage_availability(
        analysis, "refined_subject_masks", requested_run="bundle/bundle_coordinate_v4"
    )
    assert after.available is True
    assert after.run_name == "bundle/bundle_coordinate_v4"
    assert after.artifact_path == "subject_mask_bundle_runs/bundle_coordinate_v4"
    shape_source = load_subject_shape_bundle_source(analysis)
    assert shape_source.active is True
    assert shape_source.bundle_id == "bundle_coordinate_v4"


def test_publisher_activate_flag_matches_publish_then_command(tmp_path: Path) -> None:
    via_publisher = _published_recording_bundle(tmp_path / "publisher", activate=True)
    via_command = _published_recording_bundle(tmp_path / "command", activate=False)
    command.activate_recording_bundle(
        analysis_zarr=via_command, bundle_id="bundle_coordinate_v4", apply=True
    )

    authorities = {
        path: dict(_root(path).attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR])
        for path in (via_publisher, via_command)
    }
    for path, authority in authorities.items():
        _assert_same_commit_shape(authority, path)
    assert _commit_shape(authorities[via_publisher]) == _commit_shape(
        authorities[via_command]
    )
    for path in (via_publisher, via_command):
        group = _root(path)["subject_mask_bundle_runs/bundle_coordinate_v4"]
        assert group.attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] is True


# --- Clipped planner wiring -------------------------------------------------


def test_clipped_downstream_plan_activates_only_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.cluster import clipped_inference as workflow
    from tests.unit.fisheye import test_clipped_inference_index_layout as layout

    plan = layout.build_fixture_plan(
        tmp_path,
        monkeypatch,
        layout=layout.CURRENT,
        scope=workflow.WORKFLOW_SCOPE_DOWNSTREAM,
        activate_subject_mask_bundle=True,
    )
    payload = plan.to_json()
    lsf = plan.lsf_workflow.to_json()
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    target_safe = "sleepyfish_cam2010093"
    activation = jobs[f"subject_mask_bundle_activation:{target_safe}"]
    (target,) = payload["targets"]

    assert activation.dependency.upstream_job_keys == (f"validate:{target_safe}",)
    command_text = " ".join(activation.command)
    assert "fisheye.cluster.subject_masks.activate_recording_bundle" in command_text
    assert f"--bundle-id {target['subject_mask_bundle_id']}" in command_text
    assert "--apply" in activation.command
    assert f"--plan-id {plan.workflow_id}" in command_text
    assert "--replace-active-bundle" not in activation.command
    assert payload["subject_mask_bundle_activation"]["enabled"] is True
    assert target["subject_mask_bundle_activation"]["bundle_id"] == (
        target["subject_mask_bundle_id"]
    )
    assert lsf["metadata"]["selector_activation"] == (
        "subject_mask_bundle_after_validation"
    )


def test_activation_option_is_refused_outside_downstream_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.cluster import clipped_inference as workflow
    from tests.unit.fisheye import test_clipped_inference_index_layout as layout

    with pytest.raises(ValueError, match="only for the downstream scope"):
        layout.build_fixture_plan(
            tmp_path,
            monkeypatch,
            layout=layout.CURRENT,
            scope=workflow.WORKFLOW_SCOPE_KEYPOINTS,
            activate_subject_mask_bundle=True,
        )
