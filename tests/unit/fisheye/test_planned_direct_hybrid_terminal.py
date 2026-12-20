"""Planned direct-hybrid terminal: admission without registry or recovery manifest.

The shard writer is represented by persisted shard groups carrying the attrs
`run_keypoints_with_registry_model` records; the admission, the terminal
materializer and the maintained strict finalizer
(`finalize_whole_recording_keypoint_v2`) run unpatched except for the
signed-provider / crop-geometry validators, which are patched exactly as the
existing direct-hybrid tests patch them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared.pose_model_schema_binding import (
    build_explicit_pose_model_schema_binding,
)
from fisheye.shared.zarr.benchmark_runtime import sha256_array
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr_helpers import consolidate_metadata_capture_expected_warnings
from fisheye.shared.zarr_run_completion import (
    COMPLETION_EPOCH_STRICT,
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
)
from fisheye.utils import audit_clipped_keypoint_direct_hybrid as audit
from fisheye.utils import finalize_whole_recording_keypoint_v2 as finalizer
from fisheye.utils import materialize_clipped_keypoint_direct_hybrid_terminal as terminal_mod
from tests.unit.fisheye.test_clipped_keypoint_finalization import _crop
from tests.unit.fisheye.test_keypoint_publication import _pose_binding

PROVIDER = "crop_hybrid_fixture"
MODEL_PATH = "/models/pose_fixture.pt"
NATIVE = [384, 384]
PROVIDER_BINDING = {
    "provider_record_sha256": "a" * 64,
    "source_pixel_fingerprint": "b" * 64,
    "source_rowset_fingerprint": "c" * 64,
    "source_row_signature_spec_digest": "d" * 64,
}
REFERENCE = {
    "schema_id": "palette.crop_geometry.run_reference",
    "schema_version": 1,
    "profile": "signed_current_source_v1",
    "run_id": PROVIDER,
    "crop_signature": {"provider": "fixture"},
    "crop_revision": 1,
}
CROP_SNAPSHOT = {"source_crop_signature": {"provider": "fixture"}, "source_crop_revision": 1}


def _shard_arrays(crop, rows: np.ndarray) -> dict[str, np.ndarray]:
    origins = np.asarray(crop.arrays["roi_coordinates_full"], dtype=np.float64)[rows]
    n = rows.size
    points = np.stack(
        [np.asarray([[5, 10], [15, 5], [15, 15]], dtype=np.float64) + i for i in range(n)]
    )
    bbox = np.asarray([[1, 1, 19, 19]] * n, dtype=np.float32)
    return {
        "instance_key": np.asarray(crop.arrays["instance_key"], dtype=np.uint64)[rows],
        "source_crop_row_ids": rows.astype(np.int64),
        "source_acquisition_frame_index": np.asarray(
            crop.arrays["source_acquisition_frame_index"], dtype=np.int64
        )[rows],
        "frame_indices": np.asarray(crop.arrays["frame_indices"], dtype=np.int64)[rows],
        "keypoints_roi": points,
        "keypoints_img": points + origins[:, None, :],
        "keypoints_norm": points / 384.0,
        "keypoint_confidences": np.full((n, 3), 0.9, dtype=np.float64),
        "confidence": np.full(n, 0.95, dtype=np.float64),
        "pose_bbox_xyxy_roi": bbox,
        "pose_bbox_xyxy_img": bbox + np.column_stack((origins, origins)).astype(np.float32),
        "pose_bbox_xyxy_norm": bbox / np.float32(384.0),
        "detection_success": np.ones(n, dtype=bool),
        "pose_failure_codes": np.zeros(n, dtype=np.uint8),
        "detection_source": np.zeros(n, dtype=np.uint8),
        "effective_se2_radius": np.zeros(n, dtype=np.float32),
        "effective_threshold": np.zeros(n, dtype=np.float32),
        "heading": np.zeros(n, dtype=np.float32),
        "heading_finite": np.ones(n, dtype=bool),
        "heading_usable": np.ones(n, dtype=bool),
    }


def _shard_attrs(binding, arrays, *, native=NATIVE) -> dict:
    return {
        RUN_COMPLETION_STATUS_ATTR: RUN_STATUS_COMPLETE,
        "status": "complete",
        "coordinate_contract_mode": "legacy_noncanonical",
        "source_crop_run": PROVIDER,
        **CROP_SNAPSHOT,
        "model_resolution_selected_model_path": MODEL_PATH,
        "model_resolution_selected_run_id": "pose_run",
        "model_resolution_selected_set_id": "pose_set",
        "pose_schema": binding["pose_schema"],
        "run_provenance": {
            "input_artifacts": [
                {
                    "role": "keypoint_model",
                    "path": MODEL_PATH,
                    "sha256": binding["model"]["sha256"],
                }
            ]
        },
        "provenance": {
            "parameters": {
                "confidence_threshold": 0.25,
                "iou_threshold": 0.5,
                "max_det": 1,
                "imgsz": 384,
                "model_input_size": 384,
            },
            "artifacts": {
                "keypoint_shard_write": {
                    "source_sha256_by_array": {
                        name: sha256_array(values) for name, values in arrays.items()
                    }
                }
            },
        },
        "input_mode_effective": "numpy-list",
        "model_input_transform": "identity",
        "model_input_stride": 32,
        "model_input_shape_hw": [384, 384],
        "model_network_input_shape_hw": [384, 384],
        "native_roi_shape_hw": list(native),
        "ultralytics_version": "8.fixture",
        "skeleton_id": binding["pose_schema"]["skeleton_id"],
        "model_kpt_shape": binding["pose_schema"].get("kpt_shape"),
        "kpt_shape": binding["pose_schema"].get("kpt_shape"),
    }


@pytest.fixture()
def planned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    crop = _crop(tmp_path)
    binding = _pose_binding()
    archive = tmp_path / "recording_analysis.zarr"
    root = zarr.open_group(str(archive), mode="w", zarr_format=3)
    crop_parent = root.create_group("crop_runs")
    crop_parent.attrs["palette_completion_epoch"] = COMPLETION_EPOCH_STRICT
    persisted_crop = crop_parent.create_group(crop.run_id)
    persisted_crop.attrs.update(
        {
            "status": "complete",
            "stage_selector_eligible": False,
            RUN_COMPLETION_STATUS_ATTR: RUN_STATUS_COMPLETE,
            "run_manifest": crop.manifest,
        }
    )
    provider = crop_parent.create_group(PROVIDER)
    provider.attrs.update({"provider_record_sha256": PROVIDER_BINDING["provider_record_sha256"]})
    for name in ("instance_key", "frame_indices", "roi_coordinates_full", "roi_sizes_full"):
        values = np.asarray(crop.arrays[name])
        provider.create_array(name, data=values, chunks=values.shape)
    shard_parent = root.create_group("keypoint_shard_runs")
    shard_runs = []
    for clip_index, rows in enumerate((np.arange(0, 2), np.arange(2, 4))):
        name = f"keypoint_shard_fixture_clip_{clip_index:06d}"
        arrays = _shard_arrays(crop, rows)
        group = shard_parent.create_group(name)
        for array_name, values in arrays.items():
            group.create_array(array_name, data=values, chunks=values.shape)
        group.attrs.update(_shard_attrs(binding, arrays))
        shard_runs.append(name)
    consolidate_metadata_capture_expected_warnings(archive)
    binding_path = tmp_path / "contracts" / "keypoint_pose_schema_binding.json"
    binding_path.parent.mkdir()
    binding_path.write_text(json.dumps(binding), encoding="utf-8")

    for module in (audit, terminal_mod, finalizer):
        monkeypatch.setattr(
            module, "open_persisted_crop_geometry_publication", lambda *_a, **_k: crop
        )
        monkeypatch.setattr(module, "build_crop_run_reference", lambda *_a, **_k: REFERENCE)
        monkeypatch.setattr(module, "validate_crop_run_reference", lambda value: value)
        monkeypatch.setattr(
            module,
            "validate_hybrid_provider_strict_crop_geometry",
            lambda *_a, **_k: {**PROVIDER_BINDING, "exact_geometry_paths": []},
        )
    monkeypatch.setattr(
        audit, "build_source_crop_snapshot_attrs", lambda *_a, **_k: dict(CROP_SNAPSHOT)
    )
    monkeypatch.setattr(
        "fisheye.shared.zarr.clipped_keypoint_finalization."
        "validate_crop_geometry_shadow_publication",
        lambda publication: (),
    )
    return {
        "tmp": tmp_path,
        "crop": crop,
        "binding": binding,
        "binding_path": binding_path,
        "archive": archive,
        "shard_runs": shard_runs,
    }


def _run(planned, **overrides):
    kwargs = dict(
        analysis_zarr=planned["archive"],
        geometry_crop_run=planned["crop"].run_id,
        source_shard_runs=planned["shard_runs"],
        pose_binding_path=planned["binding_path"],
        target_id="fixture_cam",
        terminal_run_id="terminal_fixture",
        terminal_output=planned["tmp"] / "terminal.zarr",
        admission_json=planned["tmp"] / "admission.json",
        plan_id="clipped_plan_fixture",
        expected_native_roi_shape_hw=NATIVE,
    )
    kwargs.update(overrides)
    return terminal_mod.materialize_planned_direct_hybrid_terminal(**kwargs)


def test_planned_admission_opens_no_registry(planned, monkeypatch) -> None:
    def forbid(*_a, **_k):
        raise AssertionError("planned admission must not open the registry")

    monkeypatch.setattr(audit, "Registry", forbid)
    monkeypatch.setattr(audit, "resolve_registered_pose_model_schema_binding", forbid)

    result = _run(planned)

    assert result["status"] == "complete"
    sealed = json.loads((planned["tmp"] / "admission.json").read_text())
    assert sealed["payload_digest"] == canonical_json_sha256(sealed["payload"])
    assert sealed["payload"]["target"]["status"] == "migratable"
    assert sealed["payload"]["plan_id"] == "clipped_plan_fixture"


def test_planned_terminal_is_consumed_by_the_maintained_strict_finalizer(planned) -> None:
    _run(planned)
    output = planned["tmp"] / "terminal.zarr"
    receipt, terminal, model = finalizer._load_terminal(
        output,
        expected_analysis_zarr=planned["archive"].resolve(),
        expected_crop_run=PROVIDER,
    )
    assert receipt["schema_version"] == finalizer.DIRECT_HYBRID_TERMINAL_RECEIPT_SCHEMA_VERSION
    assert terminal.attrs["stage_selector_eligible"] is False
    assert model["pose_model_schema_binding"] == planned["binding"]
    provenance_inputs = terminal.attrs["run_provenance"]["input_run_ids"]
    assert provenance_inputs["plan_id"] == "clipped_plan_fixture"
    assert "proof_report_digest" not in provenance_inputs

    result = finalizer.finalize_whole_recording_keypoint_v2(
        analysis_zarr=planned["archive"],
        crop_run=planned["crop"].run_id,
        terminal_crop_run=PROVIDER,
        terminal_artifact=output,
        raw_run_id="raw_v2",
        quality_run_id="quality_v1",
        refined_run_id="refined_v2",
        body_frame_run_id="body_v1",
        recording_identity="keypoint_v2_canary",
        refined_lineage_id="33333333-3333-4333-8333-333333333333",
        refined_snapshot_id="44444444-4444-4444-8444-444444444444",
        scratch_root=planned["tmp"] / "scratch",
        result_json=planned["tmp"] / "finalize.json",
    )
    assert result["status"] == "complete"
    assert result["selector_eligible"] is False
    assert result["crop_provider_binding"]["mode"] == (
        "signed_hybrid_pixels_with_strict_crop_v2_geometry"
    )


@pytest.mark.parametrize(
    "case",
    ("gap", "overlap", "tampered", "wrong_native", "foreign_binding", "missing_shard"),
)
def test_planned_admission_refuses_bad_rosters(planned, case) -> None:
    archive = planned["archive"]
    shard_runs = list(planned["shard_runs"])
    overrides: dict = {}
    if case == "gap":
        shard_runs = shard_runs[:1]
    elif case == "overlap":
        shard_runs = [shard_runs[0], shard_runs[0]]
    elif case == "tampered":
        root = zarr.open_group(str(archive), mode="a", use_consolidated=False)
        root[f"keypoint_shard_runs/{shard_runs[1]}/keypoints_roi"][0, 0, 0] = 99.0
    elif case == "wrong_native":
        overrides["expected_native_roi_shape_hw"] = [512, 512]
    elif case == "foreign_binding":
        other = build_explicit_pose_model_schema_binding(
            model_sha256="e" * 64,
            assertion_id="selector_ineligible_yolo_canary",
            skeleton_id="sleepyfish_three_point_v1",
            model_kpt_shape=[3, 3],
            keypoint_labels=["swim_bladder", "eye_left", "eye_right"],
            edges=[[0, 1], [0, 2], [1, 2]],
        )
        path = planned["tmp"] / "other_binding.json"
        path.write_text(json.dumps(other), encoding="utf-8")
        overrides["pose_binding_path"] = path
    elif case == "missing_shard":
        shard_runs = [shard_runs[0], "keypoint_shard_absent"]
    with pytest.raises(Exception) as info:
        _run(planned, source_shard_runs=shard_runs, **overrides)
    expected_reason = {
        "gap": "rows uncovered",
        "overlap": "overlaps crop rows",
        "tampered": "changed after inference",
        "missing_shard": "Missing keypoint shard",
        "wrong_native": "native ROI shape differs",
        "foreign_binding": "different model content",
    }[case]
    if case in {"wrong_native", "foreign_binding"}:
        assert expected_reason in str(info.value)
    else:
        assert "refused the shard roster" in str(info.value)
        target = json.loads((planned["tmp"] / "admission.json").read_text())[
            "payload"
        ]["target"]
        reasons = [item.get("error") or "" for item in target["shards"]] + [
            item["error"] for item in target["coverage_failures"]
        ]
        assert any(expected_reason in reason for reason in reasons), reasons
    assert not (planned["tmp"] / "terminal.zarr").exists()


def test_recovery_and_planned_terminals_publish_identical_scientific_content(
    planned,
) -> None:
    _run(planned)
    sealed = json.loads((planned["tmp"] / "admission.json").read_text())
    admission = sealed["payload"]["target"]
    recovery_manifest = planned["tmp"] / "recovery.json"
    recovery_manifest.write_text(
        json.dumps(
            {
                "targets": [
                    {
                        "target_id": "fixture_cam",
                        "analysis_zarr": str(planned["archive"].resolve()),
                        "target_geometry_crop_run": planned["crop"].run_id,
                        "source_keypoint_shards": planned["shard_runs"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    proof_payload = {
        "status": "migratable",
        "production_state_changes": [],
        "recovery_manifest": str(recovery_manifest.resolve()),
        "recovery_manifest_sha256": terminal_mod._sha256_file(recovery_manifest),
        "targets": [admission],
    }
    proof = planned["tmp"] / "proof.json"
    proof.write_text(
        json.dumps(
            {
                "schema_id": audit.REPORT_SCHEMA_ID,
                "schema_version": audit.REPORT_SCHEMA_VERSION,
                "payload_digest": canonical_json_sha256(proof_payload),
                "payload": proof_payload,
            }
        ),
        encoding="utf-8",
    )
    terminal_mod.materialize_direct_hybrid_terminal(
        proof_report=proof,
        target_id="fixture_cam",
        terminal_run_id="terminal_fixture",
        terminal_output=planned["tmp"] / "terminal_recovery.zarr",
    )

    def receipt(name: str) -> dict:
        payload = json.loads(
            (planned["tmp"] / name / "terminal_receipt.json").read_text()
        )["payload"]
        payload.pop("created_at_utc")
        return payload

    assert receipt("terminal.zarr") == receipt("terminal_recovery.zarr")


# --- Planner wiring (downstream scope, option default off) -----------------

HYBRID_OPTION_GOLDEN = (
    Path(__file__).parent
    / "golden"
    / "clipped_inference_index_layout"
    / "current_downstream_hybrid_canonical_keypoints_plan.json.gz"
)


def _hybrid_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options):
    from tests.unit.fisheye import test_clipped_inference_index_layout as layout

    return layout, layout.build_fixture_plan(
        tmp_path,
        monkeypatch,
        layout=layout.CURRENT,
        scope=layout.workflow.WORKFLOW_SCOPE_DOWNSTREAM,
        **options,
    )


def test_hybrid_canonical_keypoint_option_renders_contract_flags_and_terminal_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, plan = _hybrid_plan(
        tmp_path,
        monkeypatch,
        canonical_keypoints_from_hybrid_provider=True,
        hybrid_crop_native_shape_hw=(384, 384),
    )
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    target_safe = "sleepyfish_cam2010093"
    terminal = jobs[f"keypoint_direct_hybrid_terminal:{target_safe}"]
    assert terminal.dependency.upstream_job_keys == (f"keypoints_array:{target_safe}",)
    command = list(terminal.command)
    assert "fisheye.utils.materialize_clipped_keypoint_direct_hybrid_terminal" in command
    assert "--proof-report" not in command and "--registry" not in command
    assert command[command.index("--expected-native-roi-shape") + 1 :][:2] == [
        "384",
        "384",
    ]
    (target,) = plan.target_plans
    shard_runs = [
        command[index + 1]
        for index, value in enumerate(command)
        if value == "--source-shard-run"
    ]
    assert shard_runs == [clip["keypoint_shard_run"] for clip in target["clips"]]
    keypoint_array = jobs[f"keypoints_array:{target_safe}"]
    for task in keypoint_array.execution_group.tasks:
        task_command = list(task.command)
        for flag in (
            "--imgsz",
            "--model-input-size",
            "--expected-model-stride",
            "--input-mode",
            "--model-input-transform",
        ):
            assert flag in task_command
    payload = plan.to_json()
    record = payload["canonical_keypoints_from_hybrid_provider"]
    assert record["hybrid_crop_native_shape_hw"] == [384, 384]
    assert record["pose_model_input_contract_sha256"] == "a" * 64
    assert record["pose_model_input_contract_payload_digest"] == "b" * 64
    assert payload["keypoint_contracts"]["model_input_contract"]["sha256"] == "a" * 64

    import gzip

    with gzip.open(HYBRID_OPTION_GOLDEN, "rt", encoding="utf-8") as handle:
        assert layout.normalized_plan_text(plan, tmp_path) == handle.read()


@pytest.mark.parametrize(
    "options, match",
    (
        ({"canonical_keypoints_from_hybrid_provider": True}, "native ROI shape"),
        ({"hybrid_crop_native_shape_hw": (384, 384)}, "applies only"),
    ),
)
def test_hybrid_canonical_keypoint_option_refuses_incomplete_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options, match
) -> None:
    with pytest.raises(ValueError, match=match):
        _hybrid_plan(tmp_path, monkeypatch, **options)


def test_hybrid_canonical_keypoint_option_is_downstream_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.fisheye import test_clipped_inference_index_layout as layout

    with pytest.raises(ValueError, match="only for the downstream scope"):
        layout.build_fixture_plan(
            tmp_path,
            monkeypatch,
            layout=layout.CURRENT,
            scope=layout.workflow.WORKFLOW_SCOPE_KEYPOINTS,
            canonical_keypoints_from_hybrid_provider=True,
            hybrid_crop_native_shape_hw=(384, 384),
        )
