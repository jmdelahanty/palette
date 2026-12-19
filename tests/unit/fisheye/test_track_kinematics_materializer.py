from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
import uuid

import numpy as np
import pytest
import zarr

from fisheye.analysis_workflows.materializers import track_kinematics as mod
from fisheye.shared import atomic_run_publisher as atomic_mod


@pytest.fixture(autouse=True)
def _disable_registry_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mod,
        "emit_track_kinematics_stage_completion",
        lambda *args, **kwargs: False,
    )


def _build_source(path: Path) -> None:
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.attrs.update(
        {
            "recording_id": "track-materializer-fixture",
            "source_revision": "source-revision-1",
        }
    )


def _populate_unbound_stage(
    staging_zarr: Path,
    *,
    run_name: str,
    detached_descriptor: bool = False,
) -> zarr.Group:
    root = zarr.open_group(
        str(staging_zarr),
        mode="w",
        zarr_format=3,
        use_consolidated=False,
    )
    parent = root.require_group("analysis").require_group("track_kinematics_runs")
    run = parent.require_group("offline").create_group(run_name)
    staging_manifest = {
        "schema_id": "palette.track_kinematics_staging_manifest.v1",
        "schema_version": 1,
        "run_name": run_name,
        "keypoint_run": "refined/kp_1",
        "source_coordinate_node_ref": "/crop_runs/crop_1/centers_img_xy",
        "source_coordinate_descriptor_sha256": "a" * 64,
        "source_row_identity_sha256": "b" * 64,
        "numeric_payload_manifest_sha256": "c" * 64,
    }
    run.attrs.update(
        {
            "schema_id": "analysis.track_kinematics_runs",
            "schema_version": 1,
            "method": "track_kinematics_offline",
            "method_version": "track_kinematics.v1",
            "row_axis": "track_samples",
            "source_refs": {
                "source_keypoints_path": "refined_keypoints_runs/kp_1",
            },
            "parameters": {"smoothing_seconds": 0.05},
            "palette_run_completion_contract": "palette.zarr_run_completion.v1",
            "palette_run_completion_status": "complete",
            "stage_selector_eligible": False,
            mod.track_writer.TRACK_KINEMATICS_PUBLICATION_OWNER_ATTR: str(
                uuid.uuid4()
            ),
            mod.COORDINATE_BINDING_STATUS_ATTR: mod.UNBOUND_STAGE_STATUS,
            mod.STAGING_MANIFEST_ATTR: staging_manifest,
            mod.STAGING_MANIFEST_DIGEST_ATTR: mod._canonical_mapping_sha256(
                staging_manifest
            ),
            "provenance": {
                "stage": "track_kinematics",
                "command": "unit-test-track-staging-writer",
                "parameters": {},
                "inputs": {"keypoint_run": "refined/kp_1"},
            },
        }
    )
    run.create_array(
        "track_ids",
        data=np.asarray([0, 1], dtype=np.int32),
        chunks=(2,),
    )
    tracks = run.create_group("tracks")
    for track_id, row_count, chunk_rows in ((0, 11, 3), (1, 7, 2)):
        track = tracks.create_group(f"id_{track_id}")
        track.attrs["num_samples"] = row_count
        frames = np.arange(row_count, dtype=np.int64) + track_id * 100
        vector = np.arange(row_count, dtype=np.float32) + track_id * 100.0
        track.create_array("frame_indices", data=frames, chunks=(chunk_rows,))
        track.create_array(
            "track_sample_key",
            data=np.column_stack(
                [np.full(row_count, track_id, dtype=np.int64), frames]
            ),
            chunks=(chunk_rows, 2),
        )
        track.create_array(
            "source_acquisition_frame_index",
            data=frames,
            chunks=(chunk_rows,),
        )
        interpolation = np.zeros(
            row_count,
            dtype=np.dtype(
                [
                    ("left_source_frame_index", "<i8"),
                    ("right_source_frame_index", "<i8"),
                    ("right_weight", "<f8"),
                ]
            ),
        )
        interpolation["left_source_frame_index"] = frames
        interpolation["right_source_frame_index"] = frames
        track.create_array(
            "source_frame_interpolation",
            data=interpolation,
            chunks=(chunk_rows,),
        )
        source_instances = np.zeros(
            row_count,
            dtype=np.dtype([("valid", "?"), ("instance_key", "<u8")]),
        )
        source_instances["valid"] = True
        source_instances["instance_key"] = np.arange(row_count, dtype=np.uint64)
        track.create_array(
            "source_instance_key",
            data=source_instances,
            chunks=(chunk_rows,),
        )
        track.create_array(
            "source_row_index",
            data=np.arange(row_count, dtype=np.int64) + track_id * 100,
            chunks=(chunk_rows,),
        )
        positions = track.create_array(
            "positions_px",
            data=np.column_stack([vector, vector]),
            chunks=(chunk_rows, 2),
        )
        if detached_descriptor:
            positions.attrs["coordinate_descriptor"] = {
                "schema_id": "palette.coordinate_descriptor",
                "schema_version": 2,
                "space_id": "source_camera_image_px",
            }
        for name in (
            "speed_raw_px",
            "speed_filtered_px",
            "speed_smoothed_px",
            "acceleration_px",
            "heading_degrees",
            "delta_seconds",
        ):
            track.create_array(name, data=vector, chunks=(chunk_rows,))
        track.create_array(
            "sample_valid",
            data=np.ones(row_count, dtype=bool),
            chunks=(chunk_rows,),
        )
    return run


def _install_writer_api(
    monkeypatch: pytest.MonkeyPatch,
    events: list[tuple[Any, ...]],
    *,
    detached_descriptor: bool = False,
) -> None:
    def build_scientific_validation(
        run_group,
        *,
        decoded_payload_receipt,
        run_name,
    ):
        assert run_group.attrs[mod.COORDINATE_BINDING_STATUS_ATTR] == (
            mod.UNBOUND_STAGE_STATUS
        )
        assert run_name == "track_1"
        return {
            "schema_id": "test.track_motion_staged_scientific_validation",
            "decoded_payload_root_sha256": decoded_payload_receipt["root_sha256"],
            "record_sha256": "9" * 64,
        }

    def verify_scientific_validation(
        run_group,
        value,
        *,
        payload_integrity_receipt,
    ):
        assert run_group.attrs[
            mod.track_writer.TRACK_MOTION_STAGED_SCIENTIFIC_VALIDATION_ATTR
        ] == value
        assert value["decoded_payload_root_sha256"] == (
            payload_integrity_receipt["decoded_payload"]["root_sha256"]
        )
        return dict(value)

    def stage(
        source_zarr,
        staging_zarr,
        *,
        keypoint_run,
        run_name,
        writer_arguments=(),
    ):
        source_path = Path(source_zarr).resolve()
        staging_path = Path(staging_zarr).resolve()
        source_root = zarr.open_group(
            str(source_path), mode="r", use_consolidated=False
        )
        assert str(source_root.attrs["source_revision"]) == "source-revision-1"
        assert keypoint_run == "refined/kp_1"
        events.append(
            (
                "stage",
                source_path,
                staging_path,
                tuple(writer_arguments),
            )
        )
        _populate_unbound_stage(
            staging_path,
            run_name=run_name,
            detached_descriptor=detached_descriptor,
        )
        return {
            "valid": True,
            "status": mod.UNBOUND_STAGE_STATUS,
            "run_name": run_name,
            "track_count": 2,
            "staging_manifest_sha256": "c" * 64,
        }

    def bind(
        authoritative_root,
        final_run_group,
        *,
        expected_keypoint_run,
        expected_run_name,
        payload_integrity_receipt,
        payload_run_path,
        payload_hash_workers,
    ):
        assert expected_keypoint_run == "refined/kp_1"
        assert expected_run_name == "track_1"
        assert final_run_group.path == (
            "analysis/track_kinematics_runs/offline/track_1"
        )
        assert (
            str(final_run_group.attrs[mod.COORDINATE_BINDING_STATUS_ATTR])
            == mod.PUBLISHING_BINDING_STATUS
        )
        assert str(final_run_group.attrs["palette_run_completion_status"]) == "running"
        assert final_run_group.attrs["stage_selector_eligible"] is False
        assert str(authoritative_root.attrs["source_revision"]) == "source-revision-1"
        assert payload_integrity_receipt["run_ref"] == f"/{final_run_group.path}"
        assert Path(payload_run_path).name == "track_1"
        assert payload_hash_workers >= 1
        events.append(
            (
                "bind",
                final_run_group.path,
                str(final_run_group.attrs["palette_run_completion_status"]),
            )
        )
        for track_name in final_run_group["tracks"].group_keys():
            track = final_run_group[f"tracks/{track_name}"]
            position = track["positions_px"]
            position.attrs["coordinate_descriptor"] = {
                "schema_id": "palette.coordinate_descriptor",
                "schema_version": 2,
                "node_ref": f"/{position.path}",
            }
            track.attrs["row_identity_contract"] = {
                "schema_id": "palette.row_identity_contract",
                "schema_version": 1,
            }
            track.attrs["track_position_derivation"] = {
                "schema_id": "palette.track_position_derivation",
                "schema_version": 1,
            }
        final_run_group.attrs[mod.COORDINATE_BINDING_STATUS_ATTR] = (
            mod.BOUND_CANONICAL_STATUS
        )
        final_run_group.attrs[
            mod.track_writer.TRACK_MOTION_PAYLOAD_INTEGRITY_RECEIPT_ATTR
        ] = dict(payload_integrity_receipt)
        final_run_group.attrs[
            mod.track_writer.TRACK_KINEMATICS_BINDING_VALIDATION_RECEIPT_ATTR
        ] = {"record_sha256": "f" * 64}
        return {
            "valid": True,
            "status": mod.BOUND_CANONICAL_STATUS,
            "track_count": 2,
            "binding_manifest_sha256": "d" * 64,
            "binding_validation_receipt_sha256": "f" * 64,
            "binding_phase_seconds": {
                "initial_exhaustive_payload_validation": 1.25,
                "post_binding_payload_reverification": 0.5,
            },
        }

    def validate_before_selection(
        authoritative_root,
        final_run_group,
        *,
        expected_keypoint_run,
        expected_run_name,
        require_complete,
    ):
        assert expected_keypoint_run == "refined/kp_1"
        assert expected_run_name == "track_1"
        expected_completion = "complete" if require_complete else "running"
        assert (
            str(final_run_group.attrs["palette_run_completion_status"])
            == expected_completion
        )
        assert (
            str(final_run_group.attrs[mod.COORDINATE_BINDING_STATUS_ATTR])
            == mod.BOUND_CANONICAL_STATUS
        )
        assert final_run_group.attrs["stage_selector_eligible"] is False
        assert str(authoritative_root.attrs["source_revision"]) == "source-revision-1"
        for track_name in final_run_group["tracks"].group_keys():
            position = final_run_group[f"tracks/{track_name}/positions_px"]
            assert position.attrs["coordinate_descriptor"]["node_ref"] == (
                f"/{position.path}"
            )
        events.append(
            ("validate_before", bool(require_complete), expected_completion)
        )
        return {
            "valid": True,
            "status": "canonical_track_run_valid",
            "track_count": 2,
            "binding_manifest_sha256": "d" * 64,
        }

    def validate_public(
        authoritative_root,
        final_run_group,
    ):
        assert final_run_group.attrs["palette_run_completion_status"] == "complete"
        assert final_run_group.attrs["stage_selector_eligible"] is True
        assert str(authoritative_root.attrs["source_revision"]) == "source-revision-1"
        events.append(("validate_public", True, "complete"))
        return SimpleNamespace(
            position_bindings=SimpleNamespace(run_name="track_1"),
            tracks=(object(), object()),
            manifest_sha256="e" * 64,
        )

    def validate_candidate(authoritative_root, final_run_group):
        assert final_run_group.attrs["palette_run_completion_status"] == "complete"
        assert final_run_group.attrs["stage_selector_eligible"] is False
        assert final_run_group.attrs[
            mod.track_writer.TRACK_KINEMATICS_PUBLICATION_PROFILE_ATTR
        ] == (
            mod.track_writer.TRACK_KINEMATICS_PUBLICATION_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
        )
        assert str(authoritative_root.attrs["source_revision"]) == "source-revision-1"
        events.append(("validate_candidate", False, "complete"))
        return SimpleNamespace(assert_verified=lambda: None)

    def seal_motion(
        authoritative_root,
        final_run_group,
        *,
        expected_publication_owner_uuid,
        prevalidated_staged_scientific_validation=None,
    ):
        assert final_run_group.attrs["palette_run_completion_status"] == "complete"
        assert final_run_group.attrs["stage_selector_eligible"] is False
        assert str(authoritative_root.attrs["source_revision"]) == "source-revision-1"
        assert expected_publication_owner_uuid == final_run_group.attrs[
            mod.track_writer.TRACK_KINEMATICS_PUBLICATION_OWNER_ATTR
        ]
        assert prevalidated_staged_scientific_validation is not None
        events.append(("seal_motion", False, "complete"))
        return SimpleNamespace(
            tracks=(object(), object()),
            run_group=final_run_group,
            manifest={"schema_version": 2},
            manifest_sha256="e" * 64,
            assert_verified=lambda: None,
        )

    def verify_receipt(
        authoritative_root,
        final_run_group,
        *,
        expected_publication_owner_uuid,
        run_path,
        require_complete,
        verify_physical_payload,
        hash_workers,
    ):
        assert str(authoritative_root.attrs["source_revision"]) == "source-revision-1"
        assert final_run_group.attrs["palette_run_completion_status"] == (
            "complete" if require_complete else "running"
        )
        assert expected_publication_owner_uuid == final_run_group.attrs[
            mod.track_writer.TRACK_KINEMATICS_PUBLICATION_OWNER_ATTR
        ]
        assert Path(run_path).name == "track_1"
        assert hash_workers >= 1
        return {
            "valid": True,
            "status": "receipt_bound_track_motion_valid",
            "manifest_sha256": "e" * 64,
            "physical_payload_verified": bool(verify_physical_payload),
        }

    monkeypatch.setattr(
        mod.track_writer,
        "build_track_motion_staged_scientific_validation",
        build_scientific_validation,
        raising=False,
    )
    monkeypatch.setattr(
        mod.track_writer,
        "verify_track_motion_staged_scientific_validation",
        verify_scientific_validation,
        raising=False,
    )
    monkeypatch.setattr(
        mod.track_writer,
        "stage_offline_track_kinematics_run",
        stage,
        raising=False,
    )
    monkeypatch.setattr(
        mod.track_writer,
        "bind_staged_offline_track_kinematics_run",
        bind,
        raising=False,
    )
    monkeypatch.setattr(
        mod.track_writer,
        "_validate_bound_offline_track_kinematics_run_before_selection",
        validate_before_selection,
        raising=False,
    )
    monkeypatch.setattr(
        mod.track_writer,
        "validate_bound_track_motion_run",
        validate_public,
        raising=False,
    )
    monkeypatch.setattr(
        mod.track_writer,
        "load_completed_ineligible_bound_track_motion_run",
        validate_candidate,
        raising=False,
    )
    monkeypatch.setattr(
        mod.track_writer,
        "_seal_and_load_track_motion_run_before_selection",
        seal_motion,
        raising=False,
    )
    monkeypatch.setattr(
        mod.track_writer,
        "verify_track_motion_payload_validation_receipt",
        verify_receipt,
        raising=False,
    )

    def legacy_main_was_used(_argv):  # pragma: no cover - defensive assertion
        raise AssertionError("materializer must not use legacy --output-zarr-path")

    monkeypatch.setattr(mod.track_writer, "main", legacy_main_was_used)


def _seed_previous_pointers(source: Path) -> None:
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    track_parent = root.require_group("analysis").require_group(
        "track_kinematics_runs"
    )
    offline_parent = track_parent.require_group("offline")
    track_parent.attrs.update(
        {
            "latest": "offline/previous",
            "latest_complete": "offline/previous",
            "latest_offline": "previous",
        }
    )
    offline_parent.attrs["latest"] = "previous"


def _assert_previous_pointers_restored(source: Path) -> None:
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    track_parent = root["analysis/track_kinematics_runs"]
    offline_parent = track_parent["offline"]
    assert "track_1" in offline_parent
    failed = offline_parent["track_1"]
    assert failed.attrs["palette_run_completion_status"] == "failed"
    assert failed.attrs["stage_selector_eligible"] is False
    assert "atomic_publication_tombstone" in failed.attrs
    assert track_parent.attrs["latest"] == "offline/previous"
    assert track_parent.attrs["latest_complete"] == "offline/previous"
    assert track_parent.attrs["latest_offline"] == "previous"
    assert offline_parent.attrs["latest"] == "previous"


def test_plan_is_read_only_and_refuses_existing_target(tmp_path: Path) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)

    result = mod.materialize_track_kinematics(
        source,
        scratch_root=scratch,
        keypoint_run="refined/kp_1",
        run_name="track_1",
        apply=False,
    )

    assert result["status"] == "planned"
    assert result["mutates_archive"] is False
    assert result["plan"]["staging_zarr"].endswith("track-staging.zarr")
    assert result["runtime_telemetry"]["materializer"] == "track_kinematics"
    assert [
        phase["name"] for phase in result["runtime_telemetry"]["phases"]
    ] == ["materialization_plan"]
    assert not scratch.exists()
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert "analysis" not in root


def test_materializer_stages_unbound_then_binds_only_at_final_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    events: list[tuple[Any, ...]] = []
    _install_writer_api(monkeypatch, events)
    registry_events: list[dict[str, object]] = []

    def capture_registry(root, zarr_path, **kwargs):  # type: ignore[no-untyped-def]
        run = kwargs["run_group"]
        parent = root["analysis/track_kinematics_runs"]
        assert run.attrs["palette_run_completion_status"] == "complete"
        assert run.attrs["stage_selector_eligible"] is True
        assert parent.attrs["latest"] == "offline/track_1"
        registry_events.append({"zarr_path": zarr_path, **kwargs})
        return True

    monkeypatch.setattr(
        mod,
        "emit_track_kinematics_stage_completion",
        capture_registry,
    )

    result = mod.materialize_track_kinematics(
        source,
        scratch_root=scratch,
        keypoint_run="refined/kp_1",
        run_name="track_1",
        output_shard_rows=5,
        shard_workers=2,
        writer_arguments=("--smooth-seconds", "0.1"),
        copy_backend="python",
        apply=True,
        keep_scratch=True,
    )

    assert result["status"] == "complete"
    assert result["publish"]["pre_pointer_validation"]["valid"] is True
    assert result["publish"]["final_validation"]["valid"] is True
    assert result["publish"]["registry_updated"] is True
    assert len(registry_events) == 1
    assert registry_events[0]["run_name"] == "track_1"
    assert registry_events[0]["run_type"] == "offline"
    assert registry_events[0]["source"] == (
        "track_kinematics_atomic_materializer"
    )
    assert result["publish"]["physical_copy"]["verification"] == (
        "sha256_all_physical_files"
    )
    assert result["runtime_telemetry"]["execution"]["requested_shard_workers"] == 2
    assert result["publish"]["runtime_telemetry"]["materializer"] == (
        "atomic_run_publisher"
    )
    assert events[0] == (
        "stage",
        source.resolve(),
        (scratch / "track-staging.zarr").resolve(),
        ("--smooth-seconds", "0.1"),
    )
    assert events[1] == (
        "bind",
        "analysis/track_kinematics_runs/offline/track_1",
        "running",
    )
    # Exhaustive full-motion sealing occurs once. Subsequent completion and
    # activation checks use the bound payload receipt.
    assert events[2:] == [("seal_motion", False, "complete")]

    local_run = zarr.open_group(
        str(scratch / "track-staging.zarr/analysis/track_kinematics_runs/offline/track_1"),
        mode="r",
        use_consolidated=False,
    )
    assert local_run.attrs[mod.COORDINATE_BINDING_STATUS_ATTR] == (
        mod.UNBOUND_STAGE_STATUS
    )
    assert local_run.attrs["palette_run_completion_status"] == "complete"
    assert local_run.attrs["stage_selector_eligible"] is False
    assert "coordinate_descriptor" not in local_run["tracks/id_0/positions_px"].attrs

    sharded = zarr.open_group(
        str(scratch / "track-run-sharded"),
        mode="r",
        use_consolidated=False,
    )
    assert sharded.attrs[mod.COORDINATE_BINDING_STATUS_ATTR] == (
        mod.PUBLISHING_BINDING_STATUS
    )
    assert sharded.attrs["palette_run_completion_status"] == "running"
    assert sharded.attrs["stage_selector_eligible"] is False
    assert "coordinate_descriptor" not in sharded["tracks/id_0/positions_px"].attrs

    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/track_kinematics_runs"]
    offline = parent["offline"]
    run = offline["track_1"]
    assert parent.attrs["latest"] == "offline/track_1"
    assert parent.attrs["latest_complete"] == "offline/track_1"
    assert parent.attrs["latest_offline"] == "track_1"
    assert offline.attrs["latest"] == "track_1"
    assert run.attrs[mod.COORDINATE_BINDING_STATUS_ATTR] == mod.BOUND_CANONICAL_STATUS
    assert run.attrs["palette_run_completion_status"] == "complete"
    assert run.attrs["stage_selector_eligible"] is True
    assert tuple(run["tracks/id_0/speed_raw_px"].shards) == (6,)
    assert tuple(run["tracks/id_1/speed_raw_px"].shards) == (6,)
    assert run["tracks/id_0/source_frame_interpolation"].shards is None
    assert run["tracks/id_0/source_instance_key"].shards is None
    assert tuple(run["tracks/id_0/source_frame_interpolation"].chunks) == (11,)
    assert tuple(run["tracks/id_0/source_instance_key"].chunks) == (11,)
    layouts = run.attrs["physical_storage_layout"][
        "effective_overridden_array_layouts"
    ]
    assert layouts["tracks/id_0/source_frame_interpolation"]["layout_profile"] == (
        "structured_dtype_single_chunk_zarr_v3_sharding_codec_workaround_v1"
    )
    position = run["tracks/id_0/positions_px"]
    assert position.attrs["coordinate_descriptor"]["node_ref"] == f"/{position.path}"
    staging = run.attrs["cluster_output_staging"]
    assert staging["final_validation"]["valid"] is True
    assert staging["serialization_policy"] == "per_recording_advisory_file_lock"
    assert staging["canonical_binding"] == {
        "valid": True,
        "status": mod.BOUND_CANONICAL_STATUS,
        "track_count": 2,
        "binding_manifest_sha256": "d" * 64,
        "binding_validation_receipt_sha256": "f" * 64,
        "binding_phase_seconds": {
            "initial_exhaustive_payload_validation": 1.25,
            "post_binding_payload_reverification": 0.5,
        },
    }
    assert staging["payload_integrity_receipt"]["record_sha256"] == run.attrs[
        mod.track_writer.TRACK_MOTION_PAYLOAD_INTEGRITY_RECEIPT_ATTR
    ]["record_sha256"]
    assert staging["materialization"]["stage_result"] == {
        "valid": True,
        "status": mod.UNBOUND_STAGE_STATUS,
        "run_name": "track_1",
        "track_count": 2,
        "staging_manifest_sha256": "c" * 64,
    }
    assert set(staging["parent_attrs_before"]) == {
        "analysis/track_kinematics_runs",
        "analysis/track_kinematics_runs/offline",
    }
    assert (
        tmp_path
        / f".source.zarr.{atomic_mod.ARCHIVE_PUBLICATION_LOCK_SUFFIX}.lock"
    ).is_file()


def test_selector_ineligible_materializer_publishes_without_selector_or_registry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_previous_pointers(source)
    events: list[tuple[Any, ...]] = []
    _install_writer_api(monkeypatch, events)

    result = mod.materialize_track_kinematics(
        source,
        scratch_root=scratch,
        keypoint_run="refined/kp_1",
        tracking_run="tracking_candidate",
        execution_profile_id="selector_ineligible_canary_v1",
        run_name="track_1",
        output_shard_rows=5,
        shard_workers=2,
        copy_backend="python",
        apply=True,
    )

    assert result["status"] == "complete"
    assert result["publish"]["execution_profile_id"] == (
        "selector_ineligible_canary_v1"
    )
    assert result["publish"]["registry_updated"] is False
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/track_kinematics_runs"]
    offline = parent["offline"]
    assert parent.attrs["latest"] == "offline/previous"
    assert parent.attrs["latest_complete"] == "offline/previous"
    assert parent.attrs["latest_offline"] == "previous"
    assert offline.attrs["latest"] == "previous"
    run = offline["track_1"]
    assert run.attrs["palette_run_completion_status"] == "complete"
    assert run.attrs["stage_selector_eligible"] is False
    assert run.attrs[
        mod.track_writer.TRACK_KINEMATICS_PUBLICATION_PROFILE_ATTR
    ] == (
        mod.track_writer.TRACK_KINEMATICS_PUBLICATION_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
    )
    assert events[0][0] == "stage"
    assert events[0][3][:4] == (
        "--tracking-run",
        "tracking_candidate",
        "--tracking-authority-profile",
        "tracking_selector_ineligible_canary_v1",
    )
    assert events[-2:] == [
        ("seal_motion", False, "complete"),
        ("validate_candidate", False, "complete"),
    ]


def test_unbound_stage_rejects_detached_coordinate_descriptor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    events: list[tuple[Any, ...]] = []
    _install_writer_api(monkeypatch, events, detached_descriptor=True)

    with pytest.raises(
        RuntimeError,
        match="Local unbound numerical track stage is invalid",
    ):
        mod.materialize_track_kinematics(
            source,
            scratch_root=scratch,
            keypoint_run="refined/kp_1",
            run_name="track_1",
            copy_backend="python",
            apply=True,
        )

    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert "analysis" not in root
    assert not (scratch / "track-run-sharded").exists()


def test_final_path_binding_failure_rolls_back_target_and_pointers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_previous_pointers(source)
    events: list[tuple[Any, ...]] = []
    _install_writer_api(monkeypatch, events)

    def source_drift(*_args, **_kwargs):
        raise RuntimeError("source coordinate evidence changed before binding")

    monkeypatch.setattr(
        mod.track_writer,
        "bind_staged_offline_track_kinematics_run",
        source_drift,
    )

    with pytest.raises(RuntimeError, match="source coordinate evidence changed"):
        mod.materialize_track_kinematics(
            source,
            scratch_root=scratch,
            keypoint_run="refined/kp_1",
            run_name="track_1",
            output_shard_rows=5,
            copy_backend="python",
            apply=True,
        )

    _assert_previous_pointers_restored(source)


def test_post_bind_canonical_validation_failure_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_previous_pointers(source)
    events: list[tuple[Any, ...]] = []
    _install_writer_api(monkeypatch, events)

    real_validate = mod._validate_track_run

    def invalid_binding(path, **kwargs):
        result = real_validate(path, **kwargs)
        if (
            kwargs.get("expected_binding_status") == mod.BOUND_CANONICAL_STATUS
            and kwargs.get("require_complete") is False
        ):
            result["valid"] = False
            result["errors"].append("wrong source row selection")
        return result

    monkeypatch.setattr(mod, "_validate_track_run", invalid_binding)

    with pytest.raises(RuntimeError, match="Published pre-pointer validation failed"):
        mod.materialize_track_kinematics(
            source,
            scratch_root=scratch,
            keypoint_run="refined/kp_1",
            run_name="track_1",
            output_shard_rows=5,
            copy_backend="python",
            apply=True,
        )

    _assert_previous_pointers_restored(source)


def test_completion_failure_after_pointer_update_rolls_back_both_parents(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_previous_pointers(source)
    events: list[tuple[Any, ...]] = []
    _install_writer_api(monkeypatch, events)
    mark_complete = mod.track_writer.mark_track_kinematics_run_complete

    def fail_after_pointer_update(*args, **kwargs):
        mark_complete(*args, **kwargs)
        raise RuntimeError("injected post-pointer failure")

    monkeypatch.setattr(
        mod.track_writer,
        "mark_track_kinematics_run_complete",
        fail_after_pointer_update,
    )

    with pytest.raises(RuntimeError, match="injected post-pointer failure"):
        mod.materialize_track_kinematics(
            source,
            scratch_root=scratch,
            keypoint_run="refined/kp_1",
            run_name="track_1",
            output_shard_rows=5,
            copy_backend="python",
            apply=True,
        )

    _assert_previous_pointers_restored(source)


def test_final_validation_after_completion_precedes_eligibility_commit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_previous_pointers(source)
    events: list[tuple[Any, ...]] = []
    _install_writer_api(monkeypatch, events)
    real_validate = mod._validate_track_run

    def fail_completed_validation(path, **kwargs):
        result = real_validate(path, **kwargs)
        if (
            kwargs.get("expected_binding_status") == mod.BOUND_CANONICAL_STATUS
            and kwargs.get("require_complete") is True
        ):
            result["valid"] = False
            result["errors"].append("injected post-completion validation failure")
        return result

    monkeypatch.setattr(mod, "_validate_track_run", fail_completed_validation)

    with pytest.raises(
        RuntimeError,
        match="Complete track pre-selection validation did not report valid=true",
    ):
        mod.materialize_track_kinematics(
            source,
            scratch_root=scratch,
            keypoint_run="refined/kp_1",
            run_name="track_1",
            output_shard_rows=5,
            copy_backend="python",
            apply=True,
        )

    _assert_previous_pointers_restored(source)


def test_outer_rollback_preserves_publication_committed_before_track_lease(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_previous_pointers(source)
    events: list[tuple[Any, ...]] = []
    _install_writer_api(monkeypatch, events)
    mark_complete = mod.track_writer.mark_track_kinematics_run_complete
    real_validate = mod._validate_track_run
    intervening = "intervening_winner"
    intervening_owner = str(uuid.uuid4())

    def intervene_before_track_lease(*args, **kwargs):
        root = args[0]
        track_parent = root["analysis/track_kinematics_runs"]
        offline = track_parent["offline"]
        track_parent.attrs.update(
            {
                mod.track_writer.TRACK_KINEMATICS_SELECTOR_OWNER_ATTR: (
                    mod.track_writer._track_selector_owner_record(
                        owner_uuid=intervening_owner,
                        qualified_name=f"offline/{intervening}",
                    )
                ),
                "latest": f"offline/{intervening}",
                "latest_complete": f"offline/{intervening}",
                "latest_offline": intervening,
            }
        )
        offline.attrs["latest"] = intervening
        return mark_complete(*args, **kwargs)

    def fail_completed_validation(path, **kwargs):
        result = real_validate(path, **kwargs)
        if (
            kwargs.get("expected_binding_status") == mod.BOUND_CANONICAL_STATUS
            and kwargs.get("require_complete") is True
        ):
            result["valid"] = False
            result["errors"].append("injected failure after deferred receipt")
        return result

    monkeypatch.setattr(
        mod.track_writer,
        "mark_track_kinematics_run_complete",
        intervene_before_track_lease,
    )
    monkeypatch.setattr(mod, "_validate_track_run", fail_completed_validation)

    with pytest.raises(
        RuntimeError,
        match="Complete track pre-selection validation did not report valid=true",
    ):
        mod.materialize_track_kinematics(
            source,
            scratch_root=scratch,
            keypoint_run="refined/kp_1",
            run_name="track_1",
            output_shard_rows=5,
            copy_backend="python",
            apply=True,
        )

    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    track_parent = root["analysis/track_kinematics_runs"]
    offline = track_parent["offline"]
    failed = offline["track_1"]
    assert failed.attrs["palette_run_completion_status"] == "failed"
    assert failed.attrs["stage_selector_eligible"] is False
    assert "atomic_publication_tombstone" in failed.attrs
    assert track_parent.attrs[mod.track_writer.TRACK_KINEMATICS_SELECTOR_OWNER_ATTR][
        "owner_uuid"
    ] == intervening_owner
    assert track_parent.attrs["latest"] == f"offline/{intervening}"
    assert track_parent.attrs["latest_complete"] == f"offline/{intervening}"
    assert track_parent.attrs["latest_offline"] == intervening
    assert offline.attrs["latest"] == intervening


def test_failed_exact_receipt_rollback_never_restores_precopy_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_previous_pointers(source)
    events: list[tuple[Any, ...]] = []
    _install_writer_api(monkeypatch, events)
    mark_complete = mod.track_writer.mark_track_kinematics_run_complete
    real_validate = mod._validate_track_run
    intervening = "intervening_winner"
    intervening_owner = str(uuid.uuid4())
    rollback_attempted = False
    completed_validation_count = 0

    def intervene_before_track_lease(*args, **kwargs):
        root = args[0]
        track_parent = root["analysis/track_kinematics_runs"]
        offline = track_parent["offline"]
        track_parent.attrs.update(
            {
                mod.track_writer.TRACK_KINEMATICS_SELECTOR_OWNER_ATTR: (
                    mod.track_writer._track_selector_owner_record(
                        owner_uuid=intervening_owner,
                        qualified_name=f"offline/{intervening}",
                    )
                ),
                "latest": f"offline/{intervening}",
                "latest_complete": f"offline/{intervening}",
                "latest_offline": intervening,
            }
        )
        offline.attrs["latest"] = intervening
        return mark_complete(*args, **kwargs)

    def fail_completed_validation(path, **kwargs):
        nonlocal completed_validation_count
        result = real_validate(path, **kwargs)
        if (
            kwargs.get("expected_binding_status") == mod.BOUND_CANONICAL_STATUS
            and kwargs.get("require_complete") is True
        ):
            completed_validation_count += 1
            if completed_validation_count == 2:
                result["valid"] = False
                result["errors"].append("injected failure after deferred receipt")
        return result

    def fail_exact_receipt_rollback(activation, *, root=None):
        nonlocal rollback_attempted
        rollback_attempted = True
        assert root is not None
        assert activation.expected_owner["qualified_run_name"] == "offline/track_1"
        raise RuntimeError("injected exact receipt rollback failure")

    monkeypatch.setattr(
        mod.track_writer,
        "mark_track_kinematics_run_complete",
        intervene_before_track_lease,
    )
    monkeypatch.setattr(mod, "_validate_track_run", fail_completed_validation)
    monkeypatch.setattr(
        mod.track_writer,
        "rollback_deferred_track_kinematics_selector_activation",
        fail_exact_receipt_rollback,
    )

    with pytest.raises(
        RuntimeError,
        match="rollback was incomplete.*exact receipt rollback failure",
    ):
        mod.materialize_track_kinematics(
            source,
            scratch_root=scratch,
            keypoint_run="refined/kp_1",
            run_name="track_1",
            output_shard_rows=5,
            copy_backend="python",
            apply=True,
        )

    assert rollback_attempted is True
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    track_parent = root["analysis/track_kinematics_runs"]
    offline = track_parent["offline"]
    failed = offline["track_1"]
    candidate_owner = failed.attrs[
        mod.track_writer.TRACK_KINEMATICS_PUBLICATION_OWNER_ATTR
    ]
    assert failed.attrs["palette_run_completion_status"] == "failed"
    assert failed.attrs["stage_selector_eligible"] is False
    assert track_parent.attrs[mod.track_writer.TRACK_KINEMATICS_SELECTOR_OWNER_ATTR][
        "owner_uuid"
    ] == candidate_owner
    # Exact rollback failed while C still owned the lease. The safe residue is
    # C's now-ineligible selector state, never the generic pre-copy snapshot A.
    assert track_parent.attrs["latest"] == "offline/track_1"
    assert track_parent.attrs["latest_complete"] == "offline/track_1"
    assert track_parent.attrs["latest_offline"] == "track_1"
    assert offline.attrs["latest"] == "track_1"


def test_outer_rollback_preserves_replacement_target_and_winner_selectors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_previous_pointers(source)
    events: list[tuple[Any, ...]] = []
    _install_writer_api(monkeypatch, events)
    mark_complete = mod.track_writer.mark_track_kinematics_run_complete
    winner: dict[str, str] = {}

    def replace_target_after_completion(*args, **kwargs):
        mark_complete(*args, **kwargs)
        root = args[0]
        run_name = kwargs["run_name"]
        track_parent = root["analysis/track_kinematics_runs"]
        offline = track_parent["offline"]
        del offline[run_name]
        winner_owner = str(uuid.uuid4())
        winner["owner_uuid"] = winner_owner
        offline.create_group(
            run_name,
            attributes={
                mod.track_writer.TRACK_KINEMATICS_PUBLICATION_OWNER_ATTR: (
                    winner_owner
                ),
                "palette_run_completion_status": "complete",
                "stage_selector_eligible": True,
            },
        )
        track_parent.attrs.update(
            {
                mod.track_writer.TRACK_KINEMATICS_SELECTOR_OWNER_ATTR: {
                    "owner_uuid": winner_owner,
                },
                "latest": f"offline/{run_name}",
                "latest_complete": f"offline/{run_name}",
                "latest_offline": run_name,
            }
        )
        offline.attrs["latest"] = run_name
        raise RuntimeError("concurrent winner replaced published target")

    monkeypatch.setattr(
        mod.track_writer,
        "mark_track_kinematics_run_complete",
        replace_target_after_completion,
    )

    with pytest.raises(RuntimeError, match="concurrent winner replaced"):
        mod.materialize_track_kinematics(
            source,
            scratch_root=scratch,
            keypoint_run="refined/kp_1",
            run_name="track_1",
            output_shard_rows=5,
            copy_backend="python",
            apply=True,
        )

    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    track_parent = root["analysis/track_kinematics_runs"]
    offline = track_parent["offline"]
    replacement = offline["track_1"]
    assert replacement.attrs[
        mod.track_writer.TRACK_KINEMATICS_PUBLICATION_OWNER_ATTR
    ] == winner["owner_uuid"]
    assert replacement.attrs["stage_selector_eligible"] is True
    assert track_parent.attrs[
        mod.track_writer.TRACK_KINEMATICS_SELECTOR_OWNER_ATTR
    ]["owner_uuid"] == winner["owner_uuid"]
    assert track_parent.attrs["latest"] == "offline/track_1"
    assert track_parent.attrs["latest_complete"] == "offline/track_1"
    assert track_parent.attrs["latest_offline"] == "track_1"
    assert offline.attrs["latest"] == "track_1"


def test_activation_payload_receipt_failure_prevents_eligibility_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.zarr"
    scratch = tmp_path / "scratch"
    _build_source(source)
    _seed_previous_pointers(source)
    events: list[tuple[Any, ...]] = []
    _install_writer_api(monkeypatch, events)
    verify_receipt = mod.track_writer.verify_track_motion_payload_validation_receipt

    def fail_fresh_physical_receipt(*args, verify_physical_payload, **kwargs):
        result = dict(
            verify_receipt(
                *args,
                verify_physical_payload=verify_physical_payload,
                **kwargs,
            )
        )
        if verify_physical_payload:
            result["valid"] = False
            result["errors"] = ["injected physical payload mutation"]
        return result

    monkeypatch.setattr(
        mod.track_writer,
        "verify_track_motion_payload_validation_receipt",
        fail_fresh_physical_receipt,
    )

    with pytest.raises(
        RuntimeError,
        match="eligibility commit observed a different receipt-bound motion payload",
    ):
        mod.materialize_track_kinematics(
            source,
            scratch_root=scratch,
            keypoint_run="refined/kp_1",
            run_name="track_1",
            output_shard_rows=5,
            copy_backend="python",
            apply=True,
        )

    _assert_previous_pointers_restored(source)


@pytest.mark.parametrize(
    "argument",
    (
        "--output-zarr-path=/tmp/detached.zarr",
        "--offline-run-name=other",
        "--keypoint-run=other",
        "--no-write",
    ),
)
def test_plan_rejects_materializer_owned_legacy_writer_arguments(
    tmp_path: Path,
    argument: str,
) -> None:
    source = tmp_path / "source.zarr"
    _build_source(source)

    with pytest.raises(ValueError, match="materializer owns"):
        mod.build_track_kinematics_materialization_plan(
            source,
            scratch_root=tmp_path / "scratch",
            keypoint_run="refined/kp_1",
            run_name="track_1",
            writer_arguments=(argument,),
        )


@pytest.mark.parametrize(
    ("method_version", "accepted"),
    [
        ("track_kinematics.v1", True),
        # Stamped by the writer since the speed-kernel gap and sample-validity
        # policies became explicit run parameters.
        ("track_kinematics.v2", True),
        ("track_kinematics.v3", False),
        (None, False),
    ],
)
def test_stage_validation_accepts_exactly_the_writer_supported_method_versions(
    tmp_path: Path,
    method_version: str | None,
    accepted: bool,
) -> None:
    assert mod.track_writer.SUPPORTED_TRACK_KINEMATICS_METHOD_VERSIONS == (
        "track_kinematics.v1",
        "track_kinematics.v2",
    )
    assert mod.track_writer.TRACK_KINEMATICS_METHOD_VERSION == "track_kinematics.v2"
    staging = tmp_path / "staging.zarr"
    run = _populate_unbound_stage(staging, run_name="track_1")
    if method_version is None:
        del run.attrs["method_version"]
    else:
        run.attrs["method_version"] = method_version

    report = mod._validate_track_run(  # noqa: SLF001
        staging / "analysis" / "track_kinematics_runs" / "offline" / "track_1",
        require_sharded=False,
        expected_binding_status=mod.UNBOUND_STAGE_STATUS,
        require_complete=True,
        expected_selector_eligible=False,
    )

    message = "missing or invalid track-kinematics method_version"
    assert (message not in report["errors"]) is accepted
    if accepted:
        assert report["errors"] == []
