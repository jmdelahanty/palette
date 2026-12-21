"""A training store's detector output from a source other than a model run on its frames."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest
import zarr

from fisheye.refinement import refine_detect
from fisheye.shared import detection_producer_lifecycle as lifecycle
from fisheye.shared.zarr.sampled_training_detection_publication import (
    SAMPLED_TRAINING_DETECTION_RUN_MANIFEST_ATTR,
    build_and_publish_sampled_training_detection,
    validate_sampled_training_detection_run,
)
from fisheye.shared.zarr.training_detection_producer_artifact import (
    MANIFEST_ID_BY_PRODUCER_KIND,
    TRAINING_DETECTION_PRODUCER_ARTIFACT_SCHEMA_ID,
    array_payload_sha256,
    write_training_store_detection_artifact,
)
from fisheye.utils import predict_training_detections as prediction

from tests.unit.fisheye import test_sampled_training_detection_publication as fixtures
from tests.unit.fisheye.test_sampled_training_detection_publication import (  # noqa: F401
    scratch_outside_tmp,
)

ARTIFACT = "detect_artifact_live"
DETECT_RUN = "detect_live"
EVIDENCE_ATTR = lifecycle.TRAINING_STORE_PRODUCER_SOURCE_EVIDENCE_ATTR


def _producer(**changes) -> dict:
    producer = {
        "kind": "acquisition_realtime_detector",
        "score_semantics": "detector_confidence",
        "recording_id": "recording-a",
        "class_id": 0,
        "analysis_zarr": "/recordings/rec/zarr/rec_analysis.zarr",
        "ledger_run": "ledger_20261105",
        "ledger_record_sha256": "a" * 64,
        "ledger_source_metadata_sha256": "b" * 64,
        "realtime_products_record_sha256": "c" * 64,
        "detector": {"model_id": "detect_v004", "engine_sha256": "d" * 64},
        "declared": {
            "detection_rect_coordinate_space": ["full_frame_pixels"],
            "detection_rect_layout": ["xywh_top_left"],
        },
        "rows_omitted": {"box_outside_frame": 0},
    }
    producer.update(changes)
    return producer


def _store(tmp_path: Path) -> Path:
    """A published base: 3 sampled frames (recording frames 0, 5, 10) of a 120x90 camera."""

    store = tmp_path / "rec_training.zarr"
    fixtures._write_base(store)
    zarr.open_group(str(store), mode="r+", use_consolidated=False).attrs.update(
        {"stage_selector_eligible": False}
    )
    return store


def _other_store(
    tmp_path: Path, *, recording_id: str = "recording-a", hw: tuple[int, int] = (90, 120)
) -> Path:
    """Another store with the same sampling: another recording, or another camera size."""

    store = tmp_path / "other" / "other_training.zarr"
    store.parent.mkdir()
    root = zarr.open_group(str(store), mode="w", zarr_format=3)
    root.attrs.update(
        {
            "zarr_purpose": "training",
            "zarr_use": "training",
            "recording_id": recording_id,
            "stage_selector_eligible": False,
            "source_video_width": hw[1],
            "source_video_height": hw[0],
        }
    )
    raw = root.create_group("raw_video")
    raw.attrs.update(
        {"source_frame_count": 20, "source_video_width": hw[1], "source_video_height": hw[0]}
    )
    raw.create_array("images_full", data=np.zeros((3, *hw), dtype=np.uint8), chunks=(1, *hw))
    raw.create_array(
        "original_frame_indices", data=np.asarray([0, 5, 10], dtype=np.int32), chunks=(3,)
    )
    return store


def _move_output(source: Path, destination: Path) -> None:
    """Put one store's finished detector output into another store, byte for byte."""

    lifecycle.require_detection_artifact_parent(
        zarr.open_group(str(destination), mode="r+", use_consolidated=False)
    )
    shutil.copytree(
        source / "detection_artifact_runs" / ARTIFACT,
        destination / "detection_artifact_runs" / ARTIFACT,
    )


def _write(store: Path, **changes):
    arguments = dict(
        run_name=ARTIFACT,
        producer=_producer(),
        frame_indices=[0, 2],
        bbox_norm_coords=[[0.5, 0.5, 0.1, 0.1], [0.3, 0.4, 0.2, 0.2]],
        scores=[0.8, 0.6],
        class_ids=[0, 0],
        detection_method="acquisition_realtime_detector",
        argv=["test"],
    )
    arguments.update(changes)
    return write_training_store_detection_artifact(store, **arguments)


def _bind(store: Path, scratch: Path) -> dict:
    return build_and_publish_sampled_training_detection(
        archive=store, artifact_run_id=ARTIFACT, scratch_root=scratch, run_id=DETECT_RUN
    )


def _artifact(store: Path, mode: str = "r"):
    return zarr.open_group(
        str(store / "detection_artifact_runs" / ARTIFACT), mode=mode, use_consolidated=False
    )


# --- the family is a registered one ---------------------------------------------


def test_the_live_detector_is_a_registered_producer_family() -> None:
    manifest_id = MANIFEST_ID_BY_PRODUCER_KIND["acquisition_realtime_detector"]
    manifest = lifecycle.UNBOUND_PRODUCER_MANIFESTS[manifest_id]

    assert manifest.producer_family_id == "training_acquisition_realtime_detection"
    assert manifest.source_evidence_schema_id == lifecycle.TRAINING_LEDGER_SOURCE_EVIDENCE_SCHEMA
    # Same arrays as the model family's output, so the binder reads both alike.
    model = lifecycle.UNBOUND_PRODUCER_MANIFESTS["training_detection_with_source_mapping.v1"]
    assert [name for name, _ in manifest.array_profiles] == [
        name for name, _ in model.array_profiles
    ]
    assert manifest.row_array_names == model.row_array_names
    assert manifest.source_mapping_direction == model.source_mapping_direction
    # Its profiles say the boxes are in the camera's full frame, not a stored image.
    profiles = [lifecycle.UNBOUND_NUMERIC_PROFILES[pid] for _, pid in manifest.array_profiles]
    assert {profile.reference_kind for profile in profiles} == {
        "training_store_source_camera_frame"
    }
    # The model family's registered records are untouched.
    assert model.producer_family_id == "training_detection_prediction"
    assert model.source_evidence_attr == "artifact_frame_source_lineage"


# --- write, bind, review ----------------------------------------------------------


def test_a_live_detector_output_binds_as_a_standard_detector_run(
    tmp_path: Path, scratch_outside_tmp: Path
) -> None:
    store = _store(tmp_path)

    written = _write(store)
    result = _bind(store, scratch_outside_tmp)

    assert written["manifest_id"] == "training_detection_from_acquisition_ledger.v1"
    artifact = _artifact(store)
    assert artifact.attrs["schema_id"] == TRAINING_DETECTION_PRODUCER_ARTIFACT_SCHEMA_ID
    assert artifact.attrs["stage_selector_eligible"] is False
    # The output says where its boxes came from, in sealed evidence.
    evidence = dict(artifact.attrs[EVIDENCE_ATTR])
    assert evidence["producer"] == _producer()
    assert evidence["source_camera_extent"] == {"width": 120, "height": 90, "units": "pixels"}
    # Recording frames come from the store's own mapping.
    assert artifact["source_frame_indices"][:].tolist() == [0, 10]

    assert result["stage_selector_eligible"] is False
    run_path = store / "detect_runs" / DETECT_RUN
    assert validate_sampled_training_detection_run(run_path, archive=store) == {
        "valid": True, "errors": [], "run_path": str(run_path),
    }
    run = zarr.open_group(str(run_path), mode="r", use_consolidated=False)
    # The bound run is the same nine arrays as a model-made one.
    assert sorted(run["instances"].array_keys()) == [
        "bbox_img_xyxy", "bbox_norm_coords", "centers_img_xy", "class_ids", "frame_indices",
        "frame_row_offsets", "instance_key", "scores", "source_acquisition_frame_index",
    ]
    assert np.allclose(
        run["instances/bbox_img_xyxy"][:],
        [[54.0, 40.5, 66.0, 49.5], [24.0, 27.0, 48.0, 45.0]],
        atol=1e-4,
    )
    assert np.allclose(run["instances/scores"][:], [0.8, 0.6])
    source = run.attrs[SAMPLED_TRAINING_DETECTION_RUN_MANIFEST_ATTR]["payload"]["source_artifact"]
    assert source["producer"]["kind"] == "acquisition_realtime_detector"
    assert source["producer_family_id"] == "training_acquisition_realtime_detection"
    assert source["frame_source_binding"]["coordinate_mapping"] == (
        "source_camera_normalized_identity_declared_by_producer"
    )
    # No selector anywhere.
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    for parent in ("detection_artifact_runs", "detect_runs"):
        for selector in ("latest", "latest_complete", "authoritative_run"):
            assert selector not in root[parent].attrs


def test_the_review_run_is_made_from_it_by_the_existing_passthrough(
    tmp_path: Path, scratch_outside_tmp: Path, capsys
) -> None:
    store = _store(tmp_path)
    _write(store)
    _bind(store, scratch_outside_tmp)

    refine_detect.create_refined_run(
        zarr_path=str(store), detect_run=DETECT_RUN, config={"refine_detect": {}},
        per_frame_top_k=1, refined_run_name="review_live",
        stage_selector_eligible=False, emit_completion_status=False,
    )

    review = zarr.open_group(str(store), mode="r", use_consolidated=False)[
        "refined_detect_runs/review_live"
    ]
    assert review.attrs["source_detect_run"] == DETECT_RUN
    assert review["instances/frame_indices"].shape == (2,)
    capsys.readouterr()


def test_an_output_with_no_boxes_at_all_still_binds(
    tmp_path: Path, scratch_outside_tmp: Path
) -> None:
    """The live detector found nothing on any sampled frame: a real, empty answer."""

    store = _store(tmp_path)
    _write(
        store,
        frame_indices=np.zeros(0, dtype=np.int32),
        bbox_norm_coords=np.zeros((0, 4)),
        scores=np.zeros(0, dtype=np.float32),
        class_ids=np.zeros(0, dtype=np.int32),
    )
    _bind(store, scratch_outside_tmp)

    run_path = store / "detect_runs" / DETECT_RUN
    assert validate_sampled_training_detection_run(run_path, archive=store)["valid"]
    run = zarr.open_group(str(run_path), mode="r", use_consolidated=False)
    assert run["instances/frame_row_offsets"][:].tolist() == [0, 0, 0, 0]


# --- refusals at the writer: nothing is left behind -------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"producer": _producer(kind="some_new_source")}, "Unknown detector-output producer kind"),
        ({"producer": _producer(score_semantics="not_provided")}, "Unknown score_semantics"),
        ({"scores": [0.8, float("nan")]}, "finite and within 0..1"),
        ({"scores": [0.8, 1.5]}, "finite and within 0..1"),
        ({"bbox_norm_coords": [[0.98, 0.5, 0.1, 0.1], [0.3, 0.4, 0.2, 0.2]]}, "leaves the frame"),
        ({"bbox_norm_coords": [[0.5, 0.5, 0.0, 0.1], [0.3, 0.4, 0.2, 0.2]]}, "positive width"),
        ({"frame_indices": [0, 3]}, "leave the store's sampled frame axis"),
        ({"frame_indices": [2, 0]}, "ordered by frame"),
        ({"class_ids": [0]}, "share one row count"),
        # The lifecycle refuses a source that does not identify itself.
        ({"producer": _producer(ledger_record_sha256="not-a-digest")}, "ledger_record_sha256"),
        # The producer read another recording than the store is for.
        ({"producer": _producer(recording_id="recording-b")}, "but the training store is for"),
        ({"producer": _producer(recording_id="")}, "producer.recording_id"),
        # One declared class: every row carries it.
        ({"class_ids": [0, 1]}, "the one class index the producer declares"),
        ({"producer": {k: v for k, v in _producer().items() if k != "class_id"}},
         "must declare the one class index"),
        ({"producer": _producer(class_id=True)}, "must declare the one class index"),
    ],
)
def test_a_malformed_output_is_refused_and_leaves_nothing(
    tmp_path: Path, changes: dict, message: str
) -> None:
    store = _store(tmp_path)

    with pytest.raises(ValueError, match=message):
        _write(store, **changes)

    assert not (store / "detection_artifact_runs" / ARTIFACT / "zarr.json").exists()
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert "detect_runs" not in root


# --- refusals at the binder --------------------------------------------------------


def _tamper_producer(store: Path) -> None:
    artifact = _artifact(store, "r+")
    evidence = dict(artifact.attrs[EVIDENCE_ATTR])
    evidence["producer"] = {**evidence["producer"], "ledger_run": "another_ledger"}
    artifact.attrs[EVIDENCE_ATTR] = evidence


def _change_the_stores_mapping(store: Path) -> None:
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    root["raw_video/original_frame_indices"][:] = [0, 5, 11]


def _alter_a_box(store: Path) -> None:
    _artifact(store, "r+")["bbox_norm_coords"][0] = [0.4, 0.4, 0.1, 0.1]


def _declare_another_family(store: Path) -> None:
    _artifact(store, "r+").attrs["producer_kind"] = "external_box_table"


def _mark_unfinished(store: Path) -> None:
    _artifact(store, "r+").attrs["palette_run_completion_status"] = "running"


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_tamper_producer, "source evidence digest does not match"),
        (_change_the_stores_mapping, "differ from raw_video/original_frame_indices|another frame mapping"),
        (_alter_a_box, "changed after sealing"),
        (_declare_another_family, "producer declaration is inconsistent"),
        (_mark_unfinished, "not complete"),
    ],
)
def test_the_binder_refuses_a_tampered_stale_or_unfinished_output(
    tmp_path: Path, scratch_outside_tmp: Path, damage, message: str
) -> None:
    store = _store(tmp_path)
    _write(store)
    damage(store)

    with pytest.raises(ValueError, match=message):
        _bind(store, scratch_outside_tmp)

    assert not (store / "detect_runs" / DETECT_RUN).exists()


def test_an_output_made_for_one_recording_does_not_bind_in_another_recordings_store(
    tmp_path: Path, scratch_outside_tmp: Path
) -> None:
    """Instance keys are minted under the store's recording: this must never bind."""

    store = _store(tmp_path)
    _write(store)
    other = _other_store(tmp_path, recording_id="recording-b")
    _move_output(store, other)

    with pytest.raises(ValueError, match="made for another recording"):
        build_and_publish_sampled_training_detection(
            archive=other, artifact_run_id=ARTIFACT,
            scratch_root=scratch_outside_tmp, run_id=DETECT_RUN,
        )

    assert not (other / "detect_runs").exists()
    # The same bytes still bind in the store they were made for.
    _bind(store, scratch_outside_tmp)


def test_an_output_made_for_another_camera_size_does_not_bind(
    tmp_path: Path, scratch_outside_tmp: Path
) -> None:
    store = _store(tmp_path)
    _write(store)
    other = _other_store(tmp_path, hw=(180, 240))
    _move_output(store, other)

    with pytest.raises(ValueError, match="another frame axis or camera extent"):
        build_and_publish_sampled_training_detection(
            archive=other, artifact_run_id=ARTIFACT,
            scratch_root=scratch_outside_tmp, run_id=DETECT_RUN,
        )

    assert not (other / "detect_runs").exists()


def test_the_schema_label_and_the_registered_family_must_agree(
    tmp_path: Path, monkeypatch, scratch_outside_tmp: Path
) -> None:
    # A model-family output relabelled as the new schema.
    target = fixtures._target_with_artifact(tmp_path, monkeypatch, "artifact-model")
    model_output = zarr.open_group(
        str(target / "detection_artifact_runs" / "artifact-model"), mode="r+",
        use_consolidated=False,
    )
    model_output.attrs["schema_id"] = TRAINING_DETECTION_PRODUCER_ARTIFACT_SCHEMA_ID
    with pytest.raises(ValueError, match="not a registered training-store producer"):
        build_and_publish_sampled_training_detection(
            archive=target, artifact_run_id="artifact-model",
            scratch_root=scratch_outside_tmp, run_id="detect-model",
        )

    # A realtime-detector output relabelled as a model-made one.
    (tmp_path / "live").mkdir()
    store = _store(tmp_path / "live")
    _write(store)
    _artifact(store, "r+").attrs["schema_id"] = "palette.training_detection_artifact.v1"
    with pytest.raises(ValueError, match="must be the registered model family's"):
        _bind(store, scratch_outside_tmp)
    assert not (store / "detect_runs").exists()


def test_a_bound_run_stops_validating_when_its_output_is_changed_afterwards(
    tmp_path: Path, scratch_outside_tmp: Path
) -> None:
    store = _store(tmp_path)
    _write(store)
    _bind(store, scratch_outside_tmp)
    _tamper_producer(store)

    report = validate_sampled_training_detection_run(
        store / "detect_runs" / DETECT_RUN, archive=store
    )

    assert report["valid"] is False
    assert any("digest does not match" in error for error in report["errors"])


# --- the model family is untouched -------------------------------------------------


def test_a_model_made_output_binds_with_exactly_the_evidence_it_always_had(
    tmp_path: Path, monkeypatch, scratch_outside_tmp: Path
) -> None:
    target = fixtures._target_with_artifact(tmp_path, monkeypatch, "artifact-model")
    build_and_publish_sampled_training_detection(
        archive=target, artifact_run_id="artifact-model",
        scratch_root=scratch_outside_tmp, run_id="detect-model",
    )

    run = zarr.open_group(
        str(target / "detect_runs" / "detect-model"), mode="r", use_consolidated=False
    )
    source = run.attrs[SAMPLED_TRAINING_DETECTION_RUN_MANIFEST_ATTR]["payload"]["source_artifact"]
    # Bound runs embed this record and are re-validated against it by equality,
    # so its fields must never gain or lose a key for model-made outputs.
    assert list(source) == [
        "artifact_path",
        "artifact_payload_inventory_seal_sha256",
        "artifact_payload_inventory",
        "artifact_frame_source_lineage_sha256",
        "frame_source_binding",
        "model_registry_run_id",
        "model_registry_set_id",
        "model_path",
    ]
    artifact = zarr.open_group(
        str(target / "detection_artifact_runs" / "artifact-model"), mode="r",
        use_consolidated=False,
    )
    assert artifact.attrs["schema_id"] == "palette.training_detection_artifact.v1"
    assert artifact.attrs["unbound_numeric_manifest_id"] == (
        "training_detection_with_source_mapping.v1"
    )


def test_the_shared_array_digest_is_the_one_the_model_writer_always_used() -> None:
    values = np.asarray([0, 5, 10], dtype=np.int32)
    assert prediction._array_payload_sha256 is array_payload_sha256
    # palette.ndarray_payload.v1: tag, dtype string, shape as <i8, C-order bytes.
    import hashlib

    expected = hashlib.sha256(
        b"palette.ndarray_payload.v1\x00" + b"<i4" + b"\x00"
        + np.asarray([3], dtype="<i8").tobytes() + values.tobytes()
    ).hexdigest()
    assert array_payload_sha256(values) == expected
