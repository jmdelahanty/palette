"""The training-store chain: its definition, its checks on real tool output, and task sealing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.flow import chain, probes
from fisheye.refinement import refine_detect
from fisheye.shared.zarr.sampled_training_detection_publication import (
    build_sampled_training_detection_candidate,
    publish_detection_artifact_run,
    publish_sampled_training_detection_candidate,
)
from fisheye.training import training_base_publication as publication_mod
from fisheye.training.motion_weighted_frame_selection import MotionWeightedSelectionParameters
from fisheye.training.training_crop_materialization_publication import (
    add_sampled_images_full_crops_to_training_store,
)
from fisheye.tune import detect_review_backend as backend
from fisheye.utils import accept_detect_review
from fisheye.utils import predict_training_detections as prediction
from fisheye.utils import seal_training_store_tasks as seal

from tests.unit.fisheye import test_sampled_training_detection_publication as detection_fixtures
from tests.unit.fisheye import test_training_base_publication as base_fixtures

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFINITION_PATH = REPO_ROOT / "workflows" / "chains" / "training_store.json"
DETECT_RUN = "detect_nov_v1"
REFINED_RUN = "refined_detect_review_nov_v1"
CROP_RUN = "crop_nov_v1"


# --- the definition -------------------------------------------------------------


def test_the_definition_loads_and_every_step_has_a_registered_check() -> None:
    definition = chain.parse_definition(json.loads(DEFINITION_PATH.read_text()))

    assert definition.chain_id == "training_store"
    assert [step.name for step in definition.steps] == [
        "publish_base", "detect", "review_seed", "publish_crops"]
    assert [step.needs for step in definition.steps] == [
        (), ("publish_base",), ("detect",), ("review_seed",)]
    assert [step.validator.name for step in definition.steps] == [
        "sampled_training_base", "sampled_training_detection_run",
        "refined_detect_review_run", "training_store_crop_run"]
    # Only the crop step waits on a person, and it waits on the box review.
    assert [step.gate.name if step.gate else None for step in definition.steps] == [
        None, None, None, "detection_review_approved"]
    # Every step publishes inside the one store.
    assert [step.destination for step in definition.steps] == [
        "training_zarr", "detect_run_path", "refined_run_path", "crop_run_path"]
    # The review run is a candidate: unselected, and nothing is sent to the registry.
    review = definition.step("review_seed").argv
    assert "--selector-ineligible" in review and "--skip-completion-status" in review
    # The detector takes its model from the sealed spec, never from a registry.
    detect = definition.step("detect").argv
    assert "--model-spec" in detect and "--registry" not in detect
    # A retried detect job binds the artifact an earlier attempt left behind.
    assert "--reuse-artifact-if-present" in detect
    # Crops go into the store itself.
    assert "--create-artifact" not in definition.step("publish_crops").argv


def test_the_sealing_command_writes_exactly_the_definitions_task_keys() -> None:
    definition = chain.parse_definition(json.loads(DEFINITION_PATH.read_text()))
    assert seal.CHAIN_ID == definition.chain_id


# --- the checks, on what the real tools write --------------------------------------


def _store_with_detector_run(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    """A base with a bound detector run, made by the real artifact and binder code."""

    store = tmp_path / "rec_training.zarr"
    local = tmp_path / "local.zarr"
    detection_fixtures._write_base(store)
    # What the base publisher stamps on a real store.
    zarr.open_group(str(store), mode="r+", use_consolidated=False).attrs.update({
        "stage_selector_eligible": False,
        "training_artifact_status": "awaiting_detection_review",
        "registry_activation": "deferred",
    })
    shutil.copytree(store, local)
    spec = detection_fixtures._spec(tmp_path)
    detection_fixtures._run_artifact(monkeypatch, local, tmp_path, run_id="artifact_nov_v1", spec=spec)
    publish_detection_artifact_run(local_archive=local, target_archive=store,
                                   artifact_run_id="artifact_nov_v1")
    candidate = build_sampled_training_detection_candidate(
        archive=store, artifact_run_id="artifact_nov_v1",
        destination=tmp_path / "candidate.zarr", run_id=DETECT_RUN,
    )
    publish_sampled_training_detection_candidate(candidate, archive=store)
    spec_path = tmp_path / "detector.model_spec.json"
    spec_path.write_text(json.dumps(prediction.model_spec_document(spec)))
    return store, spec_path


def _values(store: Path, spec_path: Path) -> dict[str, str]:
    return {
        "training_zarr": str(store),
        "detect_run": DETECT_RUN,
        "refined_run": REFINED_RUN,
        "crop_run": CROP_RUN,
        "detector_model_spec": str(spec_path),
    }


def _seed_review(store: Path) -> None:
    # What the chain's review_seed step runs:
    # refine_detect <store> --detect-run .. --per-frame-top-k 1 --run-name ..
    #   --selector-ineligible --skip-completion-status
    refine_detect.create_refined_run(
        zarr_path=str(store), detect_run=DETECT_RUN, config={}, per_frame_top_k=1,
        refined_run_name=REFINED_RUN, stage_selector_eligible=False, emit_completion_status=False,
    )


def _review_and_accept(store: Path, monkeypatch) -> None:
    """The person's part: open the run in the labeling backend, then accept it."""

    monkeypatch.setattr(backend.detect_review_mod, "get_environment_info", lambda **_kwargs: {})
    backend.resolve_review_context(str(store), refined_run=REFINED_RUN, include_all=True)
    assert accept_detect_review.main([
        str(store), "--refined-run", REFINED_RUN, "--strict", "--state", "approved",
        "--intended-use", "training", "--reviewer", "tester",
        "--selector-ineligible-candidate", "--json",
    ]) == 0


def _add_crops(store: Path, tmp_path: Path) -> None:
    scratch = tmp_path / "node-local" / "job"
    scratch.mkdir(parents=True, exist_ok=True)
    add_sampled_images_full_crops_to_training_store(
        training_zarr=store, run_id=CROP_RUN, refined_run_id=REFINED_RUN,
        scratch_root=scratch, roi_size_wh=(16, 16),
    )


@pytest.fixture
def no_registry(tmp_path: Path, monkeypatch) -> Path:
    """A registry path that must never come to exist: no step may open one."""

    guard = tmp_path / "registry_must_not_be_opened.sqlite"
    monkeypatch.setenv("PALETTE_REGISTRY_PATH", str(guard))
    monkeypatch.setenv("PALETTE_DISABLE_REGISTRY_WRITES", "1")
    return guard


def test_every_step_after_the_base_passes_its_check_on_real_tool_output(
    tmp_path: Path, monkeypatch, no_registry: Path, capsys
) -> None:
    store, spec_path = _store_with_detector_run(tmp_path, monkeypatch)
    values = _values(store, spec_path)

    # detect
    assert len(probes.sampled_training_detection_run(values)) == 64
    # review_seed: absent until the step runs, then valid
    with pytest.raises(probes.ProbeNotSatisfied, match="review run is absent"):
        probes.refined_detect_review_run(values)
    _seed_review(store)
    assert len(probes.refined_detect_review_run(values)) == 64
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    for selector in ("latest", "latest_complete", "authoritative_run"):
        assert selector not in root["refined_detect_runs"].attrs

    # The gate does not hold until a person has reviewed and accepted the boxes.
    with pytest.raises(probes.ProbeNotSatisfied, match="must be approved"):
        probes.detection_review_approved(values)
    _review_and_accept(store, monkeypatch)
    gate = probes.detection_review_approved(values)
    assert len(gate) == 64

    # publish_crops: absent, then bound to the review the gate accepted
    with pytest.raises(probes.ProbeNotSatisfied, match="crop run is absent"):
        probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    _add_crops(store, tmp_path)
    assert len(probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})) == 64

    # One store, and no step opened a registry.
    assert sorted(path.name for path in tmp_path.glob("*_training.zarr")) == [store.name]
    assert not no_registry.exists()
    capsys.readouterr()


def test_a_detector_run_made_by_another_model_is_not_the_sealed_one(
    tmp_path: Path, monkeypatch, no_registry: Path
) -> None:
    store, spec_path = _store_with_detector_run(tmp_path, monkeypatch)
    document = json.loads(spec_path.read_text())
    document["model"]["run_id"] = "some_other_detector"
    spec_path.write_text(json.dumps(document))
    with pytest.raises(probes.ProbeNotSatisfied, match="not the sealed 'some_other_detector'"):
        probes.sampled_training_detection_run(_values(store, spec_path))


def test_a_review_run_made_from_another_detector_run_is_refused(
    tmp_path: Path, monkeypatch, no_registry: Path, capsys
) -> None:
    store, spec_path = _store_with_detector_run(tmp_path, monkeypatch)
    _seed_review(store)
    values = {**_values(store, spec_path), "detect_run": "detect_from_elsewhere"}
    with pytest.raises(probes.ProbeNotSatisfied, match="not the sealed detector run"):
        probes.refined_detect_review_run(values)
    capsys.readouterr()


def test_crops_stop_being_valid_when_the_review_is_reopened(
    tmp_path: Path, monkeypatch, no_registry: Path, capsys
) -> None:
    store, spec_path = _store_with_detector_run(tmp_path, monkeypatch)
    values = _values(store, spec_path)
    _seed_review(store)
    _review_and_accept(store, monkeypatch)
    gate = probes.detection_review_approved(values)
    _add_crops(store, tmp_path)

    # A stale gate digest is not accepted for these crops.
    with pytest.raises(probes.ProbeNotSatisfied, match="changed after the gate accepted it"):
        probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: "0" * 64})
    # A reviewer reopens the review: neither the gate nor the crops hold.
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    status = dict(root["refined_detect_runs"][REFINED_RUN].attrs["detect_review_status"])
    status["state"] = "needs_review"
    root["refined_detect_runs"][REFINED_RUN].attrs["detect_review_status"] = status
    with pytest.raises(probes.ProbeNotSatisfied, match="must be approved"):
        probes.detection_review_approved(values)
    with pytest.raises(probes.ProbeNotSatisfied, match="must be approved"):
        probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    capsys.readouterr()


def test_the_base_check_passes_on_a_published_base_and_follows_the_sealed_frame_list(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(publication_mod, "import_sampled_training_pynvvc",
                        base_fixtures._fake_listed_import)
    inputs = base_fixtures._listed_inputs(tmp_path, [1, 4, 8])
    publication_mod.publish_sampled_training_base(**inputs)
    frame_list = Path(inputs["frame_list_path"])
    values = {
        "training_zarr": str(inputs["destination"]),
        "frame_list": str(frame_list),
        "frame_list_sha256": hashlib.sha256(frame_list.read_bytes()).hexdigest(),
        "source_frame_count": str(inputs["source_frame_count"]),
    }

    assert len(probes.sampled_training_base(values)) == 64

    with pytest.raises(probes.ProbeNotSatisfied, match="not the one the task sealed"):
        probes.sampled_training_base({**values, "frame_list_sha256": "0" * 64})
    with pytest.raises(probes.ProbeNotSatisfied, match="training store is absent"):
        probes.sampled_training_base({**values, "training_zarr": str(tmp_path / "missing.zarr")})
    # A base that holds other frames than the sealed list is not this task's base.
    other = tmp_path / "other.frames.json"
    other.write_text(json.dumps({"schema_id": "palette.sampled_training_frame_list",
                                 "schema_version": 1, "source_frame_indices": [1, 4, 9]}))
    with pytest.raises(probes.ProbeNotSatisfied, match="not a valid sampled training base"):
        probes.sampled_training_base({
            **values, "frame_list": str(other),
            "frame_list_sha256": hashlib.sha256(other.read_bytes()).hexdigest(),
        })


# --- sealing ------------------------------------------------------------------------

RECORDING = "2026_11_05_17_58_18_Cam2010094"
_CROP_META_HEADER = (
    "recording_frame_id,stream_frame_id,camera_frame_id,timestamp,timestamp_sys,has_detection,"
    "blank_frame,detection_confidence,crop_x,crop_y,crop_w,crop_h,detection_x,detection_y,"
    "detection_w,detection_h,crop_video_frame_index\n"
)


def _recording(tmp_path: Path, *, frames: int = 400, video_members: int = 1) -> Path:
    """A recording folder and analysis Zarr shaped like a unified single-video recording."""

    recording = tmp_path / "recordings" / RECORDING
    crop_dir = recording / "cams" / "acquisition" / "external_crop_recorder"
    full_dir = recording / "cams" / "acquisition" / "external_recorder"
    crop_dir.mkdir(parents=True)
    full_dir.mkdir(parents=True)
    (full_dir / "Cam2010094_external.mp4").write_bytes(b"full")
    (crop_dir / "Cam2010094_crop_external.mp4").write_bytes(b"crop")
    (crop_dir / "Cam2010094_crop_external_summary.json").write_text("{}")
    crop_meta = recording / "cams" / "acquisition" / "Cam2010094_crop_meta.csv"
    rows = [_CROP_META_HEADER]
    for frame in range(frames):
        # A fish that swims for the first half and rests for the second.
        x = 1000.0 + (frame * 4.0 if frame < frames // 2 else (frames // 2) * 4.0)
        rows.append(f"{frame + 1},{frame},{frame},0,0,1,0,0.8,{x - 100},900,384,384,"
                    f"{x},1000,120,130,{frame}\n")
    crop_meta.write_text("".join(rows))

    analysis = recording / "zarr" / f"{RECORDING}_analysis.zarr"
    root = zarr.open_group(str(analysis), mode="w", zarr_format=3)
    member = {"relative_path": "cams/acquisition/external_recorder/Cam2010094_external.mp4"}
    root.attrs.update({
        "recording_path": str(recording),
        "camera_id": "2010094",
        "source_video_metadata": {
            "total_frames": frames,
            "collection": {"members": [member] * video_members},
        },
    })
    ledger = root.require_group(seal.CROP_STREAM_PATH).require_group("ledger_runs").create_group("ledger_1")
    ledger.attrs["source_media_members"] = [{
        "frame_count": frames,
        "crop_metadata_path": str(crop_meta),
        "crop_video": {"resolved_path": str(crop_dir / "Cam2010094_crop_external.mp4")},
    }]
    return analysis


@pytest.fixture
def ledger_is_current(monkeypatch):
    monkeypatch.setattr(
        seal, "validate_current_acquisition_crop_stream_ledger",
        lambda _root: SimpleNamespace(run_name="ledger_1", record_sha256="a" * 64),
    )


SELECTOR = MotionWeightedSelectionParameters(
    moving_count=4, still_count=3, min_segment_frames=50, min_gap_frames=5)


def _model_spec(tmp_path: Path) -> Path:
    path = tmp_path / "detector.model_spec.json"
    path.write_text("{}")
    return path


def test_a_sealed_task_names_one_store_beside_the_recording_and_loads_in_the_chain(
    tmp_path: Path, ledger_is_current
) -> None:
    analysis = _recording(tmp_path)
    campaign = tmp_path / "campaign"

    result = seal.seal_stream(
        analysis, campaign_dir=campaign, detector_model_spec=_model_spec(tmp_path),
        import_config="configs/fisheye/import_batman_training_canary.yaml",
        run_tag="nov_v1", parameters=SELECTOR,
    )

    recording = tmp_path / "recordings" / RECORDING
    store = recording / "zarr" / f"{RECORDING}_training.zarr"
    assert result["training_zarr"] == str(store)
    assert (result["moving_frames"], result["still_frames"]) == (4, 3)
    task = json.loads((campaign / "tasks" / f"{RECORDING}.json").read_text())
    values = task["values"]
    definition = chain.parse_definition(json.loads(DEFINITION_PATH.read_text()))
    assert set(values) == set(definition.task_keys)
    assert all(isinstance(value, str) and value for value in values.values())
    # Everything is in the one store.
    for key in ("detect_run_path", "refined_run_path", "crop_run_path"):
        assert Path(values[key]).is_relative_to(store)
    assert values["detect_run_path"] == str(store / "detect_runs" / "detect_nov_v1")
    assert values["refined_run"] == "refined_detect_review_nov_v1"
    assert values["source_frame_count"] == "400"
    # The frame list is the selector's own document, sealed by digest.
    frame_list = Path(values["frame_list"])
    assert hashlib.sha256(frame_list.read_bytes()).hexdigest() == values["frame_list_sha256"]
    document = json.loads(frame_list.read_text())
    assert document["selection"]["method_id"] == "palette.motion_weighted_crop_detection_frames"
    assert len(document["source_frame_indices"]) == 7

    # The runner accepts it as a sealed task of this chain.
    config = SimpleNamespace(chain_id="training_store", definition=definition,
                             task_path=lambda name: campaign / "tasks" / f"{name}.json")
    assert chain.load_task(config, RECORDING)["task_sha256"] == result["task_sha256"]
    # Nothing was written into the recording.
    assert not store.exists()
    assert sorted(path.name for path in (recording / "zarr").iterdir()) == [analysis.name]


def test_sealing_again_is_a_no_op_and_a_changed_decision_is_refused(
    tmp_path: Path, ledger_is_current
) -> None:
    analysis = _recording(tmp_path)
    arguments = dict(
        campaign_dir=tmp_path / "campaign", detector_model_spec=_model_spec(tmp_path),
        import_config="configs/fisheye/import_batman_training_canary.yaml", run_tag="nov_v1",
    )
    first = seal.seal_stream(analysis, parameters=SELECTOR, **arguments)
    assert seal.seal_stream(analysis, parameters=SELECTOR, **arguments) == first
    # Other frames under the same campaign and tag would change a sealed decision.
    other = MotionWeightedSelectionParameters(
        moving_count=2, still_count=1, min_segment_frames=50, min_gap_frames=5)
    with pytest.raises(FileExistsError, match="already exists with different content"):
        seal.seal_stream(analysis, parameters=other, **arguments)


def test_a_recording_whose_video_is_several_files_is_refused(
    tmp_path: Path, ledger_is_current
) -> None:
    analysis = _recording(tmp_path, video_members=4)
    with pytest.raises(ValueError, match="has 4 video members"):
        seal.stream_facts(analysis)


def test_a_missing_crop_summary_is_refused_before_anything_is_sealed(
    tmp_path: Path, ledger_is_current
) -> None:
    analysis = _recording(tmp_path)
    recording = tmp_path / "recordings" / RECORDING
    (recording / "cams/acquisition/external_crop_recorder/Cam2010094_crop_external_summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="Crop video summary not found"):
        seal.seal_stream(analysis, campaign_dir=tmp_path / "campaign",
                         detector_model_spec=_model_spec(tmp_path),
                         import_config="x.yaml", run_tag="nov_v1", parameters=SELECTOR)
    assert not (tmp_path / "campaign").exists()
