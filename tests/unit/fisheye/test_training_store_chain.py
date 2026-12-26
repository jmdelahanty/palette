"""The training-store chain: its definition, its checks on real tool output, and task sealing."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
import zarr

from fisheye.flow import chain, probes
from fisheye.refinement import refine_detect
from fisheye.shared.sampled_training_frame_list import read_sampled_training_frame_list_document
from fisheye.shared.zarr.sampled_training_detection_publication import (
    build_sampled_training_detection_candidate,
    publish_detection_artifact_run,
    publish_sampled_training_detection_candidate,
)
from fisheye.shared.zarr import training_dataset_composition as composition
from fisheye.shared.zarr_helpers import archive_publication_lock_held_by_current_thread
from fisheye.training import training_base_publication as publication_mod
from fisheye.training import training_crop_materialization_publication as crop_publication
from fisheye.training.motion_weighted_frame_selection import MotionWeightedSelectionParameters
from fisheye.training.training_crop_materialization_publication import (
    add_sampled_images_full_crops_to_training_store,
)
from fisheye.tune import detect_review_backend as backend
from fisheye.utils import accept_detect_review
from fisheye.utils import predict_training_detections as prediction
from fisheye.utils import run_sampled_training_detection_canary as canary
from fisheye.utils import seal_training_store_tasks as seal

from tests.unit.fisheye import test_sampled_training_detection_publication as detection_fixtures
from tests.unit.fisheye import test_training_base_publication as base_fixtures

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFINITION_PATH = REPO_ROOT / "workflows" / "chains" / "training_store.json"
DETECT_RUN = "detect_nov_v1"
REFINED_RUN = "refined_detect_review_nov_v1"
CROP_RUN = "crop_nov_v1"


_NODE_SCRATCH: Path | None = None


@pytest.fixture(autouse=True)
def _node_scratch_outside_tmp(monkeypatch):
    """Give the steps a scratch folder that is not below /tmp, like a cluster node.

    pytest's temp folders are below /tmp, which hides any rule that accepts
    only /tmp; the first real run of the detect step failed on exactly that.
    """

    made: Path | None = None
    try:
        made = Path(tempfile.mkdtemp(prefix="palette-chain-test-", dir="/var/tmp"))
    except OSError:
        pass
    monkeypatch.setattr(sys.modules[__name__], "_NODE_SCRATCH", made)
    yield
    if made is not None:
        shutil.rmtree(made, ignore_errors=True)


def _scratch(name: str) -> Path:
    if _NODE_SCRATCH is None:
        # Never fall back to a folder below /tmp: that is the blind spot.
        pytest.skip("no writable local folder outside /tmp to stand in for node scratch")
    assert not _NODE_SCRATCH.resolve().is_relative_to(Path("/tmp").resolve())
    path = _NODE_SCRATCH / name
    path.mkdir(parents=True, exist_ok=True)
    return path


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
    # Its parameters come from the sealed task, not from a default path.
    assert review[review.index("--config") + 1] == "{task.refine_config}"
    assert (REPO_ROOT / seal.DEFAULT_REFINE_CONFIG).is_file()
    # The detector takes its model from the sealed spec, never from a registry.
    detect = definition.step("detect").argv
    assert "--model-spec" in detect and "--registry" not in detect
    # A retried detect job binds the artifact an earlier attempt left behind.
    assert "--reuse-artifact-if-present" in detect
    # Crops go into the store itself.
    assert "--create-artifact" not in definition.step("publish_crops").argv


def test_the_sealing_command_seals_for_this_chain() -> None:
    definition = chain.parse_definition(json.loads(DEFINITION_PATH.read_text()))
    assert seal.CHAIN_ID == definition.chain_id


def test_every_option_a_step_passes_exists_on_the_real_command() -> None:
    definition = chain.parse_definition(json.loads(DEFINITION_PATH.read_text()))
    for step in definition.steps:
        assert step.argv[0] == "-m"
        shown = subprocess.run(
            [sys.executable, "-m", step.argv[1], "--help"],
            capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        ).stdout
        options = [word for word in step.argv[2:] if word.startswith("--")]
        assert options, step.name
        assert [word for word in options if word not in shown] == [], step.name


# --- the checks, on what the real tools write --------------------------------------


def _store_with_artifact(tmp_path: Path, monkeypatch) -> tuple[Path, prediction.ModelInputSpec]:
    """A base holding a published detector artifact that is not yet bound."""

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
    return store, spec


def _store_with_detector_run(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    """A base with a bound detector run, made by the real artifact and binder code."""

    store, spec = _store_with_artifact(tmp_path, monkeypatch)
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
    #   --config configs/fisheye/training_review_seed_refine.yaml
    config = yaml.safe_load((REPO_ROOT / seal.DEFAULT_REFINE_CONFIG).read_text())
    refine_detect.create_refined_run(
        zarr_path=str(store), detect_run=DETECT_RUN, config=config, per_frame_top_k=1,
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


# What accept_detect_review wrote in a training candidate's status before box
# bindings existed (origin/main at e2fe70c7f): nothing about a binding.
CANDIDATE_STATUS_KEYS_BEFORE_BOX_BINDINGS = {
    "state", "method", "intended_use", "timestamp_utc", "timestamp", "resolved_group",
    "preference_chain", "reviewer", "authority_scope",
    "selector_ineligible_candidate_receipt", "authoritative_approval",
}


@contextmanager
def accepting_as_before_box_bindings():
    """Inside this, accept_detect_review accepts as it did before box bindings existed.

    That code wrote the same status without ``box_binding_schema_version``
    and wrote no ``detect_review_box_binding``. Nothing else of an acceptance
    differs, so a store accepted inside this context is a store as every
    store accepted before 2026-12-24 is.
    """

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(accept_detect_review, "acceptance_binds_boxes", lambda *_a, **_k: False)
        patch.setattr(accept_detect_review, "write_box_binding_at_acceptance", lambda *_a, **_k: None)
        yield


def _add_crops(store: Path, tmp_path: Path) -> None:
    scratch = _scratch("job")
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

    # The run folders are where the sealed task says each step's destination is.
    for parent, run in (("detect_runs", DETECT_RUN), ("refined_detect_runs", REFINED_RUN),
                        ("crop_runs", CROP_RUN)):
        assert (store / parent / run / "zarr.json").is_file()
    # One store, and no step opened a registry.
    assert sorted(path.name for path in tmp_path.glob("*_training.zarr")) == [store.name]
    assert not no_registry.exists()
    capsys.readouterr()


class _BoxesInTheOtherOrder(detection_fixtures._Boxes):
    """The fake detector's two boxes on one frame, listed the other way round."""

    def __init__(self, index: int) -> None:
        super().__init__(index)
        if len(self) == 2:
            self.xyxy = detection_fixtures._Tensor(self.xyxy.values[::-1].copy())
            self.conf = detection_fixtures._Tensor(self.conf.values[::-1].copy())


def _raw_rows_are_in_key_order(store: Path) -> bool:
    table = zarr.open_group(str(store), mode="r", use_consolidated=False)[
        f"detect_runs/{DETECT_RUN}/instances"]
    frames = np.asarray(table["frame_indices"][:])
    keys = np.asarray(table["instance_key"][:])
    assert np.unique(frames).size < frames.size  # one frame holds two boxes
    return bool(np.array_equal(np.lexsort((keys, frames)), np.arange(frames.size)))


@pytest.mark.parametrize("other_order", [False, True])
def test_two_detector_boxes_on_one_frame_pass_the_crop_gate_in_either_row_order(
    tmp_path: Path, monkeypatch, no_registry: Path, capsys, other_order: bool
) -> None:
    # The detector publisher keeps the detector's order inside a frame and mints
    # keys from content, so the two rows are in key order only by chance.
    if other_order:
        monkeypatch.setattr(detection_fixtures, "_Boxes", _BoxesInTheOtherOrder)
    store, spec_path = _store_with_detector_run(tmp_path, monkeypatch)
    assert _raw_rows_are_in_key_order(store) is (not other_order)
    values = _values(store, spec_path)
    _seed_review(store)
    _review_and_accept(store, monkeypatch)

    gate = probes.detection_review_approved(values)
    _add_crops(store, tmp_path)
    assert len(probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})) == 64
    capsys.readouterr()


def _table(frames: list[int], keys: list[int]) -> zarr.Group:
    run = zarr.open_group(zarr.storage.MemoryStore(), mode="w", zarr_format=3)
    count = len(frames)
    run["frame_indices"] = np.asarray(frames, dtype=np.int32)
    run["instance_key"] = np.asarray(keys, dtype=np.uint64)
    run["bbox_norm_coords"] = np.tile(np.asarray([[0.5, 0.5, 0.1, 0.1]], dtype=np.float32), (count, 1))
    return run


def test_only_the_raw_detector_table_may_have_its_keys_out_of_order_within_a_frame() -> None:
    read = composition._read_detection_table
    two_on_frame_one = _table([0, 1, 1, 2], [5, 9, 3, 7])

    # The reviewed table keeps the full rule.
    with pytest.raises(composition.TrainingDatasetCompositionError,
                       match="refined-detect rows must be sorted by frame_indices then instance_key"):
        read(two_on_frame_one, family="refined-detect", frame_count=3)
    # The raw table is read in the order the detector publisher wrote it.
    frames, _boxes, keys, _dtype, _digest = read(
        two_on_frame_one, family="detect", frame_count=3, require_key_order=False)
    assert (frames.tolist(), keys.tolist()) == ([0, 1, 1, 2], [5, 9, 3, 7])
    # It must still be in frame order, with no key twice.
    with pytest.raises(composition.TrainingDatasetCompositionError,
                       match="detect rows must be sorted by frame_indices"):
        read(_table([0, 2, 1], [5, 9, 3]), family="detect", frame_count=3, require_key_order=False)
    with pytest.raises(composition.TrainingDatasetCompositionError, match="must be unique"):
        read(_table([0, 1, 1], [5, 9, 9]), family="detect", frame_count=3, require_key_order=False)


def _retry_detect(store: Path, spec: prediction.ModelInputSpec, tmp_path: Path) -> dict:
    """A second attempt of the detect step, with the real binder."""

    scratch = _scratch("retry")
    return canary.run_sampled_training_detection_canary(
        archive=store, scratch_root=scratch, registry_path=None, model_spec=spec,
        model_run_id=None, model_path=None, model_set_id=None, artifact_kind="training",
        artifact_run_id="artifact_nov_v1", detect_run_id=DETECT_RUN, batch_size=2,
        conf=0.4, iou=0.45, max_det=20, cpu=True, copy_backend="python",
        reuse_artifact_if_present=True,
    )


def test_a_retried_detect_step_binds_the_artifact_the_first_attempt_published(
    tmp_path: Path, monkeypatch, no_registry: Path
) -> None:
    store, spec = _store_with_artifact(tmp_path, monkeypatch)
    spec_path = tmp_path / "detector.model_spec.json"
    spec_path.write_text(json.dumps(prediction.model_spec_document(spec)))
    monkeypatch.setattr(canary, "run_training_zarr_prediction", lambda **_k: pytest.fail(
        "the retry ran inference although the artifact was already published"))

    result = _retry_detect(store, spec, tmp_path)

    assert result["artifact_publication"]["status"] == "reused_existing_immutable_artifact"
    assert len(probes.sampled_training_detection_run(_values(store, spec_path))) == 64
    assert not no_registry.exists()


def _mark_unfinished(root: zarr.Group) -> None:
    root["detection_artifact_runs/artifact_nov_v1"].attrs["palette_run_completion_status"] = "running"


def _alter_detections(root: zarr.Group) -> None:
    root["detection_artifact_runs/artifact_nov_v1/scores"][:] = 0.123


def _change_the_stores_frames(root: zarr.Group) -> None:
    root["raw_video/original_frame_indices"][:] = [0, 5, 11]


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        # An attempt that died before the artifact was marked complete.
        (_mark_unfinished, "not complete"),
        # Detections changed after the artifact was sealed.
        (_alter_detections, "changed after sealing"),
        # The artifact was made from other frames than the store now holds.
        (_change_the_stores_frames, "differ from raw_video/original_frame_indices"),
    ],
)
def test_a_retry_refuses_an_artifact_that_is_unfinished_altered_or_from_other_frames(
    tmp_path: Path, monkeypatch, no_registry: Path, damage, message: str
) -> None:
    store, spec = _store_with_artifact(tmp_path, monkeypatch)
    damage(zarr.open_group(str(store), mode="r+", use_consolidated=False))

    with pytest.raises((ValueError, RuntimeError), match=message):
        _retry_detect(store, spec, tmp_path)

    assert not (store / "detect_runs" / DETECT_RUN).exists()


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


def test_the_stores_root_record_is_written_only_while_holding_the_store_lock(
    tmp_path: Path, monkeypatch, no_registry: Path, capsys
) -> None:
    """A labeling server may have the store open; every root write must be serialized."""

    store, spec_path = _store_with_detector_run(tmp_path, monkeypatch)
    _seed_review(store)
    _review_and_accept(store, monkeypatch)
    opened_for_writing: list[bool] = []
    real_open = crop_publication.open_zarr_group_direct

    def recording_open(path, mode="r", **kwargs):
        if mode != "r" and Path(path).resolve() == store.resolve():
            opened_for_writing.append(archive_publication_lock_held_by_current_thread(store))
        return real_open(path, mode=mode, **kwargs)

    monkeypatch.setattr(crop_publication, "open_zarr_group_direct", recording_open)
    _add_crops(store, tmp_path)

    assert opened_for_writing and all(opened_for_writing)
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
    # The labeling server writes without consolidating, so after this the
    # store's consolidated metadata (written with the crops) still says
    # "approved". Every check must read the live metadata, not that snapshot.
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    status = dict(root["refined_detect_runs"][REFINED_RUN].attrs["detect_review_status"])
    status["state"] = "needs_review"
    root["refined_detect_runs"][REFINED_RUN].attrs["detect_review_status"] = status
    snapshot = zarr.open_group(str(store), mode="r", use_consolidated=True)
    assert snapshot["refined_detect_runs"][REFINED_RUN].attrs["detect_review_status"]["state"] == "approved"
    live = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert live["refined_detect_runs"][REFINED_RUN].attrs["detect_review_status"]["state"] == "needs_review"
    with pytest.raises(probes.ProbeNotSatisfied, match="must be approved"):
        probes.detection_review_approved(values)
    with pytest.raises(probes.ProbeNotSatisfied, match="must be approved"):
        probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    # The crop step's own re-read of the review refuses too: no second crop run.
    scratch = _scratch("second")
    with pytest.raises(Exception, match="must be approved"):
        add_sampled_images_full_crops_to_training_store(
            training_zarr=store, run_id="crop_nov_v2", refined_run_id=REFINED_RUN,
            scratch_root=scratch, roi_size_wh=(16, 16),
        )
    assert not (store / "crop_runs" / "crop_nov_v2").exists()

    # Approved again by writing the status, without accept_detect_review: the
    # run's box binding still names the first approval, so the gate does not
    # take the new status for an approval of these boxes.
    status["state"] = "approved"
    status["notes"] = "second approval"
    root["refined_detect_runs"][REFINED_RUN].attrs["detect_review_status"] = status
    with pytest.raises(probes.ProbeNotSatisfied, match="box binding was made for another review"):
        probes.detection_review_approved(values)
    # Accepted again with the command: a new review, so new evidence.
    # The crops cut for the earlier approval are not valid for it.
    _review_and_accept(store, monkeypatch)
    second_gate = probes.detection_review_approved(values)
    assert second_gate != gate
    with pytest.raises(probes.ProbeNotSatisfied):
        probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: second_gate})
    capsys.readouterr()


# --- the acceptance receipt, as the review gate and the crop step read it -------


def _edit_review(root: zarr.Group, **changes) -> None:
    run = root["refined_detect_runs"][REFINED_RUN]
    run.attrs["detect_review_status"] = {**dict(run.attrs["detect_review_status"]), **changes}


def _edit_receipt(root: zarr.Group, **changes) -> None:
    receipt = root["refined_detect_runs"][REFINED_RUN].attrs["detect_review_status"][
        "selector_ineligible_candidate_receipt"]
    _edit_review(root, selector_ineligible_candidate_receipt={**dict(receipt), **changes})


def _drop_receipt(root: zarr.Group) -> None:
    run = root["refined_detect_runs"][REFINED_RUN]
    status = dict(run.attrs["detect_review_status"])
    del status["selector_ineligible_candidate_receipt"]
    run.attrs["detect_review_status"] = status


def _rows_without_an_instances_group(root: zarr.Group) -> None:
    # The same rows directly on the run, the layout the table reader also
    # accepts; acceptance writes a receipt only for the instances surface.
    run = root["refined_detect_runs"][REFINED_RUN]
    for name in ("frame_indices", "bbox_norm_coords", "instance_key"):
        run.create_array(name, data=np.asarray(run["instances"][name][:]))
    del run["instances"]


RECEIPT_CASES = {
    "the detector run is selected": (
        lambda root: root["detect_runs"].attrs.update(latest=DETECT_RUN),
        "conflicts with a parent selector",
    ),
    "the review run is selected": (
        lambda root: root["refined_detect_runs"].attrs.update(latest_complete=REFINED_RUN),
        "conflicts with a parent selector",
    ),
    "the store is made selectable": (
        lambda root: root.attrs.update(stage_selector_eligible=True),
        "must remain ineligible and be review-complete or complete",
    ),
    "the run is made selectable": (
        lambda root: root["refined_detect_runs"][REFINED_RUN].attrs.update(
            stage_selector_eligible=True),
        "must remain ineligible and be review-complete or complete",
    ),
    "the store is back to awaiting review": (
        lambda root: root.attrs.update(training_artifact_status="awaiting_detection_review"),
        "must remain ineligible and be review-complete or complete",
    ),
    "the approval claims an authoritative selection": (
        lambda root: _edit_review(
            root, authoritative_approval={"status": "ok", "reason_code": None, "run": REFINED_RUN}),
        "must defer authoritative selection",
    ),
    "the receipt's materialize flag is not a boolean": (
        lambda root: _edit_receipt(root, frame_decision_would_materialize="false"),
        "frame_decision_would_materialize must be boolean",
    ),
    "the receipt is gone": (_drop_receipt, "lacks its candidate receipt"),
    "the receipt is of a dry run": (
        lambda root: _edit_receipt(root, status="would_finalize"),
        "receipt is stale or malformed",
    ),
    "the receipt counts another number of boxes": (
        lambda root: _edit_receipt(root, instance_count=99),
        "receipt is stale or malformed",
    ),
    "the run has no instances group": (
        _rows_without_an_instances_group,
        "requires the refined instances surface",
    ),
}


def test_an_acceptance_that_no_longer_matches_the_store_fails_the_review_gate(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Each check of the acceptance receipt, through the gate and the crop step's validator."""

    store, spec_path = _store_with_detector_run(tmp_path, monkeypatch)
    _seed_review(store)
    _review_and_accept(store, monkeypatch)
    values = _values(store, spec_path)
    assert len(probes.detection_review_approved(values)) == 64

    for number, (case, (change, message)) in enumerate(RECEIPT_CASES.items()):
        copy = tmp_path / f"case_{number}" / store.name
        shutil.copytree(store, copy)
        change(zarr.open_group(str(copy), mode="r+", use_consolidated=False))

        with pytest.raises(composition.TrainingDatasetCompositionError, match=message):
            composition.validate_training_detection_review_base(
                copy, detect_run_id=DETECT_RUN, refined_run_id=REFINED_RUN
            )
        with pytest.raises(probes.ProbeNotSatisfied, match=message):
            probes.detection_review_approved({**values, "training_zarr": str(copy)})
        assert case  # names the case in a failure report

    # The store the copies were made from still passes.
    assert len(probes.detection_review_approved(values)) == 64
    capsys.readouterr()


# --- accepting on a store that already has crops ---------------------------------
#
# Setting a root attribute through a store opened without consolidated metadata
# makes zarr rewrite the root zarr.json without its consolidated metadata, and
# whatever reads the published crop run through consolidated metadata then
# refuses the store. An acceptance therefore writes the store's
# training_artifact_status only when the value changes.


def _root_file(store: Path) -> bytes:
    return (store / "zarr.json").read_bytes()


def _crop_binding(store: Path) -> dict:
    from fisheye.shared.zarr.training_crop_materialization import bind_training_crop_materialization

    return dict(bind_training_crop_materialization(store, run_id=CROP_RUN).binding)


def test_the_first_acceptance_marks_the_store_review_complete(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, _ = _store_with_detector_run(tmp_path, monkeypatch)
    _seed_review(store)
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert root.attrs["training_artifact_status"] == "awaiting_detection_review"
    before = _root_file(store)

    _review_and_accept(store, monkeypatch)
    capsys.readouterr()

    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert root.attrs["training_artifact_status"] == "review_complete"
    assert _root_file(store) != before


def test_accepting_again_on_a_store_that_has_crops_leaves_the_crop_run_readable(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, spec_path = _store_with_detector_run(tmp_path, monkeypatch)
    values = _values(store, spec_path)
    _seed_review(store)
    _review_and_accept(store, monkeypatch)
    _add_crops(store, tmp_path)
    root_file, binding = _root_file(store), _crop_binding(store)
    assert json.loads(root_file)["consolidated_metadata"]

    # The review is accepted again, as it is after a reopened review.
    _review_and_accept(store, monkeypatch)
    capsys.readouterr()

    # The root file, with its consolidated metadata, is byte for byte what it
    # was, and the crop run, which was not touched, still binds.
    assert _root_file(store) == root_file
    assert _crop_binding(store) == binding
    # The crops were cut for the earlier approval, and the crop probe says so,
    # instead of failing on missing consolidated metadata.
    gate = probes.detection_review_approved(values)
    with pytest.raises(probes.ProbeNotSatisfied, match="composition receipt is absent or stale"):
        probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})


def test_accepting_a_second_run_on_a_store_that_has_crops_changes_nothing_the_crops_rest_on(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, spec_path = _store_with_detector_run(tmp_path, monkeypatch)
    values = _values(store, spec_path)
    _seed_review(store)
    _review_and_accept(store, monkeypatch)
    gate = probes.detection_review_approved(values)
    _add_crops(store, tmp_path)
    # A second box run of the same store, seeded like the first.
    second = "refined_detect_review_nov_v2"
    config = yaml.safe_load((REPO_ROOT / seal.DEFAULT_REFINE_CONFIG).read_text())
    refine_detect.create_refined_run(
        zarr_path=str(store), detect_run=DETECT_RUN, config=config, per_frame_top_k=1,
        refined_run_name=second, stage_selector_eligible=False, emit_completion_status=False,
    )
    root_file, binding = _root_file(store), _crop_binding(store)
    crop_probe = probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    assert json.loads(root_file)["consolidated_metadata"]

    backend.resolve_review_context(str(store), refined_run=second, include_all=True)
    assert accept_detect_review.main([
        str(store), "--refined-run", second, "--strict", "--state", "approved",
        "--intended-use", "training", "--reviewer", "tester",
        "--selector-ineligible-candidate", "--json",
    ]) == 0
    capsys.readouterr()

    accepted = zarr.open_group(str(store), mode="r", use_consolidated=False)[
        f"refined_detect_runs/{second}"]
    assert accepted.attrs["detect_review_status"]["state"] == "approved"
    assert f"detect_frame_decision_runs/{second}" in zarr.open_group(
        str(store), mode="r", use_consolidated=False)
    # The root file, the crop run's binding, the first review's gate and the
    # crop probe's result are exactly what they were.
    assert _root_file(store) == root_file
    assert _crop_binding(store) == binding
    assert probes.detection_review_approved(values) == gate
    assert probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate}) == crop_probe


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
    assert values["refine_config"] == seal.DEFAULT_REFINE_CONFIG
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


def test_a_recording_that_already_has_a_training_store_is_refused_at_sealing(
    tmp_path: Path, ledger_is_current
) -> None:
    analysis = _recording(tmp_path)
    store = analysis.with_name(f"{RECORDING}_training.zarr")
    store.mkdir()
    arguments = dict(
        campaign_dir=tmp_path / "campaign", detector_model_spec=_model_spec(tmp_path),
        import_config="configs/fisheye/import_batman_training_canary.yaml", run_tag="nov_v1",
        parameters=SELECTOR,
    )
    with pytest.raises(FileExistsError, match="already has a training store that no task"):
        seal.seal_stream(analysis, **arguments)
    assert not (tmp_path / "campaign").exists()

    # Once this campaign's own task exists, the store it built does not block re-sealing.
    store.rmdir()
    first = seal.seal_stream(analysis, **arguments)
    store.mkdir()
    assert seal.seal_stream(analysis, **arguments) == first


def _frame_list(path: Path, frames: list[int], *, selection: dict | None = None) -> Path:
    document: dict = {"schema_id": "palette.sampled_training_frame_list",
                      "schema_version": 2 if selection else 1, "source_frame_indices": frames}
    if selection:
        document["selection"] = selection
    path.write_text(json.dumps(document))
    return path


def test_supplied_frame_lists_become_the_stores_frames_and_are_named_by_digest(
    tmp_path: Path, ledger_is_current
) -> None:
    analysis = _recording(tmp_path)
    campaign = tmp_path / "campaign"
    picked = _frame_list(tmp_path / "picked.json", [5, 40, 399])
    ranked = _frame_list(tmp_path / "ranked.json", [0, 40, 120],
                         selection={"method_id": "example.ranked", "method_version": 3})

    result = seal.seal_stream(
        analysis, campaign_dir=campaign, detector_model_spec=_model_spec(tmp_path),
        import_config="configs/fisheye/import_batman_training_canary.yaml",
        run_tag="nov_v1", frame_lists=[picked, ranked],
    )

    assert result["frames"] == 5 and result["supplied_frame_lists"] == 2
    assert "moving_frames" not in result
    values = json.loads((campaign / "tasks" / f"{RECORDING}.json").read_text())["values"]
    definition = chain.parse_definition(json.loads(DEFINITION_PATH.read_text()))
    assert set(values) == set(definition.task_keys)
    sealed = Path(values["frame_list"])
    assert hashlib.sha256(sealed.read_bytes()).hexdigest() == values["frame_list_sha256"]
    # The sealed list is one the publisher and the base check read as written.
    document = read_sampled_training_frame_list_document(sealed)
    assert document.source_frame_indices == (0, 5, 40, 120, 399)
    assert document.selection == {
        "method_id": "palette.supplied_frame_lists",
        "method_version": 1,
        "source_frame_count": 400,
        "counts": {"selected": 5},
        "sources": [
            {"path": str(picked), "sha256": hashlib.sha256(picked.read_bytes()).hexdigest(),
             "schema_version": 1, "frame_count": 3},
            {"path": str(ranked), "sha256": hashlib.sha256(ranked.read_bytes()).hexdigest(),
             "schema_version": 2, "frame_count": 3,
             "selection": {"method_id": "example.ranked", "method_version": 3}},
        ],
    }

    arguments = dict(
        campaign_dir=campaign, detector_model_spec=_model_spec(tmp_path),
        import_config="configs/fisheye/import_batman_training_canary.yaml", run_tag="nov_v1",
    )
    # Sealing again is a no-op; a list whose content changed is a changed decision.
    assert seal.seal_stream(analysis, frame_lists=[picked, ranked], **arguments) == result
    _frame_list(picked, [5, 41, 399])
    with pytest.raises(FileExistsError, match="already exists with different content"):
        seal.seal_stream(analysis, frame_lists=[picked, ranked], **arguments)


@pytest.mark.parametrize(
    ("frames", "message"),
    [
        ([5, 400], "does not fit this video.*asks for frame 400"),
        ([7, 7], "does not fit this video.*strictly increasing"),
        ([], "does not fit this video.*empty"),
    ],
)
def test_a_supplied_list_that_does_not_fit_the_video_is_refused_before_anything_is_sealed(
    tmp_path: Path, ledger_is_current, frames: list[int], message: str
) -> None:
    analysis = _recording(tmp_path)
    arguments = dict(
        campaign_dir=tmp_path / "campaign", detector_model_spec=_model_spec(tmp_path),
        import_config="configs/fisheye/import_batman_training_canary.yaml", run_tag="nov_v1",
    )
    bad = _frame_list(tmp_path / "bad.json", frames)
    with pytest.raises(ValueError, match=message):
        seal.seal_stream(analysis, frame_lists=[bad], **arguments)
    with pytest.raises(FileNotFoundError, match="Frame list not found"):
        seal.seal_stream(analysis, frame_lists=[tmp_path / "absent.json"], **arguments)
    good = _frame_list(tmp_path / "good.json", [1, 2])
    with pytest.raises(ValueError, match="given twice"):
        seal.seal_stream(analysis, frame_lists=[good, good], **arguments)
    with pytest.raises(ValueError, match="not both"):
        seal.seal_stream(analysis, frame_lists=[good], parameters=SELECTOR, **arguments)
    with pytest.raises(ValueError, match="No frame list was given"):
        seal.seal_stream(analysis, frame_lists=[], **arguments)
    assert not (tmp_path / "campaign").exists()


def test_the_command_takes_frame_lists_for_one_stream_and_never_with_the_selector(
    tmp_path: Path, ledger_is_current, capsys, monkeypatch
) -> None:
    monkeypatch.setattr(seal, "read_model_spec_document", lambda _path: None)
    analysis = _recording(tmp_path)
    picked = _frame_list(tmp_path / "picked.json", [5, 40, 399])
    common = ["--campaign-dir", str(tmp_path / "campaign"),
              "--detector-model-spec", str(_model_spec(tmp_path)),
              "--import-config", "configs/fisheye/import_batman_training_canary.yaml",
              "--run-tag", "nov_v1", "--frame-list", str(picked)]

    with pytest.raises(SystemExit):
        seal.main([*common, "--analysis-zarr", str(analysis), "--analysis-zarr", str(analysis)])
    assert "give exactly one --analysis-zarr" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        seal.main([*common, "--analysis-zarr", str(analysis), "--moving-count", "3"])
    assert "do not also give --moving-count" in capsys.readouterr().err
    assert not (tmp_path / "campaign").exists()

    assert seal.main([*common, "--analysis-zarr", str(analysis)]) == 0
    sealed = json.loads(capsys.readouterr().out)["sealed"]
    assert [(entry["frames"], entry["supplied_frame_lists"]) for entry in sealed] == [(3, 1)]


def test_the_command_refuses_a_config_that_is_not_in_the_deployment(
    tmp_path: Path, ledger_is_current, capsys
) -> None:
    analysis = _recording(tmp_path)
    with pytest.raises(SystemExit):
        seal.main(["--campaign-dir", str(tmp_path / "campaign"), "--analysis-zarr", str(analysis),
                   "--detector-model-spec", str(_model_spec(tmp_path)),
                   "--import-config", "configs/fisheye/no_such_config.yaml", "--run-tag", "nov_v1"])
    assert "is not a file in this deployment" in capsys.readouterr().err
    assert not (tmp_path / "campaign").exists()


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


# --- the earlier single-video layout (for example the 2026-08 goodbatbadbat recordings) ---

def test_a_current_layout_task_is_exactly_what_it_was(tmp_path: Path, ledger_is_current) -> None:
    """Every sealed value of a clipped-collection recording, pinned before single-video support."""

    analysis = _recording(tmp_path)
    campaign = tmp_path / "campaign"
    result = seal.seal_stream(
        analysis, campaign_dir=campaign, detector_model_spec=_model_spec(tmp_path),
        import_config="configs/fisheye/import_batman_training_canary.yaml",
        run_tag="nov_v1", frame_lists=[_frame_list(tmp_path / "picked.json", [5, 40, 399])],
    )
    recording = tmp_path / "recordings" / RECORDING
    store = recording / "zarr" / f"{RECORDING}_training.zarr"
    crop_dir = recording / "cams" / "acquisition" / "external_crop_recorder"
    task = json.loads((campaign / "tasks" / f"{RECORDING}.json").read_text())
    frame_list = campaign / "frame_lists" / f"{RECORDING}.frames.json"
    assert task["values"] == {
        "recording_dir": str(recording),
        "camera_id": "2010094",
        "training_zarr": str(store),
        "video_path": str(recording / "cams/acquisition/external_recorder/Cam2010094_external.mp4"),
        "source_frame_count": "400",
        "import_config": "configs/fisheye/import_batman_training_canary.yaml",
        "refine_config": seal.DEFAULT_REFINE_CONFIG,
        "frame_list": str(frame_list),
        "frame_list_sha256": hashlib.sha256(frame_list.read_bytes()).hexdigest(),
        "detector_model_spec": str(_model_spec(tmp_path)),
        "detect_artifact_run": "detect_artifact_nov_v1",
        "detect_run": "detect_nov_v1",
        "detect_run_path": str(store / "detect_runs" / "detect_nov_v1"),
        "refined_run": "refined_detect_review_nov_v1",
        "refined_run_path": str(store / "refined_detect_runs" / "refined_detect_review_nov_v1"),
        "crop_run": "crop_acquisition_384_nov_v1",
        "crop_run_path": str(store / "crop_runs" / "crop_acquisition_384_nov_v1"),
        "crop_video_path": str(crop_dir / "Cam2010094_crop_external.mp4"),
        "crop_metadata_path": str(recording / "cams/acquisition/Cam2010094_crop_meta.csv"),
        "crop_summary_path": str(crop_dir / "Cam2010094_crop_external_summary.json"),
    }
    assert task["task_sha256"] == chain.seal_task(seal.CHAIN_ID, RECORDING, task["values"])["task_sha256"]
    assert result["video_layout"] == seal.VIDEO_LAYOUT_COLLECTION


SINGLE = "2026-08-10T17-20-55Z_arena_1_goodbatbadbat"
SINGLE_STEM = "Cam2010093_2026-08-10T17-20-55Z_arena_1"
# The header of the real recorder's crop metadata for these recordings
# (local_frame_id: they predate stream_frame_id).
_SINGLE_CROP_META_HEADER = (
    "recording_frame_id,local_frame_id,camera_frame_id,timestamp,timestamp_sys,has_detection,"
    "blank_frame,detection_confidence,crop_x,crop_y,crop_w,crop_h,detection_x,detection_y,"
    "detection_w,detection_h,crop_video_frame_index,crop_state,crop_rect_valid,"
    "crop_rect_coordinate_space,crop_rect_layout,crop_rect_semantics,detection_rect_valid,"
    "detection_rect_coordinate_space,detection_rect_layout,detection_rect_semantics,"
    "detection_source,selection_policy,session_crop_video_frame_index\n"
)


def _single_video_recording(
    tmp_path: Path, *, frames: int = 400, declare_frame_domain: bool = True
) -> Path:
    """A recording shaped like the 2026-08-10 goodbatbadbat recordings, read from one of them.

    One full video under cams/, the external crop recorder's files under
    derived/external_crop_recorder/, ``palette.source_video_metadata.v2`` with a
    recording-relative locator and no collection, and a ``single_video_v1``
    crop ledger published by the real ledger publisher.
    """

    from fisheye.shared.acquisition_crop_stream_ledger import publish_acquisition_crop_stream_ledger

    recording = tmp_path / "recordings" / SINGLE
    cams = recording / "cams"
    crop_dir = recording / "derived" / "external_crop_recorder"
    cams.mkdir(parents=True)
    crop_dir.mkdir(parents=True)
    (cams / f"{SINGLE_STEM}.mp4").write_bytes(b"full")
    (crop_dir / f"{SINGLE_STEM}_crop_external.mp4").write_bytes(b"crop")
    (crop_dir / f"{SINGLE_STEM}_crop_external_summary.json").write_text("{}")
    rows = [_SINGLE_CROP_META_HEADER]
    for frame in range(frames):
        x = 1000.0 + (frame * 4.0 if frame < frames // 2 else (frames // 2) * 4.0)
        rows.append(
            f"{frame + 1},{18273 + frame},{18273 + frame},0,0,1,0,0.79,{int(x) - 100},900,384,384,"
            f"{x},1000,140,137,{frame},detected_crop,1,full_frame_pixels,xywh_top_left,"
            "actual_clamped_source_roi,1,full_frame_pixels,xywh_top_left,"
            f"selected_postprocessed_model_detection,model,largest_detection_by_confidence,{frame}\n"
        )
    crop_meta = crop_dir / f"{SINGLE_STEM}_crop_meta.csv"
    crop_meta.write_text("".join(rows))
    # The recorder wrote the same table beside the full video.
    shutil.copyfile(crop_meta, cams / f"{SINGLE_STEM}_meta.csv")

    relative = f"cams/{SINGLE_STEM}.mp4"
    analysis = recording / "zarr" / f"{SINGLE}_analysis.zarr"
    root = zarr.open_group(str(analysis), mode="w", zarr_format=3)
    root.attrs.update({
        "recording_path": str(recording),
        "recording_id": SINGLE,
        "camera_id": "2010093",
        "source_video": f"{SINGLE_STEM}.mp4",
        "source_video_path": str(recording / relative),
        "source_path": str(recording / relative),
        "total_frames": frames,
        "source_video_metadata": {
            "source_video": f"{SINGLE_STEM}.mp4",
            "source_path": str(recording / relative),
            "width": 4512,
            "height": 4512,
            "total_frames": frames,
            "fps": 100.0,
            "codec": "hevc",
            "pix_fmt": "yuvj420p",
            "video_color_range": "pc",
            "source_video_colorimetry_source": "ffprobe_stream",
            "camera_id": "2010093",
            "schema_id": "palette.source_video_metadata.v2",
            "layout": "single_video",
            "locator": {"kind": "recording_relative", "relative_path": relative},
            "file_fingerprint": {
                "strategy": "stat_v1",
                "value": hashlib.sha256(b"full").hexdigest(),
                "size_bytes": (recording / relative).stat().st_size,
                "mtime_ns": (recording / relative).stat().st_mtime_ns,
                "relocation_stable": False,
            },
        },
    })
    stream = root.require_group(seal.CROP_STREAM_PATH)
    manifest = {
        "camera_id": "2010093",
        "video_streams": {
            "schema_id": "orange_runtime_video_streams_v1",
            "frame_clock": "recording_frame_id",
            "streams": {"crop": {
                "stream_id": "2010093_crop",
                "output_kind": "crop",
                "camera_id": "2010093",
                "frame_clock": "recording_frame_id",
                "video_pixel_coordinate_space": "crop_frame_pixels",
                "source_geometry_coordinate_space": "full_frame_pixels",
                "width": 384,
                "height": 384,
                "frame_count": frames,
                "video": f"derived/external_crop_recorder/{SINGLE_STEM}_crop_external.mp4",
                "metadata": f"derived/external_crop_recorder/{SINGLE_STEM}_crop_meta.csv",
                "summary": f"derived/external_crop_recorder/{SINGLE_STEM}_crop_external_summary.json",
            }},
        },
    }
    publish_acquisition_crop_stream_ledger(
        stream, recording, manifest, imported_at_utc="2026-08-16T01:36:13+00:00"
    )
    if declare_frame_domain:
        _declare_sequential_frame_domain(root, frames=frames)
    return analysis


SINGLE_RAW_DETECT = "detect_goodbatbadbat_raw_detection_20260813_v1"
SINGLE_CANONICAL_DETECT = f"{SINGLE_RAW_DETECT}_canonical_v3_eligible"


def _declare_sequential_frame_domain(root: zarr.Group, *, frames: int) -> None:
    """The frame domain and its full-decode proof, as the 2026-08 analysis stores hold them.

    The acquisition frame record is stamped by Palette's own writers. The
    detection runs reproduce the attrs of the example recording's raw detector
    run and of the canonical successor ``detect_runs`` selects, which names the
    raw run as its source; the mapping record is stamped with its digest.
    """

    from fisheye.shared.coordinate_record import stamp_and_bind_persisted_coordinate_record
    from fisheye.shared.pixel_frame_authority import (
        stamp_acquisition_camera_frame,
        stamp_acquisition_import_ownership,
    )

    node = root.require_group("analysis").require_group("acquisition_camera_frames").create_group("2010093")
    frame = stamp_acquisition_camera_frame(
        root, node, import_ownership=stamp_acquisition_import_ownership(root, node)
    )
    runs = root.create_group("detect_runs")
    runs.attrs.update({"palette_completion_epoch": 2, "latest": SINGLE_CANONICAL_DETECT,
                       "latest_complete": SINGLE_CANONICAL_DETECT})
    complete = {"palette_run_completion_status": "complete",
                "palette_run_completion_contract": "palette.zarr_run_completion.v1",
                "stage_selector_eligible": True}
    canonical = runs.create_group(SINGLE_CANONICAL_DETECT)
    canonical.attrs.update({**complete, "source_evidence": {
        "schema_id": "palette.canonical_detection.legacy_source_evidence",
        "schema_version": 1,
        "source_run_id": SINGLE_RAW_DETECT,
        "recording_identity": SINGLE,
    }})
    raw = runs.create_group(SINGLE_RAW_DETECT)
    raw.attrs.update({**complete,
                      "decode_backend_effective": "pynvvc_nv12_rgb",
                      "decode_domain_proof": "pynvvc_exact_count_and_eof_probe_v1",
                      "timing_summary": {"decode_backend_effective": "pynvvc_nv12_rgb",
                                         "decode_domain_proof": "pynvvc_exact_count_and_eof_probe_v1",
                                         "frames_processed": frames}})
    indices = np.arange(frames, dtype=np.int64)
    raw.create_array("frame_indices", data=indices.astype(np.int32))
    raw.create_array("source_acquisition_frame_index", data=indices)
    metadata = root.attrs["source_video_metadata"]
    stamp_and_bind_persisted_coordinate_record(raw, _decode_identity_mapping(
        frame_ref=frame.record_ref, frame_sha256=frame.record_sha256, metadata=metadata, frames=frames,
    ), attr_name="detection_acquisition_frame_mapping")


def _decode_identity_mapping(*, frame_ref: str, frame_sha256: str, metadata: dict, frames: int) -> dict:
    base = f"/detect_runs/{SINGLE_RAW_DETECT}"
    return {
        "schema_id": "palette.detection_acquisition_frame_mapping",
        "schema_version": 1,
        "operation": "full_untrimmed_video_decode_identity_to_acquisition_v1",
        "direction": "decode_frame_index_to_source_acquisition_frame_index",
        "decode_frame_index": {"array_ref": f"{base}/frame_indices", "dtype": "<i4",
                               "shape": [frames], "content_sha256": "1" * 64},
        "source_acquisition_frame_index": {"array_ref": f"{base}/source_acquisition_frame_index",
                                           "dtype": "<i8", "shape": [frames],
                                           "content_sha256": "2" * 64},
        "acquisition_camera_frame": {"record_ref": frame_ref, "record_sha256": frame_sha256},
        "source_video_locator": metadata["locator"],
        "source_video_fingerprint": metadata["file_fingerprint"],
        "source_total_frames": frames,
        "proof": "exact_locator_and_stat_fingerprint_revalidated_after_full_decode",
    }


def _seal_single(analysis: Path, tmp_path: Path, **chosen):
    return seal.seal_stream(
        analysis, campaign_dir=tmp_path / "campaign", detector_model_spec=_model_spec(tmp_path),
        import_config="configs/fisheye/import_batman_training_canary.yaml", run_tag="aug_v1",
        **chosen,
    )


def test_a_single_video_recording_is_sealed_from_its_video_and_its_crop_ledger(
    tmp_path: Path,
) -> None:
    analysis = _single_video_recording(tmp_path)
    recording = tmp_path / "recordings" / SINGLE
    crop_dir = recording / "derived" / "external_crop_recorder"

    facts = seal.stream_facts(analysis)
    assert facts["video_layout"] == seal.VIDEO_LAYOUT_SINGLE
    assert facts["video_path"] == recording / "cams" / f"{SINGLE_STEM}.mp4"
    assert facts["source_frame_count"] == 400
    assert facts["crop_video_path"] == crop_dir / f"{SINGLE_STEM}_crop_external.mp4"
    assert facts["crop_metadata_path"] == crop_dir / f"{SINGLE_STEM}_crop_meta.csv"
    assert facts["crop_summary_path"] == crop_dir / f"{SINGLE_STEM}_crop_external_summary.json"

    result = _seal_single(analysis, tmp_path, parameters=SELECTOR)
    store = recording / "zarr" / f"{SINGLE}_training.zarr"
    assert result["video_layout"] == seal.VIDEO_LAYOUT_SINGLE
    assert result["training_zarr"] == str(store)
    # The selector reads this recorder's crop metadata as it reads the current one.
    assert (result["moving_frames"], result["still_frames"]) == (4, 3)
    values = json.loads((tmp_path / "campaign" / "tasks" / f"{SINGLE}.json").read_text())["values"]
    assert values["recording_dir"] == str(recording)
    assert values["camera_id"] == "2010093"
    assert values["video_path"] == str(facts["video_path"])
    assert values["source_frame_count"] == "400"
    for key in ("crop_video_path", "crop_metadata_path", "crop_summary_path"):
        assert values[key] == str(facts[key])
    definition = chain.parse_definition(json.loads(DEFINITION_PATH.read_text()))
    config = SimpleNamespace(chain_id="training_store", definition=definition,
                             task_path=lambda name: tmp_path / "campaign" / "tasks" / f"{name}.json")
    assert chain.load_task(config, SINGLE)["task_sha256"] == result["task_sha256"]
    assert not store.exists()
    assert sorted(path.name for path in (recording / "zarr").iterdir()) == [analysis.name]


def test_a_single_video_recording_takes_a_supplied_list_of_one_bout(tmp_path: Path) -> None:
    analysis = _single_video_recording(tmp_path)
    bout = _frame_list(tmp_path / "bout.json", list(range(65, 107)),
                       selection={"method_id": "example.one_bout", "method_version": 1})
    result = _seal_single(analysis, tmp_path, frame_lists=[bout])
    assert result["frames"] == 42 and result["video_layout"] == seal.VIDEO_LAYOUT_SINGLE
    values = json.loads((tmp_path / "campaign" / "tasks" / f"{SINGLE}.json").read_text())["values"]
    document = read_sampled_training_frame_list_document(Path(values["frame_list"]))
    assert document.source_frame_indices == tuple(range(65, 107))


def _root(analysis: Path) -> zarr.Group:
    return zarr.open_group(str(analysis), mode="r+", use_consolidated=False)


def _set_video(analysis: Path, **changes) -> None:
    root = _root(analysis)
    video = dict(root.attrs["source_video_metadata"])
    for key, value in changes.items():
        if value is None:
            video.pop(key, None)
        else:
            video[key] = value
    root.attrs["source_video_metadata"] = video


def _ledger(analysis: Path) -> zarr.Group:
    stream = _root(analysis)[seal.CROP_STREAM_PATH]
    return stream["ledger_runs"][stream.attrs["canonical_ledger_run"]]


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (lambda a: _set_video(a, schema_id=None), ValueError, "is not a single_video recording"),
        (lambda a: _set_video(a, layout="clipped_video_collection"), ValueError,
         "is not a single_video recording"),
        (lambda a: _set_video(a, locator={"kind": "absolute", "path": "/elsewhere/v.mp4"}),
         ValueError, "is not a single_video recording"),
        (lambda a: _set_video(a, collection="[]"), ValueError, "is not a single_video recording"),
        (lambda a: _set_video(a, locator={"kind": "recording_relative",
                                          "relative_path": "../other/v.mp4"}),
         ValueError, "Invalid recording-relative source-video path"),
        (lambda a: _root(a).attrs.update({"source_video_path": "/elsewhere/v.mp4"}),
         ValueError, "disagree with the canonical locator"),
        (lambda a: _set_video(a, camera_id="2010094"), ValueError, "names another camera"),
        (lambda a: _set_video(a, total_frames=401), ValueError,
         "declares frame_count = 400, but source_video_metadata.total_frames is 401"),
        (lambda a: _ledger(a).attrs.update({"source_media_members": []}), ValueError,
         "also lists video members"),
        (lambda a: _ledger(a).attrs.update({"source_video_path": "/elsewhere/crop.mp4"}),
         ValueError, "crop video is outside the recording"),
        (lambda a: _ledger(a).attrs.update({"source_metadata_path": "crop_meta.csv"}),
         ValueError, "names no absolute crop metadata path"),
        (lambda a: (a.parents[1] / "cams" / f"{SINGLE_STEM}.mp4").unlink(),
         FileNotFoundError, "Full-frame video not found"),
        (lambda a: (a.parents[1] / "derived/external_crop_recorder"
                    / f"{SINGLE_STEM}_crop_external_summary.json").unlink(),
         FileNotFoundError, "Crop video summary not found"),
    ],
)
def test_a_store_that_does_not_meet_either_layout_is_refused_before_anything_is_sealed(
    tmp_path: Path, change, error, message: str
) -> None:
    analysis = _single_video_recording(tmp_path)
    change(analysis)
    with pytest.raises(error, match=message):
        _seal_single(analysis, tmp_path, parameters=SELECTOR)
    assert not (tmp_path / "campaign").exists()


def test_a_single_video_recording_with_a_collection_ledger_is_refused(
    tmp_path: Path, monkeypatch
) -> None:
    analysis = _single_video_recording(tmp_path)
    real = seal.validate_current_acquisition_crop_stream_ledger
    monkeypatch.setattr(
        seal, "validate_current_acquisition_crop_stream_ledger",
        lambda root: SimpleNamespace(**{**vars(real(root)), "source_profile": "rolling_clip_collection_v1"}),
    )
    with pytest.raises(ValueError, match="'rolling_clip_collection_v1' ledger"):
        seal.stream_facts(analysis)


def test_a_single_video_recording_without_a_complete_crop_ledger_is_refused(tmp_path: Path) -> None:
    analysis = _single_video_recording(tmp_path)
    _root(analysis)[seal.CROP_STREAM_PATH].attrs["canonical_ledger_status"] = "missing"
    with pytest.raises(ValueError, match="no complete canonical ledger"):
        seal.stream_facts(analysis)



# --- the frame domain a single-video recording must declare --------------------

def _frame_record(analysis: Path) -> zarr.Group:
    return _root(analysis)["analysis/acquisition_camera_frames/2010093"]


def _set_frame_record(analysis: Path, **changes) -> None:
    node = _frame_record(analysis)
    record = dict(node.attrs["acquisition_camera_frame"])
    domain = dict(record["frame_domain"])
    for key, value in changes.items():
        (domain if key in domain else record)[key] = value
    record["frame_domain"] = domain
    node.attrs["acquisition_camera_frame"] = record


def _raw_run(analysis: Path) -> zarr.Group:
    return _root(analysis)["detect_runs"][SINGLE_RAW_DETECT]


def _restamp_mapping(analysis: Path, **changes) -> None:
    from fisheye.shared.coordinate_record import stamp_and_bind_persisted_coordinate_record

    run = _raw_run(analysis)
    record = {**dict(run.attrs["detection_acquisition_frame_mapping"]), **changes}
    stamp_and_bind_persisted_coordinate_record(run, record, attr_name="detection_acquisition_frame_mapping")


def test_a_single_video_recording_that_declares_its_frame_domain_is_sealed(tmp_path: Path) -> None:
    analysis = _single_video_recording(tmp_path)
    result = _seal_single(analysis, tmp_path, frame_lists=[_frame_list(tmp_path / "f.json", [65, 66])])
    assert result["video_layout"] == seal.VIDEO_LAYOUT_SINGLE and result["frames"] == 2


def _drop_detect_selection(analysis: Path) -> None:
    runs = _root(analysis)["detect_runs"]
    attrs = dict(runs.attrs)
    attrs.pop("latest_complete")
    runs.attrs.clear()
    runs.attrs.update(attrs)


def _drop_mapping(analysis: Path) -> None:
    run = _raw_run(analysis)
    attrs = dict(run.attrs)
    attrs.pop("detection_acquisition_frame_mapping")
    run.attrs.clear()
    run.attrs.update(attrs)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        # The declared domain.
        (lambda a: _root(a)["analysis"].__delitem__("acquisition_camera_frames"),
         "declares no acquisition frame domain .*has no acquisition_camera_frame.*"
         "needs external_video_sequential_frame_index_v1"),
        (lambda a: _set_frame_record(a, mode="external_clipped_recording_frame_index_v1"),
         "declares the acquisition frame domain 'external_clipped_recording_frame_index_v1', "
         "not 'external_video_sequential_frame_index_v1'"),
        (lambda a: _set_frame_record(a, frame_count=399),
         "declares frame_count = 399, but source_video_metadata.total_frames is 400"),
        (lambda a: _set_frame_record(a, last_frame_index_inclusive=398),
         r"declares last_frame_index_inclusive \+ 1 = 399, but source_video_metadata.total_frames is 400"),
        (lambda a: (_set_video(a, total_frames=401),
                    _set_frame_record(a, frame_count=401, source_total_frames=401,
                                      last_frame_index_inclusive=400)),
         "declares frame_count = 401, but the crop ledger's row count is 400"),
        (lambda a: _frame_record(a).attrs.update({"acquisition_camera_frame_sha256": "0" * 64}),
         "acquisition frame domain record does not verify"),
        # The exact-count proof.
        (_drop_detect_selection, "no exact-count proof .*detect_runs selects no complete detection run"),
        (_drop_mapping, "no exact-count proof .*has no detection_acquisition_frame_mapping"),
        (lambda a: _raw_run(a).attrs.update({"decode_domain_proof": "nominal_frame_count"}),
         "decode_domain_proof is 'nominal_frame_count', not an exact-count proof"),
        (lambda a: _raw_run(a).attrs.update({"timing_summary": {"frames_processed": 399}}),
         "decoded 399 frames, but source_video_metadata.total_frames is 400"),
        (lambda a: _raw_run(a).attrs.update({"detection_acquisition_frame_mapping_sha256": "0" * 64}),
         "detection_acquisition_frame_mapping does not verify"),
        (lambda a: _restamp_mapping(a, source_total_frames=399),
         r"detection_acquisition_frame_mapping.source_total_frames is 399, expected 400"),
        (lambda a: _restamp_mapping(a, operation="trimmed_clip_decode"),
         "detection_acquisition_frame_mapping.operation is 'trimmed_clip_decode'"),
        (lambda a: _restamp_mapping(a, acquisition_camera_frame={
            "record_ref": "/analysis/acquisition_camera_frames/2010093@acquisition_camera_frame",
            "record_sha256": "f" * 64}),
         "detection_acquisition_frame_mapping.acquisition_camera_frame is"),
    ],
)
def test_a_single_video_recording_without_its_frame_domain_and_proof_is_refused(
    tmp_path: Path, change, message: str
) -> None:
    analysis = _single_video_recording(tmp_path)
    change(analysis)
    with pytest.raises(ValueError, match=message):
        _seal_single(analysis, tmp_path, parameters=SELECTOR)
    assert not (tmp_path / "campaign").exists()


def test_a_single_video_recording_with_no_frame_record_at_all_is_refused(tmp_path: Path) -> None:
    analysis = _single_video_recording(tmp_path, declare_frame_domain=False)
    with pytest.raises(ValueError, match="declares no acquisition frame domain"):
        seal.stream_facts(analysis)
