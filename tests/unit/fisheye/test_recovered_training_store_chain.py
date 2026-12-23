"""The recovered-training-store chain: its definition, its checks on real tool output, and task sealing."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import zarr

from fisheye.flow import chain, probes
from fisheye.flow.probes import ProbeNotSatisfied
from fisheye.utils import seal_recovered_training_store_tasks as seal

from tests.unit.fisheye import test_recovered_training_frame_base as fixtures

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFINITION_PATH = REPO_ROOT / "workflows" / "chains" / "recovered_training_store.json"
RUN_TAG = "jan_v1"
BOXES_NOTE = "Reviewed in January 2026; approval carried over on the user's decision of 2026-12-23."
ANCHOR_NOTE = "Placed by rule on hand-labelled keypoints; accepted on the user's decision of 2026-12-23."


def _definition() -> chain.ChainDefinition:
    return chain.parse_definition(json.loads(DEFINITION_PATH.read_text()))


def _open(store: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)


def _seal(store: Path, campaign_dir: Path, **overrides) -> dict[str, str]:
    arguments = dict(
        campaign_dir=campaign_dir, run_tag=RUN_TAG, camera_frame_hw=fixtures.CAMERA_HW,
        reviewer="tester", boxes_acceptance_note=BOXES_NOTE, anchor_acceptance_note=ANCHOR_NOTE,
    )
    arguments.update(overrides)
    report = seal.seal_store(store, **arguments)
    return json.loads(Path(report["task"]).read_text())["values"]


def _run_step(name: str, values: dict[str, str]) -> None:
    """Run a step's own command, in process, with the arguments the chain would give it."""

    step = _definition().step(name)
    argv = [entry.replace("{task.", "{").format(**values) for entry in step.argv[2:]]
    code = importlib.import_module(step.argv[1]).main(argv)
    assert code == 0, name


def _check(name: str, values: dict[str, str]) -> str:
    step = _definition().step(name)
    gate = chain._gate_digest(step, values)
    return chain._validated(step, values, gate)


# --- the definition -------------------------------------------------------------


def test_the_definition_loads_and_every_step_has_a_registered_check() -> None:
    definition = _definition()

    assert definition.chain_id == seal.CHAIN_ID == "recovered_training_store"
    assert [step.name for step in definition.steps] == [
        "publish_frame_base", "recovered_boxes", "accept_recovered_boxes",
        "anchor_boxes", "accept_anchor_boxes",
    ]
    assert [step.needs for step in definition.steps] == [
        (), ("publish_frame_base",), ("recovered_boxes",),
        ("accept_recovered_boxes",), ("anchor_boxes",),
    ]
    assert [step.gate.name if step.gate else None for step in definition.steps] == [
        None, None, None, "recovered_pose_rows_cover_every_frame", None,
    ]
    # Each acceptance names its basis and the method that basis is recorded with.
    for name, basis, method in (
        ("accept_recovered_boxes", "recovered_historical_review", "manual"),
        ("accept_anchor_boxes", "derived_from_reviewed_keypoints", "algorithmic"),
    ):
        argv = definition.step(name).argv
        assert argv[argv.index("--review-basis") + 1] == basis
        assert argv[argv.index("--method") + 1] == method
        assert "--selector-ineligible-candidate" in argv


def test_every_option_a_step_passes_exists_on_the_real_command() -> None:
    for step in _definition().steps:
        assert step.argv[0] == "-m"
        shown = subprocess.run(
            [sys.executable, "-m", step.argv[1], "--help"],
            capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        ).stdout
        options = [word for word in step.argv[2:] if word.startswith("--")]
        assert options, step.name
        assert [word for word in options if word not in shown] == [], step.name


# --- sealing ----------------------------------------------------------------------


def test_a_sealed_task_names_the_store_and_loads_in_the_chain(tmp_path: Path) -> None:
    store = fixtures._recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    campaign = tmp_path / "campaign"

    values = _seal(store, campaign)

    assert set(values) == set(_definition().task_keys)
    assert values["training_zarr"] == str(store.resolve())
    assert values["boxes_run"] == f"refined_recovered_boxes_{RUN_TAG}"
    assert values["anchor_run"] == f"refined_swim_bladder_boxes_{RUN_TAG}"
    assert values["boxes_decision_path"].endswith(
        f"detect_frame_decision_runs/refined_recovered_boxes_{RUN_TAG}"
    )
    assert (campaign / "tasks" / "rec_a.json").is_file()
    # Sealing again is a no-op; a changed decision needs a new campaign or tag.
    assert _seal(store, campaign) == values
    with pytest.raises(FileExistsError, match="different content"):
        _seal(store, campaign, reviewer="someone_else")


def test_sealing_refuses_a_store_that_is_not_a_recovered_store(tmp_path: Path) -> None:
    other = tmp_path / "plain.zarr"
    zarr.open_group(str(other), mode="w", zarr_format=3).attrs["zarr_purpose"] = "training"

    with pytest.raises(ValueError, match="is not a"):
        _seal(other, tmp_path / "campaign")


# --- the checks, on what the real tools write --------------------------------------


def test_every_step_passes_its_check_on_real_tool_output_and_not_before(
    tmp_path: Path, capsys
) -> None:
    store = fixtures._recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    values = _seal(store, tmp_path / "campaign")

    digests = []
    for name in [step.name for step in _definition().steps]:
        with pytest.raises(ProbeNotSatisfied):
            _check(name, values)
        _run_step(name, values)
        capsys.readouterr()
        digests.append(_check(name, values))
        assert Path(values[_definition().step(name).destination]).exists(), name

    assert len(set(digests)) == len(digests)
    root = _open(store)
    for run, basis in (
        (values["boxes_run"], "recovered_historical_review"),
        (values["anchor_run"], "derived_from_reviewed_keypoints"),
    ):
        status = root[f"refined_detect_runs/{run}"].attrs["detect_review_status"]
        assert (status["state"], status["review_basis"], status["reviewer"]) == (
            "approved", basis, "tester",
        )
    assert root[f"refined_detect_runs/{values['boxes_run']}"].attrs["detect_review_status"][
        "notes"
    ] == BOXES_NOTE


def test_a_store_with_a_frame_that_has_no_reviewed_point_waits_at_the_gate(
    tmp_path: Path, capsys
) -> None:
    store = fixtures._recovered_store(
        tmp_path / "rec_a_recovered_training.zarr", pose_frames=(0, 1, 3)
    )
    values = _seal(store, tmp_path / "campaign")
    for name in ("publish_frame_base", "recovered_boxes", "accept_recovered_boxes"):
        _run_step(name, values)
        capsys.readouterr()
        _check(name, values)

    with pytest.raises(ProbeNotSatisfied, match="1 of 4 frames have no reviewed pose row"):
        chain._gate_digest(_definition().step("anchor_boxes"), values)


def test_an_acceptance_by_someone_else_or_with_another_note_is_not_the_sealed_one(
    tmp_path: Path, capsys
) -> None:
    store = fixtures._recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    values = _seal(store, tmp_path / "campaign")
    for name in ("publish_frame_base", "recovered_boxes", "accept_recovered_boxes"):
        _run_step(name, values)
        capsys.readouterr()

    for key, value in (("reviewer", "someone_else"), ("boxes_acceptance_note", "another note")):
        with pytest.raises(ProbeNotSatisfied, match="not accepted as the task sealed it"):
            _check("accept_recovered_boxes", {**values, key: value})


def test_boxes_changed_after_seeding_are_not_the_recovered_boxes(tmp_path: Path, capsys) -> None:
    store = fixtures._recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    values = _seal(store, tmp_path / "campaign")
    for name in ("publish_frame_base", "recovered_boxes"):
        _run_step(name, values)
        capsys.readouterr()
    boxes = _open(store, "r+")[f"refined_detect_runs/{values['boxes_run']}/instances/bbox_norm_coords"]
    moved = np.asarray(boxes[:])
    moved[0, 0] += 0.01
    boxes[:] = moved

    with pytest.raises(ProbeNotSatisfied):
        _check("recovered_boxes", values)


def test_the_base_check_follows_the_sealed_camera_frame_size(tmp_path: Path, capsys) -> None:
    store = fixtures._recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    values = _seal(store, tmp_path / "campaign")
    _run_step("publish_frame_base", values)
    capsys.readouterr()

    assert probes.recovered_training_frame_base(values)
    with pytest.raises(ProbeNotSatisfied, match="not the sealed"):
        probes.recovered_training_frame_base({**values, "camera_frame_height": "1920"})
