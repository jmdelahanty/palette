"""The subject-mask seed chain: its definition, and each step's command and check on real output.

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md ("The chain"). The
model is replaced by a fake predictor; every command line is the one the
chain would run, filled from a sealed-task stand-in by ``chain.job_argv``.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import zarr

from fisheye.flow import chain, probes
from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.shared.zarr_run_completion import RUN_COMPLETION_STATUS_ATTR
from fisheye.utils import prepare_refined_subject_mask_run as prepare_mod
from tests.unit.fisheye import _promptable_seed_fixtures as fx

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFINITION_PATH = REPO_ROOT / "workflows" / "chains" / "subject_mask_seed.json"


def _definition() -> chain.ChainDefinition:
    return chain.parse_definition(json.loads(DEFINITION_PATH.read_text()))


# --- the definition -------------------------------------------------------------


def test_the_definition_loads_and_every_step_has_a_registered_check() -> None:
    definition = _definition()
    assert definition.chain_id == "subject_mask_seed"
    assert [step.name for step in definition.steps] == ["infer", "seed", "editable_run"]
    assert [step.needs for step in definition.steps] == [(), ("infer",), ("seed",)]
    assert [step.validator.name for step in definition.steps] == [
        "promptable_mask_seed_intermediate", "subject_mask_seed_run",
        "refined_subject_mask_editable_run"]
    assert all(step.validator.name in probes.VALIDATORS for step in definition.steps)
    assert [step.gate for step in definition.steps] == [None, None, None]
    assert [step.destination for step in definition.steps] == [
        "seed_intermediate", "seed_run_path", "editable_run_path"]
    # Only infer runs under the SAM 3 environment, and the seed checks the same identity.
    infer, seed, editable = definition.steps
    assert infer.environment is not None and infer.environment.kind == "pinned_env_dir"
    assert (infer.environment.python, infer.environment.identity_file,
            infer.environment.identity_sha256, infer.environment.pythonpath) == (
        "sam3_python", "sam3_identity_file", "sam3_identity_sha256", ("sam3_pythonpath",))
    assert seed.environment is None and editable.environment is None
    assert seed.argv[seed.argv.index("--environment-identity-sha256") + 1] == "{task.sam3_identity_sha256}"
    # The infer script is a file of the deployment, never a Palette module.
    assert infer.argv[0] == "workflows/chains/scripts/sam3_mask_seed_infer.py"
    assert (REPO_ROOT / infer.argv[0]).is_file()
    # Nothing opens a registry: the model comes from the sealed task.
    for step in definition.steps:
        assert not any("registry" in word for word in step.argv), step.name


def test_the_definition_lists_exactly_the_task_keys_its_steps_read() -> None:
    definition = _definition()
    used: set[str] = set()
    for step in definition.steps:
        for word in step.argv:
            used.update(part[5:] for part in chain._PLACEHOLDER.findall(word) if part.startswith("task."))
        used.update(step.validator.task_keys)
        used.add(step.destination)
        if step.environment is not None:
            env = step.environment
            used.update((env.python, env.identity_file, env.identity_sha256, *env.pythonpath))
    assert used == set(definition.task_keys)


def test_a_step_needing_only_the_seed_can_sit_beside_the_editable_run() -> None:
    document = json.loads(DEFINITION_PATH.read_text())
    sibling = copy.deepcopy(document["steps"][2])
    sibling["name"] = "keypoint_candidate_placeholder"
    document["steps"].append(sibling)
    definition = chain.parse_definition(document)
    assert definition.step("keypoint_candidate_placeholder").needs == ("seed",)
    assert definition.step("editable_run").needs == ("seed",)


def test_every_option_a_step_passes_exists_on_the_real_command() -> None:
    definition = _definition()
    for step in definition.steps:
        if step.argv[0] == "-m":
            command, rest = [sys.executable, "-m", step.argv[1]], step.argv[2:]
        else:
            command, rest = [sys.executable, str(REPO_ROOT / step.argv[0])], step.argv[1:]
        shown = subprocess.run(
            [*command, "--help"], capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        ).stdout
        options = [word for word in rest if word.startswith("--")]
        assert options, step.name
        assert [word for word in options if word not in shown] == [], step.name


# --- the steps, run from the command lines the chain builds ------------------------


def _values(tmp_path: Path, store: Path) -> dict[str, str]:
    env = tmp_path / "envs" / "sam3"
    (env / "bin").mkdir(parents=True)
    (env / "clone").mkdir()
    identity = env / "IDENTITY.json"
    identity.write_text("{}\n")
    return {
        "training_zarr": str(store),
        "crop_run": fx.CROP_RUN,
        "crop_pixel_contract": fx.PIXEL_CONTRACT,
        "crop_source_compression": fx.NOT_RECORDED_COMPRESSION_JSON,
        "crop_row_naming": fx.row_naming_json(5),
        "seed_intermediate": str(tmp_path / "jobs" / "seed.npz"),
        "seed_run": "seed_001",
        "seed_run_path": str(store / "subject_mask_runs" / "seed_001"),
        "editable_run": "refined_seed_001",
        "editable_run_path": str(store / "refined_subject_masks_runs" / "refined_seed_001"),
        "model_run_id": fx.MODEL_RUN_ID,
        "model_status_at_seal": "awaiting_promotion",
        "model_weights": "/models/state.pt",
        "model_weights_sha256": fx.WEIGHTS_SHA,
        "model_base_weights": "/models/sam3.pt",
        "model_base_weights_sha256": fx.BASE_SHA,
        "prompt_recipe_id": fx.RECIPE,
        "seed_recipe_id": fx.RECIPE,
        "trained_on_override": '{"used":false}',
        "seed_rule_parameters": "{}",
        "score_threshold": "0.5",
        "part_outside_body_max_fraction": "0.2",
        "sam3_python": str(env / "bin" / "python"),
        "sam3_identity_file": str(identity),
        "sam3_identity_sha256": fx.ENV_SHA,
        "sam3_pythonpath": str(env / "clone"),
    }


def _command(step: chain.Step, values: dict[str, str]) -> list[str]:
    """The step's own command line, as node-run would start it (after '--')."""

    argv = chain.job_argv(step, values)
    return argv[argv.index("--") + 1:]


def test_each_step_runs_from_its_chain_command_line_and_passes_its_check(tmp_path) -> None:
    definition = _definition()
    store = fx.make_store(tmp_path / "rec_training.zarr")
    values = _values(tmp_path, store)
    Path(values["seed_intermediate"]).parent.mkdir()
    infer, seed, editable = definition.steps

    # infer: the script's own parser reads the chain's command line; a fake model runs.
    command = _command(infer, values)
    assert command[0] == infer.argv[0]
    script = fx.load_infer_script()
    args = script._parser().parse_args(command[1:])
    script.run(
        store=args.store, crop_run=args.crop_run, predictor=fx.FakePredictor(fx.default_plan()),
        recipe_id=args.prompt_recipe_id, score_threshold=args.score_threshold, output=args.output,
        model={"base_weights_path": str(args.base_weights), "base_weights_sha256": args.base_weights_sha256,
               "finetuned_state_path": str(args.finetuned_state),
               "finetuned_state_sha256": args.finetuned_state_sha256, "load_report": {}},
    )
    infer_digest = chain._validated(infer, values, None)
    assert len(infer_digest) == 64

    # seed and editable_run: the real commands' main() with the chain's arguments.
    command = _command(seed, values)
    assert command[:2] == ["-m", "fisheye.segmentation.seed_subject_masks_promptable"]
    assert seed_mod.main(command[2:]) == seed_mod.EXIT_DONE
    assert len(chain._validated(seed, values, None)) == 64
    assert Path(values["seed_run_path"]).is_dir()
    # Review finding S6: the seed check is bound to the sealed model identity and to infer's output.
    for key, wrong in (("model_base_weights_sha256", "c" * 64), ("sam3_identity_sha256", "d" * 64),
                       ("prompt_recipe_id", "sam3_text_prompts_v9"),
                       ("crop_pixel_contract", "decord_rgb_channel_mean_uint8"),
                       ("crop_source_compression", json.dumps(fx.LOSSLESS_COMPRESSION, sort_keys=True,
                                                              separators=(",", ":"))),
                       ("crop_row_naming", fx.row_naming_json(5, unnamed_rows=[0])),
                       ("seed_intermediate", str(tmp_path / "jobs" / "other.npz"))):
        with pytest.raises(probes.ProbeNotSatisfied):
            chain._validated(seed, {**values, key: wrong}, None)
    intermediate = Path(values["seed_intermediate"])
    original = intermediate.read_bytes()
    intermediate.write_bytes(original + b"\0")
    with pytest.raises(probes.ProbeNotSatisfied, match="intermediate now has sha256"):
        chain._validated(seed, values, None)
    intermediate.write_bytes(original)

    command = _command(editable, values)
    assert command[:2] == ["-m", "fisheye.utils.prepare_refined_subject_mask_run"]
    assert prepare_mod.main(command[2:]) == prepare_mod.EXIT_DONE
    digest = chain._validated(editable, values, None)
    assert len(digest) == 64 and chain._validated(editable, values, None) == digest
    assert Path(values["editable_run_path"]).is_dir()
    run = zarr.open_group(str(store), mode="r", use_consolidated=False)[
        "refined_subject_masks_runs/refined_seed_001"]
    seed_valid = zarr.open_group(str(store), mode="r", use_consolidated=False)[
        "subject_mask_runs/seed_001/seed_valid"]
    assert np.array_equal(run["seed_valid"][:], seed_valid[:])

    # Every step refuses a destination that exists.
    assert seed_mod.main(_command(seed, values)[2:]) == seed_mod.EXIT_REFUSED
    assert prepare_mod.main(_command(editable, values)[2:]) == prepare_mod.EXIT_REFUSED


def test_the_editable_run_check_refuses_a_run_from_another_seed_or_without_its_validity(tmp_path):
    store = fx.make_store(tmp_path / "rec_training.zarr")
    path = tmp_path / "seed.npz"
    fx.write_intermediate(store, path)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, path))
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, path, run_name="seed_002"))
    prepare_mod.prepare_refined_subject_mask_run(store, subject_run="seed_002", refined_run="refined_x")
    values = {"training_zarr": str(store), "editable_run": "refined_x", "seed_run": "seed_001"}
    with pytest.raises(probes.ProbeNotSatisfied, match="not the sealed seed run"):
        probes.refined_subject_mask_editable_run(values)
    values["seed_run"] = "seed_002"
    assert len(probes.refined_subject_mask_editable_run(values)) == 64
    group = zarr.open_group(str(store), mode="r+", use_consolidated=False)["refined_subject_masks_runs/refined_x"]
    del group.attrs["seed_validity"]
    with pytest.raises(probes.ProbeNotSatisfied, match="seed's validity"):
        probes.refined_subject_mask_editable_run(values)
    with pytest.raises(probes.ProbeNotSatisfied, match="absent"):
        probes.refined_subject_mask_editable_run({**values, "editable_run": "refined_missing"})


def test_the_editable_run_command_refuses_and_publishes_like_the_seed_command(tmp_path):
    store = fx.make_store(tmp_path / "c.zarr", consolidated=True)
    path = tmp_path / "c.npz"
    fx.write_intermediate(store, path)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, path))
    with pytest.raises(prepare_mod.PrepareRefused, match="source run is absent"):
        prepare_mod.prepare_refined_subject_mask_run(store, subject_run="nope", refined_run="r")
    with pytest.raises(prepare_mod.PrepareRefused, match="store is absent"):
        prepare_mod.prepare_refined_subject_mask_run(tmp_path / "none.zarr", subject_run="s", refined_run="r")
    summary = prepare_mod.prepare_refined_subject_mask_run(store, subject_run="seed_001", refined_run="r1")
    assert summary["seed_validity"]["source_run"] == "seed_001"
    view = zarr.open_group(str(store), mode="r", use_consolidated=True)
    assert view["refined_subject_masks_runs"]["r1"].attrs[RUN_COMPLETION_STATUS_ATTR] == "complete"
    with pytest.raises(prepare_mod.PrepareRefused, match="destination exists"):
        prepare_mod.prepare_refined_subject_mask_run(store, subject_run="seed_001", refined_run="r1")


def test_the_editable_run_does_not_take_latest_from_a_reviewed_run(tmp_path):
    """Review finding S8: readers of refined_subject_masks_runs latest keep the reviewed run."""

    from fisheye.tune import refined_subject_mask_review as review

    store = fx.make_store(tmp_path / "rec_training.zarr")
    path = tmp_path / "seed.npz"
    fx.write_intermediate(store, path)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, path))
    first = prepare_mod.prepare_refined_subject_mask_run(store, subject_run="seed_001", refined_run="reviewed")
    assert first["took_latest"] is True  # nothing approved yet: as before
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    parent = root["refined_subject_masks_runs"]
    assert parent.attrs["latest"] == "reviewed"
    review.apply_component_review_status(
        parent, "reviewed", parent["reviewed"], component_name="subject_body", state="approved",
        method="manual", intended_use="training", reviewer="pytest", notes=None, zarr_path=store,
    )
    before = {key: parent.attrs.get(key) for key in
              ("latest", "latest_complete", "refined_subject_mask_review_status_latest")}
    fx.write_intermediate(store, tmp_path / "seed2.npz")
    seed_mod.seed_subject_masks_promptable(
        store, **fx.seed_kwargs(store, tmp_path / "seed2.npz", run_name="seed_002"))
    second = prepare_mod.prepare_refined_subject_mask_run(store, subject_run="seed_002", refined_run="reseed")
    assert second["took_latest"] is False
    assert second["approved_components_elsewhere"] == ["reviewed/subject_body"]
    parent = zarr.open_group(str(store), mode="r", use_consolidated=False)["refined_subject_masks_runs"]
    assert {key: parent.attrs.get(key) for key in before} == before
    assert parent["reseed"].attrs[RUN_COMPLETION_STATUS_ATTR] == "complete"
    assert parent["reseed"].attrs["latest_publication"] == "withheld_by_writer"
    assert "latest_pending" not in dict(parent.attrs) or parent.attrs.get("latest_pending") != "reseed"
    assert len(probes.refined_subject_mask_editable_run(
        {"training_zarr": str(store), "editable_run": "reseed", "seed_run": "seed_002"})) == 64
    # Nor does an annotator's applied edit move latest to it.
    summary = review.write_refined_subject_mask_edit(
        store, refined_run="reseed", component_name="swim_bladder", roi_index=2,
        mask=fx.disk(fx.BLADDER_XY, 4).astype(np.uint8), expected_row_revision=0,
    )
    assert summary["ok"] is True
    parent = zarr.open_group(str(store), mode="r", use_consolidated=False)["refined_subject_masks_runs"]
    assert parent.attrs.get("latest") == before["latest"]
