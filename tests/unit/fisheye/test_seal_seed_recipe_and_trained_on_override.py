"""Sealing a mask seed with another seed recipe and with the recorded trained-on override.

Design: docs/design/2026-12-25-mask-seed-recipe-eyes-rostral-caudal/README.md.

A registered model names one prompt recipe and the crops it was trained on.
``--seed-recipe`` seals a seed written with another recipe of the same
prompts; ``--allow-crops-the-model-was-not-trained-on REASON`` seals a store
whose crop size or pixel contract name the model's record does not list, and
records that. The last section drives the whole chain from such a task with
the fake model: infer, seed, editable run, then the task builder and the
refined contract validator on the result.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.flow import chain
from fisheye.registry import promptable_mask_models as models
from fisheye.registry.db import Registry
from fisheye.segmentation import promptable_mask_prompt_recipes as recipes
from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.segmentation.subject_mask_seed_validation import (
    SEED_REASON_CODES,
    SubjectMaskSeedValidationError,
    parse_trained_on_override_json,
    rows_without_named_crop_pixels,
    validate_subject_mask_seed_run,
)
from fisheye.utils import prepare_refined_subject_mask_run as prepare_mod
from fisheye.utils import seal_subject_mask_seed_tasks as sealer
from fisheye.utils.validate_refined_subject_mask_contract import validate_refined_subject_mask_contract
from tests.unit.fisheye import _promptable_model_fixtures as mfx
from tests.unit.fisheye import _promptable_seed_fixtures as sfx
from tests.unit.fisheye.test_seal_subject_mask_seed_tasks import (  # noqa: F401
    DEFINITION,
    _repository_definition,
    _seed_store,
    _task,
)
from tests.unit.fisheye.test_seed_eyes_rostral_caudal import (
    BODY_MASK,
    EYE_1,
    FAR,
    LABELS,
    NEAR,
    NEW_RECIPE,
    SCHEMA_ID,
    TWO_EYES,
)

V1_RECIPE = "sam3_text_prompts_v1"
DEFAULT_PARAMETERS = {
    "rostral_distance_min": 2.0, "rostral_distance_max": 3.1, "caudal_distance_min": 4.1,
    "caudal_distance_max": 5.7, "chamber_min_distance_gap": 1.0, "eyes_area_ratio_max": 1.5,
    "eye_separation_over_sqrt_body_area_min": 0.18, "eye_separation_over_sqrt_body_area_max": 0.34,
}
NOT_USED = '{"used":false}'
REASON = "adult Danionella pilot: 896 px crops from the new recorder; seeds are reviewed by a person"
OTHER_CONTRACT = "danionella_recorder_luma_uint8_v0"
# Key order as the registry returns the model's record.
MODEL_CROPS = [{"pixel_contract": mfx.CONTRACT, "roi_height": 384, "roi_width": 384}]
# Crops of another size than any the model fixture lists, and not square.
HEIGHT, WIDTH = 80, 96
ROWS = 6
FISH = [(BODY_MASK, 0.9)]
PLAN = {
    0: {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(FAR, 0.9), (NEAR, 0.8)]},
    1: {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(NEAR, 0.9)]},
    2: {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(FAR, 0.9)]},
    3: {"fish": FISH, "eye": [(EYE_1, 0.8)], "swim bladder": [(NEAR, 0.9), (FAR, 0.8)]},
    4: {"fish": FISH, "eye": TWO_EYES},
    5: {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(NEAR, 0.9), (FAR, 0.8)]},
}
# seed_valid per row for body, eyes_both, rostral, caudal, when every row is named.
EXPECTED_VALID = np.array([
    [1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 1], [1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=bool)


def _canvas(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """A 64 px fixture mask placed in a crop of ``shape`` (offset 8 rows, 16 columns)."""

    if shape == mask.shape:
        return mask
    out = np.zeros(shape, dtype=bool)
    out[8:8 + mask.shape[0], 16:16 + mask.shape[1]] = mask
    return out


class _Predictor:
    """The fake model on crops of any size: planned detections per row."""

    def __init__(self, plan, shape):
        self.plan, self.shape, self.calls = plan, shape, 0

    def predict(self, image, prompts):
        assert tuple(np.asarray(image).shape) == self.shape
        row, self.calls = self.calls, self.calls + 1
        out = {}
        for text in prompts:
            entries = self.plan.get(row, {}).get(text, [])
            masks = (np.stack([_canvas(mask, self.shape) for mask, _score in entries]) if entries
                     else np.zeros((0, *self.shape), dtype=bool))
            scores = np.asarray([score for _mask, score in entries], dtype=np.float32)
            out[text] = (masks.astype(np.float32) * 0.9 + 0.05, masks, scores)
        return out


def _other_recorder_store(path: Path, payload: bytes) -> Path:
    """Crops of 80 x 96 px with a declared pixel contract of another name and no compression record."""

    sfx.make_store(path, rows=ROWS, seed=len(payload))
    root = zarr.open_group(str(path), mode="r+", use_consolidated=False)
    root.attrs["zarr_purpose"] = "training"  # as a real training store; the task builder reads it
    crop = root["crop_runs"][sfx.CROP_RUN]
    del crop["roi_images"]
    crop.create_array("roi_images", data=np.random.default_rng(1).integers(
        0, 255, size=(ROWS, HEIGHT, WIDTH), dtype=np.uint8))
    crop.attrs["roi_pixel_contract"] = {"name": OTHER_CONTRACT}
    return path


def _rows_store(path: Path, payload: bytes) -> Path:
    sfx.make_store(path, rows=ROWS, seed=len(payload))
    return path


def _world(tmp_path: Path, *, make_store=_seed_store, trained_on=None) -> dict:
    world = mfx.make_world(tmp_path, make_store=make_store)
    world["manifest"]["trained_on_crops"] = trained_on or [
        {"roi_height": sfx.SIZE, "roi_width": sfx.SIZE, "pixel_contract": mfx.CONTRACT}]
    registry = Registry(world["registry"])
    try:
        models.plan_and_register_promptable_mask_model(registry.conn, world["manifest"])
    finally:
        registry.close()
    world["campaign"] = tmp_path / "campaign"
    world["jobs"] = tmp_path / "jobs"
    world["jobs"].mkdir()
    return world


@pytest.fixture
def world(tmp_path: Path) -> dict:
    """The model was trained on the stores' crops (64 px, the shared contract name)."""

    return _world(tmp_path)


def _seal(world: dict, **overrides):
    kwargs = dict(
        registry=world["registry"], campaign_dir=world["campaign"], intermediate_dir=world["jobs"],
        stores=[world["store_a"]], crop_run=sfx.CROP_RUN, model_run_id=mfx.RUN_ID,
        model_weights_sha256=mfx.sha(world["weights"]), seed_run="seed_001", editable_run="refined_seed_001",
    )
    kwargs.update(overrides)
    return sealer.seal(**kwargs)


def _cli(world: dict, *extra: str) -> list[str]:
    return ["--registry", str(world["registry"]), "--campaign-dir", str(world["campaign"]),
            "--intermediate-dir", str(world["jobs"]), "--training-zarr", str(world["store_a"]),
            "--crop-run", sfx.CROP_RUN, "--model-run-id", mfx.RUN_ID,
            "--model-weights-sha256", mfx.sha(world["weights"]),
            "--seed-run", "seed_001", "--editable-run", "refined_seed_001", *extra]


def _crop(world, mode="r+"):
    return zarr.open_group(str(world["store_a"]), mode=mode, use_consolidated=False)["crop_runs"][sfx.CROP_RUN]


# --- which recipe a seed uses -----------------------------------------------------


def test_without_the_option_the_seed_recipe_is_the_models(world) -> None:
    result = _seal(world)
    values = _task(world)["values"]
    assert values["prompt_recipe_id"] == values["seed_recipe_id"] == V1_RECIPE
    assert values["trained_on_override"] == NOT_USED
    assert values["seed_rule_parameters"] == "{}" and result["seed_rule_parameters"] == {}
    assert (result["prompt_recipe_id"], result["seed_recipe_id"]) == (V1_RECIPE, V1_RECIPE)
    assert result["seed_recipe"] == recipes.prompt_recipe(V1_RECIPE).as_record()
    report = result["sealed"][0]
    assert report["seed_label_schema_id"] == "subject_v1_lr"
    assert report["trained_on_override"] == {"used": False} and report["trained_on_override_note"] == ""
    # Naming the model's own recipe is the same decision: the same task.
    _seal(world, seed_recipe=V1_RECIPE)


def test_a_recipe_with_the_models_prompts_is_sealed_beside_the_models(world) -> None:
    before = mfx.sha(world["registry"])
    result = _seal(world, seed_recipe=NEW_RECIPE)
    assert mfx.sha(world["registry"]) == before  # the registration is read, never changed
    values = _task(world)["values"]
    assert set(values) == set(DEFINITION.task_keys) and len(values) == 26
    assert (values["prompt_recipe_id"], values["seed_recipe_id"]) == (V1_RECIPE, NEW_RECIPE)
    assert (values["score_threshold"], values["part_outside_body_max_fraction"]) == ("0.5", "0.2")
    assert (result["prompt_recipe_id"], result["seed_recipe_id"]) == (V1_RECIPE, NEW_RECIPE)
    # The report carries the recipe's rules, so the sealing output says what the seed will be.
    assert result["seed_recipe"]["seed_rules"]["default_parameters"]["rostral_distance_max"] == 3.1
    assert json.loads(values["seed_rule_parameters"]) == result["seed_rule_parameters"] == DEFAULT_PARAMETERS
    assert result["seed_rule_parameters_not_default"] == {}
    assert result["sealed"][0]["seed_label_schema_id"] == SCHEMA_ID
    # The infer step is given the model's recipe (its prompts); the seed step both.
    infer, seed, _editable = DEFINITION.steps
    infer_argv = chain.job_argv(infer, values)
    assert infer_argv[infer_argv.index("--prompt-recipe-id") + 1] == V1_RECIPE and NEW_RECIPE not in infer_argv
    seed_argv = chain.job_argv(seed, values)
    assert seed_argv[seed_argv.index("--prompt-recipe-id") + 1] == V1_RECIPE
    assert seed_argv[seed_argv.index("--seed-recipe-id") + 1] == NEW_RECIPE
    assert seed_argv[seed_argv.index("--trained-on-override") + 1] == NOT_USED
    # Another recipe is another task: this campaign's task is not replaced.
    with pytest.raises(FileExistsError, match="different content"):
        _seal(world)


def test_an_unknown_recipe_and_a_recipe_with_other_prompts_are_refused(world, monkeypatch) -> None:
    with pytest.raises(sealer.SealRefused, match="unknown prompt recipe 'sam3_text_prompts_v9'"):
        _seal(world, seed_recipe="sam3_text_prompts_v9")
    other = recipes.PromptRecipe(
        recipe_id="other_phrases_v1", version=1,
        prompts=(("fish", "danionella"), ("eye", "eye"), ("swim_bladder", "swim bladder")),
        default_score_threshold=0.5, default_part_outside_body_max_fraction=0.2, eyes_overlap_max_iou=0.05,
        layout=recipes.LAYOUT_EYES_ROSTRAL_CAUDAL, swim_bladders_overlap_max_iou=0.05,
        chamber_min_distance_gap=1.0, rostral_distance_window=(2.0, 3.1), caudal_distance_window=(4.1, 5.7),
        eyes_area_ratio_max=1.5, eye_separation_over_sqrt_body_area_range=(0.18, 0.34))
    monkeypatch.setitem(recipes.PROMPT_RECIPE_DEFINITIONS, other.recipe_id, other)
    with pytest.raises(sealer.SealRefused, match="must have the same prompts") as refusal:
        _seal(world, seed_recipe=other.recipe_id)
    assert "danionella" in str(refusal.value) and V1_RECIPE in str(refusal.value)
    assert not (world["campaign"] / "tasks").exists()


def test_the_recipe_option_on_the_command_line(world, capsys, monkeypatch) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    assert sealer.main(_cli(world, "--seed-recipe", "sam3_text_prompts_v9")) == 65
    assert "unknown prompt recipe" in capsys.readouterr().err
    assert sealer.main(_cli(world, "--seed-recipe", NEW_RECIPE)) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["seed_recipe_id"] == NEW_RECIPE and out["prompt_recipe_id"] == V1_RECIPE
    assert _task(world)["values"]["seed_recipe_id"] == NEW_RECIPE


# --- the recorded trained-on override -----------------------------------------------


def test_a_wrong_size_and_a_wrong_contract_name_are_refused_without_the_option_as_before(tmp_path) -> None:
    world = _world(tmp_path, trained_on=MODEL_CROPS)
    with pytest.raises(sealer.SealRefused) as refusal:
        _seal(world)
    # The refusal is the one it always was.
    assert str(refusal.value) == (
        f"{world['store_a']}: crops of 64x64 px with pixel contract {mfx.CONTRACT!r} are not ones model "
        f"{mfx.RUN_ID!r} was trained on ({MODEL_CROPS})")
    world_named = _world(tmp_path / "named")
    _crop(world_named).attrs["roi_pixel_contract"] = {"name": OTHER_CONTRACT}
    with pytest.raises(sealer.SealRefused, match=f"pixel contract {OTHER_CONTRACT!r} are not ones model"):
        _seal(world_named)
    for item in (world, world_named):
        assert not (item["campaign"] / "tasks").exists()


@pytest.mark.parametrize("case", ["size", "name"])
def test_with_the_option_the_store_is_sealed_and_the_override_recorded(tmp_path, case) -> None:
    if case == "size":
        world = _world(tmp_path, trained_on=MODEL_CROPS)
        trained_on, contract = MODEL_CROPS, mfx.CONTRACT
    else:
        world = _world(tmp_path)
        _crop(world).attrs["roi_pixel_contract"] = {"name": OTHER_CONTRACT}
        trained_on = [{"pixel_contract": mfx.CONTRACT, "roi_height": 64, "roi_width": 64}]
        contract = OTHER_CONTRACT
    result = _seal(world, allow_crops_the_model_was_not_trained_on=f"  {REASON} ")
    record = {
        "used": True, "reason": REASON, "model_trained_on_crops": trained_on,
        "store_crop": {"roi_height": 64, "roi_width": 64, "pixel_contract": contract,
                       "compression_status": "not_recorded"},
    }
    values = _task(world)["values"]
    assert values["trained_on_override"] == json.dumps(record, sort_keys=True, separators=(",", ":"))
    assert parse_trained_on_override_json(values["trained_on_override"]) == record
    assert values["crop_pixel_contract"] == contract
    report = result["sealed"][0]
    assert report["trained_on_override"] == record
    for part in ("64x64 px", repr(contract), "compression status 'not_recorded'", str(trained_on), REASON):
        assert part in report["trained_on_override_note"]
    # The same decision seals the same task; without the option it is refused, and
    # another reason is another task.
    _seal(world, allow_crops_the_model_was_not_trained_on=REASON)
    with pytest.raises(sealer.SealRefused, match="not ones model"):
        _seal(world)
    with pytest.raises(FileExistsError, match="different content"):
        _seal(world, allow_crops_the_model_was_not_trained_on="another reason")


def test_the_override_is_not_used_for_a_store_the_model_was_trained_on(world) -> None:
    result = _seal(world, allow_crops_the_model_was_not_trained_on=REASON)
    assert _task(world)["values"]["trained_on_override"] == NOT_USED
    assert result["sealed"][0]["trained_on_override"] == {"used": False}
    # So it is the task sealed without the option.
    _seal(world)


def test_a_crop_run_with_no_pixel_contract_is_refused_with_the_option_too(tmp_path) -> None:
    world = _world(tmp_path, trained_on=MODEL_CROPS)
    del _crop(world).attrs["roi_pixel_contract"]
    for kwargs in ({}, {"allow_crops_the_model_was_not_trained_on": REASON}):
        with pytest.raises(sealer.SealRefused, match="declares no pixel contract"):
            _seal(world, **kwargs)
    with pytest.raises(sealer.SealRefused, match="needs a reason"):
        _seal(world, allow_crops_the_model_was_not_trained_on="   ")
    assert not (world["campaign"] / "tasks").exists()


def test_the_override_on_the_command_line_is_reported_on_stderr(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    world = _world(tmp_path, trained_on=MODEL_CROPS)
    assert sealer.main(_cli(world)) == 65
    assert "not ones model" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        sealer.main(_cli(world, "--allow-crops-the-model-was-not-trained-on"))  # no reason
    capsys.readouterr()
    assert sealer.main(_cli(world, "--allow-crops-the-model-was-not-trained-on", REASON)) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)["sealed"][0]
    assert report["trained_on_override"]["used"] is True and report["trained_on_override"]["reason"] == REASON
    assert "note: recA_training: OVERRIDE USED: crops of 64x64 px" in captured.err
    assert REASON in captured.err and str(MODEL_CROPS) in captured.err
    assert "compression status 'not_recorded'" in captured.err


def test_a_malformed_override_is_not_a_sealed_value() -> None:
    record = {"used": True, "reason": REASON, "model_trained_on_crops": MODEL_CROPS,
              "store_crop": {"roi_height": 64, "roi_width": 64, "pixel_contract": mfx.CONTRACT,
                             "compression_status": "not_recorded"}}
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    assert parse_trained_on_override_json(canonical) == record
    assert parse_trained_on_override_json(NOT_USED) is None
    trained = {**record, "store_crop": {**record["store_crop"], "roi_height": 384, "roi_width": 384}}
    for bad in ("yes", json.dumps(record), '{"used": false}',
                json.dumps({**record, "used": False}, sort_keys=True, separators=(",", ":")),
                json.dumps({**record, "reason": " "}, sort_keys=True, separators=(",", ":")),
                json.dumps({key: value for key, value in record.items() if key != "store_crop"},
                           sort_keys=True, separators=(",", ":")),
                # A crop the model was trained on needs no override.
                json.dumps(trained, sort_keys=True, separators=(",", ":"))):
        with pytest.raises(ValueError):
            parse_trained_on_override_json(bad)


# --- the chain, from a sealed task ---------------------------------------------------


def _run_infer(world: dict, values: dict, shape: tuple[int, int]) -> None:
    infer = DEFINITION.steps[0]
    command = chain.job_argv(infer, values)
    command = command[command.index("--") + 1:]
    script = sfx.load_infer_script()
    args = script._parser().parse_args(command[1:])
    assert args.prompt_recipe_id == V1_RECIPE
    script.run(
        store=args.store, crop_run=args.crop_run, predictor=_Predictor(PLAN, shape),
        recipe_id=args.prompt_recipe_id, score_threshold=args.score_threshold, output=args.output,
        model={"base_weights_path": str(args.base_weights), "base_weights_sha256": args.base_weights_sha256,
               "finetuned_state_path": str(args.finetuned_state),
               "finetuned_state_sha256": args.finetuned_state_sha256, "load_report": {}},
    )
    assert len(chain._validated(infer, values, None)) == 64


def _plan_masks(store, out: Path, component: str) -> tuple[dict, dict]:
    from fisheye.labeling.selection import __main__ as cli

    out.mkdir(parents=True, exist_ok=True)
    record, tasks = out / f"{component}.selection.json", out / f"{component}.tasks.json"
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        assert cli.main([
            "plan-masks", "--source", str(store), "--subject-run", "seed_001", "--component", component,
            "--count", str(ROWS), "--no-swim-bouts", "--refined-run", "refined_seed_001",
            "--split-empty-seed", "--output", str(record), "--tasks-output", str(tasks),
        ]) == 0
    return json.loads(buffer.getvalue()), json.loads(tasks.read_text())


@pytest.mark.parametrize("case", ["another_recorder_80x96", "acquisition_crops_with_an_unnamed_row"])
def test_a_sealed_task_drives_the_chain_to_an_editable_run_of_the_new_schema(tmp_path, case) -> None:
    if case == "another_recorder_80x96":
        # Another size AND another declared contract name than the model lists.
        world = _world(tmp_path, make_store=_other_recorder_store, trained_on=MODEL_CROPS)
        shape, contract, unnamed, status = (HEIGHT, WIDTH), OTHER_CONTRACT, [], "not_recorded"
    else:
        # Constant-QP acquisition crops of another size, one full-frame fallback row.
        world = _world(tmp_path, make_store=_rows_store, trained_on=MODEL_CROPS)
        sfx.stamp_acquisition_crop_attrs(world["store_a"], qp=29)
        sfx.mark_fallback_rows(world["store_a"], [5])
        shape, contract, unnamed, status = (sfx.SIZE, sfx.SIZE), mfx.CONTRACT, [5], "recorded"
    store = world["store_a"]
    with pytest.raises(sealer.SealRefused, match="not ones model"):
        _seal(world, seed_recipe=NEW_RECIPE)
    _seal(world, seed_recipe=NEW_RECIPE, allow_crops_the_model_was_not_trained_on=REASON)
    values = _task(world)["values"]
    override = {
        "used": True, "reason": REASON, "model_trained_on_crops": MODEL_CROPS,
        "store_crop": {"roi_height": shape[0], "roi_width": shape[1], "pixel_contract": contract,
                       "compression_status": status}}
    assert json.loads(values["trained_on_override"]) == override
    assert (values["prompt_recipe_id"], values["seed_recipe_id"]) == (V1_RECIPE, NEW_RECIPE)

    infer, seed, editable = DEFINITION.steps
    _run_infer(world, values, shape)
    command = chain.job_argv(seed, values)
    assert seed_mod.main(command[command.index("--") + 3:]) == seed_mod.EXIT_DONE
    seed_digest = chain._validated(seed, values, None)
    assert len(seed_digest) == 64
    # The seed check holds the run to the sealed recipe and the sealed override.
    for key, other in (("seed_recipe_id", V1_RECIPE), ("trained_on_override", NOT_USED),
                       ("trained_on_override", json.dumps({**override, "reason": "other"}, sort_keys=True,
                                                          separators=(",", ":")))):
        with pytest.raises(chain.ProbeNotSatisfied, match="the task sealed"):
            chain._validated(seed, {**values, key: other}, None)

    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    seed_run = root["subject_mask_runs/seed_001"]
    attrs = dict(seed_run.attrs)
    assert attrs["label_schema_id"] == SCHEMA_ID and attrs["mask_labels"] == list(LABELS)
    assert tuple(seed_run["masks_roi"].shape) == (ROWS, 4, *shape)
    assert np.asarray(seed_run["available_channels"][:]).all()
    assert attrs["seed_trained_on_override"] == override
    assert attrs["run_provenance"]["params"]["trained_on_override"] == override
    binding = attrs["seed_model_binding"]
    assert (binding["prompt_recipe_id"], binding["seed_recipe_id"]) == (V1_RECIPE, NEW_RECIPE)
    assert attrs["seed_crop_source"]["pixel_contract"] == contract
    expected = EXPECTED_VALID.copy()
    expected[unnamed] = False
    np.testing.assert_array_equal(seed_run["seed_valid"][:], expected)
    reasons = np.asarray(seed_run["seed_reason_code"][:])
    assert (reasons[unnamed] == SEED_REASON_CODES["crop_pixels_not_named"]).all()
    # Rostral is the nearer instance, wherever the crop is larger than the fixture masks.
    np.testing.assert_array_equal(seed_run["masks_roi"][0, 2].astype(bool), _canvas(NEAR, shape))
    np.testing.assert_array_equal(seed_run["masks_roi"][0, 3].astype(bool), _canvas(FAR, shape))

    command = chain.job_argv(editable, values)
    assert prepare_mod.main(command[command.index("--") + 3:]) == prepare_mod.EXIT_DONE
    assert len(chain._validated(editable, values, None)) == 64
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    refined = root["refined_subject_masks_runs/refined_seed_001"]
    assert refined.attrs["label_schema_id"] == SCHEMA_ID and refined.attrs["mask_labels"] == list(LABELS)
    np.testing.assert_array_equal(refined["seed_valid"][:], expected)
    np.testing.assert_array_equal(refined["masks_roi"][:], seed_run["masks_roi"][:])
    # The run a person reviews carries the override and the seed it came from.
    assert refined.attrs["seed_trained_on_override"] == override
    assert refined.attrs["seed_trained_on_override_source"] == {
        "source_stage": "subject_mask_runs", "source_run": "seed_001"}
    assert "eye_geometry" not in refined and "component_contours_components" not in refined.attrs
    summary = validate_refined_subject_mask_contract(store, run_name="refined_seed_001")
    assert summary["valid"] is True, summary["errors"]
    assert summary["label_schema_id"] == SCHEMA_ID and summary["required_components"] == list(LABELS)
    assert rows_without_named_crop_pixels(root, "refined_seed_001") == unnamed

    # The task builder, for each of the four components, with the empty seeds split off.
    named = [row for row in range(ROWS) if row not in unnamed]
    for index, component in enumerate(LABELS):
        planned, manifest = _plan_masks(store, tmp_path / "labeling", component)
        assert planned["rows_without_named_crop_pixels"] == unnamed
        empty = [row for row in named if not expected[row, index]]
        assert sorted(planned["empty_seed_rows"]) == empty, component
        in_tasks = sorted(row for task in manifest["tasks"] for row in task["scope"]["target_roi_indices"])
        assert in_tasks == named, component

    # The seed still validates after the editable run was made, to the same evidence.
    assert chain._validated(seed, values, None) == seed_digest


def test_the_seed_step_refuses_an_override_that_no_longer_describes_the_crop_run(tmp_path) -> None:
    world = _world(tmp_path, make_store=_rows_store, trained_on=MODEL_CROPS)
    _seal(world, seed_recipe=NEW_RECIPE, allow_crops_the_model_was_not_trained_on=REASON)
    values = _task(world)["values"]
    _run_infer(world, values, (sfx.SIZE, sfx.SIZE))
    record = json.loads(values["trained_on_override"])
    record["store_crop"]["roi_height"] = 896
    changed = json.dumps(record, sort_keys=True, separators=(",", ":"))
    command = chain.job_argv(DEFINITION.steps[1], {**values, "trained_on_override": changed})
    assert seed_mod.main(command[command.index("--") + 3:]) == seed_mod.EXIT_REFUSED
    command = chain.job_argv(DEFINITION.steps[1], {**values, "trained_on_override": '{"used": false}'})
    assert seed_mod.main(command[command.index("--") + 3:]) == seed_mod.EXIT_REFUSED
    assert not (world["store_a"] / "subject_mask_runs").exists()


def test_the_validator_holds_a_run_to_its_override_record(tmp_path) -> None:
    world = _world(tmp_path, make_store=_rows_store, trained_on=MODEL_CROPS)
    _seal(world, seed_recipe=NEW_RECIPE, allow_crops_the_model_was_not_trained_on=REASON)
    values = _task(world)["values"]
    _run_infer(world, values, (sfx.SIZE, sfx.SIZE))
    command = chain.job_argv(DEFINITION.steps[1], values)
    assert seed_mod.main(command[command.index("--") + 3:]) == seed_mod.EXIT_DONE
    store = world["store_a"]

    def validate(**overrides):
        kwargs = dict(run="seed_001", crop_run=sfx.CROP_RUN, model_run_id=mfx.RUN_ID,
                      weights_sha256=values["model_weights_sha256"], model_status_at_seal="awaiting_promotion")
        kwargs.update(overrides)
        return validate_subject_mask_seed_run(store, **kwargs)

    with_override = validate()
    assert validate(trained_on_override=values["trained_on_override"]) == with_override
    run = zarr.open_group(str(store), mode="r+", use_consolidated=False)["subject_mask_runs/seed_001"]
    record = dict(run.attrs["seed_trained_on_override"])
    for changed, message in (
        ({**record, "store_crop": {**record["store_crop"], "roi_height": 896}}, "describes crops"),
        ({**record, "store_crop": {**record["store_crop"], "pixel_contract": OTHER_CONTRACT}}, "describes crops"),
        ({**record, "store_crop": {**record["store_crop"], "compression_status": "recorded"}}, "describes crops"),
        ({**record, "reason": ""}, "carries no reason"),
        ({**record, "used": False}, "was not used"),
        ({key: value for key, value in record.items() if key != "model_trained_on_crops"}, "must hold exactly"),
        ({**record, "model_trained_on_crops": [{"roi_height": 64, "roi_width": 64,
                                                "pixel_contract": mfx.CONTRACT}]}, "no override is needed"),
    ):
        run.attrs["seed_trained_on_override"] = changed
        with pytest.raises(SubjectMaskSeedValidationError, match=message):
            validate()
    # The record is part of the evidence: a run without it is another run, and
    # one a task that sealed the override does not accept.
    del run.attrs["seed_trained_on_override"]
    assert validate() != with_override
    with pytest.raises(SubjectMaskSeedValidationError, match="trained-on override None; the task sealed"):
        validate(trained_on_override=values["trained_on_override"])
    assert len(validate(trained_on_override=NOT_USED)) == 64


# --- the override on the editable run ---------------------------------------------------


def _chain_to_editable(world: dict, plan=None, shape=(sfx.SIZE, sfx.SIZE), **seal_kwargs) -> dict:
    _seal(world, **seal_kwargs)
    values = _task(world)["values"]
    infer, seed, editable = DEFINITION.steps
    command = chain.job_argv(infer, values)
    command = command[command.index("--") + 1:]
    script = sfx.load_infer_script()
    args = script._parser().parse_args(command[1:])
    predictor = sfx.FakePredictor(sfx.default_plan()) if plan is None else _Predictor(plan, shape)
    script.run(
        store=args.store, crop_run=args.crop_run, predictor=predictor,
        recipe_id=args.prompt_recipe_id, score_threshold=args.score_threshold, output=args.output,
        model={"base_weights_path": str(args.base_weights), "base_weights_sha256": args.base_weights_sha256,
               "finetuned_state_path": str(args.finetuned_state),
               "finetuned_state_sha256": args.finetuned_state_sha256, "load_report": {}},
    )
    command = chain.job_argv(seed, values)
    assert seed_mod.main(command[command.index("--") + 3:]) == seed_mod.EXIT_DONE
    assert len(chain._validated(seed, values, None)) == 64
    command = chain.job_argv(editable, values)
    assert prepare_mod.main(command[command.index("--") + 3:]) == prepare_mod.EXIT_DONE
    return values


def _refined(world, mode="r"):
    return zarr.open_group(str(world["store_a"]), mode=mode, use_consolidated=False)[
        "refined_subject_masks_runs/refined_seed_001"]


OVERRIDE_ATTRS = ("seed_trained_on_override", "seed_trained_on_override_source")


def test_the_left_right_recipe_with_the_override_carries_the_record_to_the_editable_run(tmp_path) -> None:
    """The model's own recipe on crops it was not trained on: sealed, seeded, and said on both runs."""

    world = _world(tmp_path, trained_on=MODEL_CROPS)
    values = _chain_to_editable(world, allow_crops_the_model_was_not_trained_on=REASON)
    assert values["seed_recipe_id"] == values["prompt_recipe_id"] == V1_RECIPE
    record = json.loads(values["trained_on_override"])
    assert record["used"] is True and record["store_crop"]["roi_height"] == sfx.SIZE
    root = zarr.open_group(str(world["store_a"]), mode="r", use_consolidated=False)
    seed_run, refined = root["subject_mask_runs/seed_001"], _refined(world)
    assert seed_run.attrs["label_schema_id"] == "subject_v1_lr"
    assert "seed_recipe_id" not in seed_run.attrs["seed_model_binding"]
    assert seed_run.attrs["seed_trained_on_override"] == record
    assert refined.attrs["label_schema_id"] == "subject_v1_lr"
    assert refined.attrs["seed_trained_on_override"] == record
    assert refined.attrs["seed_trained_on_override_source"] == {
        "source_stage": "subject_mask_runs", "source_run": "seed_001"}
    editable = DEFINITION.steps[2]
    digest = chain._validated(editable, values, None)
    assert len(digest) == 64

    # The editable step's check: the record must be the seed's, and name the seed.
    writable = _refined(world, "r+")
    for name, changed in (
        ("seed_trained_on_override", {**record, "reason": "another reason"}),
        ("seed_trained_on_override", {**record, "used": False}),
        ("seed_trained_on_override_source", {"source_stage": "subject_mask_runs", "source_run": "seed_002"}),
    ):
        kept = writable.attrs[name]
        writable.attrs[name] = changed
        with pytest.raises(chain.ProbeNotSatisfied, match="does not carry its seed's trained-on override"):
            chain._validated(editable, values, None)
        writable.attrs[name] = kept
    assert chain._validated(editable, values, None) == digest
    for name in OVERRIDE_ATTRS:
        kept = writable.attrs[name]
        del writable.attrs[name]
        with pytest.raises(chain.ProbeNotSatisfied, match="does not carry its seed's trained-on override"):
            chain._validated(editable, values, None)
        writable.attrs[name] = kept
    assert chain._validated(editable, values, None) == digest


def test_an_editable_run_of_a_seed_without_the_override_carries_none(world) -> None:
    values = _chain_to_editable(world, allow_crops_the_model_was_not_trained_on=REASON)
    assert values["trained_on_override"] == NOT_USED  # the model was trained on these crops
    root = zarr.open_group(str(world["store_a"]), mode="r", use_consolidated=False)
    assert "seed_trained_on_override" not in root["subject_mask_runs/seed_001"].attrs
    refined = _refined(world)
    assert not set(OVERRIDE_ATTRS) & set(refined.attrs)
    editable = DEFINITION.steps[2]
    assert len(chain._validated(editable, values, None)) == 64
    # A record on the editable run that its seed does not have is refused.
    writable = _refined(world, "r+")
    writable.attrs["seed_trained_on_override"] = {"used": True, "reason": "x"}
    with pytest.raises(chain.ProbeNotSatisfied, match="does not carry its seed's trained-on override"):
        chain._validated(editable, values, None)


# --- seed rule parameters: recipe defaults, sealed per campaign ---------------------------


def _canonical(parameters: dict) -> str:
    return json.dumps(parameters, sort_keys=True, separators=(",", ":"))


# Row 4: one instance at d = 3.5, between the default windows.
BETWEEN_PLAN = {**{row: PLAN[row] for row in range(4)},
                4: {"fish": FISH, "eye": TWO_EYES, "swim bladder": [(sfx.disk((17, 32), 2), 0.9)]}}


def test_given_parameters_are_sealed_reported_and_seed_the_rows_they_allow(world) -> None:
    given = {"rostral_distance_max": 3.6, "caudal_distance_min": 4.0}
    with pytest.raises(sealer.SealRefused, match="has no seed rule parameters"):
        _seal(world, seed_rule_parameters=given)  # the model's left/right recipe has none
    assert not (world["campaign"] / "tasks").exists()
    result = _seal(world, seed_recipe=NEW_RECIPE, seed_rule_parameters=given)
    effective = {**DEFAULT_PARAMETERS, **given}
    values = _task(world)["values"]
    assert values["seed_rule_parameters"] == _canonical(effective)
    differing = {"rostral_distance_max": {"default": 3.1, "sealed": 3.6},
                 "caudal_distance_min": {"default": 4.1, "sealed": 4.0}}
    for report in (result, result["sealed"][0]):
        assert report["seed_rule_parameters"] == effective
        assert report["seed_rule_parameter_defaults"] == DEFAULT_PARAMETERS
        assert report["seed_rule_parameters_not_default"] == differing
    # The defaults are another task.
    with pytest.raises(FileExistsError, match="different content"):
        _seal(world, seed_recipe=NEW_RECIPE)

    infer, seed, editable = DEFINITION.steps
    _run_infer_plan(world, values, BETWEEN_PLAN)
    command = chain.job_argv(seed, values)
    assert command[command.index("--seed-rule-parameters") + 1] == values["seed_rule_parameters"]
    assert seed_mod.main(command[command.index("--") + 3:]) == seed_mod.EXIT_DONE
    assert len(chain._validated(seed, values, None)) == 64
    run = zarr.open_group(str(world["store_a"]), mode="r", use_consolidated=False)["subject_mask_runs/seed_001"]
    # Row 4 (d = 3.5) is rostral under the sealed window; under the default it is nobody's.
    assert np.asarray(run["seed_valid"][4]).tolist() == [True, True, True, False]
    binding = run.attrs["seed_model_binding"]
    assert binding["seed_rule_parameters"] == effective
    assert binding["seed_rules"]["default_parameters"] == DEFAULT_PARAMETERS
    assert run.attrs["chamber_assignment"]["parameters_overridden"] == {
        "rostral_distance_max": {"default": 3.1, "effective": 3.6},
        "caudal_distance_min": {"default": 4.1, "effective": 4.0}}
    # The seed check holds the run to the sealed parameters, not to the defaults.
    with pytest.raises(chain.ProbeNotSatisfied, match="seed rule parameters .* the task sealed"):
        chain._validated(seed, {**values, "seed_rule_parameters": _canonical(DEFAULT_PARAMETERS)}, None)


def _run_infer_plan(world: dict, values: dict, plan: dict) -> None:
    infer = DEFINITION.steps[0]
    command = chain.job_argv(infer, values)
    command = command[command.index("--") + 1:]
    script = sfx.load_infer_script()
    args = script._parser().parse_args(command[1:])
    script.run(
        store=args.store, crop_run=args.crop_run, predictor=_Predictor(plan, (sfx.SIZE, sfx.SIZE)),
        recipe_id=args.prompt_recipe_id, score_threshold=args.score_threshold, output=args.output,
        model={"base_weights_path": str(args.base_weights), "base_weights_sha256": args.base_weights_sha256,
               "finetuned_state_path": str(args.finetuned_state),
               "finetuned_state_sha256": args.finetuned_state_sha256, "load_report": {}},
    )


def test_the_default_parameters_leave_that_row_unseeded(world) -> None:
    _seal(world, seed_recipe=NEW_RECIPE)
    values = _task(world)["values"]
    assert json.loads(values["seed_rule_parameters"]) == DEFAULT_PARAMETERS
    _run_infer_plan(world, values, BETWEEN_PLAN)
    command = chain.job_argv(DEFINITION.steps[1], values)
    assert seed_mod.main(command[command.index("--") + 3:]) == seed_mod.EXIT_DONE
    run = zarr.open_group(str(world["store_a"]), mode="r", use_consolidated=False)["subject_mask_runs/seed_001"]
    assert np.asarray(run["seed_valid"][4]).tolist() == [True, True, False, False]
    assert np.asarray(run["seed_reason_code"][4, 2:]).tolist() == [SEED_REASON_CODES["chamber_ambiguous"]] * 2
    assert run.attrs["chamber_assignment"]["parameters_overridden"] == {}


@pytest.mark.parametrize("given, message", [
    ({"rostral_window": 3.0}, "has no seed rule parameter \\['rostral_window'\\]"),
    ({"rostral_distance_min": 3.1}, "rostral_distance_min < rostral_distance_max"),
    ({"rostral_distance_min": 3.5}, "rostral_distance_min < rostral_distance_max"),
    ({"caudal_distance_max": 4.0}, "caudal_distance_min < caudal_distance_max"),
    ({"rostral_distance_max": 4.1}, "windows overlap"),
    ({"rostral_distance_max": 4.5}, "windows overlap"),
    ({"caudal_distance_min": 3.0}, "windows overlap"),
    ({"eye_separation_over_sqrt_body_area_min": 0.4}, "eye separation range"),
    ({"eyes_area_ratio_max": 0.9}, "at least 1"),
    ({"chamber_min_distance_gap": -1.0}, "must not be negative"),
    ({"eyes_area_ratio_max": float("nan")}, "finite number"),
    ({"eyes_area_ratio_max": "1.5"}, "finite number"),
    ({"eyes_area_ratio_max": True}, "finite number"),
])
def test_parameters_that_cannot_be_sealed_are_refused(world, given, message) -> None:
    with pytest.raises(sealer.SealRefused, match=message):
        _seal(world, seed_recipe=NEW_RECIPE, seed_rule_parameters=given)
    assert not (world["campaign"] / "tasks").exists()


def test_the_parameter_option_on_the_command_line(world, capsys, monkeypatch) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    option = "--seed-rule-parameter"
    for extra, message in (
        ([option, "rostral_distance_max=wide"], "'wide' is not a number"),
        ([option, "rostral_distance_max"], "takes NAME=VALUE"),
        ([option, "=3"], "takes NAME=VALUE"),
        ([option, "rostral_distance_max=3.2", option, "rostral_distance_max=3.3"], "twice"),
        ([option, "split=3.7"], "has no seed rule parameter"),
        ([option, "rostral_distance_max=4.2"], "windows overlap"),
    ):
        assert sealer.main(_cli(world, "--seed-recipe", NEW_RECIPE, *extra)) == 65
        assert message in capsys.readouterr().err, message
    # The left/right recipe refuses the option.
    assert sealer.main(_cli(world, option, "rostral_distance_max=3.2")) == 65
    assert "has no seed rule parameters" in capsys.readouterr().err
    assert not (world["campaign"] / "tasks").exists()

    assert sealer.main(_cli(world, "--seed-recipe", NEW_RECIPE, option, "rostral_distance_max=3.2",
                            option, "eyes_area_ratio_max=2")) == 0
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert out["seed_rule_parameters_not_default"] == {
        "rostral_distance_max": {"default": 3.1, "sealed": 3.2},
        "eyes_area_ratio_max": {"default": 1.5, "sealed": 2.0}}
    assert ("note: seed rule parameter rostral_distance_max is sealed as 3.2; recipe "
            f"{NEW_RECIPE!r} defaults to 3.1") in captured.err
    assert "note: seed rule parameter eyes_area_ratio_max is sealed as 2.0" in captured.err
    assert "caudal_distance_min" not in captured.err  # only what differs
    assert json.loads(_task(world)["values"]["seed_rule_parameters"]) == {
        **DEFAULT_PARAMETERS, "rostral_distance_max": 3.2, "eyes_area_ratio_max": 2.0}
