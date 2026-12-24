"""Sealing subject_mask_seed tasks: the model from a read-only registry, checked files, and a task the chain runs.

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md ("Model identity",
"The chain"). Registries are temporary copies of the empty template; the
SAM 3 model is the fake predictor of the seed fixtures.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest
import zarr

from fisheye.flow import chain
from fisheye.registry import promptable_mask_models as models
from fisheye.registry.db import Registry
from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.utils import prepare_refined_subject_mask_run as prepare_mod
from fisheye.utils import seal_subject_mask_seed_tasks as sealer
from tests.unit.fisheye import _promptable_model_fixtures as mfx
from tests.unit.fisheye import _promptable_seed_fixtures as sfx

# The definition lives in the repository, not in the package: found from this
# file so collection also works against an installed wheel.
DEFINITION_PATH = Path(__file__).resolve().parents[3] / "workflows" / "chains" / f"{sealer.CHAIN_ID}.json"
DEFINITION = chain.parse_definition(json.loads(DEFINITION_PATH.read_text()))


@pytest.fixture(autouse=True)
def _repository_definition(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sealer, "DEFINITION_PATH", DEFINITION_PATH)


def _seed_store(path: Path, payload: bytes) -> Path:
    sfx.make_store(path, seed=len(payload))
    crop = zarr.open_group(str(path), mode="r+", use_consolidated=False)["crop_runs"][sfx.CROP_RUN]
    crop.attrs["roi_pixel_contract"] = {"name": mfx.CONTRACT}
    return path


@pytest.fixture
def world(tmp_path: Path) -> dict:
    world = mfx.make_world(tmp_path, make_store=_seed_store)
    world["manifest"]["trained_on_crops"] = [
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


def _seal(world: dict, **overrides):
    kwargs = dict(
        registry=world["registry"], campaign_dir=world["campaign"], intermediate_dir=world["jobs"],
        stores=[world["store_a"]], crop_run=sfx.CROP_RUN, model_run_id=mfx.RUN_ID,
        model_weights_sha256=mfx.sha(world["weights"]), seed_run="seed_001", editable_run="refined_seed_001",
    )
    kwargs.update(overrides)
    return sealer.seal(**kwargs)


def _task(world: dict, task_id: str = "recA_training") -> dict:
    return json.loads((world["campaign"] / "tasks" / f"{task_id}.json").read_text())


def test_the_sealed_task_has_exactly_the_chain_keys_and_the_registered_model(world) -> None:
    before = mfx.sha(world["registry"])
    result = _seal(world)
    assert mfx.sha(world["registry"]) == before  # read-only
    task = _task(world)
    values = task["values"]
    assert set(values) == set(DEFINITION.task_keys) and len(values) == 20
    assert task["chain_id"] == "subject_mask_seed" and task["recording_id"] == "recA_training"
    assert values["training_zarr"] == str(world["store_a"])
    assert values["model_run_id"] == mfx.RUN_ID
    assert values["model_status_at_seal"] == "awaiting_promotion"
    assert values["model_weights_sha256"] == mfx.sha(world["weights"])
    assert values["model_base_weights"] == str(world["base"])
    assert values["model_base_weights_sha256"] == mfx.sha(world["base"])
    assert values["sam3_identity_sha256"] == mfx.sha(world["identity"])
    assert values["sam3_python"] == str(world["env"] / "env" / "bin" / "python")
    assert values["sam3_pythonpath"] == str(world["env"] / "sam3")
    assert (values["prompt_recipe_id"], values["score_threshold"], values["part_outside_body_max_fraction"]) == (
        "sam3_text_prompts_v1", "0.5", "0.2")
    assert values["seed_intermediate"] == str(world["jobs"] / "recA_training.seed_001.npz")
    assert result["sealed"][0]["pixel_contract_source"] == "declared_roi_pixel_contract"
    # The runner accepts it: load_task's own checks.
    config = chain.parse_config(
        {"schema": chain.CONFIG_SCHEMA, "chain_id": "subject_mask_seed", "campaign_id": "c1",
         "flow_root": str(world["tmp"] / "flow"), "tasks_dir": str(world["campaign"] / "tasks"),
         "ops_deployment": str(world["tmp"] / "ops"), "lsf_repo": str(world["tmp"] / "ops"),
         "lsf": {"submit_host": "login1-citrus-poller"},
         "steps": {name: {"lsf": {}} for name in ("infer", "seed", "editable_run")}},
        load_definition=lambda ops, name: json.loads(DEFINITION_PATH.read_text()),
    )
    assert chain.load_task(config, "recA_training")["task_sha256"] == task["task_sha256"]
    # Re-sealing the same decision is a no-op; a different one is refused.
    _seal(world)
    with pytest.raises(FileExistsError, match="different content"):
        _seal(world, score_threshold=0.6)


def test_the_sealed_task_drives_every_step_of_the_chain(world) -> None:
    _seal(world, dataset_ids=["ds_b"], stores=[])
    values = _task(world, "recB_recovered_training")["values"]
    infer, seed, editable = DEFINITION.steps
    command = chain.job_argv(infer, values)
    command = command[command.index("--") + 1:]
    script = sfx.load_infer_script()
    args = script._parser().parse_args(command[1:])
    script.run(
        store=args.store, crop_run=args.crop_run, predictor=sfx.FakePredictor(sfx.default_plan()),
        recipe_id=args.prompt_recipe_id, score_threshold=args.score_threshold, output=args.output,
        model={"base_weights_path": str(args.base_weights), "base_weights_sha256": args.base_weights_sha256,
               "finetuned_state_path": str(args.finetuned_state),
               "finetuned_state_sha256": args.finetuned_state_sha256, "load_report": {}},
    )
    assert len(chain._validated(infer, values, None)) == 64
    command = chain.job_argv(seed, values)
    assert seed_mod.main(command[command.index("--") + 3:]) == seed_mod.EXIT_DONE
    assert len(chain._validated(seed, values, None)) == 64
    command = chain.job_argv(editable, values)
    assert prepare_mod.main(command[command.index("--") + 3:]) == prepare_mod.EXIT_DONE
    assert len(chain._validated(editable, values, None)) == 64
    binding = zarr.open_group(values["training_zarr"], mode="r", use_consolidated=False)[
        "subject_mask_runs/seed_001"].attrs["seed_model_binding"]
    assert binding["registered_run_id"] == mfx.RUN_ID
    assert binding["model_status_at_seal"] == "awaiting_promotion"
    # The store now has the destinations: a fresh campaign is refused.
    with pytest.raises(sealer.SealRefused, match="destination already exists"):
        _seal(world, dataset_ids=["ds_b"], stores=[], campaign_dir=world["tmp"] / "campaign2")


def test_a_crop_run_the_model_was_not_trained_on_is_refused(world) -> None:
    crop = zarr.open_group(str(world["store_a"]), mode="r+", use_consolidated=False)["crop_runs"][sfx.CROP_RUN]
    crop.attrs["roi_pixel_contract"] = {"name": "decord_rgb_channel_mean_uint8"}
    with pytest.raises(sealer.SealRefused, match="not ones model"):
        _seal(world)
    del crop.attrs["roi_pixel_contract"]
    with pytest.raises(sealer.SealRefused, match="declares no pixel contract"):
        _seal(world)
    with pytest.raises(sealer.SealRefused, match="crop run is absent"):
        _seal(world, crop_run="crop_999")
    assert not (world["campaign"] / "tasks").exists()


def test_a_size_the_model_was_not_trained_on_is_refused(world, tmp_path) -> None:
    conn = sqlite3.connect(str(world["registry"]))
    metadata = json.loads(conn.execute("SELECT metadata_json FROM training_models WHERE run_id = ?",
                                       (mfx.RUN_ID,)).fetchone()[0])
    metadata["trained_on_crops"] = [{"roi_height": 384, "roi_width": 384, "pixel_contract": mfx.CONTRACT}]
    conn.execute("UPDATE training_models SET metadata_json = ? WHERE run_id = ?",
                 (json.dumps(metadata), mfx.RUN_ID))
    conn.commit()
    conn.close()
    with pytest.raises(sealer.SealRefused, match="64x64 px"):
        _seal(world)


def test_existing_destination_runs_are_refused(world) -> None:
    (world["store_a"] / "subject_mask_runs" / "seed_001").mkdir(parents=True)
    with pytest.raises(sealer.SealRefused, match="destination already exists"):
        _seal(world)
    (world["store_b"] / "refined_subject_masks_runs" / "refined_seed_001").mkdir(parents=True)
    with pytest.raises(sealer.SealRefused, match="destination already exists"):
        _seal(world, stores=[world["store_b"]])
    (world["jobs"] / "recB_recovered_training.seed_009.npz").write_bytes(b"")
    with pytest.raises(sealer.SealRefused, match="destination already exists"):
        _seal(world, stores=[world["store_b"]], seed_run="seed_009", editable_run="refined_seed_009")
    assert not (world["campaign"] / "tasks").exists()


def test_the_model_must_be_named_and_its_files_unchanged(world) -> None:
    with pytest.raises(sealer.SealRefused, match="registered with weights sha256"):
        _seal(world, model_weights_sha256="0" * 64)
    with pytest.raises(models.PromptableMaskModelError, match="no registered model"):
        _seal(world, model_run_id="nope")
    world["base"].write_bytes(b"other base")
    with pytest.raises(models.PromptableMaskModelError, match="base weights"):
        _seal(world)


def test_a_changed_environment_identity_is_refused(world) -> None:
    world["identity"].write_text("{}")
    with pytest.raises(models.PromptableMaskModelError, match="environment identity"):
        _seal(world)


def test_a_store_that_is_not_a_registered_per_recording_store_is_refused(world, tmp_path) -> None:
    other = _seed_store(tmp_path / "loose_training.zarr", b"x")
    with pytest.raises(sealer.SealRefused, match="registered as 0 datasets"):
        _seal(world, stores=[other])
    mfx.insert_dataset(world["registry"], "merged", other, kind="derived_training_merge", use="training")
    with pytest.raises(sealer.SealRefused, match="not a registered per-recording"):
        _seal(world, stores=[other])


def test_the_registry_is_opened_read_only_and_never_migrated(world, monkeypatch) -> None:
    def no_registry(*args, **kwargs):
        raise AssertionError("the sealer must not construct Registry()")

    monkeypatch.setattr("fisheye.registry.db.Registry.__init__", no_registry)
    world["registry"].chmod(0o444)
    try:
        _seal(world)
    finally:
        world["registry"].chmod(0o644)
    assert sorted(_task(world)["values"]) == sorted(DEFINITION.task_keys)


def test_the_command_line(world, capsys, monkeypatch) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    argv = ["--registry", str(world["registry"]), "--campaign-dir", str(world["campaign"]),
            "--intermediate-dir", str(world["jobs"]), "--training-zarr", str(world["store_a"]),
            "--crop-run", sfx.CROP_RUN, "--model-run-id", mfx.RUN_ID,
            "--model-weights-sha256", mfx.sha(world["weights"]),
            "--seed-run", "seed_001", "--editable-run", "refined_seed_001"]
    assert sealer.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sealed"][0]["task_id"] == "recA_training"
    assert sealer.main([*argv[:-2], "--editable-run", "refined_other"]) == 65
    with pytest.raises(SystemExit):
        sealer.main(argv[2:])  # no --registry
    monkeypatch.setenv("LSB_JOBID", "9")
    assert sealer.main([*argv[:-2], "--editable-run", "refined_seed_001"]) == 65


# --- human edits in pending components (review finding S7) ----------------------------


def _seed_and_edit(store: Path, tmp_path: Path, *, seed_run: str, refined_run: str, edit: bool) -> None:
    from fisheye.tune import refined_subject_mask_review as review

    intermediate = tmp_path / f"{seed_run}.npz"
    sfx.write_intermediate(store, intermediate)
    seed_mod.seed_subject_masks_promptable(store, **sfx.seed_kwargs(store, intermediate, run_name=seed_run))
    prepare_mod.prepare_refined_subject_mask_run(store, subject_run=seed_run, refined_run=refined_run)
    if edit:
        summary = review.write_refined_subject_mask_edit(
            store, refined_run=refined_run, component_name="swim_bladder", roi_index=2,
            mask=sfx.disk(sfx.BLADDER_XY, 4).astype("uint8"), expected_row_revision=0,
        )
        assert summary["ok"] is True


def test_a_store_with_edits_in_a_pending_component_is_refused_and_listed(world, tmp_path) -> None:
    _seed_and_edit(world["store_a"], tmp_path, seed_run="seed_old", refined_run="refined_old", edit=True)
    with pytest.raises(sealer.SealRefused, match=r"refined_subject_masks_runs/refined_old swim_bladder \(1 edited rows\)"):
        _seal(world)
    assert not (world["campaign"] / "tasks").exists()


def test_untouched_pending_components_are_listed_and_sealed(world, tmp_path) -> None:
    _seed_and_edit(world["store_a"], tmp_path, seed_run="seed_old", refined_run="refined_old", edit=False)
    result = _seal(world)
    inventory = result["sealed"][0]["refined_component_inventory"]
    assert {(item["refined_run"], item["component"], item["status"]) for item in inventory} == {
        ("refined_old", name, "pending_untouched")
        for name in ("subject_body", "eye_left", "eye_right", "swim_bladder")}
    assert result["sealed"][0]["labeling_store_unapplied_saves"].startswith("not_checked")


def test_edits_in_the_run_this_task_creates_do_not_block_resealing(world, tmp_path) -> None:
    _seal(world)
    _seed_and_edit(world["store_a"], tmp_path, seed_run="seed_001", refined_run="refined_seed_001", edit=True)
    _seal(world)  # the same task again: its own editable run is not a reason to refuse
