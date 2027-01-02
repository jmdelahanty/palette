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
    assert set(values) == set(DEFINITION.task_keys) and len(values) == 26
    # The left/right recipe has no rule parameters.
    assert values["seed_rule_parameters"] == "{}"
    # The model's own recipe and no trained-on override: the two fixed values.
    assert values["seed_recipe_id"] == values["prompt_recipe_id"] == "sam3_text_prompts_v1"
    assert values["trained_on_override"] == '{"used":false}'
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
    # A declared contract with no compression record is sealed under its
    # declared name, as before; the task says the compression is not recorded.
    report = result["sealed"][0]
    assert report["pixel_contract_source"] == "declared_roi_pixel_contract"
    assert values["crop_pixel_contract"] == report["pixel_contract"] == mfx.CONTRACT
    assert values["crop_source_compression"] == sfx.NOT_RECORDED_COMPRESSION_JSON
    assert report["crop_source_compression"] == "unknown"
    # The declaration covers every row, and the sealed row naming says the
    # name was declared, not read by row.
    assert values["crop_row_naming"] == sfx.row_naming_json(5)
    assert report["crop_row_naming"] == sfx.row_naming(5) and report["crop_row_naming_note"] == ""
    assert report["crop_row_naming"]["named_by"] == "declared_roi_pixel_contract"
    assert report["crop_source_compression_record"] == json.loads(sfx.NOT_RECORDED_COMPRESSION_JSON)
    assert report["crop_source_compression_detail"] == sfx.NOT_RECORDED_COMPRESSION_DETAIL
    # A declared-contract crop run is not of the acquisition-hybrid provider: the
    # crop publication validator does not apply, and the report says so.
    assert report["crop_run_publication"] == sfx.PUBLICATION_NOT_THIS_PROVIDER
    assert report["model_trained_on_compression"] == "not_recorded_by_model_registration"
    assert report["compression_note"] == (
        "the store's crop run records no compression for its crops; the model registration "
        "records no compression for its training crops")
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


# --- the compression of the crops (docs/design/2026-12-24-seed-crop-compression) ------


def _crop(store: Path, mode: str = "r+"):
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)["crop_runs"][sfx.CROP_RUN]


def _cli(world: dict) -> list[str]:
    return ["--registry", str(world["registry"]), "--campaign-dir", str(world["campaign"]),
            "--intermediate-dir", str(world["jobs"]), "--training-zarr", str(world["store_a"]),
            "--crop-run", sfx.CROP_RUN, "--model-run-id", mfx.RUN_ID,
            "--model-weights-sha256", mfx.sha(world["weights"]),
            "--seed-run", "seed_001", "--editable-run", "refined_seed_001"]


def test_a_lossless_store_seals_with_the_lossless_record_and_no_note(world, capsys, monkeypatch) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    sfx.stamp_acquisition_crop_attrs(world["store_a"])
    assert sealer.main(_cli(world)) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)["sealed"][0]
    values = _task(world)["values"]
    assert set(values) == set(DEFINITION.task_keys)
    assert values["crop_pixel_contract"] == mfx.CONTRACT
    assert json.loads(values["crop_source_compression"]) == sfx.LOSSLESS_COMPRESSION
    # Canonical: sorted keys, no whitespace.
    assert values["crop_source_compression"] == json.dumps(
        sfx.LOSSLESS_COMPRESSION, sort_keys=True, separators=(",", ":")) == sfx.LOSSLESS_COMPRESSION_JSON
    assert report["pixel_contract_source"] == "authoritative"
    assert report["crop_source_compression"] == "lossless"
    assert report["crop_source_compression_record"] == sfx.LOSSLESS_COMPRESSION
    # The encoder description is in the report, not in the sealed value.
    assert report["crop_source_compression_detail"] == sfx.LOSSLESS_COMPRESSION_DETAIL
    assert report["crop_run_publication"] == sfx.PUBLICATION_VALIDATED
    # Every row of a run the whole-run reader names is named.
    assert values["crop_row_naming"] == sfx.row_naming_json(5, named_by="authoritative")
    assert report["crop_row_naming"]["unnamed_row_count"] == 0
    assert report["crop_row_naming"]["unnamed_row_reasons"] == {}
    assert report["model_trained_on_compression"] == "not_recorded_by_model_registration"
    assert report["compression_note"] == "" and "note:" not in captured.err


def test_a_constant_qp_store_seals_with_its_qp_and_rule_and_the_note_is_printed(
    world, capsys, monkeypatch
) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    sfx.stamp_acquisition_crop_attrs(world["store_a"], qp=29)
    assert sealer.main(_cli(world)) == 0  # lossy crops are sealed, not refused
    captured = capsys.readouterr()
    report = json.loads(captured.out)["sealed"][0]
    values = _task(world)["values"]
    assert set(values) == set(DEFINITION.task_keys)
    assert values["crop_pixel_contract"] == mfx.CONTRACT  # the same name as a lossless run
    record = json.loads(values["crop_source_compression"])
    assert record == sfx.cqp_compression(29)
    assert values["crop_source_compression"] == (
        '{"kind":"constant_qp","qp":29,"rule":"palette.orange_crop_cqp_gop1.v1","status":"recorded"}')
    assert report["crop_source_compression_detail"] == sfx.cqp_compression_detail(29)
    assert report["crop_run_publication"] == sfx.PUBLICATION_VALIDATED
    note = ("store crops are constant QP 29 (palette.orange_crop_cqp_gop1.v1); the model "
            "registration records no compression for its training crops")
    assert report["compression_note"] == note
    assert report["crop_source_compression"] == "constant_qp"
    assert report["model_trained_on_compression"] == "not_recorded_by_model_registration"
    assert f"note: recA_training: {note}" in captured.err


@pytest.mark.parametrize("record, reason", [
    (None, "compression_not_recorded"),
    ({"rule": "someone_elses_rule", "lossless": True}, "compression_not_admitted"),
])
def test_an_authoritative_contract_withheld_for_its_compression_is_refused(world, record, reason) -> None:
    from fisheye.shared.roi_pixel_contract import SOURCE_PIXELS_ACQUISITION_CROP_VIDEO
    from fisheye.shared.zarr.crop_consumer import authoritative_crop_roi_pixel_contract

    crop = _crop(world["store_a"])
    del crop.attrs["roi_pixel_contract"]
    crop.attrs["source_pixels"] = SOURCE_PIXELS_ACQUISITION_CROP_VIDEO
    if record is not None:
        crop.attrs["source_crop_compression"] = record
    # The bare resolver names the contract; the sealer no longer takes it alone.
    assert authoritative_crop_roi_pixel_contract(crop, run_id=sfx.CROP_RUN)["name"] == mfx.CONTRACT
    status = reason[len("compression_"):]
    with pytest.raises(sealer.SealRefused, match=rf"withheld \({reason}\).*status '{status}'") as refusal:
        _seal(world)
    message = str(refusal.value)
    # The advice depends on the reason: a missing record can be added, a wrong one must be corrected.
    if record is None:
        assert "records no compression for its source crops" in message
        assert "have the compression recorded on the crop run" in message
        assert "or build a new crop run" in message and "must be corrected" not in message
    else:
        assert "is not an admitted rule: source_crop_compression names no admitted rule" in message
        assert "the record itself must be corrected" in message
        assert "have the compression recorded" not in message and "cannot be read" not in message
    assert not (world["campaign"] / "tasks").exists()


def test_compression_records_that_contradict_each_other_are_refused(world) -> None:
    sfx.stamp_acquisition_crop_attrs(world["store_a"])
    _crop(world["store_a"]).attrs["source_crop_compression"] = {
        "rule": "palette.orange_crop_cqp_gop1.v1", "profile_name": "external_crop_hevc_cqp_gop1",
        "tuning": "hq", "qp": 29, "lossless": False}
    with pytest.raises(sealer.SealRefused, match="disagrees with acquisition_encoder_contract"):
        _seal(world)
    assert not (world["campaign"] / "tasks").exists()


def test_a_declared_contract_run_with_an_unadmitted_record_is_refused(world) -> None:
    # Review of PR #667 (S4): sealed, its record would be all nulls, so a change of the
    # crops' compression between sealing and seeding could not be seen.
    _crop(world["store_a"]).attrs["source_crop_compression"] = {"rule": "someone_elses_rule"}
    with pytest.raises(sealer.SealRefused, match=(
            "declares pixel contract .* and records a compression that is not an admitted rule: "
            "source_crop_compression names no admitted rule.*the record itself must be corrected")) as refusal:
        _seal(world)
    assert "cannot be read" not in str(refusal.value)
    assert not (world["campaign"] / "tasks").exists()


def test_a_run_with_no_contract_and_an_unadmitted_record_is_told_about_the_contract_first(world) -> None:
    crop = _crop(world["store_a"])
    del crop.attrs["roi_pixel_contract"]
    crop.attrs["source_crop_compression"] = {"rule": "someone_elses_rule"}
    with pytest.raises(sealer.SealRefused) as refusal:
        _seal(world)
    message = str(refusal.value)
    assert message.startswith(f"crop_runs/{sfx.CROP_RUN} declares no pixel contract")
    assert "compression status 'not_admitted'" in message
    assert message.index("declares no pixel contract") < message.index(
        "It also records a compression that is not an admitted rule: source_crop_compression names")
    assert message.endswith("that record must be corrected as well")
    assert not (world["campaign"] / "tasks").exists()


def test_adding_a_consistent_compression_record_to_a_crop_run_does_not_change_the_sealed_value(world) -> None:
    """Review of PR #667 (S3): a backfill of ``source_crop_compression`` must not strand a task or a seed."""

    sfx.stamp_acquisition_crop_attrs(world["store_a"])
    before = sealer.crop_run_facts(world["store_a"], sfx.CROP_RUN)
    crop = _crop(world["store_a"])
    assert "source_crop_compression" not in crop.attrs
    summary_sha256 = crop.attrs["acquisition_crop_summary_sha256"]  # what a backfill would stamp
    crop.attrs["source_crop_compression"] = {
        "rule": "palette.orange_crop_lossless.v1", "tuning": "lossless", "lossless": True,
        "summary_path": crop.attrs["acquisition_crop_summary_path"], "summary_sha256": summary_sha256}
    after = sealer.crop_run_facts(world["store_a"], sfx.CROP_RUN)
    assert after["compression"] == before["compression"] and "summary_sha256" not in after["compression"]
    assert after["compression_json"] == before["compression_json"] == sfx.LOSSLESS_COMPRESSION_JSON
    assert "summary_sha256" not in after["compression_detail"]
    # The record is not part of the crop run's publication binding: the run still validates.
    assert after["crop_run_publication"] == sfx.PUBLICATION_VALIDATED


def _run_chain_to_seed(world: dict, values: dict) -> list[str]:
    """Run infer with the fake model; return the seed step's own argument list."""

    infer, seed, _editable = DEFINITION.steps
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
    command = chain.job_argv(seed, values)
    return command[command.index("--") + 3:]


def test_a_constant_qp_task_drives_the_chain_and_the_seed_run_carries_the_record(world) -> None:
    sfx.stamp_acquisition_crop_attrs(world["store_a"], qp=29)
    report = _seal(world)["sealed"][0]
    values = _task(world)["values"]
    infer, seed, editable = DEFINITION.steps
    seed_argv = _run_chain_to_seed(world, values)
    assert seed_argv[seed_argv.index("--crop-source-compression") + 1] == values["crop_source_compression"]
    assert seed_mod.main(seed_argv) == seed_mod.EXIT_DONE
    assert len(chain._validated(seed, values, None)) == 64
    recorded = zarr.open_group(values["training_zarr"], mode="r", use_consolidated=False)[
        "subject_mask_runs/seed_001"].attrs["seed_crop_source"]
    assert recorded == {
        "schema": "palette.subject_mask_seed_crop_source.v2",
        "crop_run": sfx.CROP_RUN,
        "pixel_contract": mfx.CONTRACT,
        "pixel_contract_source": "authoritative",
        "crop_source_compression": sfx.cqp_compression(29),
        "crop_source_compression_detail": sfx.cqp_compression_detail(29),
        "model_trained_on_compression": "not_recorded_by_model_registration",
        "compression_note": report["compression_note"],
        "row_naming": json.loads(values["crop_row_naming"]),
        "crop_run_publication": sfx.PUBLICATION_VALIDATED,
        "compared_to_sealed_task": True,
    }
    command = chain.job_argv(editable, values)
    assert prepare_mod.main(command[command.index("--") + 3:]) == prepare_mod.EXIT_DONE
    assert len(chain._validated(editable, values, None)) == 64
    # The seed check holds the run to the sealed record.
    other = json.dumps(sfx.cqp_compression(30), sort_keys=True, separators=(",", ":"))
    with pytest.raises(chain.ProbeNotSatisfied, match="the task sealed"):
        chain._validated(seed, {**values, "crop_source_compression": other}, None)


def test_the_seed_step_refuses_a_crop_run_whose_compression_changed_after_sealing(world, capsys) -> None:
    sfx.stamp_acquisition_crop_attrs(world["store_a"], qp=29)
    _seal(world)
    values = _task(world)["values"]
    seed_argv = _run_chain_to_seed(world, values)
    # The crop run is replaced by a lossless one of the same name and rows.
    sfx.stamp_acquisition_crop_attrs(world["store_a"])
    capsys.readouterr()
    assert seed_mod.main(seed_argv) == seed_mod.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "source compression is now" in err and "changed between sealing and seeding" in err
    assert not (world["store_a"] / "subject_mask_runs").exists()


_RECIPE_KEYS = ("seed_recipe_id", "trained_on_override", "seed_rule_parameters")


@pytest.mark.parametrize("absent, count", [
    (("crop_pixel_contract", "crop_source_compression", "crop_row_naming", *_RECIPE_KEYS), 20),
    (("crop_row_naming", *_RECIPE_KEYS), 22),
    (_RECIPE_KEYS, 23),
    (("seed_rule_parameters",), 25),
])
def test_a_task_sealed_before_the_crop_source_keys_is_never_driven_again_and_its_done_steps_stay_done(
    world, absent, count
) -> None:
    """The 16 November 2026 tasks hold the 20 keys of the earlier definition and are complete.

    A task of the 22-key definition (the crop source keys without the row
    naming; none was ever sealed) is handled the same way, and so is a task of
    the 23-key definition (before the seed recipe and the trained-on override
    were sealed) and of the 25-key definition (before the seed rule parameters
    were).
    """

    _seal(world)
    path = world["campaign"] / "tasks" / "recA_training.json"
    values = {key: value for key, value in _task(world)["values"].items() if key not in absent}
    assert len(values) == count
    path.write_text(json.dumps(chain.seal_task("subject_mask_seed", "recA_training", values)))
    config = chain.parse_config(
        {"schema": chain.CONFIG_SCHEMA, "chain_id": "subject_mask_seed", "campaign_id": "c1",
         "flow_root": str(world["tmp"] / "flow"), "tasks_dir": str(world["campaign"] / "tasks"),
         "ops_deployment": str(world["tmp"] / "ops"), "lsf_repo": str(world["tmp"] / "ops"),
         "lsf": {"submit_host": "login1-citrus-poller"},
         "steps": {name: {"lsf": {}} for name in ("infer", "seed", "editable_run")}},
        load_definition=lambda ops, name: json.loads(DEFINITION_PATH.read_text()),
    )
    with pytest.raises(ValueError, match="exactly the chain's task keys"):
        chain.load_task(config, "recA_training")
    plan = chain.plan(config)
    assert plan["targets"] == [] and [item["recording_id"] for item in plan["skipped"]] == ["recA_training"]
    # Its finished steps: the sentinels decide, the old task is not read.
    for step in DEFINITION.steps:
        sentinel = config.sentinel_path("recA_training", step.name)
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_text("{}")
        assert chain.run_step(config, "recA_training", step.name) == chain.EXIT_DONE
    assert {row["state"] for row in chain.status_rows(config)} == {"done"}
    assert chain.plan(config)["targets"] == []
