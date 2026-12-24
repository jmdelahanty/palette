"""Registered promptable mask models: the atomic registration, its refusals, and isolation from the U-Net paths.

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md ("Model identity").
Every registry here is a temporary copy of the empty current-schema template.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
import sqlite3

import pytest

from fisheye.registry import maintenance
from fisheye.registry import promptable_mask_models as models
from fisheye.registry import training_run_inputs as inputs
from fisheye.registry.db import Registry
from fisheye.registry.recording_identity_authority import canonical_dataset_path_hash
from fisheye.shared.training_selection_digest import TRAINING_SELECTION_DIGEST_SCHEMA_ID
from fisheye.registry.model_resolution import (
    TargetProfile,
    load_candidates,
    load_subject_mask_model_candidates,
)
from fisheye.utils import backfill_training_run_inputs as inputs_backfill
from fisheye.utils import register_promptable_mask_model as cli
from tests.unit.fisheye import _promptable_model_fixtures as fx

SRC = Path(__file__).resolve().parents[3] / "src" / "fisheye"


@pytest.fixture
def world(tmp_path: Path) -> dict:
    return fx.make_world(tmp_path)


def _register(world: dict, document: dict | None = None) -> dict:
    registry = Registry(world["registry"])
    try:
        return models.plan_and_register_promptable_mask_model(registry.conn, document or world["manifest"])
    finally:
        registry.close()


def _row(registry_path: Path, table: str, run_id: str = fx.RUN_ID) -> dict:
    conn = sqlite3.connect(str(registry_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(f"SELECT * FROM {table} WHERE run_id = ?", (run_id,)).fetchone()
        return dict(row) if row is not None else {}
    finally:
        conn.close()


def _target() -> TargetProfile:
    return TargetProfile(*(["t"] + [None] * 12))


# --- registration ---------------------------------------------------------------


def test_registration_writes_runs_inputs_and_model_with_the_required_provenance(world) -> None:
    result = _register(world)
    assert result == {"registered": fx.RUN_ID, "status": "awaiting_promotion", "training_run_inputs": 3}
    run = _row(world["registry"], "training_runs")
    model = _row(world["registry"], "training_models")
    assert run["task_type"] == model["task_type"] == models.TASK_TYPE
    assert run["model_path"] == model["model_path"] == str(world["weights"])
    assert run["model_sha256"] == model["model_sha256"] == fx.sha(world["weights"])
    assert run["config_sha256"] == world["manifest"]["trainer_config"]["sha256"]
    assert run["config_path"] == world["manifest"]["trainer_config"]["path"]
    metadata = json.loads(model["metadata_json"])
    assert metadata["schema"] == models.METADATA_SCHEMA
    assert metadata["sam3"] == {"commit": fx.SAM3_COMMIT, "local_patch_sha256": fx.PATCH_SHA}
    assert metadata["environment"]["identity_sha256"] == fx.sha(world["identity"])
    assert metadata["base_weights"]["sha256"] == fx.sha(world["base"])
    assert metadata["prompt_recipe_id"] == "sam3_text_prompts_v1"
    assert metadata["prompt_recipe"]["default_score_threshold"] == 0.5
    assert metadata["trained_on_crops"] == world["manifest"]["trained_on_crops"]
    assert [seg["job_id"] for seg in metadata["training_lineage"]] == ["lsf:100", "lsf:101"]
    assert metadata["training_set"] == {"set_id": fx.SET_ID, "dataset_ids": ["ds_a", "ds_b"]}
    # The receipt is one the operator named: evidence, not grounds for promotion.
    assert metadata["promotable_inputs"] is False
    assert all("operator-named receipt" in reason for reason in metadata["not_promotable_because"])
    assert models.UNET_SUMMARY_KEY not in json.loads(model["final_metrics_json"])
    assert models.UNET_SUMMARY_KEY not in metadata

    conn = sqlite3.connect(str(world["registry"]))
    rows = conn.execute(
        f"SELECT role, input_key, presence, current_path, digest_schema_id, tree_sha256, file_count "
        f"FROM {inputs.TABLE} WHERE run_id = ? ORDER BY role, input_key", (fx.RUN_ID,)
    ).fetchall()
    conn.close()
    assert [(r[0], r[1], r[2]) for r in rows] == [
        ("base_weights", "sam3_base", "present"),
        ("training_store", "ds_a", "present"),
        ("training_store", "ds_b", "present"),
    ]
    assert rows[0][4] == inputs.FILE_DIGEST_SCHEMA_ID and rows[0][5] == fx.sha(world["base"])
    assert rows[0][6] == 1
    # A training store's row carries the digest recorded at export, never one taken now.
    assert rows[1][3] == str(world["store_a"])
    assert rows[1][4] == TRAINING_SELECTION_DIGEST_SCHEMA_ID
    assert rows[1][5] == fx.selection_digest("ds_a")["tree_sha256"]


def test_a_registered_model_is_absent_from_the_unet_view_and_every_generic_resolver(world) -> None:
    _register(world)
    registry = Registry(world["registry"])
    try:
        assert registry.conn.execute(
            "SELECT COUNT(*) FROM subject_mask_training_models WHERE run_id = ?", (fx.RUN_ID,)
        ).fetchone()[0] == 0
        assert load_subject_mask_model_candidates(
            registry, coverage_class=None, include_non_success=True, require_existing_path=False
        ) == []
        for task in ("any", "subject_masks", "eye_masks", "detect", "pose"):
            for include in (False, True):
                assert load_candidates(registry, target=_target(), task=task, set_id_filter=None,
                                       include_non_success=include) == [], task
    finally:
        registry.close()


def test_registration_never_creates_a_success_model(world) -> None:
    """Review finding S3: success is reached only through the separate promotion step."""

    document = fx.manifest_copy(world, status="success")
    with pytest.raises(models.PromptableMaskModelError, match="must be 'awaiting_promotion'"):
        _register(world, document)
    assert fx.counts(world["registry"]) == (0, 0, 0)
    assert models.REGISTRATION_STATUSES == ("awaiting_promotion",)


def test_promotion_is_refused_when_an_input_is_not_a_registered_per_recording_store(world) -> None:
    export = _coco(world)
    document = fx.manifest_copy(world)
    document["inputs"].append({"role": inputs.ROLE_TRAINING_DATA_EXPORT, "input_key": "coco_scratch",
                               "presence": "present", "current_path": str(export),
                               "evidence": {"exporter_commit": "abc"}})
    _register(world, document)
    metadata = json.loads(_row(world["registry"], "training_models")["metadata_json"])
    assert metadata["promotable_inputs"] is False
    conn = sqlite3.connect(str(world["registry"]))
    try:
        with pytest.raises(models.PromptableMaskModelError, match="cannot be promoted"):
            models.promote_promptable_mask_model(conn, fx.RUN_ID)
    finally:
        conn.close()
    assert _row(world["registry"], "training_models")["status"] == "awaiting_promotion"


def test_an_input_that_is_gone_is_recorded_absent_with_the_digest_it_had(world) -> None:
    old = {"digest_schema_id": "palette.tree_sha256.path_size_content.v1", "tree_sha256": "9" * 64,
           "file_count": 3, "byte_count": 30}
    document = fx.manifest_copy(world)
    document["inputs"][2] = {"role": inputs.ROLE_TRAINING_STORE, "input_key": "ds_b",
                             "presence": "absent", "recorded_path": "/nvme1/old/recB_training.zarr",
                             "recorded_digest": old}
    _register(world, document)
    conn = sqlite3.connect(str(world["registry"]))
    row = conn.execute(
        f"SELECT presence, current_path, tree_sha256, recorded_path, evidence_json FROM {inputs.TABLE} "
        "WHERE run_id = ? AND input_key = 'ds_b'", (fx.RUN_ID,)
    ).fetchone()
    conn.close()
    assert row[:4] == ("absent", None, None, "/nvme1/old/recB_training.zarr")
    assert json.loads(row[4])["recorded_digest"] == old


def _coco(world: dict) -> Path:
    export = world["tmp"] / "coco_export"
    (export / "annotations").mkdir(parents=True, exist_ok=True)
    (export / "annotations" / "train.json").write_text("{}")
    return export


def test_a_training_data_export_whose_bytes_changed_since_export_is_refused(world) -> None:
    document = fx.manifest_copy(world)
    document["inputs"].append({
        "role": inputs.ROLE_TRAINING_DATA_EXPORT, "input_key": "coco", "presence": "present",
        "current_path": str(_coco(world)),
        "recorded_digest": {"digest_schema_id": "palette.tree_sha256.path_size_content.v1",
                            "tree_sha256": "8" * 64, "file_count": 1, "byte_count": 2}})
    with pytest.raises(models.PromptableMaskModelError, match="record it absent"):
        _register(world, document)
    assert fx.counts(world["registry"]) == (0, 0, 0)


def test_a_training_store_is_never_hashed_at_registration(world, monkeypatch) -> None:
    hashed = []
    real = models._digest_of
    monkeypatch.setattr(models, "_digest_of", lambda path: hashed.append(Path(path)) or real(path))
    import fisheye.shared.zarr.benchmark_fixture as fixture

    monkeypatch.setattr(fixture, "inventory_tree", lambda path: pytest.fail(f"tree-hashed {path}"))
    document = fx.manifest_copy(world)
    document["inputs"][2] = fx.store_input("ds_b", world["store_b"], recorded=False)
    _register(world, document)
    assert hashed == [world["base"]]


def test_a_store_without_a_training_time_digest_says_so_and_is_never_promotable(world) -> None:
    document = fx.manifest_copy(world)
    document["inputs"][2] = fx.store_input("ds_b", world["store_b"], recorded=False)
    _register(world, document)
    conn = sqlite3.connect(str(world["registry"]))
    row = conn.execute(
        f"SELECT presence, current_path, digest_schema_id, tree_sha256, file_count, byte_count, evidence_json "
        f"FROM {inputs.TABLE} WHERE run_id = ? AND input_key = 'ds_b'", (fx.RUN_ID,)).fetchone()
    try:
        assert row[:3] == ("present", str(world["store_b"]), inputs.LOCATOR_ONLY_DIGEST_SCHEMA_ID)
        assert row[3] == canonical_dataset_path_hash(world["store_b"]) and row[4:6] == (0, 0)
        evidence = json.loads(row[6])
        assert evidence["digest_basis"] == "registration_time_not_training_time"
        assert evidence["training_time_digest"] == "not_recorded"
        with pytest.raises(models.PromptableMaskModelError, match="'ds_b' has no training-time digest"):
            models.promote_promptable_mask_model(conn, fx.RUN_ID)
    finally:
        conn.close()


def test_promotion_re_checks_registration_and_says_what_it_did_not_re_verify(world) -> None:
    _register(world)
    conn = sqlite3.connect(str(world["registry"]))
    try:
        conn.execute("UPDATE datasets SET status = 'missing' WHERE dataset_id = 'ds_a'")
        conn.commit()
        with pytest.raises(models.PromptableMaskModelError, match="'ds_a' is not a registered per-recording"):
            models.promote_promptable_mask_model(conn, fx.RUN_ID)
        conn.execute("UPDATE datasets SET status = 'active', zarr_path = '/elsewhere.zarr' WHERE dataset_id = 'ds_a'")
        conn.commit()
        with pytest.raises(models.PromptableMaskModelError, match="registered at /elsewhere.zarr"):
            models.promote_promptable_mask_model(conn, fx.RUN_ID)
        conn.execute("UPDATE datasets SET zarr_path = ? WHERE dataset_id = 'ds_a'", (str(world["store_a"]),))
        conn.commit()
        # Review finding S5: the fixture's digests are invented and its receipt is a file the
        # operator named; that is evidence at registration, never grounds for promotion.
        with pytest.raises(models.PromptableMaskModelError, match="operator-named receipt"):
            models.promote_promptable_mask_model(conn, fx.RUN_ID)
    finally:
        conn.close()
    assert _row(world["registry"], "training_models")["status"] == "awaiting_promotion"


def _input_row(world: dict, key: str) -> dict:
    conn = sqlite3.connect(str(world["registry"]))
    try:
        row = conn.execute(f"SELECT tree_sha256, evidence_json FROM {inputs.TABLE} WHERE run_id = ? "
                           "AND input_key = ?", (fx.RUN_ID, key)).fetchone()
    finally:
        conn.close()
    return {"tree_sha256": row[0], "evidence": json.loads(row[1])}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d, w: d["inputs"][1]["evidence"].pop("export_receipt"), "needs evidence.export_receipt"),
        (lambda d, w: d["inputs"][1]["evidence"]["export_receipt"].update(sha256="0" * 64), "has sha256"),
        (lambda d, w: d["inputs"][1]["evidence"]["export_receipt"].update(path="/nope/receipt.json"), "missing"),
        (lambda d, w: d["inputs"][1]["recorded_digest"].update(tree_sha256="9" * 64), "not the one export receipt"),
        (lambda d, w: d["inputs"][1]["coverage"]["runs"][0].update(rows=[0, 1]), "coverage is not the one"),
        (lambda d, w: d["inputs"][1]["evidence"].update(export_receipt=fx.write_receipt(
            w["tmp"] / "other.json", {"ds_b": w["store_b"]})), "holds no selection for dataset 'ds_a'"),
    ],
)
def test_a_training_time_digest_must_come_from_its_export_receipt(world, change, message) -> None:
    document = fx.manifest_copy(world)
    change(document, world)
    with pytest.raises(models.PromptableMaskModelError, match=message):
        _register(world, document)
    assert fx.counts(world["registry"]) == (0, 0, 0)


def test_an_altered_receipt_file_is_refused(world) -> None:
    Path(world["receipt"]["path"]).write_text("{}")
    with pytest.raises(models.PromptableMaskModelError, match="has sha256"):
        _register(world)


def test_the_selection_is_recomputed_and_a_change_since_export_is_recorded_not_refused(world, monkeypatch) -> None:
    calls = []

    def recompute(store, *, dataset_id, runs, target_label_schema_id):
        assert target_label_schema_id == "subject_v1_lr"
        calls.append((Path(store), dataset_id, runs))
        same = fx.selection_digest(dataset_id)["tree_sha256"]
        return {"tree_sha256": same if dataset_id == "ds_a" else "f" * 64}

    import fisheye.shared.training_selection_digest as digests

    monkeypatch.setattr(digests, "training_selection_digest", recompute)
    _register(world)
    assert [(path, key) for path, key, _ in calls] == [(world["store_a"], "ds_a"), (world["store_b"], "ds_b")]
    a, b = _input_row(world, "ds_a"), _input_row(world, "ds_b")
    assert a["evidence"]["selection_unchanged_since_export"] is True
    assert b["evidence"]["selection_unchanged_since_export"] is False
    # The receipt's digest stays the training-time claim either way.
    assert b["tree_sha256"] == fx.selection_digest("ds_b")["tree_sha256"]
    assert a["evidence"]["export_receipt_verified"] is True
    assert a["evidence"]["export_receipt"]["sha256"] == world["receipt"]["sha256"]


def test_a_store_whose_selection_cannot_be_recomputed_still_registers_and_says_so(world) -> None:
    _register(world)  # the fixture stores have no refined runs
    evidence = _input_row(world, "ds_a")["evidence"]
    assert evidence["selection_unchanged_since_export"] is False
    assert "refined_subject_masks_runs" in evidence["selection_recompute_error"]


def test_held_out_recordings_must_not_be_behind_any_training_dataset(world) -> None:
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("UPDATE datasets SET recording_id = 'rec_id_b' WHERE dataset_id = 'ds_b'")
    conn.commit()
    conn.close()
    for held_out in (["recC", "recA"], ["rec_id_b"]):
        with pytest.raises(models.PromptableMaskModelError, match="held_out_recordings names the recording"):
            _register(world, fx.manifest_copy(world, held_out_recordings=held_out))
    assert fx.counts(world["registry"]) == (0, 0, 0)


def test_a_registered_models_training_set_keeps_its_dataset_ids(world) -> None:
    registry = Registry(world["registry"])
    try:
        # Before any model names it, the set may change.
        registry.upsert_training_set(set_id=fx.SET_ID, name="x", task_type=models.TASK_TYPE,
                                     query_filter=None, dataset_ids=["ds_a", "ds_b", "ds_c"])
        registry.upsert_training_set(set_id=fx.SET_ID, name="x", task_type=models.TASK_TYPE,
                                     query_filter=None, dataset_ids=["ds_a", "ds_b"])
        models.plan_and_register_promptable_mask_model(registry.conn, world["manifest"])
        with pytest.raises(models.PromptableMaskModelError, match="do not change"):
            registry.upsert_training_set(set_id=fx.SET_ID, name="x", task_type=models.TASK_TYPE,
                                         query_filter=None, dataset_ids=["ds_a"])
        # The same ids (renaming only) are accepted.
        registry.upsert_training_set(set_id=fx.SET_ID, name="renamed", task_type=models.TASK_TYPE,
                                     query_filter=None, dataset_ids=["ds_b", "ds_a"])
    finally:
        registry.close()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.pop("sam3"), "lacks"),
        (lambda d: d["sam3"].update(commit="abc"), "40-character"),
        (lambda d: d.pop("held_out_recordings"), "lacks"),
        (lambda d: d.update(held_out_recordings=[]), "held_out_recordings"),
        (lambda d: d.update(eye_assignment_method="subject_eyes_union_keypoint_assignment_v1"), "eye_assignment_method"),
        (lambda d: d.update(prompt_recipe_id="sam3_text_prompts_v9"), "unknown prompt recipe"),
        (lambda d: d.update(final_metrics={"subject_mask_model_summary": {}}), "U-Net"),
        (lambda d: d.update(trained_on_crops=[]), "trained_on_crops"),
        (lambda d: d["training_lineage"][1].update(first_epoch=12), "previous segment ended"),
        (lambda d: d["training_lineage"][0].update(resumed_from_sha256="4" * 64), "must be null"),
        (lambda d: d["training_lineage"][1].update(resumed_from_sha256=None), "resumed_from_sha256"),
        (lambda d: d["inputs"].pop(0), "exactly one base_weights"),
        (lambda d: d["inputs"].pop(2), "training set 'subject_masks_promptable_set_001' names"),
        (lambda d: d["inputs"][1].pop("recorded_digest"), "training-time 'recorded_digest'"),
        (lambda d: d["inputs"][1].update(training_time_digest="not_recorded"), "training-time 'recorded_digest'"),
        (lambda d: d["inputs"][1].pop("recorded_digest") and d["inputs"][1].pop("coverage")
         and d["inputs"][1].update(training_time_digest="maybe"), "can only be 'not_recorded'"),
        (lambda d: d["inputs"][1]["recorded_digest"].update(
            digest_schema_id="palette.tree_sha256.path_size_content.v1"), "does not say what training read"),
        (lambda d: d["inputs"][1].pop("coverage"), "needs 'coverage'"),
        (lambda d: d["inputs"][1]["coverage"].update(dataset_id="ds_b"), "is not its input_key"),
        (lambda d: d["inputs"][0].update(training_time_digest="not_recorded"), "belong to"),
        (lambda d: d["model"].update(sha256="0" * 64), "fine-tuned weights"),
        (lambda d: d["base_weights"].update(sha256="0" * 64), "base weights"),
        (lambda d: d["environment"].update(identity_sha256="0" * 64), "environment identity"),
        (lambda d: d["sam3"].update(local_patch_sha256="5" * 64), "names local_patch_sha256"),
        (lambda d: d.update(status="failed"), "status"),
        (lambda d: d.update(set_id="no_such_set"), "not registered"),
        (lambda d: d.update(unexpected=1), "unknown keys"),
    ],
)
def test_registration_refuses_a_manifest_missing_or_contradicting_provenance(world, change, message) -> None:
    document = fx.manifest_copy(world)
    change(document)
    with pytest.raises(models.PromptableMaskModelError, match=message):
        _register(world, document)
    assert fx.counts(world["registry"]) == (0, 0, 0)


def test_any_failure_inside_the_transaction_leaves_nothing(world, monkeypatch) -> None:
    def broken(conn, plan):
        raise models.PromptableMaskModelError("check failed after every insert")

    monkeypatch.setattr(models, "_check_written", broken)
    with pytest.raises(models.PromptableMaskModelError, match="check failed"):
        _register(world)
    assert fx.counts(world["registry"]) == (0, 0, 0)
    monkeypatch.undo()

    calls = {"n": 0}
    real_insert = inputs.insert

    def insert_then_fail(conn, item):
        calls["n"] += 1
        if calls["n"] == 2:
            raise inputs.TrainingRunInputError("disk full")
        real_insert(conn, item)

    monkeypatch.setattr(inputs, "insert", insert_then_fail)
    with pytest.raises(inputs.TrainingRunInputError):
        _register(world)
    assert fx.counts(world["registry"]) == (0, 0, 0)


def test_a_registered_model_is_registered_once(world) -> None:
    _register(world)
    with pytest.raises(models.PromptableMaskModelError, match="already in training_runs"):
        _register(world)


def test_the_plan_refuses_a_training_set_changed_since_planning(world) -> None:
    conn = sqlite3.connect(str(world["registry"]))
    try:
        plan = models.plan_registration(conn, world["manifest"])
        conn.execute("UPDATE training_sets SET dataset_ids_json = '[\"ds_a\"]' WHERE set_id = ?", (fx.SET_ID,))
        conn.commit()
        with pytest.raises(models.PromptableMaskModelError, match="changed since the plan"):
            models.register_promptable_mask_model(conn, plan)
    finally:
        conn.close()
    assert fx.counts(world["registry"]) == (0, 0, 0)


# --- the training set registered with the model -----------------------------------


def _set_row(registry_path: Path, set_id: str = fx.SET_ID) -> dict:
    conn = sqlite3.connect(str(registry_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM training_sets WHERE set_id = ?", (set_id,)).fetchone()
        return dict(row) if row is not None else {}
    finally:
        conn.close()


def _without_set(world: dict) -> dict:
    """The world's manifest carrying the set's definition, and no such set in the registry."""

    conn = sqlite3.connect(str(world["registry"]))
    try:
        conn.execute("DELETE FROM training_sets WHERE set_id = ?", (fx.SET_ID,))
        conn.commit()
    finally:
        conn.close()
    document = fx.manifest_copy(world)
    document["training_set"] = {"name": "promptable test set", "dataset_ids": ["ds_b", "ds_a"]}
    return document


def test_a_manifest_that_defines_its_set_registers_the_set_and_the_model_together(world) -> None:
    document = _without_set(world)
    assert _set_row(world["registry"]) == {}
    _register(world, document)
    row = _set_row(world["registry"])
    assert row["task_type"] == models.TASK_TYPE and row["name"] == "promptable test set"
    assert json.loads(row["dataset_ids_json"]) == ["ds_a", "ds_b"]
    assert json.loads(row["invocation_json"])["registered_with_run_id"] == fx.RUN_ID
    assert fx.counts(world["registry"]) == (1, 3, 1)
    # The set is then held to its ids like any set a registered model names.
    registry = Registry(world["registry"])
    try:
        with pytest.raises(models.PromptableMaskModelError, match="dataset ids do not change"):
            registry.upsert_training_set(set_id=fx.SET_ID, name="x", task_type=models.TASK_TYPE,
                                         query_filter=None, dataset_ids=["ds_a"])
    finally:
        registry.close()


def test_a_failure_after_the_set_was_inserted_leaves_neither_the_set_nor_the_model(world, monkeypatch) -> None:
    document = _without_set(world)

    def broken(conn, plan):
        raise models.PromptableMaskModelError("check failed after every insert")

    monkeypatch.setattr(models, "_check_written", broken)
    with pytest.raises(models.PromptableMaskModelError, match="check failed"):
        _register(world, document)
    assert _set_row(world["registry"]) == {}
    assert fx.counts(world["registry"]) == (0, 0, 0)


def test_without_a_set_definition_an_unregistered_set_is_still_refused(world) -> None:
    document = _without_set(world)
    del document["training_set"]
    with pytest.raises(models.PromptableMaskModelError, match="is not registered"):
        _register(world, document)
    assert _set_row(world["registry"]) == {}


def test_a_set_already_registered_is_left_as_it_is_and_must_match_the_definition(world) -> None:
    before = _set_row(world["registry"])
    document = fx.manifest_copy(world)
    document["training_set"] = {"name": "another name", "dataset_ids": ["ds_a"]}
    with pytest.raises(models.PromptableMaskModelError, match="other dataset ids"):
        _register(world, document)
    assert fx.counts(world["registry"]) == (0, 0, 0)
    document["training_set"] = {"name": "another name", "dataset_ids": ["ds_a", "ds_b"]}
    _register(world, document)
    assert _set_row(world["registry"]) == before
    assert fx.counts(world["registry"]) == (1, 3, 1)


def test_a_set_definition_must_cover_exactly_the_trained_inputs(world) -> None:
    document = _without_set(world)
    document["training_set"]["dataset_ids"] = ["ds_a", "ds_b", "ds_c"]
    with pytest.raises(models.PromptableMaskModelError):
        _register(world, document)
    assert _set_row(world["registry"]) == {}
    assert fx.counts(world["registry"]) == (0, 0, 0)


@pytest.mark.parametrize("definition", [
    {"name": "s"}, {"dataset_ids": ["ds_a"]}, {"name": "s", "dataset_ids": []},
    {"name": "s", "dataset_ids": ["ds_a", "ds_a"]}, {"name": "", "dataset_ids": ["ds_a"]},
    {"name": "s", "dataset_ids": ["ds_a"], "task_type": "subject_masks"},
])
def test_a_malformed_set_definition_is_refused(world, definition) -> None:
    document = _without_set(world)
    document["training_set"] = definition
    with pytest.raises(models.PromptableMaskModelError):
        _register(world, document)
    assert _set_row(world["registry"]) == {}


def test_a_set_registered_between_plan_and_write_is_refused(world) -> None:
    document = _without_set(world)
    conn = sqlite3.connect(str(world["registry"]))
    try:
        plan = models.plan_registration(conn, document)
        conn.execute("INSERT INTO training_sets (set_id, name, task_type, dataset_ids_json) VALUES (?, ?, ?, ?)",
                     (fx.SET_ID, "raced", models.TASK_TYPE, '["ds_a", "ds_b"]'))
        conn.commit()
        with pytest.raises(models.PromptableMaskModelError, match="registered since the plan"):
            models.register_promptable_mask_model(conn, plan)
    finally:
        conn.close()
    assert _set_row(world["registry"])["name"] == "raced"
    assert fx.counts(world["registry"]) == (0, 0, 0)


def test_the_command_publishes_the_set_and_the_model_in_one_publication(world, monkeypatch, capsys) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    path = fx.write_manifest(world, _without_set(world))
    before = fx.sha(world["registry"])
    assert cli.main(["--registry", str(world["registry"]), "--manifest", str(path), "--dry-run"]) == 0
    assert fx.sha(world["registry"]) == before
    planned = json.loads(capsys.readouterr().out)["would_insert"]["training_sets"]
    assert planned["set_id"] == fx.SET_ID and planned["task_type"] == models.TASK_TYPE
    receipts = world["tmp"] / "receipts"
    assert cli.main(["--registry", str(world["registry"]), "--manifest", str(path),
                     "--backup", str(world["tmp"] / "backup.sqlite"), "--receipt-dir", str(receipts)]) == 0
    assert _set_row(world["registry"])["task_type"] == models.TASK_TYPE
    assert fx.counts(world["registry"]) == (1, 3, 1)
    (receipt_path,) = [p for p in receipts.glob("register_*.json") if not p.name.endswith(".intent.json")]
    receipt = json.loads(receipt_path.read_text())
    assert receipt["publication"]["mutation_result"]["training_set_registered"] == fx.SET_ID
    # The backup taken before the publication holds neither row.
    backup = sqlite3.connect(str(world["tmp"] / "backup.sqlite"))
    try:
        assert backup.execute("SELECT COUNT(*) FROM training_sets WHERE set_id = ?", (fx.SET_ID,)).fetchone()[0] == 0
    finally:
        backup.close()


# --- the generic paths refuse or skip the task type ---------------------------------


def test_the_generic_writers_refuse_the_task_type_and_never_overwrite_a_registered_model(world) -> None:
    _register(world)
    before = (_row(world["registry"], "training_runs"), _row(world["registry"], "training_models"))
    registry = Registry(world["registry"])
    try:
        common = dict(config_path=None, manifest_path=None, model_path=None, metrics_path=None,
                      status="success", final_metrics={})
        with pytest.raises(models.PromptableMaskModelError, match="does not write"):
            registry.record_training_run(run_id="other", set_id=None, task_type=models.TASK_TYPE, **common)
        # Inferred from the name as well, never read as a U-Net subject_masks run.
        with pytest.raises(models.PromptableMaskModelError, match="does not write"):
            registry.record_training_run(run_id="subject_masks_promptable_x", set_id=None, **common)
        with pytest.raises(models.PromptableMaskModelError, match="registered"):
            registry.record_training_run(run_id=fx.RUN_ID, set_id="s", task_type="detect", **common)
        model_args = dict(set_id=None, model_path=None, model_sha256=None, metrics_path=None,
                          metrics_sha256=None, status="success", final_metrics={})
        with pytest.raises(models.PromptableMaskModelError, match="does not write"):
            registry.record_training_model(run_id="other", task_type=models.TASK_TYPE, **model_args)
        with pytest.raises(models.PromptableMaskModelError, match="registered"):
            registry.record_training_model(run_id=fx.RUN_ID, task_type="subject_masks", **model_args)
        with pytest.raises(models.PromptableMaskModelError, match="registered"):
            registry.record_detection_model(run_id=fx.RUN_ID, **model_args)
    finally:
        registry.close()
    assert (_row(world["registry"], "training_runs"), _row(world["registry"], "training_models")) == before
    assert fx.counts(world["registry"], "other") == (0, 0, 0)


def test_the_task_type_is_not_an_alias_of_subject_masks() -> None:
    from fisheye.registry.db import _infer_task_type, _normalize_task_type

    assert _normalize_task_type("subject_masks_promptable") == "subject_masks_promptable"
    assert _normalize_task_type("subject_masks") == "subject_masks"
    assert _infer_task_type(set_id="subject_masks_promptable_set") == "subject_masks_promptable"
    assert _infer_task_type(model_path="/models/subject_masks_promptable/s/r/state.pt") == (
        "subject_masks_promptable")
    assert _infer_task_type(set_id="subject_masks_unet_set") == "subject_masks"


def test_the_model_table_backfill_skips_the_task_type(world) -> None:
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("INSERT INTO training_runs (run_id, set_id, task_type, status) VALUES (?, ?, ?, ?)",
                 ("orphan_promptable", fx.SET_ID, models.TASK_TYPE, "success"))
    conn.execute("INSERT INTO training_runs (run_id, set_id, task_type, status) VALUES (?, ?, ?, ?)",
                 ("orphan_detect", "set_d", "detect", "success"))
    conn.commit()
    conn.close()
    registry = Registry(world["registry"])
    try:
        assert maintenance._backfill_model_tables(registry, dry_run=True)["detection_missing"] == 1
        summary = maintenance._backfill_model_tables(registry, dry_run=False)
        assert summary["detection_inserted"] == 1
        assert _row(world["registry"], "training_models", "orphan_promptable") == {}
        assert _row(world["registry"], "training_models", "orphan_detect")["run_id"] == "orphan_detect"
    finally:
        registry.close()


def test_the_historical_input_backfill_skips_the_task_type(world) -> None:
    manifest = world["tmp"] / "m.json"
    manifest.write_text(json.dumps({"merged_export": {"zarr_path": str(world["store_a"])}}))
    document = fx.manifest_copy(world)
    _register(world, document)
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("UPDATE training_runs SET manifest_path = ?, manifest_sha256 = ? WHERE run_id = ?",
                 (str(manifest), fx.sha(manifest), fx.RUN_ID))
    conn.commit()
    conn.close()
    planned, skipped = inputs_backfill.plan(world["registry"], durable_root=world["tmp"])
    assert [item.run_id for item in planned] == []
    assert [entry["run_id"] for entry in skipped] == []


# --- promotion and lookups -----------------------------------------------------------


def test_an_awaiting_model_is_never_resolved_for_unattended_use(world) -> None:
    """Promotion of a promotable model and the lookups after it: see
    test_training_selection_digest_and_merged_inputs.py (the only promotable inputs today)."""

    _register(world)
    conn = sqlite3.connect(str(world["registry"]))
    try:
        assert models.get_promptable_mask_model(conn, fx.RUN_ID).status == "awaiting_promotion"
        with pytest.raises(models.PromptableMaskModelError, match="unattended use takes only 'success'"):
            models.resolve_unattended_promptable_mask_model(conn, fx.RUN_ID)
    finally:
        conn.close()


def test_lookup_refuses_other_task_types_and_verification_rehashes_the_files(world) -> None:
    _register(world)
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("INSERT INTO training_runs (run_id, task_type, status) VALUES ('u', 'subject_masks', 'success')")
    conn.execute("INSERT INTO training_models (run_id, task_type, status) VALUES ('u', 'subject_masks', 'success')")
    conn.commit()
    try:
        with pytest.raises(models.PromptableMaskModelError, match="is not a"):
            models.get_promptable_mask_model(conn, "u")
        with pytest.raises(models.PromptableMaskModelError, match="no registered model"):
            models.get_promptable_mask_model(conn, "missing")
        model = models.get_promptable_mask_model(conn, fx.RUN_ID)
    finally:
        conn.close()
    assert set(models.verify_promptable_mask_model_files(model)) == {"model", "base_weights", "environment_identity"}
    world["weights"].write_bytes(b"changed")
    with pytest.raises(models.PromptableMaskModelError, match="fine-tuned weights"):
        models.verify_promptable_mask_model_files(model)


# --- the command ---------------------------------------------------------------------


def test_the_command_needs_an_explicit_registry(world, capsys) -> None:
    path = fx.write_manifest(world, world["manifest"])
    with pytest.raises(SystemExit) as exc:
        cli.main(["--manifest", str(path), "--dry-run"])
    assert exc.value.code == 2
    assert "--registry" in capsys.readouterr().err


def test_a_dry_run_prints_the_rows_and_writes_nothing(world, capsys) -> None:
    path = fx.write_manifest(world, world["manifest"])
    before = fx.sha(world["registry"])
    assert cli.main(["--registry", str(world["registry"]), "--manifest", str(path), "--dry-run"]) == 0
    assert fx.sha(world["registry"]) == before
    report = json.loads(capsys.readouterr().out)
    plan = report["would_insert"]
    assert report["dry_run"] is True
    assert plan["training_runs"]["task_type"] == models.TASK_TYPE
    assert plan["training_runs"]["manifest_sha256"] == fx.sha(path)
    assert len(plan["training_run_inputs"]) == 3
    assert plan["training_models"]["status"] == "awaiting_promotion"


def test_the_command_refuses_and_writes_nothing_for_a_bad_manifest(world, capsys) -> None:
    document = fx.manifest_copy(world)
    document["model"]["sha256"] = "0" * 64
    path = fx.write_manifest(world, document)
    before = fx.sha(world["registry"])
    assert cli.main(["--registry", str(world["registry"]), "--manifest", str(path), "--dry-run"]) == 65
    assert cli.main(["--registry", str(world["registry"]), "--manifest", str(path),
                     "--backup", str(world["tmp"] / "b.sqlite"), "--receipt-dir", str(world["tmp"] / "r")]) == 65
    assert fx.sha(world["registry"]) == before


def test_the_command_writes_through_the_shadow_gateway_with_a_receipt(world, monkeypatch) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    path = fx.write_manifest(world, world["manifest"])
    receipts = world["tmp"] / "receipts"
    assert cli.main(["--registry", str(world["registry"]), "--manifest", str(path),
                     "--backup", str(world["tmp"] / "backup.sqlite"), "--receipt-dir", str(receipts)]) == 0
    assert (world["tmp"] / "backup.sqlite").exists()
    (receipt_path,) = [p for p in receipts.glob("register_*.json") if not p.name.endswith(".intent.json")]
    receipt = json.loads(receipt_path.read_text())
    assert receipt["schema_id"] == cli.RECEIPT_SCHEMA
    assert receipt["publication"]["mutation_result"]["registered"] == fx.RUN_ID
    assert fx.counts(world["registry"]) == (1, 3, 1)
    (intent_path,) = receipts.glob("register_*.intent.json")
    assert json.loads(intent_path.read_text())["schema_id"] == cli.INTENT_SCHEMA


def test_a_crash_between_publication_and_receipt_leaves_the_intent_record(world, monkeypatch) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    path = fx.write_manifest(world, world["manifest"])
    receipts = world["tmp"] / "receipts"
    real_write = cli._write_json

    def crash_on_receipt(target, payload):
        if not str(target).endswith(".intent.json"):
            raise KeyboardInterrupt("killed after the registry publication")
        return real_write(target, payload)

    monkeypatch.setattr(cli, "_write_json", crash_on_receipt)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["--registry", str(world["registry"]), "--manifest", str(path),
                  "--backup", str(world["tmp"] / "backup.sqlite"), "--receipt-dir", str(receipts)])
    assert fx.counts(world["registry"]) == (1, 3, 1)  # published
    (intent_path,) = receipts.glob("register_*.intent.json")
    intent = json.loads(intent_path.read_text())
    assert intent["schema_id"] == cli.INTENT_SCHEMA
    assert intent["would_insert"]["run_id"] == fx.RUN_ID


def test_the_command_refuses_to_write_inside_an_lsf_job(world, monkeypatch) -> None:
    monkeypatch.setenv("LSB_JOBID", "7")
    path = fx.write_manifest(world, world["manifest"])
    before = fx.sha(world["registry"])
    assert cli.main(["--registry", str(world["registry"]), "--manifest", str(path),
                     "--backup", str(world["tmp"] / "b.sqlite"), "--receipt-dir", str(world["tmp"] / "r")]) == 65
    assert fx.sha(world["registry"]) == before


# --- guard: only the atomic path inserts the task type ---------------------------------

_OWNER = SRC / "registry" / "promptable_mask_models.py"
_INSERT = re.compile(r"INSERT\s+(?:OR\s+\w+\s+)?INTO\s+(\{?\w+\}?)", re.IGNORECASE)
_TASK_TYPE_TOKEN = re.compile(rf"(?<![A-Za-z0-9_]){models.TASK_TYPE}(?![A-Za-z0-9_])")
_TRAINING_TABLES = {"training_runs", "training_models", "training_run_inputs"}
# Modules whose inserts name their table through a variable.
_DYNAMIC_TABLE_WRITERS = {"registry/promptable_mask_models.py", "registry/training_run_inputs.py"}
# Every function in src/fisheye that inserts into these tables. Each one other
# than the owner's refuses or skips 'subject_masks_promptable' (tested above);
# training_run_inputs.insert writes inputs only, never a run's task type.
_TRAINING_TABLE_INSERTS = {
    ("registry/db.py", "record_training_run"),
    ("registry/db.py", "record_training_model"),
    ("registry/maintenance.py", "_backfill_model_tables"),
    ("registry/migration_bodies.py", "_migration_001_initial_schema"),
    ("registry/promptable_mask_models.py", "_insert"),
    ("registry/training_run_inputs.py", "insert"),
}
# Files that may spell the task type: the owner, and the generic paths that exclude it.
_TASK_TYPE_SPELLERS = {
    "registry/promptable_mask_models.py",
    "registry/db.py",
    "registry/maintenance.py",
    "registry/model_resolution.py",
    "utils/backfill_training_run_inputs.py",
}


def _strings(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value if isinstance(part, ast.Constant) else "{" + ast.unparse(part.value) + "}"
            for part in node.values
        )
    return ""


def _inserting_functions(path: Path, relative: str) -> set[tuple[str, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = set()
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(function):
            for table in _INSERT.findall(_strings(node)):
                if table.lower() in _TRAINING_TABLES or (
                        table.startswith("{") and relative in _DYNAMIC_TABLE_WRITERS):
                    found.add((relative, function.name))
    return found


def test_only_the_known_functions_insert_training_runs_models_or_inputs() -> None:
    found = set()
    for path in sorted(SRC.rglob("*.py")):
        found |= _inserting_functions(path, path.relative_to(SRC).as_posix())
    assert found == _TRAINING_TABLE_INSERTS, (
        "A new writer of training_runs/training_models/training_run_inputs must refuse "
        "'subject_masks_promptable' and be listed here with a test; only "
        "fisheye.registry.promptable_mask_models.register_promptable_mask_model inserts it."
    )


def test_only_the_owner_and_the_excluding_generic_paths_spell_the_task_type() -> None:
    offenders = {}
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docstrings = {
            id(owner.body[0].value) for owner in ast.walk(tree)
            if isinstance(owner, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and owner.body and isinstance(owner.body[0], ast.Expr)
            and isinstance(owner.body[0].value, ast.Constant)
        }
        lines = [node.lineno for node in ast.walk(tree)
                 if isinstance(node, ast.Constant) and isinstance(node.value, str)
                 and id(node) not in docstrings and _TASK_TYPE_TOKEN.search(node.value)]
        if lines and relative not in _TASK_TYPE_SPELLERS:
            offenders[relative] = lines
    assert offenders == {}
    # Outside the owner, the literal only ever appears in a refusal or an exclusion.
    for relative in _TASK_TYPE_SPELLERS - {"registry/promptable_mask_models.py"}:
        source = (SRC / relative).read_text(encoding="utf-8")
        for line in source.splitlines():
            if f"'{models.TASK_TYPE}'" in line and not line.strip().startswith("#"):
                assert ("<>" in line or "IS NOT" in line), (relative, line)


def test_the_owner_is_the_only_caller_that_inserts_with_the_task_type() -> None:
    # The owner's insert helper writes the plan's rows, whose task type is fixed.
    source = _OWNER.read_text(encoding="utf-8")
    assert '"task_type": TASK_TYPE' in source
    assert _inserting_functions(_OWNER, "registry/promptable_mask_models.py") == {
        ("registry/promptable_mask_models.py", "_insert")}
