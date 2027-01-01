"""The seed command, validate_subject_mask_seed_run, and the editable run made from a seed."""

from __future__ import annotations

import json

import numpy as np
import pytest
import zarr

from fisheye.flow import probes
from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.segmentation.subject_mask_seed_validation import (
    SEED_METHOD,
    SEED_METHODS_WITHOUT_CROP_SOURCE,
    SEED_REASON_CODES,
    SubjectMaskSeedValidationError,
    validate_subject_mask_seed_run,
)
from fisheye.shared.zarr_run_completion import RUN_COMPLETION_STATUS_ATTR
from tests.unit.fisheye import _promptable_seed_fixtures as fx

NO, MANY, ONE_EYE, HEADING, BODY_UNAVAILABLE, FALLBACK = (SEED_REASON_CODES[k] for k in (
    "no_detection", "too_many_detections", "one_eye_only", "heading_undefined", "body_unavailable",
    "heading_reference_fallback"))


@pytest.fixture()
def store(tmp_path):
    return fx.make_store(tmp_path / "rec_training.zarr")


@pytest.fixture()
def intermediate(store, tmp_path):
    path = tmp_path / "seed.npz"
    fx.write_intermediate(store, path)
    return path


@pytest.fixture()
def seeded(store, intermediate):
    summary = seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))
    return store, summary


def _run(store, mode="r", name="seed_001"):
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)["subject_mask_runs"][name]


def _validate(store, **overrides):
    kwargs = dict(run="seed_001", crop_run=fx.CROP_RUN, model_run_id=fx.MODEL_RUN_ID,
                  weights_sha256=fx.WEIGHTS_SHA, model_status_at_seal="awaiting_promotion",
                  score_threshold=fx.THRESHOLD, part_outside_body_max_fraction=fx.OUTSIDE_MAX)
    kwargs.update(overrides)
    return validate_subject_mask_seed_run(store, **kwargs)


# --- the seed --------------------------------------------------------------------


def test_count_rules_and_eye_sides_per_row(seeded):
    store, summary = seeded
    run = _run(store)
    reasons = np.asarray(run["seed_reason_code"][:])
    valid = np.asarray(run["seed_valid"][:])
    # columns: subject_body, eye_left, eye_right, swim_bladder
    assert reasons.tolist() == [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, ONE_EYE, ONE_EYE, NO],
        # two fish: no accepted body, so no part is seeded.
        [MANY, BODY_UNAVAILABLE, BODY_UNAVAILABLE, BODY_UNAVAILABLE],
        # no bladder: the sides would come from the body centroid, so no eye (v3).
        [0, FALLBACK, FALLBACK, NO],
    ]
    assert np.array_equal(valid, reasons == 0)
    masks = np.asarray(run["masks_roi"][:])
    upper, lower = fx.disk(fx.EYE_UPPER_XY, 3), fx.disk(fx.EYE_LOWER_XY, 3)
    for row in (0, 1):  # the upper eye is anatomical left in every row
        assert np.array_equal(masks[row, 1].astype(bool), upper), row
        assert np.array_equal(masks[row, 2].astype(bool), lower), row
    assert not masks[~valid].any()
    probs = np.asarray(run["mask_probs_roi"][:], dtype=np.float32)
    assert not probs[~valid].any() and probs[valid].max() > 0.9
    metrics = run["metrics"]
    assert metrics["eye_assignment_body_fallback"][:].tolist() == [False, False, False, False, True]
    assert metrics["eye_assignment_reference"][:].tolist() == [1, 1, 0, 0, 2]
    assert metrics["detection_count"][:].tolist() == [[1, 2, 1], [1, 2, 1], [1, 1, 0], [2, 3, 2], [1, 2, 0]]
    assert metrics["part_outside_body_dropped"][:].tolist() == [[0, 0]] * 5
    scores = np.asarray(metrics["model_score"][:])
    assert np.isnan(scores[~valid]).all() and np.isfinite(scores[valid]).all()
    assert summary["seed_valid_counts"] == {"subject_body": 4, "eye_left": 2, "eye_right": 2, "swim_bladder": 2}
    assert run.attrs["eye_assignment"]["body_fallback_rows"] == 1


def test_the_run_is_complete_bound_to_its_model_and_selector_ineligible(seeded):
    store, _summary = seeded
    run = _run(store)
    attrs = dict(run.attrs)
    assert attrs[RUN_COMPLETION_STATUS_ATTR] == "complete"
    assert attrs["stage_selector_eligible"] is False
    parent = zarr.open_group(str(store), mode="r", use_consolidated=False)["subject_mask_runs"]
    assert "latest" not in parent.attrs
    assert attrs["label_schema_id"] == "subject_v1_lr"
    assert attrs["mask_labels"] == ["subject_body", "eye_left", "eye_right", "swim_bladder"]
    binding = attrs["seed_model_binding"]
    assert binding["registered_run_id"] == fx.MODEL_RUN_ID
    assert binding["weights_sha256"] == fx.WEIGHTS_SHA
    assert binding["base_weights_sha256"] == fx.BASE_SHA
    assert binding["environment_identity_sha256"] == fx.ENV_SHA
    assert binding["model_status_at_seal"] == "awaiting_promotion"
    assert binding["prompt_recipe_id"] == fx.RECIPE and binding["score_threshold"] == 0.5
    assert binding["part_outside_body_max_fraction"] == 0.2
    assert binding["seed_method"] == attrs["method"] == "promptable_subject_mask_seed_v4"
    # The crop source is read and recorded even when no sealed value was given.
    assert attrs["seed_crop_source"] == {
        "schema": "palette.subject_mask_seed_crop_source.v2",
        "crop_run": fx.CROP_RUN,
        "pixel_contract": fx.PIXEL_CONTRACT,
        "pixel_contract_source": "declared_roi_pixel_contract",
        "crop_source_compression": json.loads(fx.NOT_RECORDED_COMPRESSION_JSON),
        "crop_source_compression_detail": fx.NOT_RECORDED_COMPRESSION_DETAIL,
        "model_trained_on_compression": "not_recorded_by_model_registration",
        "compression_note": ("the store's crop run records no compression for its crops; the model "
                             "registration records no compression for its training crops"),
        # A declared contract covers every row; the naming says it was declared.
        "row_naming": fx.row_naming(5),
        # A declared-contract run is not of the acquisition-hybrid provider.
        "crop_run_publication": fx.PUBLICATION_NOT_THIS_PROVIDER,
        "compared_to_sealed_task": False,
    }
    assert attrs["run_provenance"]["params"]["crop_source"] == attrs["seed_crop_source"]
    assert binding["eye_rule_limits"] == {"eyes_overlap_max_iou": 0.05, "heading_min_separation_ratio": 1.4,
                                          "eye_axis_max_deviation_deg": 20.0, "heading_min_body_lead": 0.3}
    assert attrs["eye_assignment"]["assignment_method"] == "subject_eye_instances_mask_heading_assignment_v2"
    assert attrs["eye_assignment"]["heading_min_separation_ratio"] == 1.4
    assert run["available_channels"][:].tolist() == [True] * 4
    crop = zarr.open_group(str(store), mode="r", use_consolidated=False)["crop_runs"][fx.CROP_RUN]
    assert np.array_equal(crop["frame_indices"][:][run["source_crop_row_ids"][:]], run["frame_indices"][:])
    for component in attrs["mask_labels"]:
        prov = run["components"][component]["provenance"].attrs
        assert prov["source_crop_run"] == fx.CROP_RUN and prov["source_method"] == attrs["method"]
    assert run["components"]["eye_left"]["provenance"].attrs["assignment_method"] == (
        "subject_eye_instances_mask_heading_assignment_v2")
    assert "subject_eyes_union" not in json.dumps(attrs["eye_assignment"])


def test_an_existing_destination_is_refused(seeded, intermediate):
    store, _ = seeded
    with pytest.raises(seed_mod.SeedRefused, match="destination exists"):
        seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))


@pytest.mark.parametrize("override, message", [
    ({"weights_sha256": "c" * 64}, "fine-tuned weights sha256"),
    ({"base_weights_sha256": "c" * 64}, "base weights sha256"),
    ({"score_threshold": 0.4}, "score threshold"),
    ({"intermediate_sha256": "0" * 64}, "intermediate has sha256"),
    ({"model_status_at_seal": "failed"}, "model status"),
    ({"environment_identity_sha256": "not-hex"}, "environment identity"),
])
def test_a_mismatch_with_the_sealed_task_is_refused_before_anything_is_written(
    store, intermediate, override, message
):
    with pytest.raises(seed_mod.SeedRefused, match=message):
        seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate, **override))
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert "subject_mask_runs" not in root


def test_a_row_signature_mismatch_is_refused(store, intermediate):
    crop = zarr.open_group(str(store), mode="r+", use_consolidated=False)["crop_runs"][fx.CROP_RUN]
    signature = np.asarray(crop["source_row_signature"][:])
    signature[0, 5] ^= 1
    crop["source_row_signature"][:] = signature
    with pytest.raises(seed_mod.SeedRefused, match="source_row_signature differs"):
        seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))


def test_the_command_line_exit_codes(store, intermediate, capsys):
    argv = [str(store), "--crop-run", fx.CROP_RUN, "--run-name", "seed_cli",
            "--crop-pixel-contract", fx.PIXEL_CONTRACT,
            "--crop-source-compression", fx.NOT_RECORDED_COMPRESSION_JSON,
            "--crop-row-naming", fx.row_naming_json(5),
            "--intermediate", str(intermediate), "--model-run-id", fx.MODEL_RUN_ID,
            "--weights-sha256", fx.WEIGHTS_SHA, "--base-weights-sha256", fx.BASE_SHA,
            "--environment-identity-sha256", fx.ENV_SHA, "--model-status-at-seal", "success",
            "--prompt-recipe-id", fx.RECIPE, "--score-threshold", "0.5",
            "--part-outside-body-max-fraction", "0.2"]
    assert seed_mod.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["run"] == "seed_cli"
    assert seed_mod.main(argv) == seed_mod.EXIT_REFUSED
    assert _run(store, name="seed_cli").attrs["seed_crop_source"]["compared_to_sealed_task"] is True
    # The sealed crop source is not optional on the command line.
    with pytest.raises(SystemExit):
        seed_mod.main([word for word in argv if word not in (
            "--crop-pixel-contract", fx.PIXEL_CONTRACT,
            "--crop-source-compression", fx.NOT_RECORDED_COMPRESSION_JSON,
            "--crop-row-naming", fx.row_naming_json(5))])
    with pytest.raises(SystemExit):
        seed_mod.main([word for word in argv if word not in (
            "--crop-row-naming", fx.row_naming_json(5))])


def test_the_keypoint_cross_check_is_stored_and_never_changes_the_seed(store, intermediate):
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    kp = root.create_group("refined_keypoints_runs").create_group("kp_001")
    kp.attrs.update({"source_crop_run": fx.CROP_RUN,
                     "keypoint_labels": ["swim_bladder", "eye_left", "eye_right"]})
    points = np.zeros((4, 3, 2), dtype=np.float32)
    points[:, 0] = fx.BLADDER_XY
    points[:, 1] = fx.EYE_UPPER_XY
    points[:, 2] = fx.EYE_LOWER_XY
    points[1, 1], points[1, 2] = fx.EYE_LOWER_XY, fx.EYE_UPPER_XY  # crop row 1: swapped labels
    kp.create_array("keypoints_roi", data=points)
    kp.create_array("source_crop_row_ids", data=np.asarray([0, 1, 2, 4], dtype=np.int64))
    kp.create_array("detection_success", data=np.asarray([True, True, True, False]))
    seed_mod.seed_subject_masks_promptable(
        store, **fx.seed_kwargs(store, intermediate, keypoint_group="refined_keypoints_runs",
                                keypoint_run="kp_001"))
    run = _run(store)
    labels = run.attrs["eye_assignment"]["keypoint_check_codes"]
    checks = [labels[str(code)] for code in run["metrics"]["eye_keypoint_check"][:]]
    # Row 4 has no bladder; with the body as reference its eyes are refused, so the check is not applicable.
    assert checks == ["agree", "disagree", "not_applicable", "not_applicable", "not_applicable"]
    masks = np.asarray(run["masks_roi"][:])
    assert np.array_equal(masks[1, 1].astype(bool), fx.disk(fx.EYE_UPPER_XY, 3))
    assert run.attrs["eye_assignment"]["keypoint_source"]["keypoint_run"] == "kp_001"


def test_a_consolidated_store_is_reconsolidated_to_show_the_run(tmp_path):
    store = fx.make_store(tmp_path / "c.zarr", consolidated=True)
    path = tmp_path / "c.npz"
    fx.write_intermediate(store, path)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, path))
    view = zarr.open_group(str(store), mode="r", use_consolidated=True)
    assert view["subject_mask_runs"]["seed_001"].attrs[RUN_COMPLETION_STATUS_ATTR] == "complete"


def test_a_run_whose_job_stopped_before_consolidation_does_not_validate(tmp_path, monkeypatch):
    """Review finding S2: complete in the direct metadata, absent from the consolidated view."""

    store = fx.make_store(tmp_path / "c.zarr", consolidated=True)
    path = tmp_path / "c.npz"
    fx.write_intermediate(store, path)
    # The job is killed after mark_run_complete, before the re-consolidation.
    monkeypatch.setattr(seed_mod, "publish_consolidated_run_view", lambda *a, **k: None)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, path))
    monkeypatch.undo()
    assert _run(store).attrs[RUN_COMPLETION_STATUS_ATTR] == "complete"
    with pytest.raises(SubjectMaskSeedValidationError, match="not published"):
        _validate(store)
    # Publishing it (as the writer's last step does) makes it valid.
    from fisheye.shared.zarr_helpers import consolidate_metadata_capture_expected_warnings

    consolidate_metadata_capture_expected_warnings(store)
    assert len(_validate(store)) == 64


def test_an_editable_run_whose_job_stopped_before_consolidation_is_not_done(tmp_path, monkeypatch):
    from fisheye.utils import prepare_refined_subject_mask_run as prepare_mod

    store = fx.make_store(tmp_path / "c.zarr", consolidated=True)
    path = tmp_path / "c.npz"
    fx.write_intermediate(store, path)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, path))
    monkeypatch.setattr(seed_mod, "publish_consolidated_run_view", lambda *a, **k: None)
    prepare_mod.prepare_refined_subject_mask_run(store, subject_run="seed_001", refined_run="edit_001")
    monkeypatch.undo()
    with pytest.raises(probes.ProbeNotSatisfied, match="not published"):
        probes.refined_subject_mask_editable_run(
            {"training_zarr": str(store), "editable_run": "edit_001", "seed_run": "seed_001"})


# --- the validator ---------------------------------------------------------------


def test_a_valid_seed_run_validates_to_a_digest_and_the_probe_agrees(seeded, intermediate):
    store, _ = seeded
    digest = _validate(store)
    assert len(digest) == 64 and set(digest) <= set("0123456789abcdef")
    assert _validate(store) == digest
    values = {"training_zarr": str(store), "seed_run": "seed_001", "crop_run": fx.CROP_RUN,
              "model_run_id": fx.MODEL_RUN_ID, "model_weights_sha256": fx.WEIGHTS_SHA,
              "model_status_at_seal": "awaiting_promotion", "score_threshold": "0.5",
              "part_outside_body_max_fraction": "0.2", "model_base_weights_sha256": fx.BASE_SHA,
              "sam3_identity_sha256": fx.ENV_SHA, "prompt_recipe_id": fx.RECIPE,
              "seed_recipe_id": fx.RECIPE, "trained_on_override": '{"used":false}',
              "seed_rule_parameters": "{}",
              "seed_intermediate": str(intermediate)}
    # This run was written without sealed values, so a task cannot claim it.
    sealed = {"crop_pixel_contract": fx.PIXEL_CONTRACT,
              "crop_source_compression": fx.NOT_RECORDED_COMPRESSION_JSON,
              "crop_row_naming": fx.row_naming_json(5)}
    with pytest.raises(probes.ProbeNotSatisfied, match="without the sealed crop source"):
        probes.subject_mask_seed_run({**values, **sealed})
    run = _run(store, "r+")
    run.attrs["seed_crop_source"] = {**run.attrs["seed_crop_source"], "compared_to_sealed_task": True}
    values.update(sealed)
    digest = _validate(store)
    assert probes.VALIDATORS["subject_mask_seed_run"](values) == digest
    with pytest.raises(probes.ProbeNotSatisfied, match="model binding"):
        probes.subject_mask_seed_run({**values, "model_run_id": "other"})


def test_tampered_masks_are_refused(seeded):
    store, _ = seeded
    run = _run(store, "r+")
    masks = np.asarray(run["masks_roi"][:])
    masks[0, 0, 0, 0] = 1 - masks[0, 0, 0, 0]  # a valid row: only the digest can tell
    run["masks_roi"][:] = masks
    with pytest.raises(SubjectMaskSeedValidationError, match="payload digest"):
        _validate(store)
    masks[3, 0, 10, 10] = 1  # an empty seed with pixels
    run["masks_roi"][:] = masks
    with pytest.raises(SubjectMaskSeedValidationError, match="not valid"):
        _validate(store)


def test_missing_validity_is_refused(seeded):
    store, _ = seeded
    run = _run(store, "r+")
    del run["seed_valid"]
    with pytest.raises(SubjectMaskSeedValidationError, match="seed_valid is missing"):
        _validate(store)


def test_validity_that_disagrees_with_the_reasons_is_refused(seeded):
    store, _ = seeded
    run = _run(store, "r+")
    valid = np.asarray(run["seed_valid"][:])
    valid[3, 0] = True
    run["seed_valid"][:] = valid
    with pytest.raises(SubjectMaskSeedValidationError, match="disagrees"):
        _validate(store)


@pytest.mark.parametrize("override", [
    {"model_run_id": "another_run"},
    {"weights_sha256": "d" * 64},
    {"model_status_at_seal": "success"},
])
def test_a_wrong_model_binding_is_refused(seeded, override):
    store, _ = seeded
    with pytest.raises(SubjectMaskSeedValidationError, match="model binding"):
        _validate(store, **override)


@pytest.mark.parametrize("override", [
    {"score_threshold": 0.4},
    {"part_outside_body_max_fraction": 0.3},
])
def test_a_recipe_parameter_other_than_the_sealed_one_is_refused(seeded, override):
    store, _ = seeded
    with pytest.raises(SubjectMaskSeedValidationError, match="recipe"):
        _validate(store, **override)


def test_an_eye_seed_outside_the_body_is_refused(seeded):
    store, _ = seeded
    run = _run(store, "r+")
    masks = np.asarray(run["masks_roi"][:])
    masks[0, 1, 0:3, 0:4] = 1  # 12 pixels far outside the body beside a 29-pixel eye
    run["masks_roi"][:] = masks
    with pytest.raises(SubjectMaskSeedValidationError, match="outside the body"):
        _validate(store)


def test_an_eye_seed_on_a_row_without_a_body_is_refused(seeded):
    store, _ = seeded
    run = _run(store, "r+")
    reasons = np.asarray(run["seed_reason_code"][:])
    valid = np.asarray(run["seed_valid"][:])
    reasons[0, 0], valid[0, 0] = NO, False
    run["seed_reason_code"][:] = reasons
    run["seed_valid"][:] = valid
    with pytest.raises(SubjectMaskSeedValidationError, match="without a valid body"):
        _validate(store)


# --- the part-inside-body rule ------------------------------------------------------

WALL_XY = (60, 6)  # on the dish wall beside the head, outside the body disk


def _seed_plan(tmp_path, plan, rows, **overrides):
    store = fx.make_store(tmp_path / "rule.zarr", rows=rows)
    path = tmp_path / "rule.npz"
    fx.write_intermediate(store, path, plan=plan)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, path, **overrides))
    run = _run(store)
    return (run, np.asarray(run["seed_reason_code"][:]), np.asarray(run["masks_roi"][:]),
            np.asarray(run["metrics"]["part_outside_body_dropped"][:]))


def _shapes():
    return (fx.disk(fx.BODY_XY, 18), fx.disk(fx.BLADDER_XY, 4), fx.disk(fx.EYE_UPPER_XY, 3),
            fx.disk(fx.EYE_LOWER_XY, 3), fx.disk(WALL_XY, 3))


def test_a_wall_blob_is_dropped_before_counting_the_eyes(tmp_path):
    body, bladder, upper, lower, wall = _shapes()
    assert not (wall & body).any()
    plan = {
        # wall blob + two real eyes: two eyes, the blob dropped (it scores highest).
        0: {"fish": [(body, 0.9)], "eye": [(wall, 0.95), (lower, 0.8), (upper, 0.7)],
            "swim bladder": [(bladder, 0.9)]},
        # wall blob + one real eye: one eye only.
        1: {"fish": [(body, 0.9)], "eye": [(wall, 0.95), (upper, 0.8)],
            "swim bladder": [(bladder, 0.9)]},
        # a wall blob as the only "bladder": no bladder; the eyes fall back to the body.
        2: {"fish": [(body, 0.9)], "eye": [(upper, 0.8), (lower, 0.7)],
            "swim bladder": [(wall, 0.9)]},
        # a wall blob beside a real bladder: one bladder.
        3: {"fish": [(body, 0.9)], "eye": [(upper, 0.8), (lower, 0.7)],
            "swim bladder": [(bladder, 0.8), (wall, 0.9)]},
        # with a valid body, too many parts inside it are still too many.
        4: {"fish": [(body, 0.9)], "eye": [(upper, 0.9), (lower, 0.8), (upper, 0.7)],
            "swim bladder": [(bladder, 0.9), (bladder, 0.8)]},
    }
    run, reasons, masks, dropped = _seed_plan(tmp_path, plan, rows=5)
    assert reasons.tolist() == [[0, 0, 0, 0], [0, ONE_EYE, ONE_EYE, 0], [0, FALLBACK, FALLBACK, NO],
                                [0, 0, 0, 0], [0, MANY, MANY, MANY]]
    assert dropped.tolist() == [[1, 0], [1, 0], [0, 1], [0, 1], [0, 0]]
    for row in (0, 3):
        assert np.array_equal(masks[row, 1].astype(bool), upper), row
        assert np.array_equal(masks[row, 2].astype(bool), lower), row
    assert np.array_equal(masks[3, 3].astype(bool), bladder)
    assert run["metrics"]["eye_assignment_body_fallback"][:].tolist() == [False, False, True, False, False]
    # The raw model counts stay as the model returned them.
    assert run["metrics"]["detection_count"][:].tolist() == [
        [1, 3, 1], [1, 2, 1], [1, 2, 1], [1, 2, 2], [1, 3, 2]]
    assert run.attrs["part_outside_body_dropped_counts"] == {
        "eye": 2, "swim_bladder": 2, "rows_with_any_dropped": 4}
    assert run.attrs["seed_validity_contract"]["part_outside_body_max_fraction"] == 0.2
    assert len(_validate(tmp_path / "rule.zarr")) == 64


def test_the_outside_fraction_is_compared_strictly_with_the_sealed_maximum(tmp_path):
    body = fx.disk(fx.BODY_XY, 18)
    bladder, lower = fx.disk(fx.BLADDER_XY, 4), fx.disk(fx.EYE_LOWER_XY, 3)
    # Ten pixels: two outside the body (20%), then three outside (30%).
    inside = np.argwhere(body & ~fx.disk(fx.EYE_LOWER_XY, 5) & ~fx.disk(fx.BLADDER_XY, 6))
    outside = np.argwhere(~body)
    at_limit = np.zeros_like(body)
    for y, x in [*inside[:8], *outside[:2]]:
        at_limit[y, x] = True
    over_limit = np.zeros_like(body)
    for y, x in [*inside[:7], *outside[:3]]:
        over_limit[y, x] = True
    plan = {
        0: {"fish": [(body, 0.9)], "eye": [(at_limit, 0.9), (lower, 0.8)], "swim bladder": [(bladder, 0.9)]},
        1: {"fish": [(body, 0.9)], "eye": [(over_limit, 0.9), (lower, 0.8)], "swim bladder": [(bladder, 0.9)]},
    }
    _run_group, reasons, _masks, dropped = _seed_plan(tmp_path, plan, rows=2)
    assert dropped[:, 0].tolist() == [0, 1]
    assert reasons[1, 1] == ONE_EYE
    # A stricter sealed maximum drops the 20% instance too.
    _run_group, _reasons, _masks, dropped = _seed_plan(
        tmp_path / "strict", plan, rows=2, part_outside_body_max_fraction=0.1)
    assert dropped[:, 0].tolist() == [1, 1]


def test_without_a_valid_body_no_part_is_seeded(tmp_path):
    body, bladder, upper, lower, _wall = _shapes()
    plan = {
        # no fish: the eyes and bladder were detected, but cannot be checked.
        0: {"eye": [(upper, 0.8), (lower, 0.8)], "swim bladder": [(bladder, 0.9)]},
        # two fish: the same.
        1: {"fish": [(body, 0.9), (body, 0.8)], "eye": [(upper, 0.8), (lower, 0.8)]},
        # no fish and no parts.
        2: {},
    }
    run, reasons, masks, dropped = _seed_plan(tmp_path, plan, rows=3)
    assert reasons.tolist() == [
        [NO, BODY_UNAVAILABLE, BODY_UNAVAILABLE, BODY_UNAVAILABLE],
        [MANY, BODY_UNAVAILABLE, BODY_UNAVAILABLE, NO],
        [NO, NO, NO, NO],
    ]
    assert not masks.any() and not dropped.any()
    assert run["metrics"]["eye_assignment_reference"][:].tolist() == [0, 0, 0]
    assert run.attrs["seed_validity_contract"]["without_valid_body"] == "no_eye_or_swim_bladder_seeded"


@pytest.mark.parametrize("fraction", [1.0, -0.1, 1.5])
def test_an_outside_fraction_outside_zero_to_one_is_refused(store, intermediate, fraction):
    with pytest.raises(seed_mod.SeedRefused, match="outside-body max fraction"):
        seed_mod.seed_subject_masks_promptable(
            store, **fx.seed_kwargs(store, intermediate, part_outside_body_max_fraction=fraction))


def test_a_row_identity_mismatch_is_refused(seeded):
    store, _ = seeded
    run = _run(store, "r+")
    frames = np.asarray(run["frame_indices"][:])
    frames[2] += 1
    run["frame_indices"][:] = frames
    with pytest.raises(SubjectMaskSeedValidationError, match="row identity"):
        _validate(store)


def test_another_crop_run_or_an_incomplete_run_is_refused(seeded):
    store, _ = seeded
    with pytest.raises(SubjectMaskSeedValidationError, match="absent"):
        _validate(store, crop_run="crop_999")
    run = _run(store, "r+")
    run.attrs[RUN_COMPLETION_STATUS_ATTR] = "running"
    with pytest.raises(SubjectMaskSeedValidationError, match="not marked complete"):
        _validate(store)


# --- the editable run (chain step editable_run) -----------------------------------


def test_prepare_refined_subject_run_accepts_a_seed_run(seeded):
    from fisheye.tune import refined_subject_mask_review as review

    store, _ = seeded
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    source, refined = review.prepare_refined_subject_run(
        root, subject_run="seed_001", refined_run="refined_seed_001"
    )
    assert source.run_name == "seed_001"
    assert refined.component_names == ("subject_body", "eye_left", "eye_right", "swim_bladder")
    group = refined.group
    seed_masks = np.asarray(_run(store)["masks_roi"][:])
    assert np.array_equal(np.asarray(group["masks_roi"][:]), seed_masks)
    assert group.attrs["source_subject_mask_run"] == "seed_001"
    statuses = dict(group.attrs["component_review_statuses"])
    assert sorted(statuses) == sorted(refined.component_names)
    assert {payload["state"] for payload in statuses.values()} == {"pending"}
    assert group.attrs["refined_subject_mask_review_status"]["state"] == "pending"


def test_the_editable_run_made_from_a_seed_passes_the_refined_contract_validator(seeded):
    from fisheye.tune import refined_subject_mask_review as review
    from fisheye.utils.validate_refined_subject_mask_contract import (
        validate_refined_subject_mask_contract,
    )

    store, _ = seeded
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    review.prepare_refined_subject_run(root, subject_run="seed_001", refined_run="refined_seed_001")
    report = validate_refined_subject_mask_contract(store, run_name="refined_seed_001")
    assert report["valid"], report["errors"]


# --- the crop source: pixel contract and the compression of the crops ----------------


def _json(record) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


@pytest.mark.parametrize("stamp_qp, sealed_contract, sealed_record, message", [
    (None, fx.PIXEL_CONTRACT, fx.cqp_compression(29), "source compression is now"),
    (29, fx.PIXEL_CONTRACT, fx.LOSSLESS_COMPRESSION, "source compression is now"),
    (29, fx.PIXEL_CONTRACT, fx.cqp_compression(30), "source compression is now"),
    (27, fx.PIXEL_CONTRACT, fx.cqp_compression(29), "source compression is now"),
    (29, "decord_rgb_channel_mean_uint8", fx.cqp_compression(29), "pixel contract is now"),
])
def test_a_crop_run_that_is_not_the_sealed_one_is_refused_before_anything_is_written(
    store, intermediate, stamp_qp, sealed_contract, sealed_record, message
):
    fx.stamp_acquisition_crop_attrs(store, qp=stamp_qp)
    with pytest.raises(seed_mod.SeedRefused, match=message):
        seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(
            store, intermediate, crop_pixel_contract=sealed_contract,
            crop_source_compression=_json(sealed_record),
            crop_row_naming=fx.row_naming_json(5, named_by="authoritative")))
    assert "subject_mask_runs" not in zarr.open_group(str(store), mode="r", use_consolidated=False)


def test_the_sealed_crop_source_must_be_complete_and_canonical(store, intermediate):
    naming = fx.row_naming_json(5)
    complete = {"crop_pixel_contract": fx.PIXEL_CONTRACT,
                "crop_source_compression": fx.NOT_RECORDED_COMPRESSION_JSON}
    for overrides, message in (
        ({"crop_pixel_contract": fx.PIXEL_CONTRACT}, "go together"),
        ({"crop_source_compression": fx.NOT_RECORDED_COMPRESSION_JSON}, "go together"),
        ({"crop_row_naming": naming}, "go together"),
        ({"crop_pixel_contract": fx.PIXEL_CONTRACT,
          "crop_source_compression": fx.NOT_RECORDED_COMPRESSION_JSON}, "go together"),
        ({"crop_pixel_contract": fx.PIXEL_CONTRACT, "crop_source_compression": "lossless",
          "crop_row_naming": naming}, "not JSON"),
        ({"crop_pixel_contract": fx.PIXEL_CONTRACT, "crop_row_naming": naming,
          "crop_source_compression": json.dumps(fx.LOSSLESS_COMPRESSION)}, "canonical JSON"),
        ({"crop_pixel_contract": fx.PIXEL_CONTRACT, "crop_row_naming": naming,
          "crop_source_compression": _json({"kind": "lossless"})}, "canonical JSON"),
        # The record PR #667 alone sealed (eight fields) is not this record.
        ({"crop_pixel_contract": fx.PIXEL_CONTRACT, "crop_row_naming": naming,
          "crop_source_compression": _json({**fx.LOSSLESS_COMPRESSION, **fx.LOSSLESS_COMPRESSION_DETAIL})},
         "canonical JSON"),
        # qp belongs to a constant-QP record only.
        ({"crop_pixel_contract": fx.PIXEL_CONTRACT, "crop_row_naming": naming,
          "crop_source_compression": _json({**fx.LOSSLESS_COMPRESSION, "qp": 0})}, "qp only for"),
        ({**complete, "crop_row_naming": "all"}, "row naming is not JSON"),
        ({**complete, "crop_row_naming": json.dumps(fx.row_naming(5))}, "row naming must be the canonical JSON"),
        ({**complete, "crop_row_naming": _json({"row_count": 5})}, "row naming must be the canonical JSON"),
        ({**complete, "crop_row_naming": _json({**fx.row_naming(5), "extra": 1})},
         "row naming must be the canonical JSON"),
    ):
        with pytest.raises(seed_mod.SeedRefused, match=message):
            seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate, **overrides))


def test_a_crop_run_without_a_pixel_contract_or_with_one_withheld_is_refused(store, intermediate):
    from fisheye.shared.roi_pixel_contract import SOURCE_PIXELS_ACQUISITION_CROP_VIDEO

    crop = zarr.open_group(str(store), mode="r+", use_consolidated=False)["crop_runs"][fx.CROP_RUN]
    del crop.attrs["roi_pixel_contract"]
    with pytest.raises(seed_mod.SeedRefused, match="declares no pixel contract"):
        seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))
    crop.attrs["source_pixels"] = SOURCE_PIXELS_ACQUISITION_CROP_VIDEO
    with pytest.raises(seed_mod.SeedRefused, match="compression_not_recorded.*have the compression recorded"):
        seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))
    assert "subject_mask_runs" not in zarr.open_group(str(store), mode="r", use_consolidated=False)


@pytest.mark.parametrize("qp", [None, 29])
def test_a_new_seed_run_on_acquisition_crops_carries_the_record_and_validates(store, intermediate, qp):
    fx.stamp_acquisition_crop_attrs(store, qp=qp)
    record = fx.LOSSLESS_COMPRESSION if qp is None else fx.cqp_compression(qp)
    sealed = {"crop_pixel_contract": fx.PIXEL_CONTRACT, "crop_source_compression": _json(record),
              "crop_row_naming": fx.row_naming_json(5, named_by="authoritative")}
    summary = seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate, **sealed))
    recorded = _run(store).attrs["seed_crop_source"]
    assert summary["crop_source"] == recorded
    assert recorded["pixel_contract"] == fx.PIXEL_CONTRACT
    assert recorded["pixel_contract_source"] == "authoritative"
    assert recorded["crop_source_compression"] == record
    assert set(record) == {"status", "kind", "rule", "qp"} and record["qp"] == qp
    # The encoder description is recorded beside it, outside the compared record.
    assert recorded["crop_source_compression_detail"] == (
        fx.LOSSLESS_COMPRESSION_DETAIL if qp is None else fx.cqp_compression_detail(qp))
    assert recorded["crop_run_publication"] == fx.PUBLICATION_VALIDATED
    assert recorded["model_trained_on_compression"] == "not_recorded_by_model_registration"
    assert recorded["compared_to_sealed_task"] is True
    # Every row of a run the whole-run reader names is named.
    assert recorded["row_naming"] == fx.row_naming(5, named_by="authoritative")
    assert recorded["row_naming"]["unnamed_row_count"] == 0
    assert summary["crop_rows_without_named_pixels"] == 0
    assert bool(recorded["compression_note"]) is (qp is not None)
    if qp is not None:
        assert recorded["compression_note"].startswith(
            "store crops are constant QP 29 (palette.orange_crop_cqp_gop1.v1); ")
    digest = _validate(store, **sealed)
    assert len(digest) == 64 and _validate(store) == digest
    # Another sealed record, or another contract name, is not this run's.
    other = fx.cqp_compression(29) if qp is None else fx.LOSSLESS_COMPRESSION
    with pytest.raises(SubjectMaskSeedValidationError, match="the task sealed"):
        _validate(store, **{**sealed, "crop_source_compression": _json(other)})
    with pytest.raises(SubjectMaskSeedValidationError, match="the task sealed"):
        _validate(store, **{**sealed, "crop_pixel_contract": "decord_rgb_channel_mean_uint8"})
    with pytest.raises(SubjectMaskSeedValidationError, match="row naming .* the task sealed"):
        _validate(store, **{**sealed, "crop_row_naming": fx.row_naming_json(
            5, unnamed_rows=[1], named_by="authoritative")})
    with pytest.raises(SubjectMaskSeedValidationError, match="go together"):
        _validate(store, crop_pixel_contract=fx.PIXEL_CONTRACT)
    with pytest.raises(SubjectMaskSeedValidationError, match="go together"):
        _validate(store, crop_pixel_contract=fx.PIXEL_CONTRACT,
                  crop_source_compression=sealed["crop_source_compression"])


def test_a_new_run_without_its_crop_source_record_or_with_another_one_is_refused(seeded):
    store, _ = seeded
    run = _run(store, "r+")
    assert run.attrs["method"] == SEED_METHOD
    record = dict(run.attrs["seed_crop_source"])
    for changed in (
        {**record, "pixel_contract": "decord_rgb_channel_mean_uint8"},
        {**record, "crop_source_compression": fx.LOSSLESS_COMPRESSION},
        {**record, "compression_note": ""},
        {**record, "model_trained_on_compression": "lossless"},
        {**record, "crop_run": "crop_002"},
        {**record, "schema": "palette.subject_mask_seed_crop_source.v1"},
        {key: value for key, value in record.items() if key != "row_naming"},
        {**record, "row_naming": {**record["row_naming"], "named_by": "authoritative"}},
        {key: value for key, value in record.items() if key != "crop_source_compression"},
        {key: value for key, value in record.items() if key != "crop_source_compression_detail"},
        {**record, "crop_source_compression_detail": {"codec": None}},
        {**record, "crop_run_publication": fx.PUBLICATION_VALIDATED},
        {key: value for key, value in record.items() if key != "crop_run_publication"},
        # The compared record with the encoder description inside it (the earlier shapes).
        {**record, "crop_source_compression": {**record["crop_source_compression"],
                                                **record["crop_source_compression_detail"]}},
    ):
        run.attrs["seed_crop_source"] = changed
        with pytest.raises(SubjectMaskSeedValidationError, match="seed_crop_source differs"):
            _validate(store)
    # The record PR #667 alone wrote (schema v1): refused with every differing field named.
    run.attrs["seed_crop_source"] = {
        "schema": "palette.subject_mask_seed_crop_source.v1", "crop_run": record["crop_run"],
        "pixel_contract": record["pixel_contract"],
        "pixel_contract_source": record["pixel_contract_source"],
        "crop_source_compression": {**record["crop_source_compression"],
                                    **record["crop_source_compression_detail"]},
        "model_trained_on_compression": record["model_trained_on_compression"],
        "compression_note": record["compression_note"], "compared_to_sealed_task": False}
    with pytest.raises(SubjectMaskSeedValidationError, match=(
            r"seed_crop_source differs from crop_runs/crop_001 in \['crop_run_publication', "
            r"'crop_source_compression', 'crop_source_compression_detail', 'row_naming', 'schema'\]")):
        _validate(store)
    # The descriptive detail's values are not compared: only that it is there.
    run.attrs["seed_crop_source"] = {**record, "crop_source_compression_detail": {
        **record["crop_source_compression_detail"], "codec": "hevc", "resolved_gop_length": 1}}
    assert len(_validate(store)) == 64
    run.attrs["seed_crop_source"] = {**record, "compared_to_sealed_task": "yes"}
    with pytest.raises(SubjectMaskSeedValidationError, match="does not say whether"):
        _validate(store)
    del run.attrs["seed_crop_source"]
    with pytest.raises(SubjectMaskSeedValidationError, match="carries no seed_crop_source"):
        _validate(store)


def test_a_run_whose_crop_run_compression_changed_after_the_write_no_longer_validates(store, intermediate):
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))
    _validate(store)
    fx.stamp_acquisition_crop_attrs(store)
    with pytest.raises(SubjectMaskSeedValidationError, match="seed_crop_source differs"):
        _validate(store)


def _as_v3_run(store) -> None:
    """Rewrite the run's attributes to the shape of the v3 runs in the November stores."""

    v3 = SEED_METHODS_WITHOUT_CROP_SOURCE[0]
    assert v3 == "promptable_subject_mask_seed_v3"
    run = _run(store, "r+")
    binding = {**run.attrs["seed_model_binding"], "seed_method": v3}
    run.attrs.update({"method": v3, "seed_model_binding": binding, "model_info": binding})
    del run.attrs["seed_crop_source"]
    for component in run.attrs["mask_labels"]:
        run["components"][component]["provenance"].attrs["source_method"] = v3


def test_a_v3_run_without_the_record_still_validates_and_is_still_a_seed_run(seeded):
    from fisheye.shared.subject_mask_seed_validity import is_seed_run

    store, _ = seeded
    v4_digest = _validate(store)
    _as_v3_run(store)
    assert "seed_crop_source" not in _run(store).attrs
    digest = _validate(store)
    assert len(digest) == 64 and digest != v4_digest
    assert is_seed_run(_run(store))
    # The crop run's compression is not consulted for a v3 run: one whose
    # contract the paired reader would withhold today validates as before.
    crop = zarr.open_group(str(store), mode="r+", use_consolidated=False)["crop_runs"][fx.CROP_RUN]
    del crop.attrs["roi_pixel_contract"]
    assert _validate(store) == digest
    # A v3 run cannot satisfy a task that sealed a crop source.
    with pytest.raises(SubjectMaskSeedValidationError, match="records no crop source"):
        _validate(store, crop_pixel_contract=fx.PIXEL_CONTRACT,
                  crop_source_compression=fx.NOT_RECORDED_COMPRESSION_JSON,
                  crop_row_naming=fx.row_naming_json(5))
    # And the editable run is made from it exactly as from a new run.
    from fisheye.utils import prepare_refined_subject_mask_run as prepare_mod

    prepare_mod.prepare_refined_subject_mask_run(store, subject_run="seed_001", refined_run="refined_v3")
    assert len(probes.refined_subject_mask_editable_run(
        {"training_zarr": str(store), "editable_run": "refined_v3", "seed_run": "seed_001"})) == 64


def test_the_v3_evidence_digest_is_the_one_computed_before_this_change(seeded):
    """The v3 digest document has exactly the fields it had: no crop_source key."""

    import hashlib

    store, _ = seeded
    _as_v3_run(store)
    run = _run(store)
    attrs = dict(run.attrs)
    valid = np.asarray(run["seed_valid"][:])
    document = {
        "run": "seed_001", "crop_run": fx.CROP_RUN, "rows": 5, "roi_shape": [fx.SIZE, fx.SIZE],
        "payload_sha256": attrs["seed_payload_sha256"],
        "model_binding": dict(attrs["seed_model_binding"]),
        "intermediate_file_sha256": attrs["seed_intermediate"]["file_sha256"],
        "seed_valid_counts": [int(v) for v in valid.sum(axis=0)],
        "component_provenance": {
            component: {key: run["components"][component]["provenance"].attrs.get(key)
                        for key in ("source_stage", "source_run", "source_method", "source_channels",
                                    "source_crop_run")}
            for component in attrs["mask_labels"]},
        "completed_at": attrs["palette_run_completed_at_utc"],
        "published_view": "unconsolidated_store",
    }
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    assert _validate(store) == hashlib.sha256(text.encode("utf-8")).hexdigest()
