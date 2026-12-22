"""The seed command, validate_subject_mask_seed_run, and the editable run made from a seed."""

from __future__ import annotations

import json

import numpy as np
import pytest
import zarr

from fisheye.flow import probes
from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.segmentation.subject_mask_seed_validation import (
    SEED_REASON_CODES,
    SubjectMaskSeedValidationError,
    validate_subject_mask_seed_run,
)
from fisheye.shared.zarr_run_completion import RUN_COMPLETION_STATUS_ATTR
from tests.unit.fisheye import _promptable_seed_fixtures as fx

NO, MANY, ONE_EYE, HEADING = (SEED_REASON_CODES[k] for k in (
    "no_detection", "too_many_detections", "one_eye_only", "heading_undefined"))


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
                  weights_sha256=fx.WEIGHTS_SHA, model_status_at_seal="awaiting_promotion")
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
        [NO, 0, 0, 0],
        [0, ONE_EYE, ONE_EYE, NO],
        [MANY, MANY, MANY, MANY],
        [0, 0, 0, NO],
    ]
    assert np.array_equal(valid, reasons == 0)
    masks = np.asarray(run["masks_roi"][:])
    upper, lower = fx.disk(fx.EYE_UPPER_XY, 3), fx.disk(fx.EYE_LOWER_XY, 3)
    for row in (0, 1, 4):  # the upper eye is anatomical left in every row
        assert np.array_equal(masks[row, 1].astype(bool), upper), row
        assert np.array_equal(masks[row, 2].astype(bool), lower), row
    assert not masks[~valid].any()
    probs = np.asarray(run["mask_probs_roi"][:], dtype=np.float32)
    assert not probs[~valid].any() and probs[valid].max() > 0.9
    metrics = run["metrics"]
    assert metrics["eye_assignment_body_fallback"][:].tolist() == [False, False, False, False, True]
    assert metrics["eye_assignment_reference"][:].tolist() == [1, 1, 0, 0, 2]
    assert metrics["detection_count"][:].tolist() == [[1, 2, 1], [0, 2, 1], [1, 1, 0], [2, 3, 2], [1, 2, 0]]
    scores = np.asarray(metrics["model_score"][:])
    assert np.isnan(scores[~valid]).all() and np.isfinite(scores[valid]).all()
    assert summary["seed_valid_counts"] == {"subject_body": 3, "eye_left": 3, "eye_right": 3, "swim_bladder": 2}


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
    assert attrs["eye_assignment"]["assignment_method"] == "subject_eye_instances_mask_heading_assignment_v1"
    assert run["available_channels"][:].tolist() == [True] * 4
    crop = zarr.open_group(str(store), mode="r", use_consolidated=False)["crop_runs"][fx.CROP_RUN]
    assert np.array_equal(crop["frame_indices"][:][run["source_crop_row_ids"][:]], run["frame_indices"][:])
    for component in attrs["mask_labels"]:
        prov = run["components"][component]["provenance"].attrs
        assert prov["source_crop_run"] == fx.CROP_RUN and prov["source_method"] == attrs["method"]
    assert run["components"]["eye_left"]["provenance"].attrs["assignment_method"] == (
        "subject_eye_instances_mask_heading_assignment_v1")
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
            "--intermediate", str(intermediate), "--model-run-id", fx.MODEL_RUN_ID,
            "--weights-sha256", fx.WEIGHTS_SHA, "--base-weights-sha256", fx.BASE_SHA,
            "--environment-identity-sha256", fx.ENV_SHA, "--model-status-at-seal", "success",
            "--prompt-recipe-id", fx.RECIPE, "--score-threshold", "0.5"]
    assert seed_mod.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["run"] == "seed_cli"
    assert seed_mod.main(argv) == seed_mod.EXIT_REFUSED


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
    assert checks == ["agree", "disagree", "not_applicable", "not_applicable", "not_available"]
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


# --- the validator ---------------------------------------------------------------


def test_a_valid_seed_run_validates_to_a_digest_and_the_probe_agrees(seeded):
    store, _ = seeded
    digest = _validate(store)
    assert len(digest) == 64 and set(digest) <= set("0123456789abcdef")
    assert _validate(store) == digest
    values = {"training_zarr": str(store), "seed_run": "seed_001", "crop_run": fx.CROP_RUN,
              "model_run_id": fx.MODEL_RUN_ID, "model_weights_sha256": fx.WEIGHTS_SHA,
              "model_status_at_seal": "awaiting_promotion"}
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
