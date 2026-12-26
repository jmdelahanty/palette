"""Mask seeds on a crop run whose pixel format is named by row.

Design: docs/design/2026-12-24-seed-crop-compression/README.md ("Row naming").
An acquisition crop run with a few full-frame fallback rows has no pixel
contract as a whole run; ``crop_consumer.crop_run_row_pixel_sources`` names
its crop-video rows. The sealing command seals such a run with which rows are
named (``crop_row_naming``), the seed writer writes the unnamed rows empty and
not valid on all four components (``crop_pixels_not_named``), and the
validator holds the run to that.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import zarr

from fisheye.flow import chain
from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.segmentation import subject_mask_seed_crop_source as crop_source
from fisheye.segmentation.subject_mask_seed_validation import (
    SEED_METHODS_WITHOUT_CROP_SOURCE,
    SEED_REASON_CODES,
    SEED_REASON_LABELS,
    SubjectMaskSeedValidationError,
    seed_payload_sha256,
    validate_subject_mask_seed_run,
)
from fisheye.shared.subject_mask_seed_validity import _array_sha256
from fisheye.shared.zarr.crop_consumer import crop_run_pixel_source, crop_run_row_pixel_sources
from fisheye.utils import prepare_refined_subject_mask_run as prepare_mod
from fisheye.utils import seal_subject_mask_seed_tasks as sealer
from tests.unit.fisheye import _promptable_model_fixtures as mfx
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye.test_seal_subject_mask_seed_tasks import (  # noqa: F401
    DEFINITION,
    _cli,
    _repository_definition,
    _run_chain_to_seed,
    _seal,
    _task,
    world,
)

NOT_NAMED = SEED_REASON_CODES["crop_pixels_not_named"]
# Of the default plan: row 1 would seed all four components, and row 3 has two
# fish (no accepted body, so its parts would be body_unavailable).
UNNAMED = [1, 3]
NAMED = [0, 2, 4]
ROWS = 5
PAYLOAD = ("masks_roi", "mask_probs_roi", "seed_valid", "seed_reason_code")
METRICS = ("prob_max", "probability_present", "mask_present", "area_px", "centroid_xy", "centroid_valid",
           "bbox_xyxy", "bbox_valid", "model_score", "detection_count", "part_outside_body_dropped",
           "eye_assignment_reference", "eye_assignment_body_fallback", "eye_keypoint_check")


def _json(record) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def _hybrid_store(path, *, unnamed=UNNAMED, qp=29):
    """A store whose crop run is an acquisition-hybrid run with fallback rows ``unnamed``."""

    store = fx.make_store(path)
    fx.stamp_acquisition_crop_attrs(store, qp=qp)
    fx.mark_fallback_rows(store, unnamed)
    return store


def _sealed(*, unnamed=UNNAMED, qp=29) -> dict:
    record = fx.LOSSLESS_COMPRESSION if qp is None else fx.cqp_compression(qp)
    return {"crop_pixel_contract": fx.PIXEL_CONTRACT, "crop_source_compression": _json(record),
            "crop_row_naming": fx.row_naming_json(ROWS, unnamed_rows=unnamed, named_by="authoritative")}


def _seed(store, tmp_path, name="seed.npz", **overrides):
    intermediate = tmp_path / name
    if not intermediate.exists():
        fx.write_intermediate(store, intermediate)
    return seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate, **overrides))


def _crop(store, mode="r"):
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)["crop_runs"][fx.CROP_RUN]


def _run(store, mode="r", name="seed_001"):
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)["subject_mask_runs"][name]


def _validate(store, **overrides):
    kwargs = dict(run="seed_001", crop_run=fx.CROP_RUN, model_run_id=fx.MODEL_RUN_ID,
                  weights_sha256=fx.WEIGHTS_SHA, model_status_at_seal="awaiting_promotion",
                  score_threshold=fx.THRESHOLD, part_outside_body_max_fraction=fx.OUTSIDE_MAX)
    kwargs.update(overrides)
    return validate_subject_mask_seed_run(store, **kwargs)


@pytest.fixture()
def hybrid(tmp_path):
    store = _hybrid_store(tmp_path / "rec_training.zarr")
    summary = _seed(store, tmp_path, **_sealed())
    return store, summary


# --- the row naming record --------------------------------------------------------


def test_the_named_rows_digest_is_the_seed_validity_bool_array_digest() -> None:
    for named in (np.array([True, False, True]), np.ones((7,), bool), np.zeros((0,), bool)):
        assert crop_source.named_rows_sha256(named) == _array_sha256(named)
    # Shape and order are part of it.
    assert crop_source.named_rows_sha256([True, False]) != crop_source.named_rows_sha256([False, True])
    assert crop_source.named_rows_sha256([True]) != crop_source.named_rows_sha256([True, True])


def test_the_row_naming_is_canonical_json_of_exactly_its_fields() -> None:
    record = crop_source.row_naming_record(
        np.array([True, False, True, False, True]), {fx.FALLBACK_ROW_REASON: 2}, named_by="authoritative")
    assert record == fx.row_naming(ROWS, unnamed_rows=UNNAMED, named_by="authoritative")
    assert set(record) == set(crop_source.ROW_NAMING_FIELDS)
    text = crop_source.row_naming_json(record)
    assert text == _json(record) and crop_source.parse_row_naming_json(text) == record
    assert crop_source.row_naming_note(record).startswith("2 of 5 crop rows have no named pixel format")
    assert crop_source.row_naming_note(fx.row_naming(ROWS)) == ""
    for bad in ("rows", json.dumps(record), _json({**record, "extra": 1}),
                _json({key: value for key, value in record.items() if key != "named_by"})):
        with pytest.raises(crop_source.SeedCropSourceRefused):
            crop_source.parse_row_naming_json(bad)
    with pytest.raises(crop_source.SeedCropSourceRefused, match="do not account"):
        crop_source.row_naming_record(np.array([True, False]), {}, named_by="authoritative")


# --- sealing ------------------------------------------------------------------------


def test_a_run_with_fallback_rows_seals_with_the_contract_the_compression_and_the_row_naming(
    world, capsys, monkeypatch
) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    store = world["store_a"]
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    fx.mark_fallback_rows(store, UNNAMED)
    # The whole-run reader leaves the run unnamed; the by-row reader names three rows.
    crop = _crop(store)
    assert crop_run_pixel_source(crop, run_id=fx.CROP_RUN)["contract"] is None
    by_row = crop_run_row_pixel_sources(crop, run_id=fx.CROP_RUN)
    assert by_row["named_rows"].tolist() == [True, False, True, False, True]

    assert sealer.main(_cli(world)) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)["sealed"][0]
    values = _task(world)["values"]
    assert set(values) == set(DEFINITION.task_keys) and len(values) == 23
    assert values["crop_pixel_contract"] == mfx.CONTRACT == by_row["contract_name"]
    assert json.loads(values["crop_source_compression"]) == fx.cqp_compression(29)
    naming = fx.row_naming(ROWS, unnamed_rows=UNNAMED, named_by="authoritative")
    assert values["crop_row_naming"] == _json(naming)
    assert naming["named_rows_sha256"] == _array_sha256(by_row["named_rows"])
    assert (naming["row_count"], naming["named_row_count"], naming["unnamed_row_count"]) == (5, 3, 2)
    assert naming["unnamed_row_reasons"] == {"sampled_images_full_fallback": 2}
    assert report["pixel_contract_source"] == "authoritative"
    assert report["crop_source_compression"] == "constant_qp"
    assert report["crop_row_naming"] == naming and report["crop_rows"] == 5
    note = ("2 of 5 crop rows have no named pixel format ({'sampled_images_full_fallback': 2}); "
            "they are seeded empty and not valid on every component")
    assert report["crop_row_naming_note"] == note
    assert f"note: recA_training: {note}" in captured.err
    # Sealing again writes the same task; another set of fallback rows is another task.
    assert sealer.main(_cli(world)) == 0
    fx.mark_fallback_rows(store, [1])
    capsys.readouterr()
    assert sealer.main(_cli(world)) == 65
    assert "refused" in capsys.readouterr().err


def test_a_run_with_no_named_row_is_refused(world) -> None:
    store = world["store_a"]
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    fx.mark_fallback_rows(store, range(ROWS))
    with pytest.raises(sealer.SealRefused) as refusal:
        _seal(world)
    message = str(refusal.value)
    for part in ("declares no pixel contract", "fallback_row", "none of its 5 rows",
                 "no_authoritative_pixel_contract", "'sampled_images_full_fallback': 5",
                 "compression status 'recorded'"):
        assert part in message
    assert not (world["campaign"] / "tasks").exists()


def test_fallback_rows_do_not_excuse_a_compression_that_is_not_recorded(world) -> None:
    store = world["store_a"]
    fx.stamp_acquisition_crop_attrs(store)
    fx.mark_fallback_rows(store, UNNAMED)
    crop = _crop(store, "r+")
    contract = dict(crop.attrs["acquisition_encoder_contract"])
    contract.pop("crop_compression", None)
    contract["encoder"] = {**contract["encoder"], "tuning": "hq", "rate_control_strategy": "cqp", "qp": 40}
    crop.attrs["acquisition_encoder_contract"] = contract
    fx.bind_crop_run(store)  # a run published with that encoder record
    assert crop_run_row_pixel_sources(_crop(store), run_id=fx.CROP_RUN)["named_row_count"] == 0
    # No contract and an unadmitted record: the contract first, the record second.
    with pytest.raises(sealer.SealRefused, match=(
            "declares no pixel contract.*It also records a compression that is not an admitted rule")):
        _seal(world)


# --- the seed writer ------------------------------------------------------------------


def test_unnamed_rows_are_written_empty_and_named_rows_as_on_an_all_named_copy(hybrid, tmp_path) -> None:
    store, summary = hybrid
    # The same crops and the same model output, with every row from the crop video.
    clean = fx.make_store(tmp_path / "clean" / "rec_training.zarr")
    fx.stamp_acquisition_crop_attrs(clean, qp=29)
    _seed(clean, tmp_path, name="clean.npz", **_sealed(unnamed=[]))
    run, reference = _run(store), _run(clean)

    for name in PAYLOAD:
        np.testing.assert_array_equal(run[name][NAMED], reference[name][NAMED], err_msg=name)
    for name in METRICS:
        np.testing.assert_array_equal(run["metrics"][name][NAMED], reference["metrics"][name][NAMED],
                                      err_msg=name)
    # The all-named copy seeded something on row 1 and gave row 3 other reasons.
    assert reference["seed_valid"][1].all() and not reference["seed_valid"][3].any()
    assert set(reference["seed_reason_code"][3].tolist()) == {
        SEED_REASON_CODES["too_many_detections"], SEED_REASON_CODES["body_unavailable"]}
    assert not (np.asarray(reference["seed_reason_code"][:]) == NOT_NAMED).any()

    # The unnamed rows: nothing on any component, with the one reason.
    assert not np.asarray(run["masks_roi"][UNNAMED]).any()
    assert not np.asarray(run["mask_probs_roi"][UNNAMED]).any()
    assert not np.asarray(run["seed_valid"][UNNAMED]).any()
    assert (np.asarray(run["seed_reason_code"][UNNAMED]) == NOT_NAMED).all()
    assert SEED_REASON_LABELS[NOT_NAMED] == "crop_pixels_not_named" and NOT_NAMED == 13
    metrics = run["metrics"]
    assert np.isnan(np.asarray(metrics["model_score"][UNNAMED])).all()
    for name in ("mask_present", "probability_present", "centroid_valid", "bbox_valid",
                 "eye_assignment_body_fallback", "part_outside_body_dropped", "eye_assignment_reference",
                 "prob_max", "area_px"):
        assert not np.asarray(metrics[name][UNNAMED]).any(), name
    # What a row without an accepted body has: the model's raw counts stay,
    # and the keypoint check was not requested.
    np.testing.assert_array_equal(metrics["detection_count"][UNNAMED], reference["metrics"]["detection_count"][UNNAMED])
    assert np.asarray(metrics["detection_count"][1]).tolist() == [1, 2, 1]
    np.testing.assert_array_equal(metrics["eye_keypoint_check"][UNNAMED],
                                  reference["metrics"]["eye_keypoint_check"][3:4].repeat(2))

    attrs = dict(run.attrs)
    assert attrs["method"] == "promptable_subject_mask_seed_v4"
    naming = fx.row_naming(ROWS, unnamed_rows=UNNAMED, named_by="authoritative")
    assert attrs["seed_crop_source"]["row_naming"] == naming
    assert attrs["seed_crop_source"]["schema"] == "palette.subject_mask_seed_crop_source.v2"
    assert attrs["seed_crop_source"]["compared_to_sealed_task"] is True
    assert attrs["run_provenance"]["params"]["crop_source"] == attrs["seed_crop_source"] == summary["crop_source"]
    assert summary["crop_rows_without_named_pixels"] == 2
    contract = attrs["seed_validity_contract"]
    assert contract["reason_labels"]["13"] == "crop_pixels_not_named"
    assert contract["without_named_crop_pixels"] == "no_component_seeded_reason_crop_pixels_not_named"
    for component in attrs["mask_labels"]:
        assert attrs["seed_reason_counts"][component]["crop_pixels_not_named"] == 2
    assert summary["seed_valid_counts"]["subject_body"] == int(reference["seed_valid"][NAMED, 0].sum())


def test_the_keypoint_check_of_an_unnamed_row_is_not_applicable(tmp_path) -> None:
    store = _hybrid_store(tmp_path / "rec_training.zarr")
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    kp = root.create_group("refined_keypoints_runs").create_group("kp_001")
    kp.attrs.update({"source_crop_run": fx.CROP_RUN,
                     "keypoint_labels": ["swim_bladder", "eye_left", "eye_right"]})
    points = np.zeros((ROWS, 3, 2), dtype=np.float32)
    points[:, 0] = fx.BLADDER_XY
    points[:, 1] = fx.EYE_UPPER_XY
    points[:, 2] = fx.EYE_LOWER_XY
    kp.create_array("keypoints_roi", data=points)
    kp.create_array("source_crop_row_ids", data=np.arange(ROWS, dtype=np.int64))
    kp.create_array("detection_success", data=np.ones((ROWS,), dtype=bool))
    _seed(store, tmp_path, keypoint_group="refined_keypoints_runs", keypoint_run="kp_001", **_sealed())
    run = _run(store)
    labels = run.attrs["eye_assignment"]["keypoint_check_codes"]
    checks = [labels[str(code)] for code in run["metrics"]["eye_keypoint_check"][:]]
    # Row 1 has usable eye keypoints and would have been checked ("agree" on
    # an all-named run); nothing is assigned on it, so the check does not apply.
    assert checks == ["agree", "not_applicable", "not_applicable", "not_applicable", "not_applicable"]
    assert (np.asarray(run["seed_reason_code"][UNNAMED]) == NOT_NAMED).all()
    _validate(store, **_sealed())


@pytest.mark.parametrize("now_unnamed", [[1], [], [1, 2], [0, 3]])
def test_the_writer_refuses_a_crop_run_whose_row_naming_is_not_the_sealed_one(tmp_path, now_unnamed) -> None:
    store = _hybrid_store(tmp_path / "rec_training.zarr")
    fx.write_intermediate(store, tmp_path / "seed.npz")
    # The crop run was published again with other fallback rows after sealing
    # (the counts, or only which rows).
    fx.mark_fallback_rows(store, now_unnamed)
    with pytest.raises(seed_mod.SeedRefused, match="row naming is now .*changed between sealing and seeding"):
        _seed(store, tmp_path, **_sealed())
    assert "subject_mask_runs" not in zarr.open_group(str(store), mode="r", use_consolidated=False)


def test_the_writer_refuses_a_run_that_lost_every_named_row(tmp_path) -> None:
    store = _hybrid_store(tmp_path / "rec_training.zarr")
    fx.write_intermediate(store, tmp_path / "seed.npz")
    fx.mark_fallback_rows(store, range(ROWS))
    with pytest.raises(seed_mod.SeedRefused, match="declares no pixel contract"):
        _seed(store, tmp_path, **_sealed())
    assert "subject_mask_runs" not in zarr.open_group(str(store), mode="r", use_consolidated=False)


# --- the validator ----------------------------------------------------------------------


def test_the_validator_accepts_the_run_and_holds_it_to_the_sealed_row_naming(hybrid) -> None:
    store, _ = hybrid
    digest = _validate(store, **_sealed())
    assert len(digest) == 64 and _validate(store) == digest
    with pytest.raises(SubjectMaskSeedValidationError, match="row naming .* the task sealed"):
        _validate(store, **_sealed(unnamed=[1]))
    # Same counts, other rows: only the digest of the rows tells.
    other = _sealed(unnamed=[0, 3])
    assert json.loads(other["crop_row_naming"])["unnamed_row_count"] == 2
    with pytest.raises(SubjectMaskSeedValidationError, match="row naming .* the task sealed"):
        _validate(store, **other)
    with pytest.raises(SubjectMaskSeedValidationError, match="go together"):
        _validate(store, **{key: value for key, value in _sealed().items() if key != "crop_row_naming"})


def test_an_unnamed_row_that_carries_pixels_is_refused(hybrid) -> None:
    store, _ = hybrid
    run = _run(store, "r+")
    # A body on row 1, made consistent everywhere else: mask, probabilities,
    # validity, reason, the presence metric and the payload digest.
    body = fx.disk(fx.BODY_XY, 18).astype(np.uint8)
    masks = np.asarray(run["masks_roi"][:])
    masks[1, 0] = body
    run["masks_roi"][:] = masks
    probs = np.asarray(run["mask_probs_roi"][:])
    probs[1, 0] = body * np.float16(0.9)
    run["mask_probs_roi"][:] = probs
    valid = np.asarray(run["seed_valid"][:])
    valid[1, 0] = True
    run["seed_valid"][:] = valid
    reasons = np.asarray(run["seed_reason_code"][:])
    reasons[1, 0] = 0
    run["seed_reason_code"][:] = reasons
    present = np.asarray(run["metrics"]["mask_present"][:])
    present[1, 0] = True
    run["metrics"]["mask_present"][:] = present
    run.attrs["seed_payload_sha256"] = seed_payload_sha256(run)
    with pytest.raises(SubjectMaskSeedValidationError, match=r"no named pixel format \(rows \[1\]\)"):
        _validate(store)


def test_an_unnamed_row_with_another_reason_is_refused(hybrid) -> None:
    store, _ = hybrid
    run = _run(store, "r+")
    reasons = np.asarray(run["seed_reason_code"][:])
    reasons[3, 2] = SEED_REASON_CODES["body_unavailable"]
    run["seed_reason_code"][:] = reasons
    run.attrs["seed_payload_sha256"] = seed_payload_sha256(run)
    with pytest.raises(SubjectMaskSeedValidationError, match=r"no named pixel format \(rows \[3\]\)"):
        _validate(store)


def test_a_named_row_that_carries_the_reason_is_refused(hybrid) -> None:
    store, _ = hybrid
    run = _run(store, "r+")
    reasons = np.asarray(run["seed_reason_code"][:])
    assert reasons[2, 1] == SEED_REASON_CODES["one_eye_only"]  # row 2: named, eye not seeded
    reasons[2, 1] = NOT_NAMED
    run["seed_reason_code"][:] = reasons
    run.attrs["seed_payload_sha256"] = seed_payload_sha256(run)
    with pytest.raises(SubjectMaskSeedValidationError,
                       match=r"'crop_pixels_not_named' on a row whose crop pixels have a named pixel "
                             r"format \(rows \[2\]\)"):
        _validate(store)


def test_a_record_whose_row_naming_is_not_the_crop_runs_is_refused(hybrid) -> None:
    store, _ = hybrid
    run = _run(store, "r+")
    record = dict(run.attrs["seed_crop_source"])
    naming = record["row_naming"]
    for changed in (
        {**naming, "named_rows_sha256": "0" * 64},
        fx.row_naming(ROWS, unnamed_rows=[0, 3], named_by="authoritative"),  # same counts, other rows
        fx.row_naming(ROWS, named_by="authoritative"),
        {**naming, "unnamed_row_reasons": {"other": 2}},
        {**naming, "named_by": "declared_roi_pixel_contract"},
    ):
        run.attrs["seed_crop_source"] = {**record, "row_naming": changed}
        with pytest.raises(SubjectMaskSeedValidationError, match=r"seed_crop_source differs .*row_naming"):
            _validate(store)
    run.attrs["seed_crop_source"] = record
    _validate(store)
    # The crop run was published again after the write: a fallback row became a crop-video row.
    fx.mark_fallback_rows(store, [1])
    with pytest.raises(SubjectMaskSeedValidationError, match=r"seed_crop_source differs .*row_naming"):
        _validate(store)
    fx.mark_fallback_rows(store, [])
    with pytest.raises(SubjectMaskSeedValidationError, match=r"seed_crop_source differs .*row_naming"):
        _validate(store)


def test_a_v3_run_cannot_hold_the_reason(tmp_path) -> None:
    from tests.unit.fisheye.test_seed_subject_masks_promptable import _as_v3_run

    store = fx.make_store(tmp_path / "rec_training.zarr")
    _seed(store, tmp_path)
    _as_v3_run(store)
    assert _run(store).attrs["method"] == SEED_METHODS_WITHOUT_CROP_SOURCE[0]
    assert len(_validate(store)) == 64
    run = _run(store, "r+")
    reasons = np.asarray(run["seed_reason_code"][:])
    reasons[2, 1] = NOT_NAMED
    run["seed_reason_code"][:] = reasons
    run.attrs["seed_payload_sha256"] = seed_payload_sha256(run)
    with pytest.raises(SubjectMaskSeedValidationError, match="'crop_pixels_not_named', which a"):
        _validate(store)


# --- through the chain: sealed task, infer, seed, editable run --------------------------


def chain_store_with_unnamed_rows(world):
    """Seal, infer, seed and make the editable run on a store whose rows ``UNNAMED`` have no named crop pixels.

    Checks each step as it goes and returns the store path. Other test modules
    (the labeling review coverage) build their store with this.
    """

    from fisheye.shared.subject_mask_seed_validity import training_row_validity

    store = world["store_a"]
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    fx.mark_fallback_rows(store, UNNAMED)
    _seal(world)
    values = _task(world)["values"]
    infer, seed, editable = DEFINITION.steps
    # infer runs on every row; its own check passes.
    seed_argv = _run_chain_to_seed(world, values)
    assert len(chain._validated(infer, values, None)) == 64
    assert seed_argv[seed_argv.index("--crop-row-naming") + 1] == values["crop_row_naming"]
    assert seed_mod.main(seed_argv) == seed_mod.EXIT_DONE
    assert len(chain._validated(seed, values, None)) == 64
    other = fx.row_naming_json(ROWS, unnamed_rows=[1], named_by="authoritative")
    with pytest.raises(chain.ProbeNotSatisfied, match="the task sealed"):
        chain._validated(seed, {**values, "crop_row_naming": other}, None)

    command = chain.job_argv(editable, values)
    assert prepare_mod.main(command[command.index("--") + 3:]) == prepare_mod.EXIT_DONE
    assert len(chain._validated(editable, values, None)) == 64
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    seed_run = root["subject_mask_runs/seed_001"]
    refined = root["refined_subject_masks_runs/refined_seed_001"]
    np.testing.assert_array_equal(refined["seed_valid"][:], seed_run["seed_valid"][:])
    assert not np.asarray(refined["seed_valid"][UNNAMED]).any()
    assert np.asarray(refined["seed_valid"][0]).all()
    assert not np.asarray(refined["masks_roi"][UNNAMED]).any()
    # The export rule the editable run carries: no component of those rows may supervise.
    allowed = training_row_validity(
        refined, stage_group="refined_subject_masks_runs",
        mask_labels=list(refined.attrs["mask_labels"]), rows=ROWS, label="refined_seed_001")
    assert allowed is not None and not np.asarray(allowed)[UNNAMED].any()
    return store


def test_a_sealed_task_with_unnamed_rows_drives_the_chain_and_the_editable_run_has_them_not_valid(
    world, tmp_path,
) -> None:
    store = chain_store_with_unnamed_rows(world)
    _the_task_builder_leaves_the_unnamed_rows_out(store, tmp_path / "tasks")


def test_unnamed_rows_in_later_write_blocks_are_the_ones_written_empty(tmp_path) -> None:
    """Review of PR #695 (S4): every other test store has one write block (at most 16 rows)."""

    rows, unnamed = 50, [0, 15, 16, 31, 32, 49]
    body, bladder = fx.disk(fx.BODY_XY, 18), fx.disk(fx.BLADDER_XY, 4)
    upper, lower = fx.disk(fx.EYE_UPPER_XY, 3), fx.disk(fx.EYE_LOWER_XY, 3)
    plan = {row: {"fish": [(body, 0.9)], "eye": [(upper, 0.8), (lower, 0.8)], "swim bladder": [(bladder, 0.9)]}
            for row in range(rows)}
    store = fx.make_store(tmp_path / "rec_training.zarr", rows=rows)
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    fx.mark_fallback_rows(store, unnamed)
    intermediate = tmp_path / "seed50.npz"
    fx.write_intermediate(store, intermediate, plan=plan)
    sealed = {"crop_pixel_contract": fx.PIXEL_CONTRACT, "crop_source_compression": _json(fx.cqp_compression(29)),
              "crop_row_naming": fx.row_naming_json(rows, unnamed_rows=unnamed, named_by="authoritative")}
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate, **sealed))
    run = _run(store)
    assert int(run["masks_roi"].chunks[0]) < rows  # more than one write block
    valid = np.asarray(run["seed_valid"][:])
    reasons = np.asarray(run["seed_reason_code"][:])
    named = [row for row in range(rows) if row not in unnamed]
    assert valid[named].all() and not valid[unnamed].any()
    assert (reasons[unnamed] == NOT_NAMED).all() and not (reasons[named] == NOT_NAMED).any()
    masks = np.asarray(run["masks_roi"][:])
    assert masks[named].reshape(len(named), 4, -1).any(axis=2).all()
    assert not masks[unnamed].any()
    from fisheye.segmentation.subject_mask_seed_validation import seed_rows_without_named_crop_pixels

    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert seed_rows_without_named_crop_pixels(root, "seed_001") == unnamed
    assert seed_rows_without_named_crop_pixels(root, "no_such_run") == []


def _the_task_builder_leaves_the_unnamed_rows_out(store, tmp_path) -> None:
    """The user's decision (2026-12-25): rows without named crop pixels go into no labeling task."""

    import contextlib
    import io

    from fisheye.labeling.selection import __main__ as cli

    out = tmp_path
    out.mkdir(parents=True, exist_ok=True)
    unnamed = sorted(int(row) for row in np.atleast_1d(UNNAMED))
    for component in ("eye_left", "subject_body"):
        record, tasks = out / f"{component}.selection.json", out / f"{component}.tasks.json"
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            assert cli.main([
                "plan-masks", "--source", str(store), "--subject-run", "seed_001", "--component", component,
                "--count", str(ROWS), "--no-swim-bouts", "--refined-run", "refined_seed_001",
                "--split-empty-seed", "--output", str(record), "--tasks-output", str(tasks),
            ]) == 0
        summary = json.loads(buffer.getvalue())
        assert summary["rows_without_named_crop_pixels"] == unnamed
        assert not set(summary["empty_seed_rows"]) & set(unnamed)
        manifest = json.loads(tasks.read_text())
        in_tasks = sorted(row for task in manifest["tasks"] for row in task["scope"]["target_roi_indices"])
        assert in_tasks == [row for row in range(ROWS) if row not in unnamed]
        for task in manifest["tasks"]:
            assert "no named format" in task["notes"] and str(unnamed) in task["notes"]
            assert "result for them was discarded" in task["notes"] and "was not run" not in task["notes"]

    def plan(name, *extra):
        record, tasks = out / f"{name}.selection.json", out / f"{name}.tasks.json"
        with contextlib.redirect_stdout(io.StringIO()) as buffer:
            assert cli.main([
                "plan-masks", "--source", str(store), "--subject-run", "seed_001", "--component", "subject_body",
                "--count", str(ROWS), "--no-swim-bouts", "--output", str(record), "--tasks-output", str(tasks),
                *extra,
            ]) == 0
        return json.loads(buffer.getvalue()), json.loads(tasks.read_text())["tasks"]

    kept = [row for row in range(ROWS) if row not in unnamed]
    # Review of PR #695 (S2): a split into several tasks or labelers splits the rows that are kept.
    for name, extra in (("two_tasks", ("--refined-run", "refined_seed_001", "--tasks", "2")),
                        ("two_labelers", ("--refined-run", "refined_seed_001", "--assignees", "ann,bob"))):
        summary, tasks = plan(name, *extra)
        assert summary["rows_without_named_crop_pixels"] == unnamed and len(tasks) == 2
        assert sorted(row for task in tasks for row in task["scope"]["target_roi_indices"]) == kept
        assert all(task["scope"]["target_roi_indices"] and "no named format" in task["notes"] for task in tasks)
    # Review of PR #695 (S3): without an editable run the reasons are read from the seed itself.
    summary, tasks = plan("no_refined_run")
    assert summary["rows_without_named_crop_pixels"] == unnamed
    assert sorted(row for task in tasks for row in task["scope"]["target_roi_indices"]) == kept


def test_the_seed_step_refuses_a_crop_run_whose_fallback_rows_changed_after_sealing(world, capsys) -> None:
    store = world["store_a"]
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    fx.mark_fallback_rows(store, UNNAMED)
    _seal(world)
    values = _task(world)["values"]
    seed_argv = _run_chain_to_seed(world, values)
    fx.mark_fallback_rows(store, [1, 2])
    capsys.readouterr()
    assert seed_mod.main(seed_argv) == seed_mod.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "row naming is now" in err and "changed between sealing and seeding" in err
    assert not (store / "subject_mask_runs").exists()
