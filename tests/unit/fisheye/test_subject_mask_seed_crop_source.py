"""The crop source of a mask seed: the normalised compression record and the publication gate.

Design: docs/design/2026-12-24-seed-crop-compression/README.md ("The compared
compression record", "The crop publication validator").

- The sealed and compared compression record holds the rule (``status``,
  ``kind``, ``rule``, ``qp``), so the same compression reads the same
  whichever attribute of the crop run recorded it; the encoder description is
  recorded beside it and compared by nothing.
- ``seed_crop_source`` runs the training crop publication validator on a crop
  run of the acquisition-hybrid provider before it trusts a row name. The
  sealing command, the seed writer and the seed validator all go through it.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import zarr

from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.segmentation import subject_mask_seed_crop_source as crop_source
from fisheye.segmentation.subject_mask_seed_validation import (
    SubjectMaskSeedValidationError,
    validate_subject_mask_seed_run,
)
from fisheye.shared.roi_pixel_contract import SOURCE_PIXELS_ACQUISITION_CROP_VIDEO
from fisheye.shared.zarr.crop_consumer import crop_run_row_pixel_sources
from fisheye.utils import seal_subject_mask_seed_tasks as sealer
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye.test_seal_subject_mask_seed_tasks import (  # noqa: F401
    _repository_definition,
    _seal,
    _task,
    world,
)

LOSSLESS_RECORD = {"rule": "palette.orange_crop_lossless.v1", "tuning": "lossless", "lossless": True}
SUMMARY = {"summary_path": "/rec/crop_external_summary.json", "summary_sha256": "5" * 64}


def cqp_record(qp: int) -> dict:
    return {"rule": "palette.orange_crop_cqp_gop1.v1", "profile_name": "external_crop_hevc_cqp_gop1",
            "tuning": "hq", "qp": qp, "lossless": False}


def _json(record) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def _crop(store, mode="r"):
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)["crop_runs"][fx.CROP_RUN]


def _source(store) -> dict:
    return crop_source.seed_crop_source(_crop(store), run_id=fx.CROP_RUN, store=store)


def _record_only_store(path, record: dict):
    """A crop run whose compression is recorded only by ``source_crop_compression``.

    An acquisition crop-video run (``source_pixels``), as the acquisition
    crop-video training exports write: no ``acquisition_encoder_contract``.
    """

    store = fx.make_store(path)
    crop = _crop(store, "r+")
    del crop.attrs["roi_pixel_contract"]
    crop.attrs["source_pixels"] = SOURCE_PIXELS_ACQUISITION_CROP_VIDEO
    crop.attrs["source_crop_compression"] = {**record, **SUMMARY}
    return store


def _encoder_only_store(path, qp):
    """A November-style acquisition-hybrid run: compression recorded by ``acquisition_encoder_contract``."""

    store = fx.make_store(path)
    fx.stamp_acquisition_crop_attrs(store, qp=qp)
    assert "source_crop_compression" not in _crop(store).attrs
    return store


def _real_encoder_contract(qp) -> dict:
    contract = copy.deepcopy(json.loads(fx.REAL_CROP_ATTRS.read_text())["acquisition_encoder_contract"])
    if qp is not None:
        contract["crop_compression"] = {key: value for key, value in cqp_record(qp).items() if key != "lossless"}
        contract["encoder"].update(tuning="hq", rate_control_strategy="cqp",
                                   profile_name="external_crop_hevc_cqp_gop1", qp=qp)
    return contract


def _seed(store, tmp_path, name="seed.npz", **overrides):
    intermediate = tmp_path / name
    if not intermediate.exists():
        fx.write_intermediate(store, intermediate)
    return seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate, **overrides))


def _sealed(source: dict) -> dict:
    return {"crop_pixel_contract": source["pixel_contract"],
            "crop_source_compression": source["compression_json"],
            "crop_row_naming": source["row_naming_json"]}


def _validate(store, **overrides):
    kwargs = dict(run="seed_001", crop_run=fx.CROP_RUN, model_run_id=fx.MODEL_RUN_ID,
                  weights_sha256=fx.WEIGHTS_SHA, model_status_at_seal="awaiting_promotion",
                  score_threshold=fx.THRESHOLD, part_outside_body_max_fraction=fx.OUTSIDE_MAX)
    kwargs.update(overrides)
    return validate_subject_mask_seed_run(store, **kwargs)


# --- the compared compression record ---------------------------------------------------


def test_the_compared_record_is_the_rule_and_qp_is_null_unless_the_rule_is_constant_qp() -> None:
    assert crop_source.COMPRESSION_RECORD_FIELDS == ("status", "kind", "rule", "qp")
    # What the reader returns for the lossless encoder (acquisition_encoder_contract) ...
    by_encoder = {"status": "recorded", "kind": "lossless", "rule": "palette.orange_crop_lossless.v1",
                  "codec": "hevc", "profile_name": "external_crop_hevc_lossless_gop1", "tuning": "lossless",
                  "qp": 0, "resolved_gop_length": 1, "recorded_by": ["acquisition_encoder_contract"]}
    # ... and for the same compression recorded only by source_crop_compression.
    by_record = {"status": "recorded", "kind": "lossless", "rule": "palette.orange_crop_lossless.v1",
                 "codec": None, "profile_name": None, "tuning": "lossless", "qp": None,
                 "resolved_gop_length": None, "summary_sha256": "5" * 64}
    assert crop_source.compression_record(by_encoder) == crop_source.compression_record(by_record) == (
        fx.LOSSLESS_COMPRESSION)
    assert crop_source.compression_record_json(fx.LOSSLESS_COMPRESSION) == fx.LOSSLESS_COMPRESSION_JSON
    assert crop_source.compression_detail(by_encoder) == fx.LOSSLESS_COMPRESSION_DETAIL
    assert crop_source.compression_detail(by_record)["codec"] is None
    assert crop_source.compression_record({**by_encoder, "kind": "constant_qp", "qp": 29})["qp"] == 29
    assert crop_source.compression_record({"status": "not_recorded", "kind": "unknown", "qp": 3})["qp"] is None
    for text in (fx.LOSSLESS_COMPRESSION_JSON, fx.cqp_compression_json(29), fx.NOT_RECORDED_COMPRESSION_JSON):
        assert crop_source.compression_record_json(crop_source.parse_compression_record_json(text)) == text
    for bad in (_json({**fx.LOSSLESS_COMPRESSION, "qp": 0}),
                _json({**fx.LOSSLESS_COMPRESSION, "codec": "hevc"}),
                _json({key: value for key, value in fx.LOSSLESS_COMPRESSION.items() if key != "qp"})):
        with pytest.raises(crop_source.SeedCropSourceRefused):
            crop_source.parse_compression_record_json(bad)


@pytest.mark.parametrize("qp", [None, 29])
def test_the_same_compression_seals_the_same_value_whichever_attribute_recorded_it(tmp_path, qp) -> None:
    record = LOSSLESS_RECORD if qp is None else cqp_record(qp)
    by_record = _source(_record_only_store(tmp_path / "a" / "rec_training.zarr", record))
    by_encoder = _source(_encoder_only_store(tmp_path / "b" / "rec_training.zarr", qp))
    expected = fx.LOSSLESS_COMPRESSION_JSON if qp is None else fx.cqp_compression_json(qp)
    assert by_record["compression_json"] == by_encoder["compression_json"] == expected
    assert by_record["compression"] == by_encoder["compression"]
    assert by_record["pixel_contract"] == by_encoder["pixel_contract"] == fx.PIXEL_CONTRACT
    assert by_record["compression_note"] == by_encoder["compression_note"]
    # The descriptions differ with the recording attribute; they are information only.
    assert by_record["compression_detail"]["codec"] is None
    assert by_record["compression_detail"]["resolved_gop_length"] is None
    assert by_encoder["compression_detail"] == (
        fx.LOSSLESS_COMPRESSION_DETAIL if qp is None else fx.cqp_compression_detail(qp))
    assert by_record["compression_detail"]["qp"] == qp  # None for lossless, where the encoder says 0
    # Which runs the publication validator ran on.
    assert by_record["crop_run_publication"] == fx.PUBLICATION_NOT_THIS_PROVIDER
    assert by_encoder["crop_run_publication"] == fx.PUBLICATION_VALIDATED


@pytest.mark.parametrize("qp", [None, 29])
@pytest.mark.parametrize("holds", ["encoder_contract", "record"])
def test_adding_the_other_consistent_record_changes_neither_the_sealed_value_nor_the_verdict(
    tmp_path, qp, holds
) -> None:
    record = LOSSLESS_RECORD if qp is None else cqp_record(qp)
    path = tmp_path / "rec_training.zarr"
    store = _encoder_only_store(path, qp) if holds == "encoder_contract" else _record_only_store(path, record)
    before = _source(store)
    _seed(store, tmp_path, **_sealed(before))
    digest = _validate(store, **_sealed(before))
    recorded = dict(zarr.open_group(str(store), mode="r", use_consolidated=False)[
        "subject_mask_runs/seed_001"].attrs["seed_crop_source"])

    crop = _crop(store, "r+")
    if holds == "encoder_contract":
        # What a backfill stamps: the rule, and the summary the run already names (the
        # evidence rule holds the record's summary to the run's own).
        crop.attrs["source_crop_compression"] = {
            **record, "summary_path": crop.attrs["acquisition_crop_summary_path"],
            "summary_sha256": crop.attrs["acquisition_crop_summary_sha256"]}
    else:
        crop.attrs["acquisition_encoder_contract"] = _real_encoder_contract(qp)
    after = _source(store)

    assert after["compression_json"] == before["compression_json"]
    assert after["compression"] == before["compression"] and after["row_naming_json"] == before["row_naming_json"]
    assert after["crop_run_publication"] == before["crop_run_publication"]
    if holds == "record":
        # The description did change (codec, GOP and, for lossless, the encoder's qp 0 appear).
        assert after["compression_detail"] != before["compression_detail"]
        assert after["compression_detail"]["codec"] == "hevc"
    # The existing seed run validates as it did, to the same digest, with and without the sealed values.
    assert _validate(store, **_sealed(before)) == digest == _validate(store, **_sealed(after))
    assert len(_validate(store)) == 64
    assert zarr.open_group(str(store), mode="r", use_consolidated=False)[
        "subject_mask_runs/seed_001"].attrs["seed_crop_source"] == recorded
    # And a second seed of the changed crop run is accepted against the task sealed before.
    _seed(store, tmp_path, run_name="seed_002", **_sealed(before))
    assert len(_validate(store, run="seed_002", **_sealed(before))) == 64


@pytest.mark.parametrize("holds", ["encoder_contract", "record"])
@pytest.mark.parametrize("sealed_qp, now_qp", [(29, 27), (None, 29), (29, None)])
def test_a_real_change_of_the_compression_is_caught_at_write_time_and_by_the_validator(
    tmp_path, holds, sealed_qp, now_qp
) -> None:
    def write(path, qp):
        record = LOSSLESS_RECORD if qp is None else cqp_record(qp)
        if holds == "encoder_contract":
            if path.exists():
                fx.stamp_acquisition_crop_attrs(path, qp=qp)  # published again, another compression
                return path
            return _encoder_only_store(path, qp)
        if path.exists():
            _crop(path, "r+").attrs["source_crop_compression"] = {**record, **SUMMARY}
            return path
        return _record_only_store(path, record)

    store = write(tmp_path / "rec_training.zarr", sealed_qp)
    sealed = _sealed(_source(store))
    _seed(store, tmp_path, **sealed)
    _validate(store, **sealed)

    write(store, now_qp)
    now = _source(store)
    assert now["compression_json"] != sealed["crop_source_compression"]
    # Write time: nothing new is written.
    with pytest.raises(seed_mod.SeedRefused, match="source compression is now .*changed between sealing"):
        _seed(store, tmp_path, run_name="seed_002", **sealed)
    assert "seed_002" not in zarr.open_group(str(store), mode="r", use_consolidated=False)["subject_mask_runs"]
    # The validator: the existing run no longer matches its crop run, with or without the task.
    for kwargs in (sealed, {}):
        with pytest.raises(SubjectMaskSeedValidationError,
                           match=r"seed_crop_source differs .*'crop_source_compression'"):
            _validate(store, **kwargs)


# --- the crop publication validator, before a name is trusted ---------------------------


def _corrupt(store, array: str, row: int, value: int) -> None:
    """Change one row of a per-row evidence array after the run was published."""

    crop = _crop(store, "r+")
    values = crop[array][:]
    values[row] = value
    crop[array][:] = values


CORRUPTIONS = [
    # A crop-video row that records a fallback reason.
    ("fallback_reason_codes", 2, "Acquisition rows require reason 0"),
    # A crop-video row with a negative crop-video lineage value.
    ("source_crop_meta_row_indices", -1, "Acquisition rows require exact nonnegative crop-video lineage"),
]


def _published_run_the_reader_still_names(tmp_path, array, value):
    """A hybrid run with no fallback row, row 2's evidence changed after publication."""

    store = fx.make_store(tmp_path / "rec_training.zarr")
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    intact = _source(store)
    assert intact["crop_run_publication"] == fx.PUBLICATION_VALIDATED
    fx.write_intermediate(store, tmp_path / "seed.npz")
    _corrupt(store, array, 2, value)
    # The reader does not notice: with no fallback row it names every row on the run-level evidence.
    by_row = crop_run_row_pixel_sources(_crop(store), run_id=fx.CROP_RUN)
    assert by_row["named_rows"].all() and by_row["contract_name"] == fx.PIXEL_CONTRACT
    assert by_row["unnamed_row_reasons"] == {}
    return store, intact


@pytest.mark.parametrize("array, value, refusal", CORRUPTIONS)
def test_the_sealer_refuses_a_run_the_publication_validator_refuses(world, array, value, refusal) -> None:
    store = world["store_a"]
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    assert _seal(world)["sealed"][0]["crop_run_publication"] == fx.PUBLICATION_VALIDATED  # intact: seals
    (world["campaign"] / "tasks" / "recA_training.json").unlink()
    (world["campaign"] / "tasks").rmdir()
    _corrupt(store, array, 2, value)
    assert crop_run_row_pixel_sources(_crop(store), run_id=fx.CROP_RUN)["named_row_count"] == 5
    with pytest.raises(sealer.SealRefused, match=(
            f"does not pass the training crop publication validator.*{refusal}.*build a new crop run")):
        _seal(world)
    assert not (world["campaign"] / "tasks").exists()


@pytest.mark.parametrize("array, value, refusal", CORRUPTIONS)
def test_the_seed_writer_refuses_a_run_the_publication_validator_refuses(tmp_path, array, value, refusal) -> None:
    store, intact = _published_run_the_reader_still_names(tmp_path, array, value)
    # With the sealed values of the intact run, and without any: refused before anything is written.
    for kwargs in (_sealed(intact), {}):
        with pytest.raises(seed_mod.SeedRefused, match=f"publication validator.*{refusal}"):
            _seed(store, tmp_path, **kwargs)
    assert "subject_mask_runs" not in zarr.open_group(str(store), mode="r", use_consolidated=False)


@pytest.mark.parametrize("array, value, refusal", CORRUPTIONS)
def test_a_seed_run_whose_crop_run_was_changed_after_the_write_no_longer_validates(
    tmp_path, array, value, refusal
) -> None:
    store = fx.make_store(tmp_path / "rec_training.zarr")
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    sealed = _sealed(_source(store))
    _seed(store, tmp_path, **sealed)
    _validate(store, **sealed)
    _corrupt(store, array, 2, value)
    with pytest.raises(SubjectMaskSeedValidationError,
                       match=f"can no longer be read as a seed source.*publication validator.*{refusal}"):
        _validate(store, **sealed)


def test_a_fallback_code_changed_after_publication_is_refused_not_seeded_under_another_naming(tmp_path) -> None:
    """A change the reader does notice is still not taken: the run is not the published one."""

    store = fx.make_store(tmp_path / "rec_training.zarr")
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    fx.mark_fallback_rows(store, [1, 3])
    assert _source(store)["row_naming"]["unnamed_row_count"] == 2
    fx.mark_fallback_rows(store, [1], bind=False)
    assert crop_run_row_pixel_sources(_crop(store), run_id=fx.CROP_RUN)["named_row_count"] == 4
    with pytest.raises(crop_source.SeedCropSourceRefused, match="binding differs from decoded arrays or attrs"):
        _source(store)


def test_a_consolidated_store_is_held_to_its_consolidated_view(tmp_path) -> None:
    store = fx.make_store(tmp_path / "rec_training.zarr", consolidated=True)
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    assert json.loads((store / "zarr.json").read_text())["consolidated_metadata"] is not None
    assert _source(store)["crop_run_publication"] == fx.PUBLICATION_VALIDATED
    # The run is published again and the root is not re-consolidated: the view is stale.
    crop = _crop(store, "r+")
    codes = np.zeros((5,), dtype=np.uint8)
    codes[4] = 1
    fx._write_row_evidence(crop, codes)
    from fisheye.shared.zarr.training_crop_materialization import (
        TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE as BINDING,
        build_training_crop_materialization_binding,
    )
    crop.attrs[BINDING] = build_training_crop_materialization_binding(crop)
    with pytest.raises(crop_source.SeedCropSourceRefused, match="Direct and consolidated training crop bindings differ"):
        _source(store)
    fx.refresh_consolidated(store)
    assert _source(store)["row_naming"]["unnamed_row_count"] == 1


@pytest.mark.parametrize("edit, refusal", [
    (lambda root, crop: crop.attrs.pop("training_crop_materialization_binding"), "unexpected field set"),
    (lambda root, crop: crop.attrs.update(status="running"), "is not completed"),
    (lambda root, crop: crop.attrs.update(stage_selector_eligible=True), "selector-ineligible"),
    (lambda root, crop: root.attrs.update(zarr_purpose="analysis"), "training-purpose Zarr"),
])
def test_a_hybrid_run_that_is_not_a_published_training_crop_run_is_refused(tmp_path, edit, refusal) -> None:
    store = fx.make_store(tmp_path / "rec_training.zarr")
    fx.stamp_acquisition_crop_attrs(store)
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    edit(root, root["crop_runs"][fx.CROP_RUN])
    with pytest.raises(crop_source.SeedCropSourceRefused, match=f"publication validator.*{refusal}"):
        _source(store)


def test_runs_of_other_providers_are_not_validated_and_say_so(tmp_path) -> None:
    # make_store's crop run: a declared contract, no materialization provider, none of the arrays
    # the validator reads. It seals and seeds as before this gate existed.
    store = fx.make_store(tmp_path / "rec_training.zarr")
    crop = _crop(store)
    assert "training_materialization_provider" not in crop.attrs
    assert crop_source.require_crop_run_publication(store, crop, run_id=fx.CROP_RUN) == (
        fx.PUBLICATION_NOT_THIS_PROVIDER)
    source = _source(store)
    assert source["pixel_contract_source"] == "declared_roi_pixel_contract"
    assert source["crop_run_publication"] == fx.PUBLICATION_NOT_THIS_PROVIDER
    _seed(store, tmp_path, **_sealed(source))
    assert len(_validate(store, **_sealed(source))) == 64


# --- a reader result with no single contract ---------------------------------------------


def test_nothing_is_taken_from_a_reader_result_that_names_rows_without_one_contract(tmp_path, monkeypatch) -> None:
    """A later reader may name fallback rows with their own compression (``row_sources``).

    Then the run has no single contract (``contract`` is ``None``) although rows
    are named. Mask seeding does not read that: the run is refused, declared
    contract or not.
    """

    store = fx.make_store(tmp_path / "rec_training.zarr")
    fx.stamp_acquisition_crop_attrs(store, qp=29)
    fx.mark_fallback_rows(store, [1, 3])
    real = crop_run_row_pixel_sources(_crop(store), run_id=fx.CROP_RUN)

    def later_reader(crop_group, *, run_id):
        return {**real, "contract": None, "contract_name": None, "named_rows": np.ones((5,), dtype=bool),
                "named_row_count": 5, "unnamed_row_count": 0, "unnamed_row_reasons": {}, "unnamed_reason": None,
                "row_sources": [{"contract_name": fx.PIXEL_CONTRACT}, {"contract_name": "another"}],
                "row_source_index": [0, 1, 0, 1, 0]}

    monkeypatch.setattr(crop_source, "crop_run_row_pixel_sources", later_reader)
    with pytest.raises(crop_source.SeedCropSourceRefused, match="names 5 of 5 rows but gives no single pixel contract"):
        _source(store)
    with pytest.raises(sealer.SealRefused, match="gives no single pixel contract"):
        sealer.crop_run_facts(store, fx.CROP_RUN)
    fx.write_intermediate(store, tmp_path / "seed.npz")
    with pytest.raises(seed_mod.SeedRefused, match="gives no single pixel contract"):
        _seed(store, tmp_path)
    assert "subject_mask_runs" not in zarr.open_group(str(store), mode="r", use_consolidated=False)
