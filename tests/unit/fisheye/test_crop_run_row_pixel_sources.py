"""Crop runs name their pixel format by row when some rows are full-frame fallback.

Maintainer decision 2026-12-24, on "Name by row: rows from the crop video carry
the shared name with the compression record, fallback rows stay unnamed, and
seeding takes only the named rows": "I agree with this".

``crop_run_row_pixel_sources`` sits beside ``crop_run_pixel_source``.  A run the
run-level reader names has every row named.  A training crop run of the
acquisition-hybrid provider that is unnamed only because of its fallback rows
is named row by row: a row is named when its code is the crop-video code and
the row itself records what the publication validator requires of a crop-video
row (no fallback reason, crop-video lineage).  Every other unnamed run has no
named row, and a result with no named row carries no contract.  The two
run-level readers return what they returned before.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import zarr
from zarr.storage import MemoryStore

from fisheye.shared.orange_crop_compression import classify_crop_summary
from fisheye.shared.roi_pixel_contract import (
    ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
    SOURCE_PIXELS_ACQUISITION_CROP_VIDEO,
    SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
    orange_mono_pynvvc_luma_hybrid_pixel_contract,
    orange_mono_pynvvc_luma_pixel_contract,
)
from fisheye.shared.zarr import crop_consumer
from fisheye.shared.zarr.crop_consumer import (
    UNNAMED_REASON_NO_ROWS,
    authoritative_crop_roi_pixel_contract,
    crop_run_pixel_source,
    crop_run_row_pixel_sources,
)
from fisheye.shared.zarr.training_crop_materialization import (
    ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_V1 as V1_MAP,
    ACQUISITION_HYBRID_PIXEL_SOURCE_CODE_MAP_V2 as V2_MAP,
    ACQUISITION_HYBRID_ROW_EVIDENCE_ARRAYS,
    ROW_EVIDENCE_CONFLICT,
    ROW_EVIDENCE_MALFORMED,
    ROW_EVIDENCE_MISSING,
    TrainingCropMaterializationError,
    acquisition_crop_pixel_contract_evidence,
    sampled_acquisition_crop_named_rows,
    sampled_acquisition_crop_roi_pixel_contract,
    sampled_acquisition_crop_row_pixel_contract,
    validate_sampled_acquisition_crop_hybrid_materialization,
)

# The strict crop-v2 builder belongs to the crop consumer tests (it is made
# from that module's crop-shadow helpers).
from tests.unit.fisheye.test_crop_consumer import _strict_crop
from tests.unit.fisheye.training_acquisition_crop_store_fixture import (
    EVIDENCE_GAPS,
    REAL_CQP_SUMMARY,
    ROW_EVIDENCE_ARRAYS,
    assert_store_validates,
    build_acquisition_crop_training_store,
    crop_video_frame,
    memory_crop_run,
    memory_hybrid_crop_run,
    open_crop_run,
    real_crop_run_attributes,
)

CANONICAL = orange_mono_pynvvc_luma_pixel_contract(
    source_pixels=SOURCE_PIXELS_ACQUISITION_CROP_VIDEO
)
ROUTING = orange_mono_pynvvc_luma_hybrid_pixel_contract()
FALLBACK = "sampled_images_full_fallback"
NO_CONTRACT = "no_authoritative_pixel_contract"
RESULT_KEYS = {
    "contract", "contract_name", "compression", "named_rows", "row_count",
    "named_row_count", "unnamed_row_count", "unnamed_row_reasons", "unnamed_reason",
    "evidence_unnamed_reasons",
}
REASONS, META, VIDEO, LOCAL = ROW_EVIDENCE_ARRAYS


def _cqp_attrs(qp: int = 29) -> dict:
    """The real November attributes, as a constant-QP run records them."""

    attrs = real_crop_run_attributes()
    attrs["source_pixels"] = "cqp_acquisition_crop_or_explicit_full_frame_fallback"
    attrs["acquisition_encoder_contract"]["crop_compression"] = {
        "rule": "palette.orange_crop_cqp_gop1.v1",
        "profile_name": "external_crop_hevc_cqp_gop1", "tuning": "hq", "qp": qp}
    attrs["acquisition_encoder_contract"]["encoder"].update(
        tuning="hq", rate_control_strategy="cqp",
        profile_name="external_crop_hevc_cqp_gop1", qp=qp)
    return attrs


def _v2_attrs() -> dict:
    return {**real_crop_run_attributes(), "pixel_source_code_map": V2_MAP,
            "pixel_source_code_map_version": 2}


def _export_record(summary: dict) -> dict:
    return {**classify_crop_summary(summary), "summary_path": "/rec/summary.json",
            "summary_sha256": "0" * 64}


LOSSLESS_RECORD = _export_record(
    {"tuning": "lossless", "video_metadata": {"encoder": {"tuning": "lossless"}}}
)
CQP_RECORD = _export_record(REAL_CQP_SUMMARY)


def _geometry_run(attrs: dict, *, rows: int) -> zarr.Group:
    """An in-memory crop run that stores crop windows and no pixels."""

    group = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=3)
    group.attrs.update(attrs)
    group.create_array("roi_coordinates_full", shape=(rows, 2), dtype="int32")
    return group


def _check_shape(result: dict) -> None:
    """What every result satisfies, named or not."""

    assert set(result) == RESULT_KEYS
    named = result["named_rows"]
    assert isinstance(named, np.ndarray) and named.dtype == np.bool_
    assert named.shape == (result["row_count"],)
    assert result["named_row_count"] == int(np.count_nonzero(named))
    assert result["unnamed_row_count"] == result["row_count"] - result["named_row_count"]
    assert sum(result["unnamed_row_reasons"].values()) == result["unnamed_row_count"]
    assert all(count > 0 for count in result["unnamed_row_reasons"].values())
    if result["named_row_count"]:
        assert result["contract"] is not None and result["unnamed_reason"] is None
        assert result["contract_name"] == result["contract"]["name"]
        assert result["compression"]["status"] == "recorded"
    else:
        # No named row: no contract, and a reason.
        assert result["contract"] is None and result["contract_name"] is None
        assert isinstance(result["unnamed_reason"], str) and result["unnamed_reason"]


def _check_against_run_level(run, run_id: str) -> tuple[dict, dict]:
    """The by-row result beside the run-level result of the same run."""

    run_level = crop_run_pixel_source(run, run_id=run_id)
    by_row = crop_run_row_pixel_sources(run, run_id=run_id)
    _check_shape(by_row)
    assert by_row["compression"] == run_level["compression"]
    if run_level["contract"] is not None and by_row["row_count"]:
        # Rule 1: a named run has every row named, with that contract.
        assert by_row["contract"] == run_level["contract"]
        assert by_row["contract_name"] == run_level["contract_name"]
        assert by_row["named_rows"].all()
        assert by_row["unnamed_row_reasons"] == {} and by_row["unnamed_reason"] is None
    elif run_level["contract"] is not None:
        assert by_row["unnamed_reason"] == UNNAMED_REASON_NO_ROWS
    elif by_row["named_row_count"] == 0 and not by_row["unnamed_reason"].startswith("row_evidence_"):
        # No row named: the reason is the run-level reason.
        assert by_row["unnamed_reason"] == run_level["unnamed_reason"]
    return run_level, by_row


# --- runs the run-level reader names: every row is named (rule 1) --------------------


@pytest.mark.parametrize("lossy_qp, kind", [(None, "lossless"), (29, "constant_qp")])
def test_a_writer_run_without_fallback_rows_has_every_row_named(
    tmp_path: Path, monkeypatch, lossy_qp, kind: str
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, lossy_qp=lossy_qp)
    run = open_crop_run(built)

    run_level, by_row = _check_against_run_level(run, built.crop_run)
    assert run_level["contract"] == CANONICAL
    assert by_row["contract"] == CANONICAL
    assert by_row["compression"]["kind"] == kind
    np.testing.assert_array_equal(by_row["named_rows"], [True, True, True])
    assert (by_row["row_count"], by_row["named_row_count"], by_row["unnamed_row_count"]) == (3, 3, 0)
    assert by_row["evidence_unnamed_reasons"] == []


@pytest.mark.parametrize("attrs", [real_crop_run_attributes, _v2_attrs, _cqp_attrs], ids=["v1", "v2", "cqp"])
def test_an_all_crop_video_run_of_either_map_and_compression_has_every_row_named(attrs) -> None:
    run = memory_crop_run(attrs(), codes=[0, 0, 0, 0])

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["contract"] == CANONICAL and by_row["named_row_count"] == 4


def test_a_strict_crop_v2_run_follows_the_run_level_reader(tmp_path: Path) -> None:
    crop = _strict_crop(tmp_path, mode="a")
    # As published, a strict run records no crop compression: the run-level
    # paired reader withholds the contract, and so no row is named.
    run_level, by_row = _check_against_run_level(crop, "strict_crop")
    assert authoritative_crop_roi_pixel_contract(crop, run_id="strict_crop") is not None
    assert run_level["contract"] is None
    assert by_row["unnamed_reason"] == "compression_not_recorded"
    assert by_row["unnamed_row_reasons"] == {"compression_not_recorded": 4}
    assert by_row["evidence_unnamed_reasons"] is None
    # With a compression record the run-level reader names it, and every row.
    crop.attrs["source_crop_compression"] = LOSSLESS_RECORD
    run_level, by_row = _check_against_run_level(crop, "strict_crop")
    assert run_level["contract"]["source_pixels"] == "raw_camera_video"
    assert by_row["contract"] == run_level["contract"]
    np.testing.assert_array_equal(by_row["named_rows"], [True] * 4)


@pytest.mark.parametrize("record, kind", [(LOSSLESS_RECORD, "lossless"), (CQP_RECORD, "constant_qp")])
def test_an_acquisition_crop_video_run_has_every_row_named(record: dict, kind: str) -> None:
    run = _geometry_run(
        {"source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO, "source_crop_compression": record},
        rows=5,
    )

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["contract"] == CANONICAL
    assert by_row["compression"]["kind"] == kind
    assert (by_row["row_count"], by_row["named_row_count"]) == (5, 5)
    assert by_row["evidence_unnamed_reasons"] is None


def test_a_routing_hybrid_run_has_every_row_named_with_its_routing_contract() -> None:
    run = _geometry_run(
        {"source_pixels": SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
         "roi_pixel_contract": ROUTING, "source_crop_compression": CQP_RECORD},
        rows=6,
    )

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["contract"] == ROUTING
    assert by_row["contract"] == ROUTING
    assert by_row["contract_name"] == "orange_mono_pynvvc_luma_hybrid_uint8_v1"
    assert by_row["named_row_count"] == 6


# --- a run with no stored row has no named row and so no contract ---------------------


def _zero_row_runs(tmp_path: Path) -> dict[str, tuple[object, str, dict]]:
    """A zero-row run of every kind the run-level reader names: (run, run id, contract)."""

    acquisition = {"source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO}
    routing = {"source_pixels": SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
               "roi_pixel_contract": ROUTING}
    runs: dict[str, tuple[object, str, dict]] = {}
    for label, record in (("lossless", LOSSLESS_RECORD), ("cqp", CQP_RECORD)):
        runs[f"acquisition crop video, {label}, crop windows only"] = (
            _geometry_run({**acquisition, "source_crop_compression": record}, rows=0), "run", CANONICAL)
        runs[f"acquisition crop video, {label}, pixels"] = (
            memory_crop_run({**acquisition, "source_crop_compression": record}, codes=[]), "run", CANONICAL)
        runs[f"routing hybrid, {label}"] = (
            _geometry_run({**routing, "source_crop_compression": record}, rows=0), "run", ROUTING)
    # The acquisition crop-video profile over the hybrid provider's attributes.
    runs["acquisition crop video over the hybrid provider's attributes"] = (
        memory_crop_run({**real_crop_run_attributes(), **acquisition}, codes=[]), "run", CANONICAL)
    # A strict crop-v2 run with a compression record, its crop windows emptied.
    strict = _strict_crop(tmp_path, mode="a")
    strict.attrs["source_crop_compression"] = LOSSLESS_RECORD
    del strict["roi_coordinates_full"]
    strict.create_array("roi_coordinates_full", shape=(0, 2), dtype="int32")
    runs["strict crop-v2"] = (strict, "strict_crop", None)
    return runs


def test_a_named_run_with_no_stored_row_gives_no_contract(tmp_path: Path) -> None:
    runs = _zero_row_runs(tmp_path)
    assert len(runs) == 8
    for label, (run, run_id, expected_contract) in runs.items():
        run_level = crop_run_pixel_source(run, run_id=run_id)
        # The run-level reader names the run, as before.
        assert run_level["contract"] is not None and run_level["unnamed_reason"] is None, label
        if expected_contract is not None:
            assert run_level["contract"] == expected_contract, label

        by_row = crop_run_row_pixel_sources(run, run_id=run_id)
        _check_shape(by_row)
        assert by_row["contract"] is None and by_row["contract_name"] is None, label
        assert by_row["unnamed_reason"] == UNNAMED_REASON_NO_ROWS == "no_rows", label
        assert by_row["named_rows"].shape == (0,), label
        assert (by_row["row_count"], by_row["named_row_count"], by_row["unnamed_row_count"]) == (0, 0, 0), label
        assert by_row["unnamed_row_reasons"] == {}, label
        # The compression is still the run-level reader's.
        assert by_row["compression"] == run_level["compression"], label
        assert by_row["compression"]["status"] == "recorded", label


def test_an_unnamed_run_with_no_stored_row_keeps_the_run_level_reason() -> None:
    cases = {
        # An acquisition-hybrid run needs at least one row to be named.
        "hybrid provider": (memory_hybrid_crop_run(real_crop_run_attributes(), codes=[]), NO_CONTRACT),
        "compression withheld": (
            _geometry_run({"source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO}, rows=0),
            "compression_not_recorded"),
        "no declared source": (_geometry_run({}, rows=0), NO_CONTRACT),
    }
    for label, (run, reason) in cases.items():
        run_level, by_row = _check_against_run_level(run, "run")
        assert run_level["contract"] is None, label
        assert by_row["unnamed_reason"] == run_level["unnamed_reason"] == reason, label
        assert by_row["row_count"] == 0 and by_row["unnamed_row_reasons"] == {}, label


# --- a run with fallback rows: crop-video rows named, fallback rows not (rule 2) -----


@pytest.mark.parametrize("lossy_qp, kind", [(None, "lossless"), (29, "constant_qp")])
def test_a_writer_run_with_a_fallback_row_names_only_its_crop_video_rows(
    tmp_path: Path, monkeypatch, lossy_qp, kind: str
) -> None:
    built = build_acquisition_crop_training_store(
        tmp_path, monkeypatch, lossy_qp=lossy_qp, fallback_row=True
    )
    run = open_crop_run(built)
    codes = np.asarray(run["pixel_source_codes"][:])
    assert codes.tolist() == [1, 0, 0]

    # The two run-level readers say what they said before this reader existed.
    assert authoritative_crop_roi_pixel_contract(run, run_id=built.crop_run) is None
    assert sampled_acquisition_crop_roi_pixel_contract(run) is None
    run_level = crop_run_pixel_source(run, run_id=built.crop_run)
    assert set(run_level) == {"contract", "contract_name", "compression", "unnamed_reason"}
    assert run_level["contract"] is None and run_level["contract_name"] is None
    assert run_level["unnamed_reason"] == NO_CONTRACT
    assert (run_level["compression"]["status"], run_level["compression"]["kind"]) == ("recorded", kind)
    for attr in ("roi_pixel_contract", "roi_pixel_contract_name"):
        assert attr not in run.attrs

    by_row = crop_run_row_pixel_sources(run, run_id=built.crop_run)
    _check_shape(by_row)
    assert by_row["contract"] == CANONICAL
    assert by_row["contract_name"] == ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME
    assert by_row["compression"] == run_level["compression"]
    np.testing.assert_array_equal(by_row["named_rows"], codes == 0)
    assert (by_row["row_count"], by_row["named_row_count"], by_row["unnamed_row_count"]) == (3, 2, 1)
    assert by_row["unnamed_row_reasons"] == {FALLBACK: 1}
    assert by_row["unnamed_reason"] is None
    assert by_row["evidence_unnamed_reasons"] == ["fallback_row"]
    # What the writer stores for each row agrees with its code.
    assert np.asarray(run[REASONS][:]).tolist() == [2, 0, 0]
    for name in (META, VIDEO, LOCAL):
        values = np.asarray(run[name][:])
        assert values[0] == -1 and (values[1:] >= 0).all(), name
    # The named rows are the rows whose stored pixels are crop-video frames;
    # the unnamed row's pixels are not its crop-video frame.
    frames = np.asarray(run[VIDEO][:]).tolist()
    for row in np.flatnonzero(by_row["named_rows"]).tolist():
        np.testing.assert_array_equal(run["roi_images"][row], crop_video_frame(frames[row]))
    assert not np.array_equal(run["roi_images"][0], crop_video_frame(0))
    # Reading by row changes nothing in the store.
    assert_store_validates(built)


def test_a_writer_run_with_two_fallback_rows_names_the_rest(tmp_path: Path, monkeypatch) -> None:
    built = build_acquisition_crop_training_store(
        tmp_path, monkeypatch, lossy_qp=29, fallback_frame_count=2
    )
    run = open_crop_run(built)
    assert np.asarray(run["pixel_source_codes"][:]).tolist() == [1, 1, 0]

    by_row = crop_run_row_pixel_sources(run, run_id=built.crop_run)
    _check_shape(by_row)
    np.testing.assert_array_equal(by_row["named_rows"], [False, False, True])
    assert by_row["unnamed_row_reasons"] == {FALLBACK: 2}
    assert by_row["contract"] == CANONICAL and by_row["compression"]["qp"] == 29
    assert_store_validates(built)


def test_a_run_like_the_2026_12_07_one_names_all_but_its_two_fallback_rows() -> None:
    # 2,264 crop-video rows and 2 fallback rows (one blank crop frame, one
    # reviewed box outside the recorded crop), constant QP 29.
    codes = np.zeros(2266, dtype=np.uint8)
    codes[[311, 1970]] = 1
    reasons = np.zeros(2266, dtype=np.uint8)
    reasons[311], reasons[1970] = 2, 5
    run = memory_hybrid_crop_run(_cqp_attrs(), codes=codes.tolist(), fallback_reason_codes=reasons)

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["contract"] is None and run_level["unnamed_reason"] == NO_CONTRACT
    assert by_row["contract"] == CANONICAL
    assert (by_row["compression"]["kind"], by_row["compression"]["qp"]) == ("constant_qp", 29)
    assert (by_row["row_count"], by_row["named_row_count"], by_row["unnamed_row_count"]) == (2266, 2264, 2)
    assert np.flatnonzero(~by_row["named_rows"]).tolist() == [311, 1970]
    assert by_row["unnamed_row_reasons"] == {FALLBACK: 2}


@pytest.mark.parametrize("attrs", [real_crop_run_attributes, _v2_attrs, _cqp_attrs], ids=["v1", "v2", "cqp"])
def test_named_rows_follow_the_stored_row_order(attrs) -> None:
    codes = [0, 1, 0, 0, 1, 0, 0]
    run = memory_hybrid_crop_run(attrs(), codes=codes)

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["contract"] is None
    assert run_level["unnamed_reason"] == NO_CONTRACT
    assert by_row["contract"] == CANONICAL
    np.testing.assert_array_equal(by_row["named_rows"], np.asarray(codes) == 0)
    assert by_row["unnamed_row_reasons"] == {FALLBACK: 2}
    # The label is the run's own, the same under both map versions.
    assert V1_MAP["1"] == V2_MAP["1"] == FALLBACK


def test_the_named_rows_of_a_mixed_run_get_the_contract_the_run_would_get_without_fallback() -> None:
    for attrs in (real_crop_run_attributes(), _v2_attrs(), _cqp_attrs()):
        clean = crop_run_pixel_source(memory_crop_run(copy.deepcopy(attrs), codes=[0, 0, 0]), run_id="run")
        mixed = crop_run_row_pixel_sources(
            memory_hybrid_crop_run(copy.deepcopy(attrs), codes=[0, 1, 0]), run_id="run")
        assert clean["contract"] is not None
        assert mixed["contract"] == clean["contract"]
        assert mixed["compression"] == clean["compression"]


def test_a_run_of_only_fallback_rows_has_no_named_row(tmp_path: Path, monkeypatch) -> None:
    # In memory: every other piece of evidence complete.
    run = memory_hybrid_crop_run(real_crop_run_attributes(), codes=[1, 1, 1])
    run_level, by_row = _check_against_run_level(run, "run")
    assert by_row["named_row_count"] == 0 and by_row["contract"] is None
    assert by_row["unnamed_reason"] == NO_CONTRACT
    assert by_row["unnamed_row_reasons"] == {FALLBACK: 3}
    assert by_row["evidence_unnamed_reasons"] == ["fallback_row"]

    # From the writer: no crop-video frame was decoded, so the decode evidence
    # is not PyNvVC luma either, and the rows are unnamed for the run's reason.
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, every_row_fallback=True)
    run = open_crop_run(built)
    assert np.asarray(run["pixel_source_codes"][:]).tolist() == [1, 1, 1]
    assert run.attrs["decode_backend"] == "not_run_no_acquisition_rows"
    run_level, by_row = _check_against_run_level(run, built.crop_run)
    assert run_level["contract"] is None
    assert not by_row["named_rows"].any()
    assert by_row["unnamed_row_reasons"] == {NO_CONTRACT: 3}
    assert by_row["evidence_unnamed_reasons"] == ["evidence_conflicting", "fallback_row"]
    assert_store_validates(built)


# --- a row is named on its own evidence, not on its code alone ------------------------


def test_a_crop_video_code_with_a_fallback_reason_and_no_crop_video_frame_is_not_named() -> None:
    # The reviewer's example: row 0 carries the crop-video code, a fallback
    # reason and no crop-video frame.
    run = memory_hybrid_crop_run(
        real_crop_run_attributes(),
        codes=[0, 1, 0],
        fallback_reason_codes=[2, 2, 0],
        source_crop_video_frame_indices=[-1, -1, 7],
    )

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["contract"] is None and run_level["unnamed_reason"] == NO_CONTRACT
    np.testing.assert_array_equal(by_row["named_rows"], [False, False, True])
    assert by_row["unnamed_row_reasons"] == {ROW_EVIDENCE_CONFLICT: 1, FALLBACK: 1}
    assert ROW_EVIDENCE_CONFLICT == "row_evidence_conflict"
    assert by_row["contract"] == CANONICAL and by_row["unnamed_reason"] is None
    assert (by_row["named_row_count"], by_row["unnamed_row_count"]) == (1, 2)


# One condition broken on row 0 of codes [0, 1, 0, 0]: array, the whole array.
_ONE_CONDITION = {
    "a fallback reason": (REASONS, [2, 2, 0, 0]),
    "another fallback reason": (REASONS, [5, 2, 0, 0]),
    "a reason outside the registry": (REASONS, [9, 2, 0, 0]),
    "no crop metadata row": (META, [-1, -1, 2, 3]),
    "no crop-video frame": (VIDEO, [-1, -1, 9, 10]),
    "a negative crop-video frame": (VIDEO, [-5, -1, 9, 10]),
    "no recorder-local crop frame": (LOCAL, [-1, -1, 102, 103]),
}


@pytest.mark.parametrize("case", sorted(_ONE_CONDITION))
def test_each_condition_alone_leaves_the_row_unnamed_and_the_validator_refuses_the_run(
    tmp_path: Path, monkeypatch, case: str
) -> None:
    name, values = _ONE_CONDITION[case]
    run = memory_hybrid_crop_run(real_crop_run_attributes(), codes=[0, 1, 0, 0], **{name: values})

    run_level, by_row = _check_against_run_level(run, "run")
    np.testing.assert_array_equal(by_row["named_rows"], [False, False, True, True])
    assert by_row["unnamed_row_reasons"] == {ROW_EVIDENCE_CONFLICT: 1, FALLBACK: 1}
    assert by_row["contract"] == CANONICAL

    # The same edit on a store the writer made: the publication validator
    # refuses it, and the reader does not name the row.
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, fallback_row=True)
    root = zarr.open_group(str(built.store), mode="r+", use_consolidated=False)
    stored = root[f"crop_runs/{built.crop_run}"]
    assert np.asarray(stored["pixel_source_codes"][:]).tolist() == [1, 0, 0]
    validate_sampled_acquisition_crop_hybrid_materialization(stored)
    edited = np.asarray(stored[name][:]).copy()
    edited[1] = values[0]
    stored[name][:] = edited
    with pytest.raises(TrainingCropMaterializationError, match="Acquisition rows require|outside the v1 registries"):
        validate_sampled_acquisition_crop_hybrid_materialization(stored)
    tampered = crop_run_row_pixel_sources(stored, run_id=built.crop_run)
    _check_shape(tampered)
    np.testing.assert_array_equal(tampered["named_rows"], [False, False, True])
    assert tampered["unnamed_row_reasons"] == {ROW_EVIDENCE_CONFLICT: 1, FALLBACK: 1}


def test_when_every_crop_video_row_contradicts_its_code_no_row_is_named() -> None:
    run = memory_hybrid_crop_run(
        real_crop_run_attributes(), codes=[0, 1, 0], fallback_reason_codes=[3, 2, 4])

    run_level, by_row = _check_against_run_level(run, "run")
    assert not by_row["named_rows"].any()
    assert by_row["contract"] is None and by_row["contract_name"] is None
    assert by_row["unnamed_reason"] == NO_CONTRACT
    assert by_row["unnamed_row_reasons"] == {ROW_EVIDENCE_CONFLICT: 2, FALLBACK: 1}


def test_a_fallback_row_is_unnamed_whatever_else_it_records() -> None:
    # A row with the fallback code is counted under its code's label even when
    # its reason and lineage look like a crop-video row's.
    run = memory_hybrid_crop_run(
        real_crop_run_attributes(), codes=[0, 1, 0],
        fallback_reason_codes=[0, 0, 0],
        source_crop_meta_row_indices=[0, 1, 2],
        source_crop_video_frame_indices=[7, 8, 9],
        source_crop_local_frame_ids=[100, 101, 102],
    )
    by_row = crop_run_row_pixel_sources(run, run_id="run")
    np.testing.assert_array_equal(by_row["named_rows"], [True, False, True])
    assert by_row["unnamed_row_reasons"] == {FALLBACK: 1}


@pytest.mark.parametrize(
    "omit",
    [(REASONS,), (META,), (VIDEO,), (LOCAL,), (LOCAL, REASONS), ROW_EVIDENCE_ARRAYS],
    ids=["reasons", "meta", "video", "local", "two", "all"],
)
def test_a_missing_row_evidence_array_names_no_row_and_says_which(omit: tuple[str, ...]) -> None:
    run = memory_hybrid_crop_run(real_crop_run_attributes(), codes=[0, 1, 0], omit=omit)
    listed = ",".join(name for name in ROW_EVIDENCE_ARRAYS if name in omit)
    reason = f"row_evidence_missing:{listed}"

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["contract"] is None and run_level["unnamed_reason"] == NO_CONTRACT
    assert not by_row["named_rows"].any()
    assert by_row["contract"] is None and by_row["contract_name"] is None
    assert by_row["unnamed_reason"] == reason
    assert reason.startswith(ROW_EVIDENCE_MISSING + ":")
    assert by_row["unnamed_row_reasons"] == {reason: 3}
    assert by_row["evidence_unnamed_reasons"] == ["fallback_row"]


def test_the_row_evidence_arrays_are_the_ones_the_fixture_and_the_writer_use() -> None:
    assert tuple(name for name, _ in ACQUISITION_HYBRID_ROW_EVIDENCE_ARRAYS) == ROW_EVIDENCE_ARRAYS
    assert [str(dtype) for _, dtype in ACQUISITION_HYBRID_ROW_EVIDENCE_ARRAYS] == [
        "uint8", "int64", "int64", "int64"]


@pytest.mark.parametrize(
    "name, value",
    [
        (REASONS, np.asarray([0, 2, 0], dtype=np.int16)),
        (VIDEO, np.asarray([7, -1, 9], dtype=np.int32)),
        (META, np.asarray([0, -1], dtype=np.int64)),
        (LOCAL, np.asarray([100, -1, 102, 103], dtype=np.int64)),
        (VIDEO, np.asarray([[7], [-1], [9]], dtype=np.int64)),
    ],
    ids=["reason dtype", "video dtype", "short", "long", "two axes"],
)
def test_a_malformed_row_evidence_array_names_no_row_and_is_not_raised_on(name: str, value) -> None:
    run = memory_hybrid_crop_run(real_crop_run_attributes(), codes=[0, 1, 0], **{name: value})
    reason = f"{ROW_EVIDENCE_MALFORMED}:{name}"

    run_level, by_row = _check_against_run_level(run, "run")
    assert not by_row["named_rows"].any() and by_row["contract"] is None
    assert by_row["unnamed_reason"] == reason == f"row_evidence_malformed:{name}"
    assert by_row["unnamed_row_reasons"] == {reason: 3}


def test_a_missing_array_is_reported_before_a_malformed_one() -> None:
    run = memory_hybrid_crop_run(
        real_crop_run_attributes(), codes=[0, 1, 0], omit=(LOCAL,),
        fallback_reason_codes=np.asarray([0, 2, 0], dtype=np.int16))
    by_row = crop_run_row_pixel_sources(run, run_id="run")
    assert by_row["unnamed_reason"] == f"row_evidence_missing:{LOCAL}"


def test_a_run_without_fallback_rows_is_the_run_level_readers_to_name() -> None:
    # Rule 1 holds for a run the run-level reader names: every row is named on
    # that reader's word.  The per-row evidence decides rows only of a run
    # with fallback rows, which is the run the run-level reader leaves unnamed.
    attrs = real_crop_run_attributes()
    without_arrays = memory_crop_run(attrs, codes=[0, 0, 0])
    contradicting = memory_hybrid_crop_run(attrs, codes=[0, 0, 0], fallback_reason_codes=[2, 0, 0])
    for run in (without_arrays, contradicting):
        run_level, by_row = _check_against_run_level(run, "run")
        assert run_level["contract"] == CANONICAL
        assert by_row["named_rows"].all() and by_row["unnamed_row_reasons"] == {}


def test_the_named_rows_function_reports_rows_conflicts_and_refusals() -> None:
    run = memory_hybrid_crop_run(
        real_crop_run_attributes(), codes=[0, 1, 0], fallback_reason_codes=[2, 2, 0])
    rows = sampled_acquisition_crop_named_rows(run, np.asarray([True, False, True]))
    assert set(rows) == {"named_rows", "conflict_row_count", "refusal"}
    np.testing.assert_array_equal(rows["named_rows"], [False, False, True])
    assert (rows["conflict_row_count"], rows["refusal"]) == (1, None)

    missing = memory_hybrid_crop_run(real_crop_run_attributes(), codes=[0, 1, 0], omit=(META, VIDEO))
    assert sampled_acquisition_crop_named_rows(missing, np.asarray([True, False, True])) == {
        "named_rows": None, "conflict_row_count": 0,
        "refusal": f"row_evidence_missing:{META},{VIDEO}"}


# --- every condition but the every-row one still has to hold ---------------------------


@pytest.mark.parametrize(
    "version, code_map",
    [(3, V2_MAP), ("2", V2_MAP), (True, V1_MAP), (1.0, V1_MAP), (2, V1_MAP), (None, V2_MAP)],
)
def test_an_unknown_or_mismatched_code_map_names_no_row(version, code_map) -> None:
    attrs = {**real_crop_run_attributes(), "pixel_source_code_map": code_map}
    if version is not None:
        attrs["pixel_source_code_map_version"] = version
    run = memory_hybrid_crop_run(attrs, codes=[0, 1, 0])

    run_level, by_row = _check_against_run_level(run, "run")
    assert not by_row["named_rows"].any() and by_row["contract"] is None
    assert by_row["unnamed_reason"] == NO_CONTRACT
    assert by_row["unnamed_row_reasons"] == {NO_CONTRACT: 3}
    assert by_row["evidence_unnamed_reasons"] == ["evidence_conflicting", "fallback_row"]
    assert "pixel_source_code_map" in acquisition_crop_pixel_contract_evidence(run)["conflicting"]


@pytest.mark.parametrize("case", sorted(EVIDENCE_GAPS))
def test_missing_or_contradicting_evidence_names_no_row_of_a_mixed_run(case: str) -> None:
    # Every gap that leaves an all-crop-video run unnamed leaves the crop-video
    # rows of a mixed run unnamed too.
    edit, _piece, _status, verdict = EVIDENCE_GAPS[case]
    attrs = copy.deepcopy(real_crop_run_attributes())
    edit(attrs)
    assert authoritative_crop_roi_pixel_contract(memory_crop_run(attrs, codes=[0, 0, 0]), run_id="run") is None
    run = memory_hybrid_crop_run(attrs, codes=[0, 1, 0])

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["contract"] is None
    assert not by_row["named_rows"].any() and by_row["contract"] is None
    assert by_row["unnamed_reason"] == run_level["unnamed_reason"] == NO_CONTRACT
    assert by_row["unnamed_row_reasons"] == {NO_CONTRACT: 3}
    assert by_row["evidence_unnamed_reasons"][0] == verdict
    assert by_row["evidence_unnamed_reasons"][-1] == "fallback_row"


@pytest.mark.parametrize("case", ["qp above range", "wrong rule", "gop not 1", "encoder qp disagrees"])
def test_a_compression_outside_the_admitted_rules_names_no_row(case: str) -> None:
    attrs = _cqp_attrs()
    encoder_contract = attrs["acquisition_encoder_contract"]
    encoder, record = encoder_contract["encoder"], encoder_contract["crop_compression"]
    if case == "qp above range":
        record["qp"] = encoder["qp"] = 52
    elif case == "wrong rule":
        record["rule"] = "palette.orange_crop_cqp_gop1.v2"
    elif case == "gop not 1":
        encoder["resolved_gop_length"] = 25
    else:
        encoder["qp"] = 30
    run = memory_hybrid_crop_run(attrs, codes=[0, 0, 1])

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["compression"]["status"] == "not_admitted"
    assert not by_row["named_rows"].any() and by_row["contract"] is None
    assert by_row["evidence_unnamed_reasons"][0] == "compression_not_admitted"
    assert by_row["unnamed_row_reasons"] == {NO_CONTRACT: 3}


@pytest.mark.parametrize("status", ["not_recorded", "not_admitted"])
def test_rows_are_named_only_beside_a_recorded_compression(monkeypatch, status: str) -> None:
    # Today the evidence report and the compression reader cannot disagree on
    # a run of this provider, so this case is made at the seam: the evidence
    # is complete and the compression reader says the compression is not
    # recorded.  The rows must then stay unnamed.
    run = memory_hybrid_crop_run(real_crop_run_attributes(), codes=[0, 1, 0])
    named = crop_run_row_pixel_sources(run, run_id="run")
    assert named["named_row_count"] == 2 and named["compression"]["status"] == "recorded"

    withheld = {**named["compression"], "status": status, "kind": "unknown", "rule": None}
    monkeypatch.setattr(crop_consumer, "crop_run_source_compression", lambda group: dict(withheld))
    by_row = crop_run_row_pixel_sources(run, run_id="run")
    _check_shape(by_row)
    assert by_row["compression"]["status"] == status
    assert not by_row["named_rows"].any()
    assert by_row["contract"] is None and by_row["contract_name"] is None
    assert by_row["unnamed_reason"] == NO_CONTRACT
    assert by_row["unnamed_row_reasons"] == {NO_CONTRACT: 3}


def test_a_whole_run_declaration_on_a_mixed_run_is_refused_by_both_readers() -> None:
    for declared in ({"roi_pixel_contract": CANONICAL},
                     {"roi_pixel_contract_name": ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME}):
        run = memory_hybrid_crop_run({**real_crop_run_attributes(), **declared}, codes=[0, 1])
        with pytest.raises(ValueError, match="evidence does not establish"):
            crop_run_pixel_source(run, run_id="run")
        with pytest.raises(ValueError, match="evidence does not establish"):
            crop_run_row_pixel_sources(run, run_id="run")
        with pytest.raises(ValueError, match="evidence does not establish"):
            sampled_acquisition_crop_row_pixel_contract(run)


def test_a_stamped_compression_record_that_disagrees_is_refused_by_both_readers(
    tmp_path: Path, monkeypatch
) -> None:
    built = build_acquisition_crop_training_store(
        tmp_path, monkeypatch, lossy_qp=29, fallback_row=True
    )
    attrs = copy.deepcopy(dict(open_crop_run(built).attrs))
    attrs["source_crop_compression"]["qp"] = 28
    run = memory_hybrid_crop_run(attrs, codes=[1, 0, 0])

    with pytest.raises(ValueError, match="disagrees"):
        crop_run_pixel_source(run, run_id="run")
    with pytest.raises(ValueError, match="disagrees"):
        crop_run_row_pixel_sources(run, run_id="run")


# --- runs the run-level reader leaves unnamed for another reason (rule 3) -------------


def _wide_codes_run() -> zarr.Group:
    group = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=3)
    group.attrs.update(real_crop_run_attributes())
    group.create_array("roi_images", shape=(4, 4, 4), dtype="uint8")
    group.create_array("pixel_source_codes", data=np.zeros(4, dtype=np.int16))
    return group


def _no_codes_run() -> zarr.Group:
    group = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=3)
    group.attrs.update(real_crop_run_attributes())
    group.create_array("roi_images", shape=(4, 4, 4), dtype="uint8")
    return group


def test_runs_unnamed_for_another_reason_have_no_named_row() -> None:
    real = real_crop_run_attributes()
    bad_record = {**CQP_RECORD, "qp": 60}
    cases = {
        # an analysis acquisition crop-video run that records no compression
        "compression withheld": (
            _geometry_run({"source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO}, rows=4),
            "compression_not_recorded", None),
        "compression refused": (
            _geometry_run({"source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO,
                           "source_crop_compression": bad_record}, rows=4),
            "compression_not_admitted", None),
        "routing hybrid, compression withheld": (
            _geometry_run({"source_pixels": SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
                           "roi_pixel_contract": ROUTING}, rows=4),
            "compression_not_recorded", None),
        "older signed run": (
            _geometry_run({"crop_signature": {"revision": 4}, "crop_revision": 4}, rows=4),
            NO_CONTRACT, None),
        "no declared source": (_geometry_run({}, rows=4), NO_CONTRACT, None),
        "another training provider": (
            memory_hybrid_crop_run(
                {**real, "training_materialization_provider": "sampled_training_images_full"},
                codes=[0, 1, 0, 0]),
            NO_CONTRACT, None),
        "no provider": (
            memory_hybrid_crop_run(
                {k: v for k, v in real.items() if k != "training_materialization_provider"},
                codes=[0, 1, 0, 0]),
            NO_CONTRACT, None),
        "codes of another dtype": (_wide_codes_run(), NO_CONTRACT, ["evidence_conflicting"]),
        "an unknown code": (
            memory_hybrid_crop_run(real, codes=[0, 2, 0, 0]), NO_CONTRACT, ["evidence_conflicting"]),
        "no codes": (_no_codes_run(), NO_CONTRACT, ["evidence_missing"]),
    }
    for name, (run, reason, evidence_reasons) in cases.items():
        run_level, by_row = _check_against_run_level(run, "run")
        assert run_level["contract"] is None, name
        assert by_row["row_count"] == 4, name
        assert not by_row["named_rows"].any() and by_row["contract"] is None, name
        assert by_row["unnamed_reason"] == run_level["unnamed_reason"] == reason, name
        assert by_row["unnamed_row_reasons"] == {reason: 4}, name
        assert by_row["evidence_unnamed_reasons"] == evidence_reasons, name


def test_an_acquisition_crop_video_source_profile_keeps_precedence_over_the_codes() -> None:
    # A run that declares the acquisition crop-video source is decided by that
    # profile, as in the run-level reader; its codes are not this rule's.
    run = memory_crop_run(
        {**real_crop_run_attributes(), "source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO},
        codes=[1, 0])
    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["contract"] == CANONICAL
    assert by_row["named_rows"].all() and by_row["evidence_unnamed_reasons"] is None


# --- row order and length (rule 5) ------------------------------------------------------


@pytest.mark.parametrize("n_codes", [2, 4])
def test_codes_of_another_length_than_the_stored_rows_are_refused(
    tmp_path: Path, monkeypatch, n_codes: int
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, fallback_row=True)
    root = zarr.open_group(str(built.store), mode="r+", use_consolidated=False)
    run = root[f"crop_runs/{built.crop_run}"]
    assert run["roi_images"].shape[0] == 3
    del run["pixel_source_codes"]
    run.create_array("pixel_source_codes", data=np.zeros(n_codes, dtype=np.uint8))

    # The run-level readers leave the run unnamed, as before.
    assert authoritative_crop_roi_pixel_contract(run, run_id=built.crop_run) is None
    assert crop_run_pixel_source(run, run_id=built.crop_run)["contract"] is None
    with pytest.raises(ValueError, match="per-row arrays differ in length"):
        crop_run_row_pixel_sources(run, run_id=built.crop_run)


def test_pixel_rows_and_crop_windows_of_different_lengths_are_refused() -> None:
    run = memory_hybrid_crop_run(real_crop_run_attributes(), codes=[0, 1, 0])
    run.create_array("roi_coordinates_full", shape=(4, 2), dtype="int32")
    with pytest.raises(ValueError, match="per-row arrays differ in length"):
        crop_run_row_pixel_sources(run, run_id="run")
    # The same run with matching crop windows is read.
    matching = memory_hybrid_crop_run(real_crop_run_attributes(), codes=[0, 1, 0])
    matching.create_array("roi_coordinates_full", shape=(3, 2), dtype="int32")
    assert crop_run_row_pixel_sources(matching, run_id="run")["named_row_count"] == 2


def test_a_run_whose_rows_cannot_be_counted_is_refused() -> None:
    run = memory_crop_run(real_crop_run_attributes(), codes=[0, 0], with_roi_images=False)
    assert crop_run_pixel_source(run, run_id="run")["contract"] is None
    with pytest.raises(ValueError, match="rows cannot be counted"):
        crop_run_row_pixel_sources(run, run_id="run")


@pytest.mark.parametrize("name", ["roi_images", "roi_coordinates_full", "pixel_source_codes"])
@pytest.mark.parametrize("kind", ["no axis", "a group"])
def test_a_row_axis_array_without_a_row_axis_is_refused_by_name(name: str, kind: str) -> None:
    # An acquisition crop-video run, which the run-level reader names without
    # reading any array; the other row-axis arrays would count four rows.
    run = _geometry_run(
        {"source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO,
         "source_crop_compression": LOSSLESS_RECORD}, rows=4)
    if name in run:
        del run[name]
    if kind == "no axis":
        run.create_array(name, shape=(), dtype="uint8")
    else:
        run.create_group(name)

    assert crop_run_pixel_source(run, run_id="run")["contract"] == CANONICAL
    with pytest.raises(ValueError, match=f"{name} is not an array with a row axis"):
        crop_run_row_pixel_sources(run, run_id="run")


def test_an_acquisition_hybrid_run_whose_pixels_have_no_row_axis_is_refused_by_name() -> None:
    # The rows are counted before anything else is read, so the refusal names
    # the array.
    run = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=3)
    run.attrs.update(real_crop_run_attributes())
    run.create_array("roi_images", shape=(), dtype="uint8")
    run.create_array("pixel_source_codes", data=np.zeros(3, dtype=np.uint8))
    with pytest.raises(ValueError, match="roi_images is not an array with a row axis"):
        crop_run_row_pixel_sources(run, run_id="run")


# --- the shared implementation ------------------------------------------------------------


@pytest.mark.parametrize(
    "codes, run_named, rows_named",
    [([0, 0, 0], True, [True, True, True]), ([0, 1, 0], False, [True, False, True]),
     ([1, 1], False, [False, False])],
)
def test_the_run_level_rule_returns_from_the_by_row_implementation(
    codes: list[int], run_named: bool, rows_named: list[bool]
) -> None:
    run = memory_crop_run(real_crop_run_attributes(), codes=codes)
    by_row = sampled_acquisition_crop_row_pixel_contract(run)

    assert set(by_row) == {"run_contract", "row_contract", "crop_video_rows",
                           "other_row_sources", "unnamed_reasons"}
    assert by_row["run_contract"] == sampled_acquisition_crop_roi_pixel_contract(run)
    assert by_row["run_contract"] == (CANONICAL if run_named else None)
    assert by_row["row_contract"] == CANONICAL
    np.testing.assert_array_equal(by_row["crop_video_rows"], rows_named)
    assert by_row["other_row_sources"] == (
        {FALLBACK: rows_named.count(False)} if False in rows_named else {})
    assert by_row["unnamed_reasons"] == acquisition_crop_pixel_contract_evidence(run)["unnamed_reasons"]


def test_the_by_row_implementation_names_nothing_without_the_rest_of_the_evidence() -> None:
    attrs = {k: v for k, v in real_crop_run_attributes().items() if k != "decode_backend"}
    by_row = sampled_acquisition_crop_row_pixel_contract(memory_crop_run(attrs, codes=[0, 1]))
    assert by_row == {"run_contract": None, "row_contract": None, "crop_video_rows": None,
                      "other_row_sources": {}, "unnamed_reasons": ["evidence_missing", "fallback_row"]}
    other = {**real_crop_run_attributes(), "training_materialization_provider": "sampled_training_images_full"}
    assert sampled_acquisition_crop_row_pixel_contract(memory_crop_run(other, codes=[0, 1])) is None
