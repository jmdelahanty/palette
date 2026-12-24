"""Crop runs name their pixel format by row when some rows are full-frame fallback.

Maintainer decision 2026-12-24, on "Name by row: rows from the crop video carry
the shared name with the compression record, fallback rows stay unnamed, and
seeding takes only the named rows": "I agree with this".

``crop_run_row_pixel_sources`` sits beside ``crop_run_pixel_source``.  A run the
run-level reader names has every row named.  A training crop run of the
acquisition-hybrid provider that is unnamed only because of its fallback rows
has its crop-video rows named and its fallback rows not.  Every other unnamed
run has no named row.  The two run-level readers return what they returned
before.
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
from fisheye.shared.zarr.crop_consumer import (
    authoritative_crop_roi_pixel_contract,
    crop_run_pixel_source,
    crop_run_row_pixel_sources,
)
from fisheye.shared.zarr.training_crop_materialization import (
    acquisition_crop_pixel_contract_evidence,
    sampled_acquisition_crop_roi_pixel_contract,
    sampled_acquisition_crop_row_pixel_contract,
)

from tests.unit.fisheye.test_acquisition_crop_training_pixel_contract import (
    REAL_CQP_SUMMARY,
    V1_MAP,
    V2_MAP,
    _GAPS,
    _assert_store_validates,
    _memory_run,
    _real_attrs,
    _run,
)
from tests.unit.fisheye.test_crop_consumer import _strict_crop
from tests.unit.fisheye.training_acquisition_crop_store_fixture import (
    build_acquisition_crop_training_store,
    crop_video_frame,
)

CANONICAL = orange_mono_pynvvc_luma_pixel_contract(
    source_pixels=SOURCE_PIXELS_ACQUISITION_CROP_VIDEO
)
ROUTING = orange_mono_pynvvc_luma_hybrid_pixel_contract()
FALLBACK = "sampled_images_full_fallback"
RESULT_KEYS = {
    "contract", "contract_name", "compression", "named_rows", "row_count",
    "named_row_count", "unnamed_row_count", "unnamed_row_reasons", "unnamed_reason",
    "evidence_unnamed_reasons",
}


def _cqp_attrs(qp: int = 29) -> dict:
    """The real November attributes, as a constant-QP run records them."""

    attrs = _real_attrs()
    attrs["source_pixels"] = "cqp_acquisition_crop_or_explicit_full_frame_fallback"
    attrs["acquisition_encoder_contract"]["crop_compression"] = {
        "rule": "palette.orange_crop_cqp_gop1.v1",
        "profile_name": "external_crop_hevc_cqp_gop1", "tuning": "hq", "qp": qp}
    attrs["acquisition_encoder_contract"]["encoder"].update(
        tuning="hq", rate_control_strategy="cqp",
        profile_name="external_crop_hevc_cqp_gop1", qp=qp)
    return attrs


def _v2_attrs() -> dict:
    return {**_real_attrs(), "pixel_source_code_map": V2_MAP, "pixel_source_code_map_version": 2}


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
        assert result["contract"] is None and result["contract_name"] is None
        assert result["unnamed_reason"] is not None


def _check_against_run_level(run, run_id: str) -> tuple[dict, dict]:
    """The by-row result beside the run-level result of the same run."""

    run_level = crop_run_pixel_source(run, run_id=run_id)
    by_row = crop_run_row_pixel_sources(run, run_id=run_id)
    _check_shape(by_row)
    assert by_row["compression"] == run_level["compression"]
    if run_level["contract"] is not None:
        # Rule 1: a named run has every row named, with that contract.
        assert by_row["contract"] == run_level["contract"]
        assert by_row["contract_name"] == run_level["contract_name"]
        assert by_row["named_rows"].all() and by_row["row_count"] >= 1
        assert by_row["unnamed_row_reasons"] == {} and by_row["unnamed_reason"] is None
    elif by_row["named_row_count"] == 0:
        # No row named: the reason is the run-level reason.
        assert by_row["unnamed_reason"] == run_level["unnamed_reason"]
    return run_level, by_row


# --- runs the run-level reader names: every row is named (rule 1) --------------------


@pytest.mark.parametrize("lossy_qp, kind", [(None, "lossless"), (29, "constant_qp")])
def test_a_writer_run_without_fallback_rows_has_every_row_named(
    tmp_path: Path, monkeypatch, lossy_qp, kind: str
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, lossy_qp=lossy_qp)
    run = _run(built)

    run_level, by_row = _check_against_run_level(run, built.crop_run)
    assert run_level["contract"] == CANONICAL
    assert by_row["contract"] == CANONICAL
    assert by_row["compression"]["kind"] == kind
    np.testing.assert_array_equal(by_row["named_rows"], [True, True, True])
    assert (by_row["row_count"], by_row["named_row_count"], by_row["unnamed_row_count"]) == (3, 3, 0)
    assert by_row["evidence_unnamed_reasons"] == []


@pytest.mark.parametrize("attrs", [_real_attrs, _v2_attrs, _cqp_attrs], ids=["v1", "v2", "cqp"])
def test_an_all_crop_video_run_of_either_map_and_compression_has_every_row_named(attrs) -> None:
    run = _memory_run(attrs(), codes=[0, 0, 0, 0])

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


# --- a run with fallback rows: crop-video rows named, fallback rows not (rule 2) -----


@pytest.mark.parametrize("lossy_qp, kind", [(None, "lossless"), (29, "constant_qp")])
def test_a_writer_run_with_a_fallback_row_names_only_its_crop_video_rows(
    tmp_path: Path, monkeypatch, lossy_qp, kind: str
) -> None:
    built = build_acquisition_crop_training_store(
        tmp_path, monkeypatch, lossy_qp=lossy_qp, fallback_row=True
    )
    run = _run(built)
    codes = np.asarray(run["pixel_source_codes"][:])
    assert codes.tolist() == [1, 0, 0]

    # The two run-level readers say what they said before this reader existed.
    assert authoritative_crop_roi_pixel_contract(run, run_id=built.crop_run) is None
    assert sampled_acquisition_crop_roi_pixel_contract(run) is None
    run_level = crop_run_pixel_source(run, run_id=built.crop_run)
    assert set(run_level) == {"contract", "contract_name", "compression", "unnamed_reason"}
    assert run_level["contract"] is None and run_level["contract_name"] is None
    assert run_level["unnamed_reason"] == "no_authoritative_pixel_contract"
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
    # The named rows are the rows whose stored pixels are crop-video frames;
    # the unnamed row's pixels are not its crop-video frame.
    frames = np.asarray(run["source_crop_video_frame_indices"][:]).tolist()
    for row in np.flatnonzero(by_row["named_rows"]).tolist():
        np.testing.assert_array_equal(run["roi_images"][row], crop_video_frame(frames[row]))
    assert not np.array_equal(run["roi_images"][0], crop_video_frame(0))
    # Reading by row changes nothing in the store.
    _assert_store_validates(built)


@pytest.mark.parametrize("attrs", [_real_attrs, _v2_attrs, _cqp_attrs], ids=["v1", "v2", "cqp"])
def test_named_rows_follow_the_stored_row_order(attrs) -> None:
    codes = [0, 1, 0, 0, 1, 0, 0]
    run = _memory_run(attrs(), codes=codes)

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["contract"] is None
    assert run_level["unnamed_reason"] == "no_authoritative_pixel_contract"
    assert by_row["contract"] == CANONICAL
    np.testing.assert_array_equal(by_row["named_rows"], np.asarray(codes) == 0)
    assert by_row["unnamed_row_reasons"] == {FALLBACK: 2}
    # The label is the run's own, the same under both map versions.
    assert V1_MAP["1"] == V2_MAP["1"] == FALLBACK


def test_the_named_rows_of_a_mixed_run_get_the_contract_the_run_would_get_without_fallback() -> None:
    for attrs in (_real_attrs(), _v2_attrs(), _cqp_attrs()):
        clean = crop_run_pixel_source(_memory_run(copy.deepcopy(attrs), codes=[0, 0, 0]), run_id="run")
        mixed = crop_run_row_pixel_sources(_memory_run(copy.deepcopy(attrs), codes=[0, 1, 0]), run_id="run")
        assert clean["contract"] is not None
        assert mixed["contract"] == clean["contract"]
        assert mixed["compression"] == clean["compression"]


def test_a_run_of_only_fallback_rows_has_no_named_row(tmp_path: Path, monkeypatch) -> None:
    # In memory: every other piece of evidence complete.
    run = _memory_run(_real_attrs(), codes=[1, 1, 1])
    run_level, by_row = _check_against_run_level(run, "run")
    assert by_row["named_row_count"] == 0 and by_row["contract"] is None
    assert by_row["unnamed_reason"] == "no_authoritative_pixel_contract"
    assert by_row["unnamed_row_reasons"] == {FALLBACK: 3}
    assert by_row["evidence_unnamed_reasons"] == ["fallback_row"]

    # From the writer: no crop-video frame was decoded, so the decode evidence
    # is not PyNvVC luma either, and the rows are unnamed for the run's reason.
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, every_row_fallback=True)
    run = _run(built)
    assert np.asarray(run["pixel_source_codes"][:]).tolist() == [1, 1, 1]
    assert run.attrs["decode_backend"] == "not_run_no_acquisition_rows"
    run_level, by_row = _check_against_run_level(run, built.crop_run)
    assert run_level["contract"] is None
    assert not by_row["named_rows"].any()
    assert by_row["unnamed_row_reasons"] == {"no_authoritative_pixel_contract": 3}
    assert by_row["evidence_unnamed_reasons"] == ["evidence_conflicting", "fallback_row"]
    _assert_store_validates(built)


# --- every condition but the every-row one still has to hold ---------------------------


@pytest.mark.parametrize(
    "version, code_map",
    [(3, V2_MAP), ("2", V2_MAP), (True, V1_MAP), (1.0, V1_MAP), (2, V1_MAP), (None, V2_MAP)],
)
def test_an_unknown_or_mismatched_code_map_names_no_row(version, code_map) -> None:
    attrs = {**_real_attrs(), "pixel_source_code_map": code_map}
    if version is not None:
        attrs["pixel_source_code_map_version"] = version
    run = _memory_run(attrs, codes=[0, 1, 0])

    run_level, by_row = _check_against_run_level(run, "run")
    assert not by_row["named_rows"].any() and by_row["contract"] is None
    assert by_row["unnamed_reason"] == "no_authoritative_pixel_contract"
    assert by_row["unnamed_row_reasons"] == {"no_authoritative_pixel_contract": 3}
    assert by_row["evidence_unnamed_reasons"] == ["evidence_conflicting", "fallback_row"]
    assert "pixel_source_code_map" in acquisition_crop_pixel_contract_evidence(run)["conflicting"]


@pytest.mark.parametrize("case", sorted(_GAPS))
def test_missing_or_contradicting_evidence_names_no_row_of_a_mixed_run(case: str) -> None:
    # Every gap that leaves an all-crop-video run unnamed leaves the crop-video
    # rows of a mixed run unnamed too.
    edit, _piece, _status, verdict = _GAPS[case]
    attrs = copy.deepcopy(_real_attrs())
    edit(attrs)
    assert authoritative_crop_roi_pixel_contract(_memory_run(attrs, codes=[0, 0, 0]), run_id="run") is None
    run = _memory_run(attrs, codes=[0, 1, 0])

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["contract"] is None
    assert not by_row["named_rows"].any() and by_row["contract"] is None
    assert by_row["unnamed_reason"] == run_level["unnamed_reason"] == "no_authoritative_pixel_contract"
    assert by_row["unnamed_row_reasons"] == {"no_authoritative_pixel_contract": 3}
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
    run = _memory_run(attrs, codes=[0, 0, 1])

    run_level, by_row = _check_against_run_level(run, "run")
    assert run_level["compression"]["status"] == "not_admitted"
    assert not by_row["named_rows"].any() and by_row["contract"] is None
    assert by_row["evidence_unnamed_reasons"][0] == "compression_not_admitted"
    assert by_row["unnamed_row_reasons"] == {"no_authoritative_pixel_contract": 3}


def test_a_whole_run_declaration_on_a_mixed_run_is_refused_by_both_readers() -> None:
    for declared in ({"roi_pixel_contract": CANONICAL},
                     {"roi_pixel_contract_name": ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME}):
        run = _memory_run({**_real_attrs(), **declared}, codes=[0, 1])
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
    attrs = copy.deepcopy(dict(_run(built).attrs))
    attrs["source_crop_compression"]["qp"] = 28
    run = _memory_run(attrs, codes=[1, 0, 0])

    with pytest.raises(ValueError, match="disagrees"):
        crop_run_pixel_source(run, run_id="run")
    with pytest.raises(ValueError, match="disagrees"):
        crop_run_row_pixel_sources(run, run_id="run")


# --- runs the run-level reader leaves unnamed for another reason (rule 3) -------------


def test_runs_unnamed_for_another_reason_have_no_named_row() -> None:
    real = _real_attrs()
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
            "no_authoritative_pixel_contract", None),
        "no declared source": (_geometry_run({}, rows=4), "no_authoritative_pixel_contract", None),
        "another training provider": (
            _memory_run({**real, "training_materialization_provider": "sampled_training_images_full"},
                        codes=[0, 1, 0, 0]),
            "no_authoritative_pixel_contract", None),
        "no provider": (
            _memory_run({k: v for k, v in real.items() if k != "training_materialization_provider"},
                        codes=[0, 1, 0, 0]),
            "no_authoritative_pixel_contract", None),
        "codes of another dtype": (
            _wide_codes_run(), "no_authoritative_pixel_contract", ["evidence_conflicting"]),
        "an unknown code": (
            _memory_run(real, codes=[0, 2, 0, 0]),
            "no_authoritative_pixel_contract", ["evidence_conflicting"]),
        "no codes": (
            _no_codes_run(), "no_authoritative_pixel_contract", ["evidence_missing"]),
    }
    for name, (run, reason, evidence_reasons) in cases.items():
        run_level, by_row = _check_against_run_level(run, "run")
        assert run_level["contract"] is None, name
        assert by_row["row_count"] == 4, name
        assert not by_row["named_rows"].any() and by_row["contract"] is None, name
        assert by_row["unnamed_reason"] == run_level["unnamed_reason"] == reason, name
        assert by_row["unnamed_row_reasons"] == {reason: 4}, name
        assert by_row["evidence_unnamed_reasons"] == evidence_reasons, name


def _wide_codes_run() -> zarr.Group:
    group = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=3)
    group.attrs.update(_real_attrs())
    group.create_array("roi_images", shape=(4, 4, 4), dtype="uint8")
    group.create_array("pixel_source_codes", data=np.zeros(4, dtype=np.int16))
    return group


def _no_codes_run() -> zarr.Group:
    group = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=3)
    group.attrs.update(_real_attrs())
    group.create_array("roi_images", shape=(4, 4, 4), dtype="uint8")
    return group


def test_an_acquisition_crop_video_source_profile_keeps_precedence_over_the_codes() -> None:
    # A run that declares the acquisition crop-video source is decided by that
    # profile, as in the run-level reader; its codes are not this rule's.
    run = _memory_run({**_real_attrs(), "source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO},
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
    run = _memory_run(_real_attrs(), codes=[0, 1, 0])
    run.create_array("roi_coordinates_full", shape=(4, 2), dtype="int32")
    with pytest.raises(ValueError, match="per-row arrays differ in length"):
        crop_run_row_pixel_sources(run, run_id="run")
    # The same run with matching crop windows is read.
    matching = _memory_run(_real_attrs(), codes=[0, 1, 0])
    matching.create_array("roi_coordinates_full", shape=(3, 2), dtype="int32")
    assert crop_run_row_pixel_sources(matching, run_id="run")["named_row_count"] == 2


def test_a_run_whose_rows_cannot_be_counted_is_refused() -> None:
    run = _memory_run(_real_attrs(), codes=[0, 0], with_roi_images=False)
    assert crop_run_pixel_source(run, run_id="run")["contract"] is None
    with pytest.raises(ValueError, match="rows cannot be counted"):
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
    run = _memory_run(_real_attrs(), codes=codes)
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
    attrs = {k: v for k, v in _real_attrs().items() if k != "decode_backend"}
    by_row = sampled_acquisition_crop_row_pixel_contract(_memory_run(attrs, codes=[0, 1]))
    assert by_row == {"run_contract": None, "row_contract": None, "crop_video_rows": None,
                      "other_row_sources": {}, "unnamed_reasons": ["evidence_missing", "fallback_row"]}
    other = {**_real_attrs(), "training_materialization_provider": "sampled_training_images_full"}
    assert sampled_acquisition_crop_row_pixel_contract(_memory_run(other, codes=[0, 1])) is None
