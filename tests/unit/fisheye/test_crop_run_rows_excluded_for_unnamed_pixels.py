"""Which rows of a crop run label consumers leave out because of their pixels.

``crop_run_rows_excluded_for_unnamed_pixels`` sits on ``crop_run_row_pixel_sources``.
A row is excluded only when its run names rows one by one and this row is not
named.  A run with no named row excludes nothing, so the labels of crop runs
made before pixel formats were named are used as before.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fisheye.shared import training_export_source_digest as sd
from fisheye.shared.zarr.crop_consumer import (
    CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE,
    CROP_RUN_PROVIDER_ATTR,
    CropRunDeclaredStateRefusal,
    crop_run_can_be_named_by_row,
    crop_run_row_pixel_sources,
    crop_run_rows_excluded_for_unnamed_pixels,
)
from fisheye.shared.zarr.training_crop_materialization import ROW_EVIDENCE_CONFLICT
from tests.unit.fisheye.test_crop_run_row_pixel_sources import (
    FALLBACK,
    _cqp_attrs,
    _geometry_run,
    _no_codes_run,
    _v2_attrs,
)
from tests.unit.fisheye.training_acquisition_crop_store_fixture import (
    ROW_EVIDENCE_ARRAYS,
    build_acquisition_crop_training_store,
    memory_crop_run,
    memory_hybrid_crop_run,
    open_crop_run,
    real_crop_run_attributes,
)

RESULT_KEYS = {"rule", "excluded_rows", "row_count", "excluded_row_count", "excluded_row_reasons"}


def _excluded(run, run_id: str = "run") -> dict:
    result = crop_run_rows_excluded_for_unnamed_pixels(run, run_id=run_id)
    assert set(result) == RESULT_KEYS
    assert result["rule"] == CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE
    rows = result["excluded_rows"]
    assert rows.dtype == np.bool_ and rows.shape == (result["row_count"],)
    assert result["excluded_row_count"] == int(np.count_nonzero(rows))
    assert sum(result["excluded_row_reasons"].values()) == result["excluded_row_count"]
    return result


@pytest.mark.parametrize("attrs", [real_crop_run_attributes, _v2_attrs, _cqp_attrs], ids=["v1", "v2", "cqp"])
def test_a_run_with_every_row_named_excludes_nothing(attrs) -> None:
    result = _excluded(memory_crop_run(attrs(), codes=[0, 0, 0, 0]))
    assert not result["excluded_rows"].any()
    assert result["excluded_row_reasons"] == {}


@pytest.mark.parametrize("attrs", [real_crop_run_attributes, _v2_attrs, _cqp_attrs], ids=["v1", "v2", "cqp"])
def test_the_fallback_rows_of_a_run_named_by_row_are_excluded(attrs) -> None:
    codes = [0, 1, 0, 0, 1, 0, 0]
    result = _excluded(memory_hybrid_crop_run(attrs(), codes=codes))
    np.testing.assert_array_equal(result["excluded_rows"], np.asarray(codes) == 1)
    assert result["excluded_row_reasons"] == {FALLBACK: 2}


def test_a_run_like_the_2026_12_07_one_excludes_its_two_fallback_rows() -> None:
    codes = np.zeros(2266, dtype=np.uint8)
    codes[[196, 878]] = 1
    reasons = np.zeros(2266, dtype=np.uint8)
    reasons[196], reasons[878] = 2, 5
    run = memory_hybrid_crop_run(_cqp_attrs(), codes=codes.tolist(), fallback_reason_codes=reasons)
    result = _excluded(run)
    assert np.flatnonzero(result["excluded_rows"]).tolist() == [196, 878]
    assert (result["row_count"], result["excluded_row_count"]) == (2266, 2)
    assert result["excluded_row_reasons"] == {FALLBACK: 2}


def test_a_run_made_by_the_writer_with_fallback_rows_excludes_them(tmp_path: Path, monkeypatch) -> None:
    built = build_acquisition_crop_training_store(
        tmp_path, monkeypatch, lossy_qp=29, fallback_frame_count=2
    )
    run = open_crop_run(built)
    result = _excluded(run, built.crop_run)
    np.testing.assert_array_equal(result["excluded_rows"], [True, True, False])
    assert result["excluded_row_reasons"] == {FALLBACK: 2}


def test_a_crop_video_row_whose_evidence_contradicts_its_code_is_excluded() -> None:
    reasons_name = ROW_EVIDENCE_ARRAYS[0]
    reasons = np.zeros(5, dtype=np.uint8)
    reasons[3] = 2  # a crop-video code beside a fallback reason
    run = memory_hybrid_crop_run(
        real_crop_run_attributes(), codes=[0, 1, 0, 0, 0], **{reasons_name: reasons}
    )
    by_row = crop_run_row_pixel_sources(run, run_id="run")
    assert by_row["unnamed_row_reasons"] == {FALLBACK: 1, ROW_EVIDENCE_CONFLICT: 1}
    result = _excluded(run)
    np.testing.assert_array_equal(result["excluded_rows"], [False, True, False, True, False])
    assert result["excluded_row_reasons"] == {FALLBACK: 1, ROW_EVIDENCE_CONFLICT: 1}


def test_a_run_with_no_named_row_excludes_nothing() -> None:
    cases = {
        # every row is a fallback row
        "only fallback rows": memory_hybrid_crop_run(real_crop_run_attributes(), codes=[1, 1, 1]),
        # runs made before pixel formats were named
        "no declared source": _geometry_run({}, rows=4),
        "older signed run": _geometry_run({"crop_signature": {"revision": 4}, "crop_revision": 4}, rows=4),
        "no codes": _no_codes_run(),
    }
    for name, run in cases.items():
        by_row = crop_run_row_pixel_sources(run, run_id="run")
        assert by_row["named_row_count"] == 0, name
        assert by_row["unnamed_row_count"] == by_row["row_count"] > 0, name
        result = _excluded(run)
        assert not result["excluded_rows"].any(), name
        assert result["excluded_row_reasons"] == {}, name
        assert result["row_count"] == by_row["row_count"], name


def test_a_mixed_run_whose_row_evidence_is_missing_excludes_nothing() -> None:
    # No row is named when a per-row evidence array is absent, so the run is
    # unnamed as a whole and its rows are not excluded here; the reader's
    # reason is what a consumer that needs a named run refuses on.
    run = memory_hybrid_crop_run(
        real_crop_run_attributes(), codes=[0, 1, 0], omit=(ROW_EVIDENCE_ARRAYS[0],)
    )
    by_row = crop_run_row_pixel_sources(run, run_id="run")
    assert by_row["named_row_count"] == 0
    assert str(by_row["unnamed_reason"]).startswith("row_evidence_missing")
    result = _excluded(run)
    assert not result["excluded_rows"].any()


def test_what_the_reader_refuses_is_refused_with_the_same_error() -> None:
    run = _geometry_run({}, rows=4)
    del run["roi_coordinates_full"]
    with pytest.raises(ValueError, match="cannot be counted") as from_reader:
        crop_run_row_pixel_sources(run, run_id="run")
    with pytest.raises(ValueError, match="cannot be counted") as from_helper:
        crop_run_rows_excluded_for_unnamed_pixels(run, run_id="run")
    assert str(from_helper.value) == str(from_reader.value)


def test_the_result_does_not_share_the_readers_array() -> None:
    run = memory_hybrid_crop_run(real_crop_run_attributes(), codes=[0, 1, 0])
    first = _excluded(run)
    first["excluded_rows"][:] = True
    second = _excluded(run)
    np.testing.assert_array_equal(second["excluded_rows"], [False, True, False])


# --- what the decision reads, for a consumer that records its reads ------------------


def _same_result(first: dict, second: dict) -> None:
    assert set(first) == set(second)
    for key, value in first.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, second[key])
            assert value.dtype == second[key].dtype
        else:
            assert value == second[key], key


def _noted_runs() -> dict:
    return {
        "named by row": memory_hybrid_crop_run(real_crop_run_attributes(), codes=[0, 1, 0, 0]),
        "named by row, constant qp": memory_hybrid_crop_run(_cqp_attrs(), codes=[0, 1, 0, 0]),
        "every row named": memory_hybrid_crop_run(_v2_attrs(), codes=[0, 0, 0]),
        "only fallback rows": memory_hybrid_crop_run(real_crop_run_attributes(), codes=[1, 1, 1]),
        "row evidence missing": memory_hybrid_crop_run(
            real_crop_run_attributes(), codes=[0, 1, 0], omit=(ROW_EVIDENCE_ARRAYS[0],)),
        "row evidence malformed": memory_hybrid_crop_run(
            real_crop_run_attributes(), codes=[0, 1, 0],
            **{ROW_EVIDENCE_ARRAYS[0]: np.array([0, 2, 0], dtype=np.int64)}),
        "no declared source": _geometry_run({}, rows=4),
        "no codes": _no_codes_run(),
    }


def _noted(run) -> tuple[dict, "sd.SourceReadLog"]:
    log = sd.SourceReadLog()
    result = crop_run_rows_excluded_for_unnamed_pixels(
        run, run_id="run", reads=log.view(prefix="crop_runs/run", parts=sd.PARTS))
    return result, log


@pytest.mark.parametrize("name", sorted(_noted_runs()))
def test_the_result_is_the_same_with_and_without_reads(name: str) -> None:
    run = _noted_runs()[name]
    plain = crop_run_rows_excluded_for_unnamed_pixels(run, run_id="run")
    noted, _log = _noted(run)
    _same_result(plain, noted)
    by_row = crop_run_row_pixel_sources(run, run_id="run")
    by_row_noted = crop_run_row_pixel_sources(run, run_id="run", reads=sd.SourceReadLog().view())
    _same_result(by_row, by_row_noted)


def test_reads_is_told_the_row_arrays_and_every_attribute_the_decision_asked_for() -> None:
    _result, log = _noted(_noted_runs()["named by row"])
    arrays = log.arrays()
    assert sorted(arrays) == sorted(
        f"crop_runs/run/{name}" for name in ("pixel_source_codes", *ROW_EVIDENCE_ARRAYS))
    np.testing.assert_array_equal(arrays["crop_runs/run/pixel_source_codes"], [0, 1, 0, 0])
    assert arrays["crop_runs/run/pixel_source_codes"].dtype == np.uint8
    # Looked for and not there (the fixture run stores pixels, not crop windows).
    assert log.absent("labels") == log.absent("images") == ["crop_runs/run/roi_coordinates_full"]
    names = {(entry["path"], entry["name"]): entry for entry in log.attributes("labels")}
    assert log.attributes("images") == log.attributes("labels")
    # The run's pixels are counted, not read: their shape is noted, and no value.
    assert {path for path, _name in names} == {"crop_runs/run", "crop_runs/run/roi_images"}
    assert names[("crop_runs/run/roi_images", "@row_count")]["value"] == 4
    assert names[("crop_runs/run/roi_images", "@row_shape")]["value"] == [4, 4]
    asked = {name for path, name in names if path == "crop_runs/run"}
    assert {
        "training_materialization_provider", "source_pixels", "run_manifest", "source_crop_compression",
        "acquisition_encoder_contract", "pixel_source_code_map", "pixel_source_code_map_version",
        "pixel_verification", "decode_backend", "decode_evidence", "roi_pixel_contract",
        "roi_pixel_contract_name",
    } <= asked
    assert names[("crop_runs/run", "roi_pixel_contract")]["present"] is False
    assert names[("crop_runs/run", "training_materialization_provider")]["value"] == (
        "sampled_acquisition_crop_video_hybrid")


def test_a_run_with_every_row_named_is_not_asked_for_its_row_evidence() -> None:
    _result, log = _noted(_noted_runs()["every row named"])
    assert list(log.arrays()) == ["crop_runs/run/pixel_source_codes"]


def test_a_malformed_row_evidence_array_is_noted_although_the_decision_does_not_read_it() -> None:
    """Its dtype decided that no row is named; once it is rewritten the digest differs."""

    _result, log = _noted(_noted_runs()["row evidence malformed"])
    assert log.arrays()[f"crop_runs/run/{ROW_EVIDENCE_ARRAYS[0]}"].dtype == np.int64
    _result, log = _noted(_noted_runs()["row evidence missing"])
    assert f"crop_runs/run/{ROW_EVIDENCE_ARRAYS[0]}" in log.absent("labels")


def test_a_run_made_before_pixel_formats_were_named_notes_what_was_asked_of_it() -> None:
    _result, log = _noted(_noted_runs()["no declared source"])
    assert log.arrays() == {}
    assert log.absent("labels") == ["crop_runs/run/pixel_source_codes", "crop_runs/run/roi_images"]
    assert [(e["name"], e["present"]) for e in log.attributes("labels") if e["path"] == "crop_runs/run"] == [
        ("acquisition_encoder_contract", False), ("roi_pixel_provider", False), ("run_manifest", False),
        ("source_crop_compression", False), ("source_pixels", False),
        ("training_materialization_provider", False),
    ]


def test_only_an_acquisition_hybrid_run_can_be_named_by_row() -> None:
    """Every run the helper excludes a row of passes the question that is asked first."""

    for name, run in _noted_runs().items():
        excluded = crop_run_rows_excluded_for_unnamed_pixels(run, run_id="run")
        log = sd.SourceReadLog()
        can = crop_run_can_be_named_by_row(run, reads=log.view(prefix="crop_runs/run"))
        assert can or not excluded["excluded_row_count"], name
        assert can is (run.attrs.get(CROP_RUN_PROVIDER_ATTR) == "sampled_acquisition_crop_video_hybrid"), name
        # One attribute is read and noted, nothing else.
        assert [(e["path"], e["name"]) for e in log.attributes("labels")] == [
            ("crop_runs/run", CROP_RUN_PROVIDER_ATTR)], name
        assert log.arrays() == {} and log.absent("labels") == [], name
    assert crop_run_can_be_named_by_row(_noted_runs()["named by row"]) is True
    assert crop_run_can_be_named_by_row(_noted_runs()["no declared source"]) is False


# --- what the readers refuse of a run's declared state is one exception type ---------

# The two refusals met on real July 2026 crop runs (reproduced from the shape of their
# attributes, with made-up values): a crop-video run whose declared contract carries
# fields its source profile does not, and a run_manifest written under another schema.
CROP_VIDEO_CONTRACT_REFUSAL = (
    "Acquisition crop-video run declares a pixel contract that differs from its "
    "authoritative PyNvVC luma source profile."
)
OTHER_SCHEMA_MANIFEST_REFUSAL = (
    "Invalid crop run_manifest: crop run manifest envelope has unexpected fields; crop run manifest "
    "envelope identity mismatch; crop run manifest payload has unexpected fields; crop publication is "
    "not in exact persisted form; metadata_declarations_digest must be a lowercase SHA-256 digest.; "
    "crop logical_"
)


def crop_video_run_with_a_contract_of_another_shape_attrs() -> dict:
    """Attributes of a crop-video run whose declared contract is the right name with other fields."""

    return {
        "source_pixels": "acquisition_crop_video",
        "roi_pixel_contract_name": "orange_mono_pynvvc_luma_uint8_v1",
        "roi_pixel_contract": {
            "schema": "palette_roi_pixel_contract_v1", "name": "orange_mono_pynvvc_luma_uint8_v1",
            "image_representation": "uint8_grayscale_roi_v1", "dtype": "uint8",
            "row_order": "crop_runs/<run> row order", "padding": "zero outside source-frame bounds",
        },
    }


def run_manifest_of_another_schema(run_id: str = "run") -> dict:
    """A ``run_manifest`` envelope written under a schema the crop readers do not know."""

    from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

    digest = {"digest_algorithm": "sha256_canonical_json_v1", "digest": "0" * 64, "document": {}}
    payload = {
        "run_id": run_id, "run_path": f"crop_runs/{run_id}", "recording_identity": "recording_a",
        "stage": "crop", "source_kind": "self_contained_training_crop_materialization",
        "training_crop_binding": {"payload": {}, "payload_digest_algorithm": "sha256_canonical_json_v1",
                                  "payload_digest": "0" * 64},
        "dimensions": {"n_frames": 5, "n_instances": 5, "source_width": 512, "source_height": 512},
        "coordinate_contract": dict(digest), "logical_content": dict(digest),
        "row_signatures_digest": "0" * 64,
        "publication": {"stage_selector_eligible": False, "metadata_mode": "unconsolidated"},
    }
    return {
        "schema_id": "tests.another_training_crop_source_manifest", "schema_version": 1,
        "digest_algorithm": "sha256_canonical_json_v1", "payload_digest": canonical_json_sha256(payload),
        "payload": payload,
    }


def _refused_runs() -> dict:
    real = real_crop_run_attributes()
    mixed_lengths = memory_hybrid_crop_run(real, codes=[0, 1, 0])
    mixed_lengths.create_array("roi_coordinates_full", shape=(4, 2), dtype="int32")
    no_row_axis = _geometry_run({}, rows=4)
    del no_row_axis["roi_coordinates_full"]
    no_row_axis.create_array("roi_coordinates_full", shape=(), dtype="int32")
    stamped = memory_hybrid_crop_run(
        {**_cqp_attrs(), "source_crop_compression": {
            "rule": "palette.orange_crop_cqp_gop1.v1", "profile_name": "external_crop_hevc_cqp_gop1",
            "tuning": "hq", "qp": 28, "lossless": False}},
        codes=[1, 0, 0])
    return {
        "crop-video contract of another shape": (
            _geometry_run(crop_video_run_with_a_contract_of_another_shape_attrs(), rows=4),
            CROP_VIDEO_CONTRACT_REFUSAL),
        "run_manifest of another schema": (
            memory_hybrid_crop_run({**real, "run_manifest": run_manifest_of_another_schema()}, codes=[0, 1]),
            OTHER_SCHEMA_MANIFEST_REFUSAL),
        "run_manifest that is not an object": (
            _geometry_run({"run_manifest": "manifest.json"}, rows=4), "must be an object when present"),
        "hybrid full-frame run without its routing contract": (
            _geometry_run({"source_pixels": "hybrid_acquisition_crop_video_or_raw_camera_video"}, rows=4),
            None),
        "whole-run contract on a mixed run": (
            memory_hybrid_crop_run({**real, "roi_pixel_contract_name": "orange_mono_pynvvc_luma_uint8_v1"},
                                   codes=[0, 1]),
            "evidence does not establish"),
        "stamped compression that disagrees": (stamped, "disagrees with acquisition_encoder_contract"),
        "row-axis arrays of different lengths": (mixed_lengths, "per-row arrays differ in length"),
        "no row axis": (no_row_axis, "is not an array with a row axis"),
        "rows cannot be counted": (
            memory_crop_run(real, codes=[0, 0], with_roi_images=False), "rows cannot be counted"),
    }


@pytest.mark.parametrize("name", sorted(_refused_runs()))
def test_a_refusal_of_the_runs_declared_state_is_one_type_and_still_a_value_error(name: str) -> None:
    run, text = _refused_runs()[name]
    if name.startswith("hybrid full-frame"):
        from fisheye.shared.roi_pixel_contract import SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME

        run.attrs["source_pixels"] = SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME
        text = "does not declare its exact per-row pixel-source routing contract"
    for reader in (crop_run_rows_excluded_for_unnamed_pixels, crop_run_row_pixel_sources):
        with pytest.raises(ValueError, match=text) as raised:
            reader(run, run_id="run")
        assert type(raised.value) is CropRunDeclaredStateRefusal, name
    # With reads the refusal is the same, and what was asked before it is noted.
    log = sd.SourceReadLog()
    with pytest.raises(CropRunDeclaredStateRefusal, match=text):
        crop_run_rows_excluded_for_unnamed_pixels(run, run_id="run", reads=log.view(prefix="crop_runs/run"))
    assert log.attributes("labels") or log.absent("labels") or log.arrays()
    if "row axis" in name or "lengths" in name:
        # What the refusal was decided on: the lengths of the row-axis arrays that are there.
        counted = {entry["path"]: entry["value"] for entry in log.attributes("labels")
                   if entry["name"] == "@row_count"}
        assert counted, name


def test_the_refusal_type_is_a_direct_value_error_subclass_under_one_name() -> None:
    """Pinned for the callers that catch ``ValueError`` or everything.

    The registry crop extractor catches every exception of the resolver so one
    refused run does not fail its dataset, and older callers catch
    ``ValueError``; both keep working only while the refusal is a
    ``ValueError``. Its name is what those callers put in their warnings and
    failure records, so it is pinned too, with the one class object the two
    modules export.
    """

    from fisheye.shared import roi_pixel_contract
    from fisheye.shared.zarr import crop_consumer

    assert issubclass(CropRunDeclaredStateRefusal, ValueError)
    assert CropRunDeclaredStateRefusal.__bases__ == (ValueError,)
    assert CropRunDeclaredStateRefusal.__name__ == "CropRunDeclaredStateRefusal"
    assert crop_consumer.CropRunDeclaredStateRefusal is roi_pixel_contract.CropRunDeclaredStateRefusal
    assert CropRunDeclaredStateRefusal is roi_pixel_contract.CropRunDeclaredStateRefusal


def test_the_two_refusals_met_on_real_crop_runs_are_reproduced_word_for_word() -> None:
    run, _text = _refused_runs()["crop-video contract of another shape"]
    with pytest.raises(CropRunDeclaredStateRefusal) as raised:
        crop_run_rows_excluded_for_unnamed_pixels(run, run_id="run")
    assert str(raised.value) == CROP_VIDEO_CONTRACT_REFUSAL
    run, _text = _refused_runs()["run_manifest of another schema"]
    with pytest.raises(CropRunDeclaredStateRefusal) as raised:
        crop_run_rows_excluded_for_unnamed_pixels(run, run_id="run")
    # The first 300 characters, which is what was kept of the real refusal.
    assert str(raised.value).startswith(OTHER_SCHEMA_MANIFEST_REFUSAL) and len(OTHER_SCHEMA_MANIFEST_REFUSAL) == 300


def test_a_wrong_run_id_is_not_a_refusal_of_the_run() -> None:
    """The caller's mistake stays a plain ``ValueError``: a consumer that goes on past a refusal must not."""

    run = memory_hybrid_crop_run(real_crop_run_attributes(), codes=[0, 1])
    with pytest.raises(ValueError, match="one exact nonempty group name") as raised:
        crop_run_rows_excluded_for_unnamed_pixels(run, run_id="")
    assert type(raised.value) is ValueError
