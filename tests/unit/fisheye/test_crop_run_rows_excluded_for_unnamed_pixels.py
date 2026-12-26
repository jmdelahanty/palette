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

from fisheye.shared.zarr.crop_consumer import (
    CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE,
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
