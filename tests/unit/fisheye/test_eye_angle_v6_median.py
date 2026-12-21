"""eye_angle_analysis.v6: stored median-filtered eye-angle arrays.

The median variant is a separate derived array pair (``roi_angles_median`` and
``frame_angles_median`` with ``median_channel_index``) written only for v6 runs.
Unsmoothed and ``_smoothed`` channels are untouched, and v5 runs are unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr

import fisheye.analysis.eye_angle_analysis as eye_angle_analysis
from tests.unit.fisheye import numeric_golden
from tests.unit.fisheye import test_eye_angle_method_v6 as tv6

V6 = "eye_angle_analysis.v6"
MEDIAN_ARRAYS = {
    "roi_angles_median",
    "frame_angles_median",
    "median_channel_index/name",
    "median_channel_index/source_channel",
    "median_channel_index/roi_available",
    "median_channel_index/frame_available",
}


@pytest.fixture(autouse=True)
def _disable_registry_writes(monkeypatch):
    monkeypatch.setattr(
        eye_angle_analysis,
        "emit_eye_angle_stage_completion",
        lambda *args, **kwargs: False,
    )


def _v6_run(tmp_path: Path, monkeypatch, backend: str = "serial_driver") -> zarr.Group:
    zarr_path, _root, _shape = tv6._build_v6_store(tmp_path, monkeypatch)
    return tv6._run(
        zarr_path,
        "eye_v6",
        "--execution-backend",
        backend,
        "--eye-angle-method-version",
        V6,
    )


@pytest.mark.parametrize("backend", ["serial_driver", "dask_worker_chunks"])
def test_v6_existing_arrays_are_unchanged_by_the_median_variant(
    tmp_path, monkeypatch, backend: str
) -> None:
    """Every array a v6 run wrote before the median variant existed is
    unchanged (golden captured at 31b3b9ab9, before this change)."""

    run = _v6_run(tmp_path, monkeypatch, backend)
    arrays = {
        path: value
        for path, value in tv6._arrays(run).items()
        if path not in MEDIAN_ARRAYS
    }
    golden = numeric_golden.load_or_write("eye_angle_v6_run_pre_median_31b3b9ab9", arrays)
    numeric_golden.assert_matches(arrays, golden, policy=tv6._run_tolerance_policy(arrays))


# ---------------------------------------------------------------------------
# The filter procedure (unit level).
# ---------------------------------------------------------------------------

from fisheye.analysis import eye_angle_median_filter as emf  # noqa: E402
from fisheye.analysis.angle_temporal_filters import median_filter_signal  # noqa: E402
from fisheye.shared import eye_angle_schema as schema  # noqa: E402


def test_plain_channel_is_her_filter_unchanged() -> None:
    rng = np.random.default_rng(5)
    values = rng.normal(20.0, 3.0, 40).astype(np.float32)
    values[[4, 11, 12]] = np.nan
    expected = median_filter_signal(
        values.astype(np.float64), window=5, min_finite=3, keep_invalid_nan=True
    ).astype(np.float32)
    np.testing.assert_array_equal(emf.median_filter_channel("left_deg", values, window=5, min_finite=3), expected)


def test_nan_rows_stay_nan_and_sparse_windows_are_nan() -> None:
    values = np.asarray([1.0, np.nan, 3.0, 4.0, np.nan, 6.0, 7.0], np.float32)
    out = emf.median_filter_channel("left_deg", values, window=5, min_finite=3)
    assert np.isnan(out[[1, 4]]).all()  # NaN input stays NaN (no gap filling)
    # Row 0's window (rows 0-2) holds two finite samples < min_finite 3.
    assert np.isnan(out[0])
    assert out[2] == pytest.approx(3.0)  # median(1, 3, 4)
    assert out[3] == pytest.approx(4.0)  # median(3, 4, 6)


def test_frame_gap_is_not_bridged_for_detection_rows() -> None:
    # Five rows on frames 0,1,2 then 10,11: rows across the gap are not neighbours.
    frames = np.asarray([0, 1, 2, 10, 11], dtype=np.int64)
    values = np.asarray([10.0, 11.0, 12.0, 50.0, 51.0], dtype=np.float32)
    out = emf.median_filter_detection_rows({"left_deg": values}, frames, window=5, min_finite=3)["left_deg"]
    np.testing.assert_allclose(out[:3], [11.0, 11.0, 11.0])
    # The two rows after the gap have only two samples in reach -> NaN.
    assert np.isnan(out[3:]).all()
    # Without the frame index the gap would be bridged (rows 2-4 are neighbours).
    bridged = median_filter_signal(values.astype(np.float64), window=5, min_finite=3)
    assert np.isfinite(bridged[3])


def test_rows_sharing_a_frame_are_not_filtered_and_order_is_required() -> None:
    frames = np.asarray([0, 1, 2, 2, 3, 4, 5], dtype=np.int64)
    values = np.arange(7, dtype=np.float32)
    out = emf.median_filter_detection_rows({"left_deg": values}, frames, window=5, min_finite=3)["left_deg"]
    assert np.isnan(out[[2, 3]]).all()
    assert np.isfinite(out[[1, 4, 5]]).all()
    with pytest.raises(ValueError, match="nondecreasing"):
        emf.detection_row_filter_plan(np.asarray([0, 2, 1], dtype=np.int64))


def test_seam_crossing_series_is_filtered_across_the_seam() -> None:
    # Left gaze is defined modulo 180 in [0, 180]: 178, 179, 1, 2, 3 is a
    # smooth series crossing the half-plane boundary (179 -> 1 is a 2 deg step).
    values = np.asarray([176.0, 177.0, 178.0, 179.0, 1.0, 2.0, 3.0, 4.0], np.float32)
    out = emf.median_filter_channel("left_gaze_signed_deg", values, window=5, min_finite=3)
    expected = np.asarray([177.0, 177.5, 178.0, 179.0, 1.0, 2.0, 2.5, 3.0], np.float32)
    # Ends use truncated windows (even counts average the two middle values).
    np.testing.assert_allclose(out, expected, atol=1e-5)
    # Plain-number filtering takes the wrong sample at the seam (177, not 179).
    naive = median_filter_signal(values.astype(np.float64), window=5, min_finite=3)
    assert naive[3] == pytest.approx(177.0) and out[3] == pytest.approx(179.0)
    # Centroid angles are true directions (period 360, range [-180, 180]).
    centroid = np.asarray([178.0, 179.0, -179.0, -178.0, -177.0], np.float32)
    out = emf.median_filter_channel("left_centroid_deg", centroid, window=5, min_finite=3)
    # Unwrapped 178, 179, 181, 182, 183: medians 180, 181 (= -179), 181.5 (= -178.5).
    np.testing.assert_allclose(out[1:4], [180.0, -179.0, -178.5], atol=1e-5)
    assert np.all((out[np.isfinite(out)] >= -180.0) & (out[np.isfinite(out)] <= 180.0))


def test_every_median_channel_has_a_declared_seam_rule() -> None:
    assert set(emf.EYE_ANGLE_MEDIAN_SEAMS) == set(schema.MEDIAN_SOURCE_ANGLE_CHANNELS)
    assert len(schema.MEDIAN_ANGLE_CHANNELS) == 29
    # Only channels with a _smoothed variant are mirrored; no delta variant.
    for name in schema.MEDIAN_SOURCE_ANGLE_CHANNELS:
        assert f"{name}_smoothed" in set(schema.CANONICAL_ROI_ANGLE_CHANNELS) | set(
            schema.CANONICAL_FRAME_ANGLE_CHANNELS
        )
    assert not any("delta" in name for name in schema.MEDIAN_ANGLE_CHANNELS)


# ---------------------------------------------------------------------------
# Through the real run() and the materializer (11-row v6 fixture).
# ---------------------------------------------------------------------------

from fisheye.analysis.eye_angle_schema import validate_eye_angle_compact_run  # noqa: E402


def _decode(values) -> list[str]:
    return [bytes(row).rstrip(b"\0").decode() for row in np.asarray(values, dtype=np.uint8)]


def _channels(run: zarr.Group, data: str, index: str) -> dict[str, np.ndarray]:
    names = _decode(run[f"{index}/name"][:])
    block = np.asarray(run[data][:])
    return {name: block[:, column] for column, name in enumerate(names)}


def _direct_v6_run(tmp_path: Path, monkeypatch, *, method_version: str = V6):
    from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6

    source = tmp_path / "source.zarr"
    tmv6.build_v6_source(monkeypatch, source)
    argv = [
        str(source),
        "--subject-shape-run", "shape_1",
        "--keypoint-run", "kp_raw_1",
        "--run-name", "eye_direct",
        "--fps", "100",
        "--chunk-size", "3",
        "--smoothing-window", "3",
        "--quiet",
        "--eye-angle-method-version", method_version,
    ]
    eye_angle_analysis.run(eye_angle_analysis.build_parser().parse_args(argv))
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    return source, root["analysis/eye_angle_runs/eye_direct"]


def test_v6_run_stores_median_arrays_and_records_the_procedure(tmp_path, monkeypatch) -> None:
    _source, run = _direct_v6_run(tmp_path, monkeypatch)
    attrs = dict(run.attrs)
    assert MEDIAN_ARRAYS <= set(tv6._arrays(run))
    assert validate_eye_angle_compact_run(run) == ()
    assert eye_angle_analysis.validate_eye_angle_persisted_contract_manifests(attrs) == ()

    # Array schema version 2 declares exactly the 47 written arrays.
    manifest = attrs["eye_angle_array_schema"]
    assert manifest["schema_version"] == 2
    assert {item["path"] for item in manifest["arrays"]} == set(tv6._arrays(run))
    assert manifest["dimensions"]["n_median_channels"] == 29
    # Output schema version 10 declares the median outputs and arrays.
    output = attrs["eye_angle_output_schema"]
    assert output["schema_version"] == 10
    assert output["groups"]["angles/roi"]["median_array"] == "roi_angles_median"
    assert output["groups"]["angles/frame"]["median_array"] == "frame_angles_median"
    assert output["temporal_operators"]["median"] == emf.EYE_ANGLE_MEDIAN_FILTER_METHOD

    # The procedure, in the run attributes and the algorithm contract.
    contract = attrs["eye_angle_algorithm_contract"]["median_filter"]
    assert attrs["eye_angle_median_filter"] == contract
    # 150 ms at the run's 100 fps: 15 frames, majority 8.
    assert attrs["angle_median_window_ms"] == 150.0
    assert attrs["angle_median_window_ms_source"] == "module_default"
    assert (attrs["angle_median_window_frames"], attrs["angle_median_min_finite"]) == (15, 8)
    assert contract["window_ms"] == 150.0 and contract["window_frames"] == 15
    assert contract["min_finite"] == 8
    assert contract["fps"] == attrs["fps"] == 100.0
    assert contract["fps_source"] == attrs["fps_source"]
    assert contract["window_frames_rule"] == emf.EYE_ANGLE_MEDIAN_FRAME_ROUNDING_RULE
    assert contract["min_finite_rule"] == emf.EYE_ANGLE_MEDIAN_MIN_FINITE_RULE
    assert contract["implementation"].endswith("median_filter_signal")
    for key in ("nan_rule", "frame_gap_rule", "multiple_detection_rule", "seam_rule"):
        assert contract[key]
    assert contract["seams_deg"]["left_gaze_signed_deg"] == {
        "period": 180.0,
        "range": [-180.0, 180.0],
    }
    assert contract["seams_deg"]["left_deg"] is None
    # Item 6: v6's existing smoothing block states its NaN and adjacency rule.
    smoothing = attrs["eye_angle_algorithm_contract"]["smoothing"]
    assert "fills a NaN" in smoothing["missing_value_and_adjacency_statement"]

    # Stored medians are the filter applied to the stored unsmoothed channels.
    frames = np.asarray(run["support/source_acquisition_frame_index"][:])
    roi = _channels(run, "roi_angles", "angle_channel_index")
    frame = _channels(run, "frame_angles", "angle_channel_index")
    roi_median = _channels(run, "roi_angles_median", "median_channel_index")
    frame_median = _channels(run, "frame_angles_median", "median_channel_index")
    roi_available = np.asarray(run["median_channel_index/roi_available"][:])
    frame_available = np.asarray(run["median_channel_index/frame_available"][:])
    finite_values = 0
    for column, source in enumerate(schema.MEDIAN_SOURCE_ANGLE_CHANNELS):
        name = f"{source}_median"
        if roi_available[column]:
            expected = emf.median_filter_detection_rows(
                {source: roi[source]}, frames, window=15, min_finite=8
            )[source]
            np.testing.assert_array_equal(roi_median[name], expected, err_msg=name)
            # NaN rows stay NaN.
            assert np.isnan(roi_median[name][~np.isfinite(roi[source])]).all()
            finite_values += int(np.isfinite(roi_median[name]).sum())
        else:
            assert np.isnan(roi_median[name]).all()
        if frame_available[column]:
            np.testing.assert_array_equal(
                frame_median[name],
                emf.median_filter_channel(source, frame[source], window=15, min_finite=8),
            )
        else:
            assert np.isnan(frame_median[name]).all()
    assert finite_values > 0


def test_v5_run_has_no_median_arrays_or_attrs(tmp_path, monkeypatch) -> None:
    _source, run = _direct_v6_run(tmp_path, monkeypatch, method_version="eye_angle_analysis.v5")
    assert not MEDIAN_ARRAYS & set(tv6._arrays(run))
    assert "median_channel_index" not in run
    assert run.attrs["eye_angle_array_schema"]["schema_version"] == 1
    assert run.attrs["eye_angle_output_schema"]["schema_version"] == 9
    for key in ("angle_median_window_ms", "angle_median_window_frames", "eye_angle_median_filter"):
        assert key not in run.attrs
    assert "median_filter" not in run.attrs["eye_angle_algorithm_contract"]
    assert "missing_value_and_adjacency_statement" not in (
        run.attrs["eye_angle_algorithm_contract"]["smoothing"]
    )


def test_median_inventory_and_procedure_are_enforced(tmp_path, monkeypatch) -> None:
    source, _run = _direct_v6_run(tmp_path, monkeypatch)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    run = root["analysis/eye_angle_runs/eye_direct"]
    attrs = dict(run.attrs)
    # The procedure record must match the contract.
    tampered = dict(
        attrs,
        eye_angle_median_filter={**attrs["eye_angle_median_filter"], "window_frames": 7},
    )
    assert eye_angle_analysis.validate_eye_angle_persisted_contract_manifests(tampered)
    tampered = dict(attrs, angle_median_window_frames=7)
    assert eye_angle_analysis.validate_eye_angle_persisted_contract_manifests(tampered)
    tampered = dict(attrs, angle_median_window_ms=200.0)
    assert eye_angle_analysis.validate_eye_angle_persisted_contract_manifests(tampered)
    # A v6 run without its median arrays fails the exact inventory.
    del run["roi_angles_median"]
    codes = {issue.code for issue in validate_eye_angle_compact_run(run)}
    assert "missing_required_array" in codes


def test_v6_materialized_run_stores_the_same_medians(tmp_path, monkeypatch) -> None:
    from fisheye.analysis_workflows.materializers import eye_angles as mod
    from tests.unit.fisheye import test_eye_angle_materializer as tm
    from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6

    monkeypatch.setattr(mod, "emit_eye_angle_stage_completion", lambda *a, **k: False)
    source, direct = _direct_v6_run(tmp_path, monkeypatch)
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_v6",
        eye_angle_method_version=V6,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )
    assert result["status"] == "complete"
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    materialized = root["analysis/eye_angle_runs/eye_v6"]
    assert validate_eye_angle_compact_run(materialized) == ()
    for path in ("roi_angles_median", "frame_angles_median"):
        np.testing.assert_array_equal(materialized[path][:], direct[path][:])
    assert materialized.attrs["eye_angle_median_filter"] == direct.attrs["eye_angle_median_filter"]


def test_v6_byte_planned_candidate_plans_the_median_arrays(tmp_path, monkeypatch) -> None:
    zarr_path, _root, _shape = tv6._build_v6_store(tmp_path, monkeypatch)
    run = tv6._run(
        zarr_path,
        "eye_v6_candidate",
        "--eye-angle-method-version",
        V6,
        "--storage-profile",
        "eye_angle_access_aware_candidate_v1",
    )
    plan_paths = {
        entry["declaration"]["path"]
        for entry in run.attrs["eye_angle_storage_plan"]["payload"]["arrays"]
    }
    assert MEDIAN_ARRAYS <= plan_paths and len(plan_paths) == 47
    assert validate_eye_angle_compact_run(run) == ()


def test_v6_refuses_the_hierarchical_layout(tmp_path, monkeypatch) -> None:
    zarr_path, _root, _shape = tv6._build_v6_store(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="requires the compact_dense_v2 layout"):
        tv6._run(zarr_path, "eye_v6_h", "--eye-angle-method-version", V6, "--layout", "hierarchical_v1")



# ---------------------------------------------------------------------------
# Window as a duration (3b).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("window_ms", "fps", "frames", "min_finite"),
    [
        (150.0, 30.0, 5, 3),  # 4.5 -> 5
        (150.0, 100.0, 15, 8),  # 15 exactly
        (150.0, 29.97, 5, 3),  # 4.4955 -> 5
        (100.0, 40.0, 5, 3),  # 4.0 exactly: tie between 3 and 5 -> the larger
        (200.0, 30.0, 7, 4),  # 6.0 exactly: tie between 5 and 7 -> 7
        (10.0, 30.0, 3, 2),  # 0.3 -> minimum 3
    ],
)
def test_window_frames_and_min_finite_from_duration(window_ms, fps, frames, min_finite) -> None:
    assert emf.median_window_frames(window_ms, fps) == frames
    assert emf.median_min_finite(frames) == min_finite
    contract = emf.median_filter_contract(
        window_ms=window_ms, window_ms_source="module_default", fps=fps, fps_source="cli_override"
    )
    assert (contract["window_frames"], contract["min_finite"]) == (frames, min_finite)


def test_window_needs_a_positive_fps() -> None:
    with pytest.raises(ValueError, match="fps"):
        emf.median_window_frames(150.0, 0.0)
    with pytest.raises(ValueError, match="fps"):
        emf.median_window_frames(150.0, float("nan"))


def _two_row_v6_store(tmp_path, monkeypatch):
    zarr_path, _root, _shape = tv6._build_v6_store(tmp_path, monkeypatch)
    return zarr_path


def _run_args(zarr_path, *extra):
    return eye_angle_analysis.build_parser().parse_args(
        [
            str(zarr_path),
            "--subject-shape-run", "shape_001",
            "--keypoint-run", "kp_from_shape",
            "--run-name", "eye_v6_fps",
            "--chunk-size", "1",
            "--quiet",
            "--eye-angle-method-version", V6,
            *extra,
        ]
    )


@pytest.mark.parametrize(("fps", "frames"), [("30", 5), ("100", 15)])
def test_run_derives_frames_from_its_fps(tmp_path, monkeypatch, fps, frames) -> None:
    zarr_path = _two_row_v6_store(tmp_path, monkeypatch)
    eye_angle_analysis.run(_run_args(zarr_path, "--fps", fps))
    run = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)[
        "analysis/eye_angle_runs/eye_v6_fps"
    ]
    assert run.attrs["angle_median_window_frames"] == frames
    assert run.attrs["eye_angle_median_filter"]["fps"] == float(fps)
    assert eye_angle_analysis.validate_eye_angle_persisted_contract_manifests(dict(run.attrs)) == ()


def test_requested_window_ms_is_recorded(tmp_path, monkeypatch) -> None:
    zarr_path = _two_row_v6_store(tmp_path, monkeypatch)
    eye_angle_analysis.run(_run_args(zarr_path, "--fps", "30", "--median-window-ms", "250"))
    run = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)[
        "analysis/eye_angle_runs/eye_v6_fps"
    ]
    assert run.attrs["angle_median_window_ms"] == 250.0
    assert run.attrs["angle_median_window_ms_source"] == "cli_override"
    assert run.attrs["angle_median_window_frames"] == 7  # 7.5 -> 7 (nearest odd)
    assert eye_angle_analysis.validate_eye_angle_persisted_contract_manifests(dict(run.attrs)) == ()


def test_v6_refuses_without_an_fps_authority(tmp_path, monkeypatch) -> None:
    zarr_path = _two_row_v6_store(tmp_path, monkeypatch)
    monkeypatch.setattr(eye_angle_analysis, "get_fps", lambda _root: None)
    with pytest.raises(ValueError, match="no fps authority"):
        eye_angle_analysis.run(_run_args(zarr_path))


def test_median_window_flag_is_v6_only(tmp_path, monkeypatch) -> None:
    zarr_path = _two_row_v6_store(tmp_path, monkeypatch)
    args = _run_args(zarr_path, "--fps", "30", "--median-window-ms", "150")
    args.eye_angle_method_version = "eye_angle_analysis.v5"
    with pytest.raises(ValueError, match="applies only to"):
        eye_angle_analysis.run(args)


@pytest.mark.parametrize("length", range(1, 20))
def test_short_series_match_her_filter_on_a_padded_copy(length) -> None:
    """Her filter raises for 2 <= n < window // 2 (a slicing bug); the wrapper
    pads with NaN, which changes no output: compare against a long series."""

    rng = np.random.default_rng(length)
    values = rng.normal(10.0, 2.0, length).astype(np.float32)
    padded = np.concatenate([np.full(40, np.nan), values, np.full(40, np.nan)])
    reference = median_filter_signal(padded, window=15, min_finite=8)[40 : 40 + length]
    out = emf.median_filter_channel("left_deg", values, window=15, min_finite=8)
    np.testing.assert_array_equal(out, reference.astype(np.float32))
