from __future__ import annotations

import dataclasses
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from fisheye.analysis import eye_angle_kernel

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN_PATH = Path(__file__).with_name("eye_angle_kernel_golden.npz")
KEYPOINT_INDICES = {"swim_bladder": 0, "eye_left": 1, "eye_right": 2}
MOVED_NAMES = (
    "REASON_NONE",
    "REASON_DETECTION_FAILURE",
    "REASON_HEADING_INVALID",
    "REASON_LEFT_ELLIPSE_INVALID",
    "REASON_RIGHT_ELLIPSE_INVALID",
    "REASON_MULTI_DETECTION",
    "REASON_NO_DETECTION",
    "REASON_CODE_MAP",
    "ELLIPSE_CIRCULARITY_THRESHOLD",
    "ANGLE_SMOOTHING_WINDOW",
    "MAJOR_AXIS_MARGINAL_DOT_THRESHOLD",
    "EyeAngleResults",
    "_to_half_turn",
    "_signed_angle_from_body_axes",
    "_wrap_signed_degrees",
    "_rotate_body_frame_90",
    "_undirected_axis_separation_deg",
    "_resolve_smoothing_window",
    "_smooth_signal",
    "_compute_delta",
    "_process_chunk",
    "_project_detection_arrays_to_frames",
    "_project_detection_bool_to_frames",
)
STUB_HEAVY_MODULES = """
import sys
from unittest import mock

for name in ("dask", "dask.distributed", "rich", "rich.console", "h5py"):
    stub = mock.MagicMock()
    stub.__spec__ = None
    sys.modules[name] = stub
sys.modules["dask"].delayed = lambda function: function
"""


def _run_python(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT / "src"), "PATH": ""},
        check=False,
    )


def test_kernel_imports_without_heavy_dependencies() -> None:
    """The kernel imports with dask, rich and h5py blocked."""
    result = _run_python(
        """
        import importlib.abc, sys

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in {"dask", "rich", "h5py"}:
                    raise ImportError("blocked: " + name)

        sys.meta_path.insert(0, Blocker())
        import fisheye.analysis.eye_angle_kernel
        assert not {"dask", "rich", "h5py"} & set(sys.modules)
        """
    )
    assert result.returncode == 0, result.stderr


def test_writer_module_reexports_kernel_objects() -> None:
    """Each moved name in eye_angle_analysis is the same object as in eye_angle_kernel."""
    result = _run_python(
        STUB_HEAVY_MODULES
        + f"""
from fisheye.analysis import eye_angle_analysis as writer, eye_angle_kernel as kernel

not_identical = [n for n in {MOVED_NAMES!r} if getattr(writer, n) is not getattr(kernel, n)]
assert not not_identical, not_identical
"""
    )
    assert result.returncode == 0, result.stderr


def _assert_same(actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    assert actual.dtype == expected.dtype, label
    assert actual.shape == expected.shape, label
    if actual.dtype.kind == "f":
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=True, err_msg=label)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=label)


@pytest.fixture(scope="module")
def golden() -> dict[str, np.ndarray]:
    with np.load(GOLDEN_PATH) as archive:
        return {name: archive[name] for name in archive.files}


def test_process_chunk_matches_golden_outputs(golden: dict[str, np.ndarray]) -> None:
    """135 rows cover circularity ratios around 0.95, half-plane flips near +/-90 degrees, marginal
    major axes, angle wraps at +/-180, NaN and infinite inputs, coincident keypoints, failed
    detections and failed ellipses; every output field is compared."""
    result = eye_angle_kernel._process_chunk(
        golden["in_ellipse_params"],
        golden["in_ellipse_success"],
        golden["in_keypoints"],
        golden["in_detection_success"],
        keypoint_indices=KEYPOINT_INDICES,
    )
    fields = dataclasses.fields(eye_angle_kernel.EyeAngleResults)
    assert {f"out_{field.name}" for field in fields} == {k for k in golden if k.startswith("out_")}
    for field in fields:
        _assert_same(getattr(result, field.name), golden[f"out_{field.name}"], field.name)


def test_angle_helpers_match_golden_outputs(golden: dict[str, np.ndarray]) -> None:
    kernel = eye_angle_kernel
    angles = golden["h_angles"]
    signal = golden["h_sig"]
    _assert_same(kernel._wrap_signed_degrees(angles), golden["h_wrap"], "wrap_signed_degrees")
    _assert_same(kernel._to_half_turn(np.deg2rad(angles)), golden["h_half_turn"], "to_half_turn")
    _assert_same(
        kernel._undirected_axis_separation_deg(golden["h_left"], golden["h_right"]),
        golden["h_separation"],
        "undirected_axis_separation_deg",
    )
    for window in (2, 3, 5, 7):
        _assert_same(kernel._smooth_signal(signal, window), golden[f"h_smooth_{window}"], f"smooth_{window}")
    _assert_same(kernel._compute_delta(signal), golden["h_delta"], "compute_delta")
    windows = [kernel._resolve_smoothing_window(n, w) for n in (0, 1, 2, 3, 4, 10) for w in (1, 2, 3, 4, 7)]
    _assert_same(np.array(windows), golden["h_windows"], "resolve_smoothing_window")


def test_frame_projection_counts_duplicate_and_missing_frames() -> None:
    frame_indices = np.array([0, 2, 2, 4, 7, -1])
    values = np.arange(6, dtype=np.float32)
    arrays, valid, reason = eye_angle_kernel._project_detection_arrays_to_frames(
        frame_indices,
        num_frames=5,
        valid_frame=np.ones(6, dtype=bool),
        reason_codes=np.zeros(6, dtype=np.uint16),
        arrays={"a": values},
    )
    np.testing.assert_array_equal(arrays["a"], [0, np.nan, np.nan, np.nan, 3])
    assert valid.tolist() == [True, False, False, False, True]
    no_detection = int(eye_angle_kernel.REASON_NO_DETECTION)
    multi = int(eye_angle_kernel.REASON_MULTI_DETECTION)
    assert reason.tolist() == [0, no_detection, multi, no_detection, 0]
    projected = eye_angle_kernel._project_detection_bool_to_frames(
        frame_indices, num_frames=5, values=np.ones(6, dtype=bool)
    )
    assert projected.tolist() == [True, False, False, False, True]
