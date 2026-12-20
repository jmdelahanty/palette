from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from fisheye.analysis import eye_angle_kernel

REPO_ROOT = Path(__file__).resolve().parents[3]
KERNEL_BASELINE_COMMIT = "16ff4433"
BASELINE_MODULE_PATH = "src/fisheye/analysis/eye_angle_analysis.py"
NAN = float("nan")
KEYPOINT_INDICES = {"swim_bladder": 0, "eye_left": 1, "eye_right": 2}


def _run_python(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *args],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT / "src"), "PATH": ""},
        check=False,
    )


def test_kernel_imports_without_heavy_dependencies() -> None:
    """Importing the kernel succeeds with only dask, rich and h5py made unimportable (zarr stays importable)."""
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


def _golden_inputs():
    keypoints = np.tile(np.array([[0, 0], [2, -1], [2, 1]], dtype=np.float32), (6, 1, 1))

    def eyes(left_angle, right_angle):
        return [[2, -1, 4, 1.5, left_angle], [2, 1, 4, 1.5, right_angle]]

    ellipse_params = np.array(
        [
            eyes(20, 160),
            eyes(100, 60),
            eyes(30, 150),
            [[2, -1, 4, 3.88, 30], [2, 1, 4, 3.88, 150]],
            [[2, -1, NAN, NAN, NAN], [2, 1, NAN, NAN, NAN]],
            eyes(10, 170),
        ],
        dtype=np.float32,
    )
    ellipse_success = np.ones((6, 2), dtype=bool)
    detection_success = np.array([True, True, False, True, True, True])
    return ellipse_params, ellipse_success, keypoints, detection_success


def test_kernel_golden_rows() -> None:
    """Rows: three valid, one failed detection, one 0.97 minor/major ratio, one NaN ellipse."""
    ellipse_params, ellipse_success, keypoints, detection_success = _golden_inputs()
    result = eye_angle_kernel._process_chunk(
        ellipse_params,
        ellipse_success,
        keypoints,
        detection_success,
        keypoint_indices=KEYPOINT_INDICES,
    )
    expected_left = [20.0, -80.0, NAN, NAN, NAN, 10.0]
    expected_right = [20.000003814697266, -60.0, NAN, NAN, NAN, 10.000006675720215]
    expected_vergence = [40.000003814697266, -140.0, NAN, NAN, NAN, 20.00000762939453]
    np.testing.assert_allclose(result.left_eye_angle_deg, expected_left, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(result.right_eye_angle_deg, expected_right, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(result.vergence_eye_angle_deg, expected_vergence, atol=1e-6, equal_nan=True)
    assert result.valid_frame.tolist() == [True, True, False, False, False, True]
    assert result.reason_codes.tolist() == [0, 0, 3, 12, 12, 0]


EQUIVALENCE_SCRIPT = """
import dataclasses, importlib.util, sys
from unittest import mock
import numpy as np

SOURCE_PATH, SEED = sys.argv[1], int(sys.argv[2])
for name in ("dask", "dask.distributed", "rich", "rich.console", "h5py"):
    stub = mock.MagicMock()
    stub.__spec__ = None
    sys.modules[name] = stub
sys.modules["dask"].delayed = lambda function: function
spec = importlib.util.spec_from_file_location("baseline_eye_angle_analysis", SOURCE_PATH)
baseline = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = baseline
spec.loader.exec_module(baseline)
from fisheye.analysis import eye_angle_kernel as kernel

def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()

def random_chunk(rng, rows):
    keypoints = rng.uniform(0, 384, size=(rows, 3, 2)).astype(np.float32)
    coincident = rng.random(rows) < 0.05
    keypoints[coincident, 1] = keypoints[coincident, 0]
    keypoints[coincident, 2] = keypoints[coincident, 0]
    keypoints[rng.random((rows, 3)) < 0.03] = np.nan
    keypoints[rng.random((rows, 3)) < 0.01] = np.inf
    major = rng.uniform(0.5, 12, size=(rows, 2))
    ratio = rng.choice([0.2, 0.5, 0.9, 0.949999, 0.95, 0.96, 0.97, 1.0], size=(rows, 2))
    params = np.stack(
        [
            rng.uniform(0, 384, (rows, 2)),
            rng.uniform(0, 384, (rows, 2)),
            major,
            major * ratio,
            rng.uniform(-360, 720, (rows, 2)),
        ],
        axis=-1,
    ).astype(np.float32)
    params[rng.random((rows, 2, 5)) < 0.03] = np.nan
    params[rng.random((rows, 2)) < 0.03] = 0.0
    params[rng.random((rows, 2)) < 0.02, 3] = 0.0
    success = rng.random((rows, 2)) < 0.9
    detected = rng.random(rows) < 0.9
    return params, success, keypoints, detected

rng = np.random.default_rng(SEED)
mismatches = []
compared = 0
for trial in range(40):
    rows = int(rng.integers(1, 400))
    params, success, keypoints, detected = random_chunk(rng, rows)
    args = (params.copy(), success.copy(), keypoints.copy(), detected.copy())
    old = baseline._process_chunk(*args, keypoint_indices={"swim_bladder": 0, "eye_left": 1, "eye_right": 2})
    new = kernel._process_chunk(
        params.copy(), success.copy(), keypoints.copy(), detected.copy(),
        keypoint_indices={"swim_bladder": 0, "eye_left": 1, "eye_right": 2},
    )
    for field in dataclasses.fields(kernel.EyeAngleResults):
        compared += 1
        if not same(getattr(old, field.name), getattr(new, field.name)):
            mismatches.append((trial, field.name))
    assert [f.name for f in dataclasses.fields(baseline.EyeAngleResults)] == [f.name for f in dataclasses.fields(kernel.EyeAngleResults)]

    angles = rng.uniform(-400, 400, size=(rows, 2)).astype(np.float32)
    angles[rng.random((rows, 2)) < 0.1] = np.nan
    left, right = angles[:, 0], angles[:, 1]
    vectors = rng.normal(size=(rows, 2))
    forward = rng.normal(size=(rows, 2))
    left_axis = rng.normal(size=(rows, 2))
    helper_pairs = [
        (baseline._to_half_turn(left), kernel._to_half_turn(left)),
        (baseline._signed_angle_from_body_axes(vectors, forward, left_axis), kernel._signed_angle_from_body_axes(vectors, forward, left_axis)),
        (baseline._wrap_signed_degrees(left), kernel._wrap_signed_degrees(left)),
        (baseline._rotate_body_frame_90(vectors, forward, left_axis, direction=1), kernel._rotate_body_frame_90(vectors, forward, left_axis, direction=1)),
        (baseline._rotate_body_frame_90(vectors, forward, left_axis, direction=-1), kernel._rotate_body_frame_90(vectors, forward, left_axis, direction=-1)),
        (baseline._undirected_axis_separation_deg(left, right), kernel._undirected_axis_separation_deg(left, right)),
        (baseline._smooth_signal(left, 7), kernel._smooth_signal(left, 7)),
        (baseline._smooth_signal(left, 2), kernel._smooth_signal(left, 2)),
        (baseline._compute_delta(left), kernel._compute_delta(left)),
        (baseline._resolve_smoothing_window(rows, 7), kernel._resolve_smoothing_window(rows, 7)),
    ]
    for index, (old_value, new_value) in enumerate(helper_pairs):
        compared += 1
        if not same(old_value, new_value):
            mismatches.append((trial, "helper_%d" % index))

    num_frames = int(rng.integers(0, 300))
    frame_indices = rng.integers(-5, num_frames + 5, size=rows).astype(np.int64)
    arrays = {"a": left.copy(), "b": right.copy()}
    old_proj = baseline._project_detection_arrays_to_frames(
        frame_indices, num_frames=num_frames, valid_frame=old.valid_frame, reason_codes=old.reason_codes, arrays=arrays)
    new_proj = kernel._project_detection_arrays_to_frames(
        frame_indices, num_frames=num_frames, valid_frame=new.valid_frame, reason_codes=new.reason_codes, arrays=arrays)
    for key in ("a", "b"):
        compared += 1
        if not same(old_proj[0][key], new_proj[0][key]):
            mismatches.append((trial, "project_" + key))
    for index in (1, 2):
        compared += 1
        if not same(old_proj[index], new_proj[index]):
            mismatches.append((trial, "project_%d" % index))
    compared += 1
    if not same(
        baseline._project_detection_bool_to_frames(frame_indices, num_frames=num_frames, values=detected),
        kernel._project_detection_bool_to_frames(frame_indices, num_frames=num_frames, values=detected),
    ):
        mismatches.append((trial, "project_bool"))

for name in ("REASON_NONE", "REASON_DETECTION_FAILURE", "REASON_HEADING_INVALID", "REASON_LEFT_ELLIPSE_INVALID",
             "REASON_RIGHT_ELLIPSE_INVALID", "REASON_MULTI_DETECTION", "REASON_NO_DETECTION", "REASON_CODE_MAP",
             "ELLIPSE_CIRCULARITY_THRESHOLD", "ANGLE_SMOOTHING_WINDOW", "MAJOR_AXIS_MARGINAL_DOT_THRESHOLD"):
    compared += 1
    if repr(getattr(baseline, name)) != repr(getattr(kernel, name)):
        mismatches.append((-1, name))

print("compared", compared, "mismatches", mismatches)
assert not mismatches
assert compared > 1000
"""


def _baseline_source_path(tmp_path: Path) -> Path:
    shown = subprocess.run(
        ["git", "show", f"{KERNEL_BASELINE_COMMIT}:{BASELINE_MODULE_PATH}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if shown.returncode != 0:
        pytest.skip(f"baseline commit {KERNEL_BASELINE_COMMIT} is not available: {shown.stderr.strip()}")
    path = tmp_path / "baseline_eye_angle_analysis.py"
    path.write_text(shown.stdout)
    return path


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_kernel_matches_baseline_bit_for_bit(tmp_path: Path, seed: int) -> None:
    """Moved arithmetic returns byte-identical arrays to the pre-extraction module on random inputs with NaN, inf and degenerate rows.

    Skipped when commit 16ff4433 is not reachable in the local git history.
    """
    baseline_path = _baseline_source_path(tmp_path)
    result = _run_python(EQUIVALENCE_SCRIPT, str(baseline_path), str(seed))
    assert result.returncode == 0, result.stdout + result.stderr


IDENTITY_SCRIPT = """
import sys
from unittest import mock

for name in ("dask", "dask.distributed", "rich", "rich.console", "h5py"):
    stub = mock.MagicMock()
    stub.__spec__ = None
    sys.modules[name] = stub
sys.modules["dask"].delayed = lambda function: function
from fisheye.analysis import eye_angle_analysis as writer, eye_angle_kernel as kernel

names = (
    "REASON_NONE", "REASON_DETECTION_FAILURE", "REASON_HEADING_INVALID", "REASON_LEFT_ELLIPSE_INVALID",
    "REASON_RIGHT_ELLIPSE_INVALID", "REASON_MULTI_DETECTION", "REASON_NO_DETECTION", "REASON_CODE_MAP",
    "ELLIPSE_CIRCULARITY_THRESHOLD", "ANGLE_SMOOTHING_WINDOW", "MAJOR_AXIS_MARGINAL_DOT_THRESHOLD",
    "EyeAngleResults", "_to_half_turn", "_signed_angle_from_body_axes", "_wrap_signed_degrees",
    "_rotate_body_frame_90", "_undirected_axis_separation_deg", "_resolve_smoothing_window", "_smooth_signal",
    "_compute_delta", "_process_chunk", "_project_detection_arrays_to_frames", "_project_detection_bool_to_frames",
)
not_identical = [name for name in names if getattr(writer, name) is not getattr(kernel, name)]
assert not not_identical, not_identical
"""


def test_writer_module_reexports_kernel_objects() -> None:
    result = _run_python(IDENTITY_SCRIPT)
    assert result.returncode == 0, result.stderr

