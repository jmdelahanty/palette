"""The TailCycleNet terminal job, run end to end with stand-in external programs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat
import sys

import numpy as np
import pytest
import zarr

from fisheye.shared.pose_schema import schema_from_package
from fisheye.shared.tailcyclenet_terminal_adapter import (
    TAILCYCLENET_PREPROCESSING_PROFILE_ID,
    limited_to_full_stretch_lut,
    pose_schema_labels_and_edges,
)
from fisheye.shared.zarr.keypoint_manifest import keypoint_preprocessing_from_manifest
from fisheye.utils import finalize_whole_recording_keypoint_v2 as finalizer
from fisheye.utils import run_whole_recording_tailcyclenet_terminal as mod


N, H, W = 24, 8, 8
SCHEMA = "head_tail11_fins_v2"
LABELS = pose_schema_labels_and_edges(schema_from_package(SCHEMA))[0]
DATASET = "zebrafish-19pt-head-tail11-fins"

_FAKE_FFMPEG = """#!{python}
import sys
args = sys.argv[1:]
size = args[args.index("-s") + 1]
data = sys.stdin.buffer.read()
{corrupt}
open(args[-1], "wb").write(data)
open(args[-1] + ".shape", "w").write(size)
"""

_FAKE_PYTHON = """#!{python}
import sys
import numpy as np
args = sys.argv[1:]
assert args[0] == "-I"
video, output, wanted = args[2], args[3], [int(v) for v in args[4:]]
width, height = (int(v) for v in open(video + ".shape").read().split("x"))
frames = np.frombuffer(open(video, "rb").read(), np.uint8).reshape(-1, height, width)
np.savez(output, frames=np.asarray([len(frames)]), indices=np.asarray(wanted), planes=frames[wanted])
"""

# The stand-in model reports, for frame i and label j, x = 1 + mean(frame i) / 64
# and y = 1 + j / 8, so the test can tell that mapped pixels arrived in row order.
_FAKE_TCN = """#!{python}
import sys
from pathlib import Path
import numpy as np
import pandas as pd
args = sys.argv[1:]
assert args[0] == "infer"
value = lambda flag: args[args.index(flag) + 1]
if {fail}:
    raise SystemExit(3)
video, out = value("--videos"), Path(value("--out"))
width, height = (int(v) for v in open(video + ".shape").read().split("x"))
frames = np.frombuffer(open(video, "rb").read(), np.uint8).reshape(-1, height, width)
boxes = np.load(value("--boxes"))
key = value("--session-id") + "/" + Path(video).stem
assert boxes[key].shape == (1, len(frames), 2, 2)
labels = {labels!r}
n, k = len(frames), len(labels)
out.mkdir(parents=True)
quoted = ", ".join('"' + name + '"' for name in labels)
(out / "session.toml").write_text(
    'mode = "2d"\\nunits = "px"\\nnames = [' + quoted + ']\\nprediction_session = true\\ncomplete = true\\n'
)
group = Path(video).stem
pd.DataFrame({{"group_id": [group], "n_frames": np.asarray([n], np.int32), "fps": np.asarray([100.0], np.float32),
              "source_video": [video], "source_frame_start": np.asarray([0], np.int32),
              "source_frame_step": np.asarray([1], np.int32), "notes": [""]}}).to_parquet(out / "groups.pq")
frame = np.repeat(np.arange(n, dtype=np.int32), k)
part = np.tile(np.arange(k), n)
means = frames.reshape(n, -1).mean(1)
pd.DataFrame({{"group_id": group, "frame": frame, "animal_id": "det00", "camera": "cam0",
              "bodypart": [labels[j] for j in part],
              "x": (1.0 + means[frame] / 64.0).astype(np.float32),
              "y": (1.0 + part / 8.0).astype(np.float32),
              "visibility_probability": np.full(n * k, 0.75, np.float32)}}).to_parquet(out / "points2d.pq")
pd.DataFrame({{"group_id": group, "window_start": np.asarray([0], np.int32),
              "window_stop": np.asarray([n], np.int32), "outcome": ["ok"]}}).to_parquet(out / "windows.pq")
"""


def _executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _environment(root: Path, *, fail: bool = False, corrupt: bool = False) -> Path:
    env = root / "tcn_env"
    env.mkdir(parents=True)
    (env / "IDENTITY.json").write_text(
        json.dumps(
            {
                "schema": "tailcyclenet.env_identity.v1",
                "repo": "https://example.invalid/tailcyclenet",
                "commit": "0" * 40,
                "version": "v0.0.0",
                "pixi_lock_sha256": "1" * 64,
                "path": str(env.resolve()),
            }
        ),
        encoding="utf-8",
    )
    bindir = env / ".pixi" / "envs" / "default" / "bin"
    _executable(
        bindir / "ffmpeg",
        _FAKE_FFMPEG.format(
            python=sys.executable,
            corrupt="data = bytes([data[0] ^ 1]) + data[1:]" if corrupt else "",
        ),
    )
    _executable(bindir / "python", _FAKE_PYTHON.format(python=sys.executable))
    _executable(
        env / "tcn",
        _FAKE_TCN.format(python=sys.executable, labels=LABELS, fail=repr(bool(fail))),
    )
    return env


def _fixture(tmp_path: Path, *, height: int = H, width: int = W) -> dict:
    analysis = tmp_path / "recording_analysis.zarr"
    root = zarr.open_group(str(analysis), mode="w", zarr_format=3)
    root.attrs.update({"recording_id": "recording-a", "width": 4512, "height": 4512})
    crop = root.create_group("crop_runs").create_group("crop_v2")
    arrays = {
        "instance_key": np.arange(500, 500 + N, dtype=np.uint64),
        "frame_indices": np.arange(3, 3 + N, dtype=np.int64),
        "source_acquisition_frame_index": np.arange(3, 3 + N, dtype=np.int64),
        "roi_coordinates_full": np.stack(
            [np.arange(N, dtype=np.int32) + 1000, np.full(N, 2000, np.int32)], axis=1
        ),
        "roi_sizes_full": np.tile(np.asarray([[width, height]], np.int32), (N, 1)),
    }
    for name, values in arrays.items():
        crop.create_array(name, shape=values.shape, dtype=values.dtype)[...] = values
    pixels = np.random.default_rng(7).integers(0, 256, (N, height, width), dtype=np.uint8)
    payload = tmp_path / "cache" / "flat_roi_cache.bin"
    payload.parent.mkdir()
    payload.write_bytes(pixels.tobytes())
    manifest = payload.with_suffix(".json")
    manifest.write_text(
        json.dumps(
            {
                "schema": "palette_roi_cache_flat_bin_v1",
                "layout": "flat_bin_v1",
                "cache_complete": True,
                "array": {
                    "bin_path": payload.name,
                    "shape": [N, height, width],
                    "dtype": "uint8",
                    "order": "C",
                    "sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
                },
                "source": {"archive_path": str(analysis), "crop_run_name": "crop_v2"},
                "builder": {"pixel_contract": {"name": "orange_mono_pynvvc_luma_uint8_v1"}},
            }
        ),
        encoding="utf-8",
    )
    model = tmp_path / "model" / "pose_packaged.pth"
    model.parent.mkdir()
    model.write_bytes(b"packaged tailcyclenet checkpoint")
    return {
        "analysis": analysis,
        "manifest": manifest,
        "pixels": pixels,
        "crop": arrays,
        "model": model,
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }


def _run(tmp_path: Path, fixture: dict, env: Path, **overrides):
    arguments = dict(
        recording_id="recording-a",
        recording_dir=tmp_path,
        analysis_zarr=fixture["analysis"],
        crop_run="crop_v2",
        cache_manifest=fixture["manifest"],
        roi_provider_record_sha256=None,
        tailcyclenet_env=env,
        tailcyclenet_dataset_name=DATASET,
        expected_model_path=fixture["model"],
        expected_model_sha256=fixture["model_sha256"],
        pose_schema=SCHEMA,
        terminal_run_id="keypoint_terminal_test",
        terminal_output=tmp_path / "out" / "terminal.zarr",
        scratch_root=tmp_path / "scratch",
        frame_check_count=5,
    )
    arguments.update(overrides)
    return mod.run_whole_recording_tailcyclenet_terminal(**arguments), arguments


def test_terminal_job_seals_an_artifact_the_finalizer_loads(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    receipt, arguments = _run(tmp_path, fixture, _environment(tmp_path))
    output = arguments["terminal_output"]
    payload = receipt["payload"]

    assert receipt["schema_version"] == 3 and payload["status"] == "complete"
    assert payload["row_count"] == N and payload["terminal_success_count"] == N
    assert payload["model"]["sha256"] == fixture["model_sha256"]
    assert payload["model"]["pose_model_schema_binding"]["pose_schema"]["keypoint_labels"] == LABELS
    preprocessing = keypoint_preprocessing_from_manifest(payload["preprocessing"])
    assert preprocessing.profile_id == TAILCYCLENET_PREPROCESSING_PROFILE_ID
    staged = preprocessing.document["model_input_pixels"]["staged_input"]
    assert staged["frames"] == N and staged["qp"] == 0
    assert staged["frame_check"]["result"] == "decoded_equals_mapped_cache_rows_exactly"
    assert payload["cache"]["staging_verification"]["copy"]["staged_sha256"] == (
        payload["cache"]["payload_sha256"]
    )

    # The unchanged finalizer accepts the receipt, the run state and every array hash.
    loaded_receipt, run, model = finalizer._load_terminal(
        output,
        expected_analysis_zarr=fixture["analysis"].resolve(),
        expected_crop_run="crop_v2",
    )
    assert loaded_receipt == json.loads((output / "terminal_receipt.json").read_text())
    assert model["method"] == "tailcyclenet"
    assert np.array_equal(run["instance_key"][:], fixture["crop"]["instance_key"])
    assert np.array_equal(run["frame_indices"][:], fixture["crop"]["frame_indices"])

    # The model saw the mapped pixels, row i as frame i.
    mapped = limited_to_full_stretch_lut()[fixture["pixels"]]
    expected_x = 1.0 + mapped.reshape(N, -1).mean(1) / 64.0
    assert np.allclose(run["keypoints_roi"][:, 0, 0], expected_x, atol=1e-5)
    assert np.allclose(
        run["keypoints_img"][:, 0, 0],
        expected_x + fixture["crop"]["roi_coordinates_full"][:, 0],
        atol=1e-4,
    )
    assert np.allclose(run["confidence"][:], 0.75)

    # Nothing was written into the analysis archive, and scratch is gone.
    root = zarr.open_group(str(fixture["analysis"]), mode="r", use_consolidated=False)
    assert sorted(root.group_keys()) == ["crop_runs"]
    assert not any((tmp_path / "scratch").iterdir())


def test_wrong_model_bytes_are_refused_before_any_work(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    with pytest.raises(ValueError, match="model bytes differ"):
        _run(tmp_path, fixture, _environment(tmp_path), expected_model_sha256="a" * 64)
    assert not (tmp_path / "out").exists()


def test_odd_crop_dimensions_are_refused(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, height=7, width=8)
    with pytest.raises(ValueError, match="even crop dimensions"):
        _run(tmp_path, fixture, _environment(tmp_path))


def test_staged_video_that_differs_from_mapped_rows_is_refused(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    with pytest.raises(RuntimeError, match="differs from the mapped cache row"):
        _run(tmp_path, fixture, _environment(tmp_path, corrupt=True))
    assert not (tmp_path / "out" / "terminal.zarr").exists()
    assert not any((tmp_path / "scratch").iterdir())


def test_failed_inference_publishes_nothing(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    with pytest.raises(RuntimeError, match="tcn infer failed"):
        _run(tmp_path, fixture, _environment(tmp_path, fail=True))
    assert not (tmp_path / "out" / "terminal.zarr").exists()
    assert not any((tmp_path / "scratch").iterdir())


def test_existing_terminal_output_is_never_overwritten(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    env = _environment(tmp_path)
    _run(tmp_path, fixture, env)
    with pytest.raises(FileExistsError):
        _run(tmp_path, fixture, env)


def test_cache_for_another_crop_run_is_refused(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    document = json.loads(fixture["manifest"].read_text())
    document["source"]["crop_run_name"] = "another_crop"
    fixture["manifest"].write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="crop run mismatch"):
        _run(tmp_path, fixture, _environment(tmp_path))
