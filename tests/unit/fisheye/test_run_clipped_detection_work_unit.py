from __future__ import annotations

import json
from pathlib import Path

from fisheye.utils import run_clipped_detection_work_unit as worker


def test_detection_scratch_is_unique_per_lsf_array_element(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("USER", "palette_array_fixture_user")
    monkeypatch.setenv("LSB_JOBID", "123")
    monkeypatch.setenv("LSB_JOBINDEX", "7")
    monkeypatch.setattr(worker.tempfile, "gettempdir", lambda: str(tmp_path))

    assert worker._scratch_root() == (  # noqa: SLF001
        tmp_path
        / "palette_array_fixture_user"
        / "123_7"
        / "palette_clipped_detection"
    )


def test_work_unit_builds_imports_and_validates(monkeypatch, tmp_path: Path) -> None:
    calls: dict[str, object] = {}
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(worker, "_scratch_root", lambda: scratch)

    def fake_build(**kwargs):
        calls["build"] = kwargs
        Path(kwargs["tarball_output"]).parent.mkdir(parents=True, exist_ok=True)
        Path(kwargs["tarball_output"]).write_bytes(b"tar")
        return {"status": "ok", "run_name": kwargs["run_name"]}

    def fake_import(**kwargs):
        calls["import"] = kwargs
        return {"status": "ok", "applied": True}

    def fake_validate(**kwargs):
        calls["validate"] = kwargs
        return {"status": "ok"}

    monkeypatch.setattr(worker, "build_detection_artifact", fake_build)
    monkeypatch.setattr(worker, "apply_import", fake_import)
    monkeypatch.setattr(worker, "validate_imported_run_group", fake_validate)
    report_path = tmp_path / "reports" / "clip.json"
    report = worker.run_work_unit(
        video_path=tmp_path / "clip.mp4",
        target_zarr=tmp_path / "analysis.zarr",
        target_group_path="clips/clip_000000/cameras/2010093/detect_runs/detect_run",
        model_path=tmp_path / "model.pt",
        model_sha256="a" * 64,
        model_registry_set_id="detect_set",
        model_registry_run_id="detect_model_run",
        config_path=tmp_path / "config.yaml",
        workflow_id="campaign",
        recording_id="recording:z1",
        clip_id="clip_000000",
        clip_index=0,
        camera_serial="2010093",
        recording_frame_index=tmp_path / "recording_frame_index.parquet",
        run_name="detect_run",
        report_path=report_path,
    )

    assert report["status"] == "ok"
    assert report["model"]["registry_run_id"] == "detect_model_run"
    assert calls["build"]["model_sha256"] == "a" * 64
    assert calls["build"]["model_registry_set_id"] == "detect_set"
    assert calls["build"]["recording_frame_index"] == tmp_path / "recording_frame_index.parquet"
    assert calls["import"]["use_intended_target"] is True
    assert calls["validate"]["target_group_path"].endswith("/detect_run")
    assert calls["validate"]["validate_source_tarball"] is True
    assert report["mode"] == "build_import"
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "ok"


def test_work_unit_revalidates_existing_without_build_or_import(monkeypatch, tmp_path: Path) -> None:
    calls: dict[str, object] = {}

    def forbidden(*_args, **_kwargs):
        raise AssertionError("reuse mode must not build, import, or allocate scratch")

    def fake_validate(**kwargs):
        calls["validate"] = kwargs
        return {"status": "ok", "receipt_path": "/archive/.imports/run.json"}

    monkeypatch.setattr(worker, "_scratch_root", forbidden)
    monkeypatch.setattr(worker, "build_detection_artifact", forbidden)
    monkeypatch.setattr(worker, "apply_import", forbidden)
    monkeypatch.setattr(worker, "validate_imported_run_group", fake_validate)
    report_path = tmp_path / "reports" / "clip.json"
    report = worker.run_work_unit(
        video_path=tmp_path / "clip.mp4",
        target_zarr=tmp_path / "analysis.zarr",
        target_group_path="clips/clip_000000/cameras/2010093/detect_runs/detect_run",
        model_path=tmp_path / "model.pt",
        model_sha256="a" * 64,
        model_registry_set_id="detect_set",
        model_registry_run_id="detect_model_run",
        config_path=tmp_path / "config.yaml",
        workflow_id="campaign",
        recording_id="recording:z1",
        clip_id="clip_000000",
        clip_index=0,
        camera_serial="2010093",
        recording_frame_index=tmp_path / "recording_frame_index.parquet",
        run_name="detect_run",
        report_path=report_path,
        reuse_existing=True,
    )

    assert report["status"] == "ok"
    assert report["mode"] == "reuse_existing"
    assert report["artifact"] is None
    assert report["import"] == {"status": "existing", "applied": False}
    assert calls["validate"]["validate_source_tarball"] is False
    assert json.loads(report_path.read_text(encoding="utf-8"))["mode"] == "reuse_existing"


def test_work_unit_forwards_max_det_override(monkeypatch, tmp_path: Path) -> None:
    calls: dict[str, object] = {}
    monkeypatch.setattr(worker, "_scratch_root", lambda: tmp_path / "scratch")

    def fake_build(**kwargs):
        calls["build"] = kwargs
        Path(kwargs["tarball_output"]).parent.mkdir(parents=True, exist_ok=True)
        Path(kwargs["tarball_output"]).write_bytes(b"tar")
        return {"status": "ok"}

    monkeypatch.setattr(worker, "build_detection_artifact", fake_build)
    monkeypatch.setattr(
        worker, "apply_import", lambda **_k: {"status": "ok", "applied": True}
    )
    monkeypatch.setattr(
        worker, "validate_imported_run_group", lambda **_k: {"status": "ok"}
    )
    common = dict(
        video_path=tmp_path / "clip.mp4",
        target_zarr=tmp_path / "analysis.zarr",
        target_group_path="clips/clip_000000/cameras/2010093/detect_runs/detect_run",
        model_path=tmp_path / "model.pt",
        model_sha256="a" * 64,
        model_registry_set_id="detect_set",
        model_registry_run_id="detect_model_run",
        config_path=tmp_path / "config.yaml",
        workflow_id="campaign",
        recording_id="recording:z1",
        clip_id="clip_000000",
        clip_index=0,
        camera_serial="2010093",
        recording_frame_index=tmp_path / "recording_frame_index.parquet",
        run_name="detect_run",
    )
    default = worker.run_work_unit(report_path=tmp_path / "a.json", **common)
    assert calls["build"]["max_det"] is None
    assert "detection_overrides" not in default

    report = worker.run_work_unit(
        report_path=tmp_path / "b.json", max_det=5, **common
    )
    assert calls["build"]["max_det"] == 5
    assert report["detection_overrides"] == {"max_det": 5}
    args = worker._parser().parse_args(  # noqa: SLF001
        [
            "--video", "v", "--target-zarr", "z", "--target-group-path", "g",
            "--model", "m", "--model-sha256", "s", "--model-registry-set-id", "x",
            "--model-registry-run-id", "y", "--config", "c", "--workflow-id", "w",
            "--recording-id", "r", "--clip-id", "c0", "--clip-index", "0",
            "--camera-serial", "1", "--run-name", "n", "--report", "p",
            "--max-det", "4",
        ]
    )
    assert args.max_det == 4
