"""A detector model resolved once on the workstation, then used without a registry."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
import zarr

from fisheye.registry.db import Registry
from fisheye.utils import predict_training_detections as prediction
from fisheye.utils import resolve_detection_model_spec as resolve_cli
from fisheye.utils import run_sampled_training_detection_canary as canary


def _registry(tmp_path: Path) -> tuple[Path, Path]:
    model = tmp_path / "models" / "best.pt"
    model.parent.mkdir()
    model.write_text("fake model weights", encoding="utf-8")
    path = tmp_path / "registry.sqlite"
    registry = Registry(path)
    try:
        registry.record_training_run(
            run_id="detect_run",
            set_id="detect_set",
            task_type="detect",
            config_path=None,
            manifest_path=None,
            model_path=model,
            metrics_path=None,
            status="success",
            final_metrics={"imgsz_h": 640, "imgsz_w": 640},
        )
    finally:
        registry.close()
    return path, model


def _tree(path: Path) -> tuple[bytes, int]:
    return path.read_bytes(), path.stat().st_mtime_ns


def test_read_only_resolution_gives_the_same_model_and_leaves_the_registry_untouched(
    tmp_path: Path, monkeypatch
) -> None:
    registry, _model = _registry(tmp_path)
    arguments = dict(model_run_id="detect_run", model_path=None, set_id=None, artifact_kind="training")
    through_registry = prediction.resolve_model_input_spec(registry, **arguments)
    before = _tree(registry)

    # Read-only resolution must never construct Registry (which can migrate).
    def forbidden(*_args, **_kwargs):
        raise AssertionError("read-only resolution constructed Registry")

    monkeypatch.setattr(prediction, "Registry", forbidden)
    read_only = prediction.resolve_model_input_spec(registry, read_only=True, **arguments)

    assert read_only == through_registry
    assert _tree(registry) == before
    assert sorted(path.name for path in tmp_path.glob("registry.sqlite*")) == ["registry.sqlite"]
    with pytest.raises(FileNotFoundError, match="Registry does not exist"):
        prediction.resolve_model_input_spec(tmp_path / "absent.sqlite", read_only=True, **arguments)


def test_the_resolve_command_writes_a_spec_a_job_can_read_without_a_registry(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    registry, model = _registry(tmp_path)
    output = tmp_path / "campaign" / "detector.model_spec.json"
    output.parent.mkdir()

    assert resolve_cli.main(
        ["--registry", str(registry), "--model-run-id", "detect_run", "--output", str(output)]
    ) == 0

    document = json.loads(output.read_text())
    assert document["schema_id"] == "palette.training_detection_model_spec"
    assert document["model"]["run_id"] == "detect_run"
    assert document["model"]["set_id"] == "detect_set"
    assert document["artifact_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert json.loads(capsys.readouterr().out)["artifact_sha256"] == document["artifact_sha256"]

    # Reading it back opens no registry at all.
    registry.unlink()
    monkeypatch.setattr(prediction, "Registry", None)
    spec = prediction.read_model_spec_document(output)
    assert (spec.run_id, spec.img_h, spec.img_w) == ("detect_run", 640, 640)
    assert spec.artifact_path == str(model)

    # An existing spec is never replaced.
    with pytest.raises(FileExistsError, match="already exists"):
        resolve_cli.main(["--registry", str(tmp_path / "x"), "--model-run-id", "detect_run",
                          "--output", str(output)])


def _spec_file(tmp_path: Path) -> tuple[Path, Path, dict]:
    registry, model = _registry(tmp_path)
    spec = prediction.resolve_model_input_spec(
        registry, model_run_id="detect_run", model_path=None, set_id=None,
        artifact_kind="training", read_only=True,
    )
    document = prediction.model_spec_document(spec)
    path = tmp_path / "detector.model_spec.json"
    path.write_text(json.dumps(document))
    return path, model, document


def test_a_spec_whose_artifact_changed_is_refused(tmp_path: Path) -> None:
    path, model, _document = _spec_file(tmp_path)
    model.write_text("other model weights", encoding="utf-8")  # same length
    with pytest.raises(ValueError, match="not the file the spec was resolved for"):
        prediction.read_model_spec_document(path)
    model.unlink()
    with pytest.raises(FileNotFoundError, match="Model artifact does not exist"):
        prediction.read_model_spec_document(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(schema_version=2), "must declare"),
        (lambda d: d.update(note="x"), "exactly the fields"),
        (lambda d: d["model"].pop("img_h"), "exactly the resolved model fields"),
        (lambda d: d["model"].update(task_type="pose"), "usable detect model"),
        (lambda d: d["model"].update(img_w=None), "usable detect model"),
    ],
)
def test_a_malformed_spec_is_refused(tmp_path: Path, change, message: str) -> None:
    path, _model, document = _spec_file(tmp_path)
    change(document)
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=message):
        prediction.read_model_spec_document(path)


def _canary_kwargs(tmp_path: Path, **overrides) -> dict:
    archive = tmp_path / "training.zarr"
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    root = zarr.open_group(str(archive), mode="w", zarr_format=3)
    artifact = root.create_group("detection_artifact_runs").create_group("artifact-v1")
    artifact.attrs["model_registry_run_id"] = "detect_run"
    kwargs = dict(
        archive=archive, scratch_root=scratch, registry_path=None, model_run_id=None,
        model_path=None, model_set_id=None, artifact_kind="training",
        artifact_run_id="artifact-v1", detect_run_id="detect-v1", batch_size=8, conf=0.4,
        iou=0.45, max_det=20, cpu=False, copy_backend="python", reuse_existing_artifact=True,
    )
    kwargs.update(overrides)
    return kwargs


def test_the_canary_runs_from_a_spec_without_resolving_anything(tmp_path: Path, monkeypatch) -> None:
    path, _model, _document = _spec_file(tmp_path)
    spec = prediction.read_model_spec_document(path)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the canary resolved a model although it was given one")

    monkeypatch.setattr(canary, "resolve_model_input_spec", forbidden)
    monkeypatch.setattr(
        canary,
        "build_and_publish_sampled_training_detection",
        lambda **kwargs: {"status": "complete", "run_id": kwargs["run_id"]},
    )

    result = canary.run_sampled_training_detection_canary(
        **_canary_kwargs(tmp_path, model_spec=spec)
    )

    assert result["registry"] is None
    assert result["model_resolution"] == "model_spec"
    assert result["model"] == dataclasses.asdict(spec)
    assert result["detection_publication"]["run_id"] == "detect-v1"


def test_the_canary_needs_exactly_one_way_to_know_its_model(tmp_path: Path) -> None:
    path, _model, _document = _spec_file(tmp_path)
    spec = prediction.read_model_spec_document(path)
    with pytest.raises(ValueError, match="either a registry to resolve the model from or a model spec"):
        canary.run_sampled_training_detection_canary(**_canary_kwargs(tmp_path))
    with pytest.raises(ValueError, match="either a registry to resolve the model from or a model spec"):
        canary.run_sampled_training_detection_canary(
            **_canary_kwargs(tmp_path, model_spec=spec, registry_path=tmp_path / "registry.sqlite")
        )


def test_the_canary_command_refuses_a_spec_together_with_registry_arguments(tmp_path: Path) -> None:
    path, _model, _document = _spec_file(tmp_path)
    kwargs = _canary_kwargs(tmp_path)
    base = [str(kwargs["archive"]), "--scratch-root", str(kwargs["scratch_root"]),
            "--artifact-run-id", "artifact-v1", "--detect-run-id", "detect-v1",
            "--model-spec", str(path)]
    with pytest.raises(SystemExit, match="already names the model"):
        canary.main([*base, "--model-run-id", "detect_run"])
    with pytest.raises(SystemExit, match="already names the model"):
        canary.main([*base, "--registry", str(tmp_path / "registry.sqlite")])
