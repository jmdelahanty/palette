from __future__ import annotations

import json
from pathlib import Path

import fisheye.shared.run_provenance as run_provenance_module
from fisheye.shared.run_provenance import append_input_artifacts
from fisheye.shared.run_provenance import build_run_provenance
from fisheye.shared.run_provenance import build_run_provenance_from_stage_record
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.run_provenance import scheduler_context
from fisheye.shared.run_provenance import sha256_payload
from fisheye.shared.run_provenance import validate_run_provenance
from fisheye.shared.system_metadata import get_git_info


def _valid_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "git_sha": "a" * 40,
        "config_hash": "b" * 64,
        "params": {},
        "input_run_ids": {},
        "command": "",
        "fisheye_version": None,
    }
    payload.update(overrides)
    return payload


def test_run_provenance_validator_requires_only_git_sha_and_config_hash_values() -> None:
    result = validate_run_provenance(_valid_payload(command="", fisheye_version=None))

    assert result.valid is True
    assert result.errors == ()


def test_run_provenance_validator_does_not_require_input_artifacts() -> None:
    result = validate_run_provenance(_valid_payload())

    assert result.valid is True
    assert result.errors == ()


def test_run_provenance_validator_rejects_missing_value_required_fields() -> None:
    result = validate_run_provenance(_valid_payload(git_sha="", config_hash=None))

    assert result.valid is False
    assert result.missing_value_required == ("git_sha", "config_hash")
    assert "missing value-required fields" in result.errors[0]


def test_run_provenance_validator_rejects_missing_structural_keys() -> None:
    payload = {
        "git_sha": "a" * 40,
        "config_hash": "b" * 64,
    }

    result = validate_run_provenance(payload)

    assert result.valid is False
    assert result.missing_structural == (
        "params",
        "input_run_ids",
        "command",
        "fisheye_version",
    )


def test_build_run_provenance_hashes_normalized_params_without_system_context() -> None:
    left = build_run_provenance(
        command="unit",
        params={"path": Path("/tmp/a"), "a": 1},
        input_run_ids={"detect": "detect_001"},
        include_system_context=False,
    )
    right = build_run_provenance(
        command="unit",
        params={"a": 1, "path": Path("/tmp/a")},
        input_run_ids={"detect": "detect_001"},
        include_system_context=False,
    )

    assert left["config_hash"] == right["config_hash"]
    assert left["config_hash"] == sha256_payload({"a": 1, "path": "/tmp/a"})
    assert left["input_run_ids"] == {"detect": "detect_001"}
    assert left["input_artifacts"] == []
    assert "system" not in left


def test_build_writer_run_provenance_defaults_to_minimal_valid_payload() -> None:
    payload = build_writer_run_provenance(
        command="unit-writer",
        params={"b": 2, "a": 1},
        input_run_ids={"detect": "detect_001"},
    )

    assert payload["command"] == "unit-writer"
    assert payload["config_hash"] == sha256_payload({"a": 1, "b": 2})
    assert payload["input_run_ids"] == {"detect": "detect_001"}
    assert payload["input_artifacts"] == []
    assert "system" not in payload
    assert payload["runtime"]["host"]["hostname"]
    assert payload["runtime"]["cpu"]["model"]
    assert validate_run_provenance(payload).valid is True


def test_build_run_provenance_accepts_input_artifacts() -> None:
    payload = build_run_provenance(
        command="unit",
        params={},
        input_artifacts=[
            {
                "role": "detect_model",
                "path": Path("/tmp/model.pt"),
                "fingerprint_scheme": "content_v1",
                "sha256": "a" * 64,
            }
        ],
        include_system_context=False,
    )

    assert payload["input_artifacts"] == [
        {
            "role": "detect_model",
            "path": "/tmp/model.pt",
            "fingerprint_scheme": "content_v1",
            "sha256": "a" * 64,
        }
    ]
    assert validate_run_provenance(payload).valid is True


def test_append_input_artifacts_merges_into_caller_supplied_provenance() -> None:
    provenance = _valid_payload(
        params={"threshold": 0.5},
        input_artifacts=[
            {
                "role": "detect_model",
                "path": "/tmp/old.pt",
                "fingerprint_scheme": "content_v1",
                "sha256": "a" * 64,
            }
        ],
    )

    merged = append_input_artifacts(
        provenance,
        [
            {
                "role": "keypoint_model",
                "path": Path("/tmp/pose.pt"),
                "fingerprint_scheme": "content_v1",
                "sha256": "b" * 64,
            }
        ],
    )

    assert merged is not provenance
    assert merged["params"] == {"threshold": 0.5}
    assert merged["input_artifacts"] == [
        {
            "role": "detect_model",
            "path": "/tmp/old.pt",
            "fingerprint_scheme": "content_v1",
            "sha256": "a" * 64,
        },
        {
            "role": "keypoint_model",
            "path": "/tmp/pose.pt",
            "fingerprint_scheme": "content_v1",
            "sha256": "b" * 64,
        },
    ]


def test_append_input_artifacts_replaces_duplicate_role_path() -> None:
    provenance = _valid_payload(
        input_artifacts=[
            {
                "role": "detect_model",
                "path": "/tmp/model.pt",
                "fingerprint_scheme": "content_v1",
                "sha256": "a" * 64,
            }
        ],
    )

    merged = append_input_artifacts(
        provenance,
        [
            {
                "role": "detect_model",
                "path": "/tmp/model.pt",
                "fingerprint_scheme": "content_v1",
                "sha256": "c" * 64,
                "source": "computed",
            }
        ],
    )

    assert merged["input_artifacts"] == [
        {
            "role": "detect_model",
            "path": "/tmp/model.pt",
            "fingerprint_scheme": "content_v1",
            "sha256": "c" * 64,
            "source": "computed",
        }
    ]


def test_build_run_provenance_from_stage_record_reuses_parameters_and_inputs() -> None:
    payload = build_run_provenance_from_stage_record(
        {
            "stage": "detect_quality",
            "command": "quality --run detect_001",
            "parameters": {"jump_threshold": 100},
            "inputs": {"source_detect_run": "detect_001"},
        }
    )

    assert payload["command"] == "quality --run detect_001"
    assert payload["params"] == {"jump_threshold": 100}
    assert payload["input_run_ids"] == {"source_detect_run": "detect_001"}
    assert validate_run_provenance(payload).valid is True


def test_build_run_provenance_from_stage_record_reuses_accelerator_snapshot() -> None:
    accelerator = {
        "schema_id": "palette.accelerator_runtime",
        "schema_version": 1,
        "available": True,
        "backend": "cuda",
        "driver_version": "550.54.15",
        "runtime": {
            "torch_version": "2.5.1",
            "cuda_version": "12.4",
            "cudnn_version": 90100,
        },
        "devices": [
            {
                "index": 0,
                "name": "NVIDIA L4",
                "uuid": "GPU-fixture",
            }
        ],
    }

    payload = build_run_provenance_from_stage_record(
        {
            "stage": "subject_masks",
            "parameters": {"batch_size": 128},
            "inputs": {"crop_run": "crop_001"},
            "environment": {
                "python_version": "3.11.15",
                "accelerator": accelerator,
            },
        }
    )

    assert payload["system"] == {
        "environment": {"python_version": "3.11.15"},
        "gpu": accelerator,
    }


def test_provenance_resolves_source_checkout_outside_git_working_directory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    payload = build_writer_run_provenance(
        command="outside-repo-writer",
        params={},
    )
    stage_git = get_git_info()

    assert validate_run_provenance(payload).valid is True
    assert payload["git_sha"] == stage_git["commit_hash"]
    assert payload["git_root"] == stage_git["top_level"]
    assert payload["git_sha"] not in (None, "", "N/A")


def test_scheduler_context_captures_lsf_job_identity(monkeypatch) -> None:
    monkeypatch.setenv("LSB_JOBID", "12345")
    monkeypatch.setenv("LSB_JOBINDEX", "7")
    monkeypatch.setenv("LSB_QUEUE", "short")
    monkeypatch.setenv("LSB_HOSTS", "node-a node-a node-a")
    monkeypatch.setenv("LSB_DJOB_NUMPROC", "3")
    monkeypatch.setenv("LSB_MCPU_HOSTS", "node-a 3")

    lsf = scheduler_context()["lsf"]
    assert lsf["lsb_jobid"] == "12345"
    assert lsf["lsb_jobindex"] == "7"
    assert lsf["lsb_queue"] == "short"
    assert lsf["lsb_hosts"] == "node-a node-a node-a"
    assert lsf["lsb_djob_numproc"] == "3"
    assert lsf["lsb_mcpu_hosts"] == "node-a 3"


def test_runtime_context_captures_lightweight_host_and_cpu_identity(
    monkeypatch,
) -> None:
    monkeypatch.setattr(run_provenance_module.socket, "gethostname", lambda: "node-a")
    monkeypatch.setattr(run_provenance_module, "_runtime_cpu_model", lambda: "Test CPU")
    monkeypatch.setattr(run_provenance_module.platform, "machine", lambda: "test-arch")
    monkeypatch.setattr(run_provenance_module.platform, "system", lambda: "TestOS")
    monkeypatch.setattr(run_provenance_module.platform, "release", lambda: "1.2.3")
    monkeypatch.setattr(run_provenance_module.os, "cpu_count", lambda: 64)

    runtime = run_provenance_module.runtime_context()

    assert runtime == {
        "host": {"hostname": "node-a"},
        "cpu": {
            "model": "Test CPU",
            "architecture": "test-arch",
            "logical_count": 64,
        },
        "platform": {
            "system": "TestOS",
            "kernel_release": "1.2.3",
        },
    }


IMAGE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
IMAGE_LOCK_SHA = "c" * 64


def _image_identity(**overrides: object) -> dict[str, object]:
    identity: dict[str, object] = {
        "schema": "palette.image_identity.v1",
        "palette_commit": IMAGE_COMMIT,
        "env_lock_sha256": IMAGE_LOCK_SHA,
        "env_image_digest": "sha256:" + "d" * 64,
        "build_time": "2026-12-01T20:56:15Z",
    }
    identity.update(overrides)
    return identity


def _image_source_root(tmp_path: Path, monkeypatch, identity: object | None) -> Path:
    """A source tree shaped like the image's: no ``.git``, optional identity."""

    root = tmp_path / "opt" / "palette"
    (root / "src").mkdir(parents=True)
    if identity is not None:
        (root / "IDENTITY.json").write_text(json.dumps(identity), encoding="utf-8")
    monkeypatch.setattr(
        run_provenance_module.system_metadata, "palette_source_root", lambda: root
    )
    monkeypatch.delenv("PALETTE_IMAGE_IDENTITY", raising=False)
    # Real git runs in ``root``; it must not find a repository above tmp_path.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    for name in (
        "APPTAINER_CONTAINER",
        "SINGULARITY_CONTAINER",
        "container",
        *run_provenance_module.CONTAINER_DECLARED_ENV_VARS,
    ):
        monkeypatch.delenv(name, raising=False)
    return root


def test_git_answers_and_the_image_identity_file_is_ignored(tmp_path: Path, monkeypatch) -> None:
    identity_path = tmp_path / "IDENTITY.json"
    identity_path.write_text(json.dumps(_image_identity()), encoding="utf-8")
    monkeypatch.setenv("PALETTE_IMAGE_IDENTITY", str(identity_path))

    identity = run_provenance_module.git_identity()
    payload = build_writer_run_provenance(command="unit", params={})

    assert identity["code_identity_source"] == "git"
    assert identity["git_sha"] == get_git_info()["commit_hash"]
    assert identity["git_sha"] != IMAGE_COMMIT
    assert "git_unavailable_reason" not in identity
    assert run_provenance_module.system_metadata.load_image_identity() is None
    assert payload["code_identity_source"] == "git"
    # A checkout with ``.git`` is never described as an image.
    assert payload.get("container", {}).get("image_identity") is None


def test_image_identity_supplies_code_identity_without_git(tmp_path: Path, monkeypatch) -> None:
    root = _image_source_root(tmp_path, monkeypatch, _image_identity())

    identity = run_provenance_module.git_identity(cwd=root)
    payload = build_writer_run_provenance(command="unit", params={}, cwd=root)

    assert identity["git_sha"] == IMAGE_COMMIT
    assert identity["git_short_sha"] == IMAGE_COMMIT[:9]
    assert identity["git_dirty"] is False
    assert identity["code_identity_source"] == "image_identity"
    assert "git_unavailable_reason" not in identity
    assert validate_run_provenance(payload).valid is True
    assert payload["git_sha"] == IMAGE_COMMIT
    assert payload["code_identity_source"] == "image_identity"
    assert payload["container"]["image_identity"] == _image_identity()


def test_image_identity_applies_when_no_directory_is_requested(tmp_path: Path, monkeypatch) -> None:
    _image_source_root(tmp_path, monkeypatch, _image_identity())
    monkeypatch.setattr(run_provenance_module, "_git_command_cwd", lambda cwd: None)
    monkeypatch.setattr(
        run_provenance_module,
        "_run_git",
        lambda args, cwd: (None, "fatal: not a git repository"),
    )

    identity = run_provenance_module.git_identity()

    assert identity == {
        "git_sha": IMAGE_COMMIT,
        "git_short_sha": IMAGE_COMMIT[:9],
        "git_dirty": False,
        "code_identity_source": "image_identity",
    }


def test_image_identity_path_can_be_overridden_by_environment(tmp_path: Path, monkeypatch) -> None:
    root = _image_source_root(tmp_path, monkeypatch, None)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(json.dumps(_image_identity()), encoding="utf-8")
    monkeypatch.setenv("PALETTE_IMAGE_IDENTITY", str(elsewhere))

    assert run_provenance_module.git_identity(cwd=root)["git_sha"] == IMAGE_COMMIT


def test_image_identity_is_not_reported_for_another_directory(tmp_path: Path, monkeypatch) -> None:
    _image_source_root(tmp_path, monkeypatch, _image_identity())
    other = tmp_path / "third_party" / "model_checkout"
    other.mkdir(parents=True)

    identity = run_provenance_module.git_identity(cwd=other)

    assert identity["git_sha"] is None
    assert "code_identity_source" not in identity
    assert identity["git_unavailable_reason"]


def test_malformed_image_identity_leaves_git_failure_unchanged(tmp_path: Path, monkeypatch) -> None:
    malformed: list[object] = [
        _image_identity(schema="palette.image_identity.v2"),
        _image_identity(palette_commit=IMAGE_COMMIT[:12]),
        _image_identity(palette_commit=IMAGE_COMMIT.upper()),
        _image_identity(palette_commit=None),
        [IMAGE_COMMIT],
        "not json at all {",
    ]
    for index, identity in enumerate(malformed):
        case = tmp_path / f"case_{index}"
        case.mkdir()
        root = _image_source_root(case, monkeypatch, None)
        text = identity if isinstance(identity, str) else json.dumps(identity)
        (root / "IDENTITY.json").write_text(text, encoding="utf-8")

        got = run_provenance_module.git_identity(cwd=root)
        payload = build_writer_run_provenance(command="unit", params={}, cwd=root)

        assert got["git_sha"] is None, identity
        assert got["git_short_sha"] is None
        assert got["git_dirty"] is None
        assert "not a git repository" in got["git_unavailable_reason"]
        assert "code_identity_source" not in got
        assert set(got) == {
            "git_sha", "git_short_sha", "git_dirty", "git_root", "git_unavailable_reason",
        }
        result = validate_run_provenance(payload)
        assert result.valid is False
        assert result.missing_value_required == ("git_sha",)
        assert "container" not in payload


def test_missing_image_identity_leaves_git_failure_unchanged(tmp_path: Path, monkeypatch) -> None:
    root = _image_source_root(tmp_path, monkeypatch, None)

    got = run_provenance_module.git_identity(cwd=root)

    assert got["git_sha"] is None
    assert "code_identity_source" not in got
    assert "not a git repository" in got["git_unavailable_reason"]


def test_container_block_records_apptainer_and_launcher_declared_values(
    tmp_path: Path, monkeypatch
) -> None:
    root = _image_source_root(tmp_path, monkeypatch, _image_identity())
    monkeypatch.setenv("APPTAINER_CONTAINER", "/images/palette with space.sif")
    monkeypatch.setenv("APPTAINER_NAME", "palette with space.sif")
    monkeypatch.setenv("PALETTE_IMAGE_SHA256", "e" * 64)
    monkeypatch.setenv("PALETTE_CONTAINER_RUNTIME_VERSION", "apptainer version 1.5.4-1.el9")

    payload = build_writer_run_provenance(command="unit", params={}, cwd=root)

    assert payload["container"] == {
        "runtime": "apptainer",
        "image_path": "/images/palette with space.sif",
        "image_identity": _image_identity(),
        "declared": {
            "source": "launcher_environment",
            "verified_in_process": False,
            "values": {
                "PALETTE_IMAGE_SHA256": "e" * 64,
                "PALETTE_CONTAINER_RUNTIME_VERSION": "apptainer version 1.5.4-1.el9",
            },
        },
    }


def test_container_block_detects_runtimes_without_an_image_identity(
    tmp_path: Path, monkeypatch
) -> None:
    _image_source_root(tmp_path, monkeypatch, None)
    real_exists = Path.exists
    monkeypatch.setattr(
        Path, "exists", lambda self: False if str(self) == "/run/.containerenv" else real_exists(self)
    )
    assert run_provenance_module.container_context() == {}

    monkeypatch.setenv("SINGULARITY_CONTAINER", "/images/legacy.sif")
    singularity = run_provenance_module.container_context()
    assert singularity["runtime"] == "apptainer"
    assert singularity["image_path"] == "/images/legacy.sif"
    assert singularity["image_identity"] is None
    assert singularity["declared"]["values"] == {}

    monkeypatch.delenv("SINGULARITY_CONTAINER")
    monkeypatch.setenv("container", "podman")
    monkeypatch.setenv("PALETTE_IMAGE_DIGEST", "sha256:" + "f" * 64)
    monkeypatch.setenv("PALETTE_IMAGE_REF", "registry.example/palette:tag")
    podman = run_provenance_module.container_context()
    assert podman["runtime"] == "podman"
    assert podman["image_path"] is None
    assert podman["declared"]["values"] == {
        "PALETTE_IMAGE_DIGEST": "sha256:" + "f" * 64,
        "PALETTE_IMAGE_REF": "registry.example/palette:tag",
    }
