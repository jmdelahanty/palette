from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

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


def test_container_block_embeds_the_launcher_invocation_record(
    tmp_path: Path, monkeypatch
) -> None:
    root = _image_source_root(tmp_path, monkeypatch, _image_identity())
    monkeypatch.setenv("APPTAINER_CONTAINER", "/images/palette.sif")
    record = {"schema": "palette.container_invocation.v1", "command": ["apptainer", "exec"]}
    record_path = tmp_path / "container_invocation.json"
    raw = json.dumps(record, indent=1).encode() + b"\n"
    record_path.write_bytes(raw)
    monkeypatch.setenv("PALETTE_CONTAINER_INVOCATION_RECORD", str(record_path))

    payload = build_writer_run_provenance(command="unit", params={}, cwd=root)

    assert payload["container"]["invocation"] == {
        "source": "launcher_record",
        "verified_in_process": False,
        "read_from": str(record_path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "record": record,
    }
    assert validate_run_provenance(payload).valid is True

    # A named record that cannot be used is reported and never blocks the run.
    for bad in (b"not json", b"[1]"):
        record_path.write_bytes(bad)
        container = run_provenance_module.container_context()
        assert "invocation" not in container
        assert str(record_path) in container["invocation_unavailable_reason"]
    record_path.unlink()
    container = run_provenance_module.container_context()
    assert "FileNotFoundError" in container["invocation_unavailable_reason"]
    assert container["image_identity"] == _image_identity()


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


def _unrelated_checkout(tmp_path: Path) -> tuple[Path, str]:
    """A real git repository that is not Palette, with one commit."""

    repo = tmp_path / "groups" / "someone_elses_checkout"
    repo.mkdir(parents=True)
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    subprocess.run([*git, "init", "-q"], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "unrelated"], cwd=repo, check=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    return repo, sha


def _hide_this_checkout(monkeypatch) -> None:
    """Make the module's own file look like it is not in a git checkout."""

    for module in (run_provenance_module, run_provenance_module.system_metadata):
        real = module._find_git_root
        own_file = Path(module.__file__).resolve()
        monkeypatch.setattr(
            module,
            "_find_git_root",
            lambda start, *args, _real=real, _own=own_file, **kwargs: (
                None if Path(start).resolve() == _own else _real(start, *args, **kwargs)
            ),
        )


def test_image_identity_wins_over_a_checkout_found_from_the_working_directory(
    tmp_path: Path, monkeypatch
) -> None:
    _image_source_root(tmp_path, monkeypatch, _image_identity())
    repo, unrelated_sha = _unrelated_checkout(tmp_path)
    _hide_this_checkout(monkeypatch)
    monkeypatch.chdir(repo)
    asked: list[object] = []
    real_run_git = run_provenance_module._run_git
    monkeypatch.setattr(
        run_provenance_module,
        "_run_git",
        lambda args, cwd: asked.append(cwd) or real_run_git(args, cwd=cwd),
    )

    identity = run_provenance_module.git_identity()
    payload = build_writer_run_provenance(command="unit", params={})

    assert identity == {
        "git_sha": IMAGE_COMMIT,
        "git_short_sha": IMAGE_COMMIT[:9],
        "git_dirty": False,
        "code_identity_source": "image_identity",
    }
    assert identity["git_sha"] != unrelated_sha
    assert payload["git_sha"] == IMAGE_COMMIT
    assert validate_run_provenance(payload).valid is True
    # git was not consulted at all.
    assert asked == []


def test_malformed_identity_keeps_the_working_directory_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    root = _image_source_root(tmp_path, monkeypatch, None)
    (root / "IDENTITY.json").write_text(
        json.dumps(_image_identity(palette_commit=IMAGE_COMMIT[:12])), encoding="utf-8"
    )
    repo, unrelated_sha = _unrelated_checkout(tmp_path)
    _hide_this_checkout(monkeypatch)
    monkeypatch.chdir(repo)

    identity = run_provenance_module.git_identity()

    # Today's behaviour, unchanged: git answers for the working directory.
    assert identity["git_sha"] == unrelated_sha
    assert identity["git_root"] == str(repo.resolve())
    assert identity["code_identity_source"] == "git"


def test_explicit_directory_outside_the_image_tree_asks_git_about_it(
    tmp_path: Path, monkeypatch
) -> None:
    root = _image_source_root(tmp_path, monkeypatch, _image_identity())
    repo, unrelated_sha = _unrelated_checkout(tmp_path)
    nested = root / "third_party" / "model"
    nested.mkdir(parents=True)
    (nested / ".git").mkdir()

    assert run_provenance_module.git_identity(cwd=repo)["git_sha"] == unrelated_sha
    assert run_provenance_module.git_identity(cwd=repo)["code_identity_source"] == "git"
    # A repository nested below the image tree is its own repository.
    assert run_provenance_module.system_metadata.image_identity_for(nested) is None
    assert run_provenance_module.git_identity(cwd=root / "src")["git_sha"] == IMAGE_COMMIT


GIT_INFO_KEYS = {
    "top_level", "commit_hash", "short_hash", "branch", "is_dirty", "dirty_files", "remote_url",
}


def test_get_git_info_keeps_its_keys_when_git_answers() -> None:
    info = get_git_info()

    assert set(info) == GIT_INFO_KEYS
    assert info["short_hash"] == info["commit_hash"][:8]


def test_get_git_info_reports_the_image_identity(tmp_path: Path, monkeypatch) -> None:
    root = _image_source_root(tmp_path, monkeypatch, _image_identity())
    repo, unrelated_sha = _unrelated_checkout(tmp_path)
    _hide_this_checkout(monkeypatch)
    monkeypatch.chdir(repo)
    expected = {
        "top_level": str(root),
        "commit_hash": IMAGE_COMMIT,
        "short_hash": IMAGE_COMMIT[:8],
        "branch": "DETACHED",
        "is_dirty": False,
        "dirty_files": [],
        "remote_url": "unknown",
    }

    # No directory requested: the working directory's checkout is not consulted.
    assert get_git_info() == expected
    # The usual caller form, Path(__file__).resolve().parents[3] or below it.
    assert get_git_info(root) == expected
    assert get_git_info(repo_path=root / "src") == expected
    assert "error" not in expected

    # Another repository is still described by git, never by the image.
    other = get_git_info(repo)
    assert other["commit_hash"] == unrelated_sha
    assert set(other) == GIT_INFO_KEYS


def test_get_git_info_is_unchanged_when_the_identity_is_malformed(
    tmp_path: Path, monkeypatch
) -> None:
    root = _image_source_root(tmp_path, monkeypatch, None)
    (root / "IDENTITY.json").write_text(
        json.dumps(_image_identity(schema="something.else")), encoding="utf-8"
    )
    repo, unrelated_sha = _unrelated_checkout(tmp_path)
    _hide_this_checkout(monkeypatch)

    monkeypatch.chdir(repo)
    from_cwd = get_git_info()
    assert from_cwd["commit_hash"] == unrelated_sha
    assert set(from_cwd) == GIT_INFO_KEYS

    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)
    assert get_git_info() == {
        "commit_hash": "N/A",
        "branch": "N/A",
        "is_dirty": False,
        "error": "Not a git repository or git not found",
    }
    explicit = get_git_info(root)
    assert explicit["commit_hash"] == "N/A"
    assert explicit["short_hash"] == "N/A"
    assert "code_identity_source" not in explicit


def _recording_git(monkeypatch, *, time_out_status: bool = False) -> list[tuple[tuple[str, ...], object]]:
    """Fake ``subprocess.run`` for ``_run_git``; records (args, timeout) per call."""

    calls: list[tuple[tuple[str, ...], object]] = []

    def fake_run(command, **kwargs):
        args = tuple(command[1:])
        calls.append((args, kwargs.get("timeout")))
        if time_out_status and args[0] == "status":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        stdout = {"rev-parse": "a" * 40, "status": ""}[args[0]]
        if args[:2] == ("rev-parse", "--short"):
            stdout = "a" * 9
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(run_provenance_module.system_metadata, "image_identity_for", lambda cwd: None)
    monkeypatch.setattr(run_provenance_module, "_git_command_cwd", lambda cwd: None)
    monkeypatch.setattr(run_provenance_module.subprocess, "run", fake_run)
    return calls


def test_git_identity_default_bounds_every_git_call_at_two_seconds(monkeypatch) -> None:
    calls = _recording_git(monkeypatch)

    identity = run_provenance_module.git_identity()
    build_writer_run_provenance(command="unit", params={})
    build_run_provenance(command="unit", params={}, include_system_context=False)

    assert run_provenance_module.DEFAULT_GIT_TIMEOUT_SECONDS == 2.0
    assert [args for args, _ in calls[:3]] == [
        ("rev-parse", "HEAD"),
        ("rev-parse", "--short", "HEAD"),
        ("status", "--porcelain"),
    ]
    assert len(calls) == 9
    assert {timeout for _, timeout in calls} == {2.0}
    assert identity == {
        "git_sha": "a" * 40,
        "git_short_sha": "a" * 9,
        "git_dirty": False,
        "code_identity_source": "git",
    }


def test_git_identity_passes_an_explicit_timeout_to_every_git_call(monkeypatch) -> None:
    calls = _recording_git(monkeypatch)

    default = run_provenance_module.git_identity()
    explicit = run_provenance_module.git_identity(git_timeout_seconds=60.0)
    build_writer_run_provenance(command="unit", params={}, git_timeout_seconds=45.0)

    assert explicit == default
    assert [timeout for _, timeout in calls] == [2.0] * 3 + [60.0] * 3 + [45.0] * 3


def test_timed_out_git_status_reports_unknown_dirty_state_and_its_reason(monkeypatch) -> None:
    _recording_git(monkeypatch, time_out_status=True)

    identity = run_provenance_module.git_identity(git_timeout_seconds=60.0)

    assert identity["git_sha"] == "a" * 40
    assert identity["git_dirty"] is None
    assert "timed out after 60.0 seconds" in identity["git_dirty_unavailable_reason"]
    assert "git_unavailable_reason" not in identity


def test_stage_record_provenance_forwards_only_an_explicit_git_bound(monkeypatch) -> None:
    calls = _recording_git(monkeypatch)

    build_run_provenance_from_stage_record({"command": "unit"})
    build_run_provenance_from_stage_record(
        {"command": "unit"},
        git_timeout_seconds=run_provenance_module.PRODUCING_CODE_GIT_TIMEOUT_SECONDS,
    )

    assert run_provenance_module.PRODUCING_CODE_GIT_TIMEOUT_SECONDS == 60.0
    assert [timeout for _, timeout in calls] == [2.0] * 3 + [60.0] * 3


def test_known_commit_and_dirty_and_the_unknown_identity_reason() -> None:
    known = run_provenance_module.known_commit_and_dirty
    describe = run_provenance_module.describe_unknown_git_identity

    assert known({"git_sha": "a" * 40, "git_dirty": False}) == ("a" * 40, False)
    assert known({"git_sha": "a" * 40, "git_dirty": True}) == ("a" * 40, True)
    for identity in (
        {"git_sha": "a" * 40, "git_dirty": None},
        {"git_sha": None, "git_dirty": False},
        {"git_sha": "a" * 9, "git_dirty": False},
        {"git_sha": "a" * 40, "git_dirty": 0},
        {},
    ):
        assert known(identity) is None, identity

    assert describe(
        {"git_sha": "a" * 40, "git_dirty": None, "git_dirty_unavailable_reason": "timed out"},
        git_timeout_seconds=60.0,
    ) == (
        f"commit '{'a' * 40}', dirty None; git_dirty_unavailable_reason: timed out; "
        "each git call is bounded by 60 s"
    )
    assert describe({}, git_timeout_seconds=2.0) == (
        "commit None, dirty None; git reported no reason; each git call is bounded by 2 s"
    )
