"""flow.lsf: optional GPU request and image-pinned container jobs; intake unchanged."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from fisheye.flow.config import FlowConfigError, parse_lsf_settings
from fisheye.flow.lsf import (
    EXIT_IMAGE_MISMATCH,
    IMAGE_SHA256_FILE,
    ContainerSpec,
    job_script,
    submit,
)

# The intake job script as main produced it before container support (db51627a).
_INTAKE_GOLDEN = """#!/usr/bin/env bash
set -uo pipefail
ATTEMPT=/groups/x/flow/attempt-3
cd /groups/x/deploy || exit 70
( exec </dev/null >/dev/null 2>&1; while :; do touch "$ATTEMPT/heartbeat"; sleep 60; done ) &
HEARTBEAT_PID=$!
trap 'pkill -P "$HEARTBEAT_PID" 2>/dev/null; kill "$HEARTBEAT_PID" 2>/dev/null' EXIT
scripts/py -m fisheye.intake import 'a b' --x=1 >"$ATTEMPT/.result.json.tmp" 2>"$ATTEMPT/payload.err"
rc=$?
mv -f "$ATTEMPT/.result.json.tmp" "$ATTEMPT/result.json"
printf '%s\\n' "$rc" >"$ATTEMPT/.exit_code.tmp"
mv -f "$ATTEMPT/.exit_code.tmp" "$ATTEMPT/exit_code"
exit "$rc"
"""


def test_job_script_without_a_container_is_unchanged() -> None:
    script = job_script(remote_repo=Path("/groups/x/deploy"), attempt_dir=Path("/groups/x/flow/attempt-3"),
                        argv=["-m", "fisheye.intake", "import", "a b", "--x=1"])
    assert script == _INTAKE_GOLDEN


def _fake_apptainer(bin_dir: Path, log: Path) -> None:
    bin_dir.mkdir(parents=True)
    fake = bin_dir / "apptainer"
    # Records its argv, then behaves like the image's scripts/py printing JSON.
    fake.write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$@\" > {log}\n"
        'echo \'{"node": "ok"}\'\n'
        "echo node-log >&2\n"
        "exit 0\n"
    )
    fake.chmod(0o755)


def _run(script_path: Path, bin_dir: Path, scratch_user: Path) -> subprocess.CompletedProcess:
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "USER": "tester", "LSB_JOBID": "4242", "HOME": str(scratch_user)}
    return subprocess.run(["bash", str(script_path)], capture_output=True, text=True, timeout=30, env=env)


@pytest.fixture
def image(tmp_path: Path) -> tuple[Path, str]:
    sif = tmp_path / "images" / "palette-test.sif"
    sif.parent.mkdir()
    sif.write_bytes(b"not really an image")
    return sif, hashlib.sha256(sif.read_bytes()).hexdigest()


def _script_with_scratch(script: str, scratch_root: Path) -> str:
    # Point job scratch at the test's tmp dir instead of the node's /scratch.
    return script.replace('SCRATCH="/scratch/$USER/', f'SCRATCH="{scratch_root}/')


def test_container_job_verifies_the_image_then_runs_inside_it(tmp_path: Path, image) -> None:
    sif, digest = image
    attempt = tmp_path / "attempt-1"
    attempt.mkdir()
    log = tmp_path / "apptainer.args"
    _fake_apptainer(tmp_path / "bin", log)
    spec = ContainerSpec(sif_path=sif, sif_sha256=digest, env=(("PALETTE_IMAGE_DIGEST", "sha256:" + "b" * 64),))
    script = job_script(remote_repo=Path("/unused"), attempt_dir=attempt,
                        argv=["-m", "fisheye.flow.training", "node", "--plan", "/p/plan.json"], container=spec)
    (attempt / "job.sh").write_text(_script_with_scratch(script, tmp_path / "scratch"))

    completed = _run(attempt / "job.sh", tmp_path / "bin", tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert (attempt / "exit_code").read_text().strip() == "0"
    assert json.loads((attempt / "result.json").read_text()) == {"node": "ok"}
    assert (attempt / IMAGE_SHA256_FILE).read_text().strip() == digest
    args = log.read_text().splitlines()
    assert args[:4] == ["exec", "--nv", "--cleanenv", "--no-home"]
    assert str(sif) in args and "/opt/palette/scripts/py" in args
    env = args[args.index("--env") + 1]
    assert "YOLO_CONFIG_DIR=/scratchtmp/yolo" in env and f"PALETTE_IMAGE_SHA256={digest}" in env
    assert args[-4:] == ["fisheye.flow.training", "node", "--plan", "/p/plan.json"]
    assert not (tmp_path / "scratch" / "palette-4242").exists()  # scratch removed on exit


def test_container_job_refuses_an_image_that_changed(tmp_path: Path, image) -> None:
    sif, _digest = image
    attempt = tmp_path / "attempt-1"
    attempt.mkdir()
    log = tmp_path / "apptainer.args"
    _fake_apptainer(tmp_path / "bin", log)
    spec = ContainerSpec(sif_path=sif, sif_sha256="0" * 64)
    script = job_script(remote_repo=Path("/unused"), attempt_dir=attempt, argv=["-m", "x"], container=spec)
    (attempt / "job.sh").write_text(_script_with_scratch(script, tmp_path / "scratch"))

    completed = _run(attempt / "job.sh", tmp_path / "bin", tmp_path)

    assert completed.returncode == EXIT_IMAGE_MISMATCH
    assert (attempt / "exit_code").read_text().strip() == str(EXIT_IMAGE_MISMATCH)
    assert "does not match the plan's" in (attempt / "payload.err").read_text()
    assert not log.exists()  # nothing ran inside the image


def test_container_spec_rejects_unpinned_or_unsafe_values(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="absolute"):
        ContainerSpec(sif_path=Path("rel.sif"), sif_sha256="a" * 64)
    with pytest.raises(ValueError, match="64 lowercase hex"):
        ContainerSpec(sif_path=tmp_path / "x.sif", sif_sha256="A" * 64)
    with pytest.raises(ValueError, match="bind"):
        ContainerSpec(sif_path=tmp_path / "x.sif", sif_sha256="a" * 64, binds=("/a:/b",))
    with pytest.raises(ValueError, match="env"):
        ContainerSpec(sif_path=tmp_path / "x.sif", sif_sha256="a" * 64, env=(("X", "a,b"),))


def _settings(**overrides):
    return parse_lsf_settings({"submit_host": "login1-citrus-poller", "walltime": "3:00", **overrides})


def test_gpu_is_requested_only_when_configured(tmp_path: Path) -> None:
    calls = []

    def bsub(command, cwd):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "Job <77> is submitted to queue <gpu_l4>.\n", "")

    submit(attempt_dir=tmp_path / "a1", job_name="t", remote_repo=Path("/r"), argv=["-m", "x"],
           settings=_settings(queue="gpu_l4", gpu="num=1", ncores=8), bsub_runner=bsub)
    submit(attempt_dir=tmp_path / "a2", job_name="t", remote_repo=Path("/r"), argv=["-m", "x"],
           settings=_settings(), bsub_runner=bsub)
    with_gpu, without = calls
    assert with_gpu[with_gpu.index("-gpu") + 1] == "num=1"
    assert with_gpu[with_gpu.index("-q") + 1] == "gpu_l4" and with_gpu[with_gpu.index("-W") + 1] == "3:00"
    assert "-gpu" not in without


def test_submission_record_names_the_pinned_image(tmp_path: Path, image) -> None:
    sif, digest = image

    def bsub(command, cwd):
        return subprocess.CompletedProcess(command, 0, "Job <78> is submitted.\n", "")

    submit(attempt_dir=tmp_path / "a1", job_name="t", remote_repo=Path("/r"), argv=["-m", "x"],
           settings=_settings(gpu="num=1"), bsub_runner=bsub,
           container=ContainerSpec(sif_path=sif, sif_sha256=digest))
    record = json.loads((tmp_path / "a1" / "submission.json").read_text())
    assert record["container"] == {"sif_path": str(sif), "sif_sha256": digest, "binds": ["/groups/johnson"]}


@pytest.mark.parametrize("gpu", ["num=1;rm -rf /", 1, "num=1 mode=shared"])
def test_lsf_gpu_value_must_be_a_plain_bsub_value(gpu) -> None:
    with pytest.raises(FlowConfigError, match="lsf.gpu"):
        _settings(gpu=gpu)
