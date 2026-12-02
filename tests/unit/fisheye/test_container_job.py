"""The rendered container job script: quoting, refusals, record and exit code."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from fisheye.cluster.container_job import BindMount
from fisheye.cluster.container_job import CONTAINER_INVOCATION_SCHEMA
from fisheye.cluster.container_job import EXIT_IMAGE_SHA256_MISMATCH
from fisheye.cluster.container_job import EXIT_RUNTIME_NOT_FOUND
from fisheye.cluster.container_job import EXIT_SCRATCH_UNAVAILABLE
from fisheye.cluster.container_job import exit_code_filename
from fisheye.cluster.container_job import job_scratch_name
from fisheye.cluster.container_job import record_filename
from fisheye.cluster.container_job import render_container_job_script

IMAGE_BYTES = b"not really a sif"
IMAGE_SHA256 = hashlib.sha256(IMAGE_BYTES).hexdigest()

REAL_IMAGE = Path("/groups/johnson/johnsonlab/jeremy/images/palette/palette-f8cc0ff52286.sif")
REAL_IMAGE_SHA256 = "6e816e41027d60ad566d789742f45f908e4bb6f950fa138976f452191e99026c"

# What the script needs from the node besides bash, python3 and a runtime.
NODE_TOOLS = ("bash", "python3", "sha256sum", "cut", "mkdir", "rm", "grep", "sort", "hostname", "id", "cp")

AWKWARD_ARGUMENT = "print('a b'); $(touch INJECTED) `touch INJECTED` \"x\" ; touch INJECTED"
AWKWARD_VALUE = "it's; $(touch INJECTED) a,b && touch INJECTED"

FAKE_RUNTIME = """#!/bin/bash
if [ "$1" = "--version" ]; then echo "apptainer version 0.0-fake"; exit 0; fi
python3 - "$FAKE_RUNTIME_LOG" "$@" <<'PY'
import json, os, sys
scratch = [a.split(":")[0] for a in sys.argv if a.endswith(":/scratchtmp:rw")]
try:
    seen = open(os.path.join(scratch[0], "container_invocation.json")).read()
except (IndexError, OSError):
    seen = None
json.dump({"argv": sys.argv[2:], "env": dict(os.environ), "record_seen": seen}, open(sys.argv[1], "w"))
PY
exit "${FAKE_RUNTIME_EXIT:-0}"
"""


def _node_path(tmp_path: Path, *, runtime: str | None) -> str:
    """A PATH holding only the node tools and, optionally, a fake runtime."""

    bin_dir = tmp_path / "node bin"
    bin_dir.mkdir()
    for tool in NODE_TOOLS:
        found = shutil.which(tool)
        assert found is not None, tool
        (bin_dir / tool).symlink_to(found)
    if runtime is not None:
        fake = bin_dir / runtime
        fake.write_text(FAKE_RUNTIME, encoding="utf-8")
        fake.chmod(0o755)
    return str(bin_dir)


def _awkward_job(tmp_path: Path, *, expected_sha256: str = IMAGE_SHA256, gpu: bool = True):
    work = tmp_path / "it's a dir"
    (work / "data in").mkdir(parents=True)
    image = work / "palette image's.sif"
    image.write_bytes(IMAGE_BYTES)
    out = work / "out put's"
    scratch_root = work / "scr atch"
    script = render_container_job_script(
        image_path=image,
        expected_sha256=expected_sha256,
        mounts=[
            BindMount(str(work / "data in")),
            BindMount(str(work), "/mnt/in put", "rw"),
        ],
        command=["python", "-c", AWKWARD_ARGUMENT, ""],
        output_dir=out,
        extra_env={"PALETTE_IMAGE_REF": AWKWARD_VALUE, "OMP_NUM_THREADS": "4"},
        gpu=gpu,
        scratch_root=scratch_root,
    )
    return script, work, image, out, scratch_root


def _run(script: str, tmp_path: Path, *, path: str, **env: str) -> subprocess.CompletedProcess[str]:
    job = tmp_path / "job dir" / "job.sh"
    job.parent.mkdir(exist_ok=True)
    job.write_text(script, encoding="utf-8")
    environment = {
        "PATH": path,
        "USER": "tester",
        "HOME": str(tmp_path / "real home"),
        "FAKE_RUNTIME_LOG": str(tmp_path / "runtime.json"),
        **env,
    }
    return subprocess.run(
        [shutil.which("bash") or "bash", str(job)],
        cwd=job.parent, env=environment, check=False, text=True, capture_output=True, timeout=120,
    )


def test_rendered_script_is_valid_bash_and_uses_a_scratch_home(tmp_path: Path) -> None:
    script, _work, _image, _out, _scratch = _awkward_job(tmp_path)
    job = tmp_path / "job.sh"
    job.write_text(script, encoding="utf-8")

    checked = subprocess.run(["bash", "-n", str(job)], check=False, text=True, capture_output=True)

    assert checked.returncode == 0, checked.stderr
    assert '--cleanenv --home "$SCRATCH_HOME:$IMAGE_HOME"' in script
    assert 'SCRATCH_HOME="$SCRATCH/home"' in script
    assert "--no-home" not in script
    assert "$HOME" not in script and "${HOME" not in script and "~" not in script
    assert os.path.expanduser("~") not in script
    assert " exec --nv --cleanenv" in script

    default = render_container_job_script(
        image_path="/images/palette.sif",
        expected_sha256=IMAGE_SHA256,
        mounts=[],
        command=["true"],
        output_dir="/records/run",
    )
    assert 'SCRATCH_ROOT="/scratch/${USER:-$(id -un)}"' in default
    assert 'SCRATCH="$SCRATCH_ROOT/$WORK_UNIT"' in default
    assert "--nv" not in default
    assert "--no-home" not in default


def test_script_runs_the_command_and_records_the_invocation(tmp_path: Path) -> None:
    script, work, image, out, scratch_root = _awkward_job(tmp_path)

    done = _run(
        script,
        tmp_path,
        path=_node_path(tmp_path, runtime="apptainer"),
        LSB_JOBID="4242",
        LSB_QUEUE="gpu l4",
        LSB_JOBNAME="it's a job",
        LS_JOBPID="99",
        CUDA_VISIBLE_DEVICES="0",
        NOT_PASSED="secret",
        FAKE_RUNTIME_EXIT="7",
    )

    assert done.returncode == 7, done.stderr
    assert (out / "exit_code.4242.0").read_text() == "7\n"
    # Nothing a caller supplied was executed by the shell.
    assert not list(tmp_path.rglob("INJECTED"))
    # Job scratch is removed on exit.
    assert scratch_root.is_dir() and not list(scratch_root.iterdir())

    scratch = str(scratch_root / "4242")
    runtime = json.loads((tmp_path / "runtime.json").read_text())
    assert runtime["argv"] == [
        "exec", "--nv", "--cleanenv",
        "--home", f"{scratch}/home:/home/palette",
        "-B", f"{scratch}:/scratchtmp:rw",
        "-B", f"{work}/data in:{work}/data in:ro",
        "-B", f"{work}:/mnt/in put:rw",
        str(image), "python", "-c", AWKWARD_ARGUMENT, "",
    ]
    inside = {
        name[len("APPTAINERENV_"):]: value
        for name, value in runtime["env"].items()
        if name.startswith("APPTAINERENV_")
    }
    legacy = {
        name[len("SINGULARITYENV_"):]: value
        for name, value in runtime["env"].items()
        if name.startswith("SINGULARITYENV_")
    }
    assert inside == legacy == {
        "LSB_JOBID": "4242",
        "LSB_QUEUE": "gpu l4",
        "LSB_JOBNAME": "it's a job",
        "LS_JOBPID": "99",
        "CUDA_VISIBLE_DEVICES": "0",
        "YOLO_CONFIG_DIR": "/scratchtmp/yolo",
        "MPLCONFIGDIR": "/scratchtmp/mpl",
        "TMPDIR": "/scratchtmp",
        "PALETTE_IMAGE_SHA256": IMAGE_SHA256,
        "PALETTE_CONTAINER_RUNTIME_VERSION": "apptainer version 0.0-fake",
        "PALETTE_CONTAINER_INVOCATION_RECORD": "/scratchtmp/container_invocation.json",
        "PALETTE_IMAGE_REF": AWKWARD_VALUE,
        "OMP_NUM_THREADS": "4",
    }

    record = json.loads((out / "container_invocation.4242.0.json").read_text())
    assert set(record) == {
        "schema", "record_path", "written_utc", "runtime", "image", "command", "mounts", "home",
        "passed_variable_names", "environment_set", "scheduler", "host", "gpu", "user",
    }
    assert record["schema"] == CONTAINER_INVOCATION_SCHEMA == "palette.container_invocation.v1"
    assert record["record_path"] == str(out / "container_invocation.4242.0.json")
    # The command saw the same record, byte for byte, in job scratch.
    assert runtime["record_seen"] == (out / "container_invocation.4242.0.json").read_text()
    assert record["runtime"]["name"] == "apptainer"
    assert record["runtime"]["version"] == "apptainer version 0.0-fake"
    assert record["command"] == [record["runtime"]["binary"], *runtime["argv"]]
    assert record["image"] == {
        "kind": "sif",
        "path": str(image),
        "sha256": IMAGE_SHA256,
        "expected_sha256": IMAGE_SHA256,
        "sha256_matches": True,
        "bytes": len(IMAGE_BYTES),
    }
    assert record["mounts"] == [
        {"source": scratch, "target": "/scratchtmp", "mode": "rw"},
        {"source": f"{work}/data in", "target": f"{work}/data in", "mode": "ro"},
        {"source": str(work), "target": "/mnt/in put", "mode": "rw"},
    ]
    assert record["home"] == {"source": f"{scratch}/home", "target": "/home/palette"}
    assert record["passed_variable_names"] == [
        "CUDA_VISIBLE_DEVICES", "LSB_JOBID", "LSB_JOBNAME", "LSB_QUEUE", "LS_JOBPID",
    ]
    assert record["environment_set"] == {
        name: inside[name]
        for name in (
            "YOLO_CONFIG_DIR", "MPLCONFIGDIR", "TMPDIR", "PALETTE_IMAGE_SHA256",
            "PALETTE_CONTAINER_RUNTIME_VERSION", "PALETTE_CONTAINER_INVOCATION_RECORD",
            "PALETTE_IMAGE_REF", "OMP_NUM_THREADS",
        )
    }
    assert record["scheduler"] == {
        "LSB_JOBID": "4242", "LSB_JOBNAME": "it's a job", "LSB_QUEUE": "gpu l4",
    }
    assert set(record["host"]) == {"hostname", "kernel", "os"}
    assert record["gpu"]["requested"] is True
    assert record["gpu"]["cuda_visible_devices"] == "0"
    # The stripped PATH has no nvidia-smi, so the record says why.
    assert record["gpu"]["devices"] == []
    assert "nvidia-smi" in record["gpu"]["unavailable_reason"]
    assert record["user"] == "tester"


def test_script_refuses_an_image_with_another_sha256(tmp_path: Path) -> None:
    script, _work, _image, out, scratch_root = _awkward_job(tmp_path, expected_sha256="0" * 64)

    done = _run(script, tmp_path, path=_node_path(tmp_path, runtime="apptainer"), LSB_JOBID="5")

    assert done.returncode == EXIT_IMAGE_SHA256_MISMATCH == 92
    assert "sha256 mismatch" in done.stderr
    assert not (tmp_path / "runtime.json").exists()
    assert not list(out.glob("exit_code*"))
    record = json.loads((out / "container_invocation.5.0.json").read_text())
    assert record["image"]["sha256"] == IMAGE_SHA256
    assert record["image"]["expected_sha256"] == "0" * 64
    assert record["image"]["sha256_matches"] is False
    assert not list(scratch_root.iterdir())


def test_script_reports_a_missing_runtime_and_falls_back_to_singularity(tmp_path: Path) -> None:
    script, _work, _image, out, _scratch = _awkward_job(tmp_path, gpu=False)
    bare = tmp_path / "bare"
    bare.mkdir()

    missing = _run(script, bare, path=_node_path(bare, runtime=None), LSB_JOBID="6")

    assert missing.returncode == EXIT_RUNTIME_NOT_FOUND == 91
    assert "no apptainer or singularity" in missing.stderr
    assert not out.exists() or not list(out.glob("exit_code*"))

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    done = _run(script, tmp_path, path=_node_path(legacy, runtime="singularity"), LSB_JOBID="6")

    assert done.returncode == 0, done.stderr
    assert (out / "exit_code.6.0").read_text() == "0\n"
    record = json.loads((out / "container_invocation.6.0.json").read_text())
    assert record["runtime"]["name"] == "singularity"
    assert record["gpu"]["requested"] is False
    assert "--nv" not in record["command"]


def test_script_needs_a_job_id_for_its_scratch(tmp_path: Path) -> None:
    script, _work, _image, out, scratch_root = _awkward_job(tmp_path)

    done = _run(script, tmp_path, path=_node_path(tmp_path, runtime="apptainer"))

    assert done.returncode == EXIT_SCRATCH_UNAVAILABLE == 90
    assert not scratch_root.exists()
    assert not out.exists()


def test_names_follow_the_job_id_and_array_index() -> None:
    assert job_scratch_name(155987856) == job_scratch_name("155987856", "0") == "155987856"
    assert job_scratch_name(155987856, 3) == "155987856_3"
    assert record_filename(155987856) == "container_invocation.155987856.0.json"
    assert record_filename(155987856, 3) == "container_invocation.155987856.3.json"
    assert exit_code_filename(155987856) == "exit_code.155987856.0"
    assert exit_code_filename(155987856, 3) == "exit_code.155987856.3"
    for bad in ("", "1/2", "..", "-1", "1 2"):
        with pytest.raises(ValueError):
            record_filename(bad)
        with pytest.raises(ValueError):
            job_scratch_name(1, bad)


@pytest.mark.parametrize("job_index", [None, "", "0"])
def test_a_job_that_is_not_an_array_element_uses_the_plain_job_id(
    tmp_path: Path, job_index: str | None
) -> None:
    script, _work, _image, out, scratch_root = _awkward_job(tmp_path)
    env = {"LSB_JOBID": "700"} if job_index is None else {"LSB_JOBID": "700", "LSB_JOBINDEX": job_index}

    done = _run(script, tmp_path, path=_node_path(tmp_path, runtime="apptainer"), **env)

    assert done.returncode == 0, done.stderr
    assert sorted(path.name for path in out.iterdir()) == [
        record_filename(700), exit_code_filename(700),
    ]
    record = json.loads((out / record_filename(700)).read_text())
    assert record["mounts"][0]["source"] == str(scratch_root / job_scratch_name(700))
    assert record["mounts"][0]["source"] == str(scratch_root / "700")


def test_array_elements_and_resubmissions_never_share_scratch_or_files(tmp_path: Path) -> None:
    script, _work, _image, out, scratch_root = _awkward_job(tmp_path)
    path = _node_path(tmp_path, runtime="apptainer")

    runs = [("800", "1", "3"), ("800", "2", "4"), ("801", "1", "5")]
    for job_id, job_index, exit_code in runs:
        done = _run(
            script, tmp_path, path=path,
            LSB_JOBID=job_id, LSB_JOBINDEX=job_index, FAKE_RUNTIME_EXIT=exit_code,
        )
        assert done.returncode == int(exit_code), done.stderr

    assert sorted(path.name for path in out.iterdir()) == sorted(
        [
            "container_invocation.800.1.json", "exit_code.800.1",
            "container_invocation.800.2.json", "exit_code.800.2",
            "container_invocation.801.1.json", "exit_code.801.1",
        ]
    )
    scratch_sources = set()
    for job_id, job_index, exit_code in runs:
        assert (out / exit_code_filename(job_id, job_index)).read_text() == f"{exit_code}\n"
        record = json.loads((out / record_filename(job_id, job_index)).read_text())
        assert record["scheduler"]["LSB_JOBINDEX"] == job_index
        assert record["mounts"][0]["source"] == str(
            scratch_root / job_scratch_name(job_id, job_index)
        )
        assert record["home"]["source"] == record["mounts"][0]["source"] + "/home"
        scratch_sources.add(record["mounts"][0]["source"])
    assert scratch_sources == {
        str(scratch_root / "800_1"), str(scratch_root / "800_2"), str(scratch_root / "801_1"),
    }
    assert not list(scratch_root.iterdir())


def test_one_element_exiting_leaves_another_elements_scratch_alone(tmp_path: Path) -> None:
    script, _work, _image, _out, scratch_root = _awkward_job(tmp_path)
    neighbour = scratch_root / "900_2" / "home"
    neighbour.mkdir(parents=True)
    (neighbour / "in use").write_text("x")

    done = _run(
        script, tmp_path, path=_node_path(tmp_path, runtime="apptainer"),
        LSB_JOBID="900", LSB_JOBINDEX="1",
    )

    assert done.returncode == 0, done.stderr
    assert (neighbour / "in use").read_text() == "x"
    assert not (scratch_root / "900_1").exists()


@pytest.mark.parametrize(
    ("job_id", "job_index"), [("12; touch INJECTED", "0"), ("../..", "0"), ("12", "1/../.."), ("12", "x")]
)
def test_script_refuses_a_job_id_or_index_that_is_not_a_number(
    tmp_path: Path, job_id: str, job_index: str
) -> None:
    script, _work, _image, out, scratch_root = _awkward_job(tmp_path)

    done = _run(
        script, tmp_path, path=_node_path(tmp_path, runtime="apptainer"),
        LSB_JOBID=job_id, LSB_JOBINDEX=job_index,
    )

    assert done.returncode == EXIT_SCRATCH_UNAVAILABLE
    assert not scratch_root.exists() and not out.exists()
    assert not list(tmp_path.rglob("INJECTED"))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"expected_sha256": "ABC"}, "expected_sha256"),
        ({"image_path": "relative.sif"}, "absolute"),
        ({"output_dir": "relative/out"}, "absolute"),
        ({"command": []}, "command"),
        ({"command": "python -c 1"}, "command"),
        ({"mounts": [BindMount("/data", mode="rwx")]}, "mode"),
        ({"mounts": [BindMount("/data:/etc")]}, "cannot contain"),
        ({"mounts": [BindMount("/data", "/x,y")]}, "cannot contain"),
        ({"mounts": [BindMount("/data", "/scratchtmp/yolo")]}, "reserved"),
        ({"mounts": [BindMount("/data", "/home/palette")]}, "reserved"),
        ({"extra_env": {"BAD NAME": "1"}}, "variable name"),
        ({"extra_env": {"TMPDIR": "/tmp"}}, "cannot set"),
        ({"extra_env": {"PALETTE_IMAGE_SHA256": "f" * 64}}, "cannot set"),
        ({"extra_env": {"LSB_JOBID": "1"}}, "cannot set"),
        ({"scratch_root": "/scratch:other"}, "cannot contain"),
    ],
)
def test_render_refuses_inputs_it_cannot_express(change: dict, message: str) -> None:
    arguments: dict = {
        "image_path": "/images/palette.sif",
        "expected_sha256": IMAGE_SHA256,
        "mounts": [],
        "command": ["true"],
        "output_dir": "/records/run",
    }
    arguments.update(change)

    with pytest.raises(ValueError, match=message):
        render_container_job_script(**arguments)


@pytest.mark.slow
@pytest.mark.skipif(
    shutil.which("apptainer") is None or not REAL_IMAGE.is_file(),
    reason="needs apptainer and the Palette image on /groups; workstation only, never in CI",
)
def test_rendered_script_runs_the_real_image_without_gpu(tmp_path: Path) -> None:
    out = tmp_path / "records"
    scratch_root = tmp_path / "scratch"
    script = render_container_job_script(
        image_path=REAL_IMAGE,
        expected_sha256=REAL_IMAGE_SHA256,
        mounts=[],
        command=["python", "-c", "print(1)"],
        output_dir=out,
        gpu=False,
        scratch_root=scratch_root,
    )
    job = tmp_path / "job.sh"
    job.write_text(script, encoding="utf-8")

    done = subprocess.run(
        ["bash", str(job)],
        cwd=tmp_path, env=dict(os.environ, LSB_JOBID="424242"),
        check=False, text=True, capture_output=True, timeout=900,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "1"
    assert (out / exit_code_filename(424242)).read_text() == "0\n"
    record = json.loads((out / record_filename(424242)).read_text())
    assert record["schema"] == CONTAINER_INVOCATION_SCHEMA
    assert record["image"]["sha256"] == REAL_IMAGE_SHA256
    assert record["image"]["sha256_matches"] is True
    assert record["runtime"]["name"] == "apptainer"
    assert record["home"]["source"] == str(scratch_root / "424242" / "home")
    assert not list(scratch_root.iterdir())
