"""Render the outer job script that runs one command inside the Palette image.

The script runs on a compute node that has bash and a system ``python3`` only:
no Palette environment and no Palette checkout. Everything it needs is baked
in at render time, on the workstation, the way other launchers bake values
into a generated ``job.sh``. This module renders text; it submits nothing and
no launcher uses it yet.

What the script does, in order:

1. creates job scratch ``<scratch root>/<work unit>`` with ``yolo``, ``mpl`` and
   ``home``, and removes it on exit;
2. finds ``apptainer`` or ``singularity`` and hashes the image;
3. writes the record (``palette.container_invocation.v1``) into the output
   directory and copies it into job scratch, where the command reads it at
   ``$PALETTE_CONTAINER_INVOCATION_RECORD`` so that run provenance carries the
   whole record inside the store it writes (``container.invocation``);
4. refuses to run when the image sha256 differs from the expected one;
5. runs the command with ``--cleanenv`` and a scratch home, writes its exit
   code to the exit-code file and exits with it.

Names depend on the LSF job, so array elements and re-submissions never share
them. With ``<id>`` = ``$LSB_JOBID`` and ``<index>`` = ``$LSB_JOBINDEX`` (LSF
sets it to ``0`` for a job that is not an array element; unset counts as 0):

- scratch work unit: ``<id>`` for index 0, ``<id>_<index>`` for an array
  element, as ``fisheye.cluster.lsf.runtime`` names job scratch;
- record: ``<output_dir>/container_invocation.<id>.<index>.json``;
- exit code: ``<output_dir>/exit_code.<id>.<index>``.

:func:`job_scratch_name`, :func:`record_filename` and
:func:`exit_code_filename` return the same names. An LSF requeue keeps the job
id, so a requeued attempt replaces that job's record and exit code.

Exit codes of the script itself are :data:`EXIT_SCRATCH_UNAVAILABLE`,
:data:`EXIT_RUNTIME_NOT_FOUND`, :data:`EXIT_IMAGE_SHA256_MISMATCH` and
:data:`EXIT_RECORD_FAILED`. The in-container command can return the same
numbers; the exit-code file exists only when the command ran.

The record is runtime-neutral. ``runtime.name`` and ``image.kind`` say which
runtime and which kind of image; a podman invocation would use
``image.kind = "oci"`` with ``reference``, ``digest``, ``expected_digest`` and
``digest_matches`` in place of ``path``, ``sha256``, ``expected_sha256``,
``sha256_matches`` and ``bytes``. Only Apptainer with a ``.sif`` is rendered.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import PurePosixPath
import re
import shlex
from typing import Mapping, Sequence

CONTAINER_INVOCATION_SCHEMA = "palette.container_invocation.v1"

EXIT_SCRATCH_UNAVAILABLE = 90
EXIT_RUNTIME_NOT_FOUND = 91
EXIT_IMAGE_SHA256_MISMATCH = 92
EXIT_RECORD_FAILED = 93

RECORD_BASENAME = "container_invocation"
EXIT_CODE_BASENAME = "exit_code"

CONTAINER_SCRATCH = "/scratchtmp"
CONTAINER_HOME = "/home/palette"

# Set by the script itself; a caller cannot override them through extra_env.
WRAPPER_ENVIRONMENT_NAMES = (
    "YOLO_CONFIG_DIR",
    "MPLCONFIGDIR",
    "TMPDIR",
    "PALETTE_IMAGE_SHA256",
    "PALETTE_CONTAINER_RUNTIME_VERSION",
    "PALETTE_CONTAINER_INVOCATION_RECORD",
)
# Where the container reads the record; run provenance embeds it from there.
CONTAINER_RECORD_PATH = CONTAINER_SCRATCH + "/container_invocation.json"
# Host variables passed through --cleanenv by name.
PASSED_VARIABLE_PATTERN = r"^(LSB_[A-Za-z0-9_]+|LS_JOBPID|CUDA_VISIBLE_DEVICES)$"

_SHA256 = re.compile(r"[0-9a-f]{64}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MOUNT_MODES = ("ro", "rw")


@dataclass(frozen=True)
class BindMount:
    """One host path bound into the container. ``target`` defaults to ``source``."""

    source: str
    target: str | None = None
    mode: str = "ro"


def _job_numbers(job_id: object, job_index: object) -> tuple[str, str]:
    numbers = (str(job_id), str(job_index))
    if not all(number.isascii() and number.isdigit() for number in numbers):
        raise ValueError("job id and job index must be non-negative integers")
    return numbers


def job_scratch_name(job_id: int | str, job_index: int | str = 0) -> str:
    """Name of the scratch directory below the scratch root for one job."""

    job, index = _job_numbers(job_id, job_index)
    return job if index == "0" else f"{job}_{index}"


def record_filename(job_id: int | str, job_index: int | str = 0) -> str:
    """Name of the invocation record the script writes for one job."""

    job, index = _job_numbers(job_id, job_index)
    return f"{RECORD_BASENAME}.{job}.{index}.json"


def exit_code_filename(job_id: int | str, job_index: int | str = 0) -> str:
    """Name of the exit-code file the script writes for one job."""

    job, index = _job_numbers(job_id, job_index)
    return f"{EXIT_CODE_BASENAME}.{job}.{index}"


def _text(value: object, label: str) -> str:
    text = os.fspath(value) if isinstance(value, os.PathLike) else value
    if not isinstance(text, str) or not text:
        raise ValueError(f"{label} must be non-empty text")
    if "\0" in text:
        raise ValueError(f"{label} must not contain a NUL byte")
    return text


def _absolute_path(value: object, label: str) -> str:
    text = _text(value, label)
    if not PurePosixPath(text).is_absolute():
        raise ValueError(f"{label} must be an absolute path: {text!r}")
    return text


def _bind_path(value: object, label: str) -> str:
    text = _absolute_path(value, label)
    # ``-B source:target:mode`` has no escaping for its own separators.
    if ":" in text or "," in text or "\n" in text:
        raise ValueError(f"{label} cannot contain ':' ',' or a newline: {text!r}")
    return text


_RECORD_WRITER = r'''
import json, os, platform, socket, subprocess, sys, time

rest = sys.argv[1:]


def take(count):
    global rest
    head, rest = rest[:count], rest[count:]
    return head


(record_path, schema, runtime_bin, runtime_version, image, actual, expected,
 gpu_requested, home_source, home_target) = take(10)
count = int(take(1)[0])
sources, targets, modes = take(count), take(count), take(count)
count = int(take(1)[0])
passed = take(count)
count = int(take(1)[0])
env_names, env_values = take(count), take(count)
command = rest


def os_name():
    try:
        with open("/etc/os-release") as handle:
            for line in handle:
                key, sep, value = line.strip().partition("=")
                if sep and key == "PRETTY_NAME":
                    return value.strip('"')
    except OSError:
        pass
    return None


def gpu():
    query = ["nvidia-smi", "--query-gpu=index,name,driver_version,uuid", "--format=csv,noheader"]
    try:
        done = subprocess.run(query, capture_output=True, text=True, timeout=30)
    except Exception as exc:
        return [], "nvidia-smi could not run: %s" % exc
    if done.returncode != 0:
        detail = (done.stderr or done.stdout).strip()
        return [], "nvidia-smi exited %d: %s" % (done.returncode, detail)
    return [line.strip() for line in done.stdout.splitlines() if line.strip()], None


try:
    image_bytes = os.path.getsize(image)
except OSError:
    image_bytes = None
devices, gpu_reason = gpu()
record = {
    "schema": schema,
    "record_path": record_path,
    "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "runtime": {
        "name": os.path.basename(runtime_bin),
        "binary": runtime_bin,
        "version": runtime_version or None,
    },
    "image": {
        "kind": "sif",
        "path": image,
        "sha256": actual or None,
        "expected_sha256": expected,
        "sha256_matches": bool(actual) and actual == expected,
        "bytes": image_bytes,
    },
    "command": command,
    "mounts": [
        {"source": source, "target": target, "mode": mode}
        for source, target, mode in zip(sources, targets, modes)
    ],
    "home": {"source": home_source, "target": home_target},
    "passed_variable_names": passed,
    "environment_set": dict(zip(env_names, env_values)),
    "scheduler": {key: value for key, value in sorted(os.environ.items()) if key.startswith("LSB_")},
    "host": {"hostname": socket.gethostname(), "kernel": platform.release(), "os": os_name()},
    "gpu": {
        "requested": gpu_requested == "1",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "devices": devices,
        "unavailable_reason": gpu_reason,
    },
    "user": os.environ.get("USER") or None,
}
partial = record_path + ".partial"
with open(partial, "w") as handle:
    json.dump(record, handle, indent=1)
    handle.write("\n")
os.replace(partial, record_path)
'''.strip("\n")

_HEREDOC_TAG = "PALETTE_CONTAINER_INVOCATION_RECORD"


def render_container_job_script(
    *,
    image_path: str | os.PathLike[str],
    expected_sha256: str,
    mounts: Sequence[BindMount],
    command: Sequence[str],
    output_dir: str | os.PathLike[str],
    extra_env: Mapping[str, str] | None = None,
    gpu: bool = False,
    scratch_root: str | os.PathLike[str] | None = None,
) -> str:
    """Return the text of a self-contained bash job script.

    Args:
        image_path: Absolute path of the ``.sif`` on the compute node.
        expected_sha256: The image's sha256; the script refuses any other file.
        mounts: Host paths to bind. Job scratch is always bound read-write at
            ``/scratchtmp`` in addition to these.
        command: The argv to run inside the container.
        output_dir: Absolute host directory for the record and the exit-code
            file (see the module docstring for their names). It may be shared
            by array elements. It is not bound into the container unless a
            mount covers it.
        extra_env: Variables to set inside the container, as literal values.
        gpu: Pass ``--nv`` only when true.
        scratch_root: Parent of the per-job scratch directory. The default is
            ``/scratch/$USER``, resolved on the node.

    Every caller-supplied string reaches the script through ``shlex.quote``.
    """

    image = _absolute_path(image_path, "image_path")
    if not isinstance(expected_sha256, str) or not _SHA256.fullmatch(expected_sha256):
        raise ValueError("expected_sha256 must be 64 lowercase hex characters")
    out = _absolute_path(output_dir, "output_dir")
    if isinstance(command, (str, bytes)) or not command:
        raise ValueError("command must be a non-empty sequence of arguments")
    argv = list(command)
    for arg in argv:
        if not isinstance(arg, str) or "\0" in arg:
            raise ValueError("command arguments must be text without a NUL byte")
    if not argv[0]:
        raise ValueError("command must name a program")
    if not isinstance(gpu, bool):
        raise ValueError("gpu must be a bool")

    bind_sources: list[str] = []
    bind_targets: list[str] = []
    bind_modes: list[str] = []
    for index, mount in enumerate(mounts):
        if not isinstance(mount, BindMount):
            raise ValueError(f"mounts[{index}] must be a BindMount")
        source = _bind_path(mount.source, f"mounts[{index}].source")
        target = _bind_path(
            mount.source if mount.target is None else mount.target, f"mounts[{index}].target"
        )
        if mount.mode not in _MOUNT_MODES:
            raise ValueError(f"mounts[{index}].mode must be 'ro' or 'rw'")
        for reserved in (CONTAINER_SCRATCH, CONTAINER_HOME):
            if target == reserved or target.startswith(reserved + "/"):
                raise ValueError(f"mounts[{index}].target is reserved for the script: {target!r}")
        bind_sources.append(source)
        bind_targets.append(target)
        bind_modes.append(mount.mode)

    environment: list[tuple[str, str]] = []
    for name, value in (extra_env or {}).items():
        if not isinstance(name, str) or not _ENV_NAME.fullmatch(name):
            raise ValueError(f"extra_env name is not a variable name: {name!r}")
        if name in WRAPPER_ENVIRONMENT_NAMES or re.fullmatch(PASSED_VARIABLE_PATTERN, name):
            raise ValueError(f"extra_env cannot set {name}; the script sets or passes it")
        if not isinstance(value, str) or "\0" in value:
            raise ValueError(f"extra_env[{name!r}] must be text without a NUL byte")
        environment.append((name, value))

    if scratch_root is None:
        scratch_root_line = 'SCRATCH_ROOT="/scratch/${USER:-$(id -un)}"'
    else:
        scratch_root_line = "SCRATCH_ROOT=" + shlex.quote(
            _bind_path(scratch_root, "scratch_root")
        )

    q = shlex.quote
    quoted = lambda values: " ".join(q(value) for value in values)  # noqa: E731
    lines = [
        "#!/bin/bash",
        "# Rendered by fisheye.cluster.container_job. Do not edit; render it again.",
        "set -u",
        f"OUT={q(out)}",
        f"IMAGE={q(image)}",
        f"EXPECTED_SHA256={q(expected_sha256)}",
        scratch_root_line,
        "",
        'JOB_ID="${LSB_JOBID:-}"',
        'JOB_INDEX="${LSB_JOBINDEX:-0}"',
        'case "$JOB_ID" in \'\'|*[!0-9]*) echo "LSB_JOBID is not a job id: \'$JOB_ID\'" >&2; '
        f"exit {EXIT_SCRATCH_UNAVAILABLE};; esac",
        'case "$JOB_INDEX" in \'\'|*[!0-9]*) '
        'echo "LSB_JOBINDEX is not an array index: \'$JOB_INDEX\'" >&2; '
        f"exit {EXIT_SCRATCH_UNAVAILABLE};; esac",
        "# LSF sets LSB_JOBINDEX=0 for a job that is not an array element.",
        'WORK_UNIT="$JOB_ID"',
        '[ "$JOB_INDEX" = 0 ] || WORK_UNIT="${JOB_ID}_${JOB_INDEX}"',
        'SCRATCH="$SCRATCH_ROOT/$WORK_UNIT"',
        f'RECORD="$OUT"/{q(RECORD_BASENAME)}".$JOB_ID.$JOB_INDEX.json"',
        f'EXIT_CODE_FILE="$OUT"/{q(EXIT_CODE_BASENAME)}".$JOB_ID.$JOB_INDEX"',
        'mkdir -p "$SCRATCH/yolo" "$SCRATCH/mpl" "$SCRATCH/home" || '
        f'{{ echo "cannot create $SCRATCH" >&2; exit {EXIT_SCRATCH_UNAVAILABLE}; }}',
        "trap 'rm -rf \"$SCRATCH\"' EXIT",
        'mkdir -p "$OUT" || '
        f'{{ echo "cannot create $OUT" >&2; exit {EXIT_RECORD_FAILED}; }}',
        "# The exit-code file exists only when this attempt's command ran.",
        'rm -f "$EXIT_CODE_FILE"',
        "",
        'RUNTIME_BIN="$(command -v apptainer || command -v singularity || true)"',
        '[ -n "$RUNTIME_BIN" ] || { echo "no apptainer or singularity on $(hostname); PATH=$PATH" >&2; '
        f"exit {EXIT_RUNTIME_NOT_FOUND}; }}",
        'RUNTIME_VERSION="$("$RUNTIME_BIN" --version 2>/dev/null || true)"',
        "ACTUAL_SHA256=\"$(sha256sum < \"$IMAGE\" | cut -d' ' -f1)\"",
        "",
        "# --cleanenv drops the host environment; APPTAINERENV_X sets X inside.",
        "ENV_NAMES=()",
        "ENV_VALUES=()",
        "set_env() {",
        '  export "APPTAINERENV_$1=$2" "SINGULARITYENV_$1=$2"',
        '  ENV_NAMES+=("$1")',
        '  ENV_VALUES+=("$2")',
        "}",
        "PASS_VARS=()",
        "while IFS= read -r name; do",
        '  PASS_VARS+=("$name")',
        '  export "APPTAINERENV_$name=${!name}" "SINGULARITYENV_$name=${!name}"',
        f"done < <(compgen -e | grep -E {q(PASSED_VARIABLE_PATTERN)} | LC_ALL=C sort)",
        f"set_env YOLO_CONFIG_DIR {q(CONTAINER_SCRATCH + '/yolo')}",
        f"set_env MPLCONFIGDIR {q(CONTAINER_SCRATCH + '/mpl')}",
        f"set_env TMPDIR {q(CONTAINER_SCRATCH)}",
        'set_env PALETTE_IMAGE_SHA256 "$ACTUAL_SHA256"',
        'set_env PALETTE_CONTAINER_RUNTIME_VERSION "$RUNTIME_VERSION"',
        f"set_env PALETTE_CONTAINER_INVOCATION_RECORD {q(CONTAINER_RECORD_PATH)}",
        *[f"set_env {q(name)} {q(value)}" for name, value in environment],
        "",
        'MOUNT_SOURCES=("$SCRATCH"' + "".join(f" {q(source)}" for source in bind_sources) + ")",
        f"MOUNT_TARGETS=({quoted([CONTAINER_SCRATCH, *bind_targets])})",
        f"MOUNT_MODES=({quoted(['rw', *bind_modes])})",
        'SCRATCH_HOME="$SCRATCH/home"',
        f"IMAGE_HOME={q(CONTAINER_HOME)}",
        'CMD=("$RUNTIME_BIN" exec'
        + (" --nv" if gpu else "")
        + ' --cleanenv --home "$SCRATCH_HOME:$IMAGE_HOME")',
        'for i in "${!MOUNT_SOURCES[@]}"; do',
        '  CMD+=(-B "${MOUNT_SOURCES[$i]}:${MOUNT_TARGETS[$i]}:${MOUNT_MODES[$i]}")',
        "done",
        f'CMD+=("$IMAGE" {quoted(argv)})',
        "",
        "# The record holds what the container cannot see for itself. It is written",
        "# before the sha256 check so that a refused image is recorded too.",
        f'python3 - "$RECORD" {q(CONTAINER_INVOCATION_SCHEMA)} "$RUNTIME_BIN" "$RUNTIME_VERSION" \\',
        f'  "$IMAGE" "$ACTUAL_SHA256" "$EXPECTED_SHA256" {"1" if gpu else "0"} '
        '"$SCRATCH_HOME" "$IMAGE_HOME" \\',
        '  "${#MOUNT_SOURCES[@]}" "${MOUNT_SOURCES[@]}" "${MOUNT_TARGETS[@]}" "${MOUNT_MODES[@]}" \\',
        '  "${#PASS_VARS[@]}" ${PASS_VARS[@]+"${PASS_VARS[@]}"} \\',
        '  "${#ENV_NAMES[@]}" "${ENV_NAMES[@]}" "${ENV_VALUES[@]}" \\',
        f"  \"${{CMD[@]}}\" <<'{_HEREDOC_TAG}'",
        _RECORD_WRITER,
        _HEREDOC_TAG,
        f'[ $? -eq 0 ] || {{ echo "cannot write $RECORD" >&2; exit {EXIT_RECORD_FAILED}; }}',
        "# The in-container copy; run provenance embeds it in the store it writes.",
        f'cp "$RECORD" "$SCRATCH"/{q(PurePosixPath(CONTAINER_RECORD_PATH).name)} || '
        f'{{ echo "cannot copy $RECORD into $SCRATCH" >&2; exit {EXIT_RECORD_FAILED}; }}',
        "",
        '[ -n "$ACTUAL_SHA256" ] && [ "$ACTUAL_SHA256" = "$EXPECTED_SHA256" ] || '
        '{ echo "image sha256 mismatch: got \'$ACTUAL_SHA256\', expected \'$EXPECTED_SHA256\'" >&2; '
        f"exit {EXIT_IMAGE_SHA256_MISMATCH}; }}",
        '"${CMD[@]}"',
        "rc=$?",
        'echo "$rc" > "$EXIT_CODE_FILE"',
        'exit "$rc"',
        "",
    ]
    return "\n".join(lines)
