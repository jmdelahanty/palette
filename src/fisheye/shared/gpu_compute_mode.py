"""Best-effort observation of NVIDIA GPU compute modes (an execution-resource fact).

Several processes can open CUDA contexts (for example one NVIDIA hardware
video decoder each) on one GPU only when that GPU is in the ``Default``
(shared) compute mode.  In ``Exclusive_Process`` (the cluster's default for
a GPU job) the second process fails with ``CUDA_ERROR_DEVICE_UNAVAILABLE``.

:func:`probe_gpu_compute_mode` asks ``nvidia-smi`` (no Python dependency) and
returns a tri-state record:

* ``shared``: every considered device reports ``Default``;
* ``not_shared``: at least one considered device reports another mode
  (named in ``not_shared_devices``);
* ``unknown``: the probe could not run, failed, timed out, listed no device or
  a device reported no mode; ``unknown_reason`` says why.

Considered devices: the devices named by ``CUDA_VISIBLE_DEVICES`` when it is
set (passed to ``nvidia-smi -i``, which accepts the same indexes or UUIDs a
CUDA process is given), else every GPU on the host.  A CUDA process opens
ordinal 0 of its visible set, but ``nvidia-smi`` lists devices in PCI order
while CUDA may enumerate them in another order, so the record is
conservative: any considered device not in ``Default`` mode makes the whole
observation ``not_shared``.  The record is execution provenance only; it
never enters a scientific identity or digest.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import os
import subprocess
from typing import Any

GPU_COMPUTE_MODE_SHARED = "shared"
GPU_COMPUTE_MODE_NOT_SHARED = "not_shared"
GPU_COMPUTE_MODE_UNKNOWN = "unknown"
SHARED_COMPUTE_MODE_NAME = "Default"
GPU_COMPUTE_MODE_PROBE_METHOD = "nvidia-smi"
DEFAULT_PROBE_TIMEOUT_SECONDS = 10.0
_QUERY = ("nvidia-smi", "--query-gpu=index,uuid,compute_mode", "--format=csv,noheader")
_NO_DEVICE_SELECTORS = {"", "-1", "NoDevFiles"}


def unknown_gpu_compute_mode(reason: str, *, method: str = GPU_COMPUTE_MODE_PROBE_METHOD) -> dict[str, Any]:
    """An ``unknown`` observation with ``reason`` (no device was observed)."""

    return {
        "status": GPU_COMPUTE_MODE_UNKNOWN,
        "method": method,
        "command": None,
        "unknown_reason": str(reason),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_scope": None,
        "devices": [],
        "not_shared_devices": [],
    }


def probe_gpu_compute_mode(
    *,
    environ: Mapping[str, str] | None = None,
    run: Callable[..., Any] = subprocess.run,
    timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Observe the compute mode of the GPUs a CUDA process here would see; never raises."""

    env = os.environ if environ is None else environ
    visible = env.get("CUDA_VISIBLE_DEVICES")
    record: dict[str, Any] = {
        "status": GPU_COMPUTE_MODE_UNKNOWN,
        "method": GPU_COMPUTE_MODE_PROBE_METHOD,
        "command": None,
        "unknown_reason": None,
        "cuda_visible_devices": visible,
        "device_scope": None,
        "devices": [],
        "not_shared_devices": [],
    }
    command = list(_QUERY)
    if visible is not None:
        if visible.strip() in _NO_DEVICE_SELECTORS:
            record["device_scope"] = "cuda_visible_devices"
            record["unknown_reason"] = f"CUDA_VISIBLE_DEVICES={visible!r} makes no GPU visible to CUDA."
            return record
        command.extend(["-i", visible.strip()])
        record["device_scope"] = "cuda_visible_devices"
    else:
        record["device_scope"] = "all_host_gpus (CUDA_VISIBLE_DEVICES is not set; conservative)"
    record["command"] = " ".join(command)
    try:
        done = run(command, capture_output=True, text=True, timeout=float(timeout_seconds), check=False)
    except FileNotFoundError:
        record["unknown_reason"] = "nvidia-smi was not found on PATH."
        return record
    except subprocess.TimeoutExpired:
        record["unknown_reason"] = f"nvidia-smi did not answer within {float(timeout_seconds):g} s."
        return record
    except Exception as exc:  # noqa: BLE001 - best effort; the reason is recorded
        record["unknown_reason"] = f"nvidia-smi could not run: {type(exc).__name__}: {exc}"
        return record
    if done.returncode != 0:
        detail = " ".join(str(done.stderr or done.stdout or "").split())
        record["unknown_reason"] = f"nvidia-smi exited {done.returncode}: {detail[:500]}"
        return record
    devices: list[dict[str, Any]] = []
    for line in str(done.stdout or "").splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3:
            record["unknown_reason"] = f"Unparseable nvidia-smi line: {line.strip()!r}"
            return record
        index, uuid, mode = fields
        if mode == SHARED_COMPUTE_MODE_NAME:
            status = GPU_COMPUTE_MODE_SHARED
        elif not mode or mode.startswith("["):  # "[N/A]", "[Not Supported]"
            status = GPU_COMPUTE_MODE_UNKNOWN
        else:
            status = GPU_COMPUTE_MODE_NOT_SHARED
        devices.append({"index": index, "uuid": uuid, "compute_mode": mode, "status": status})
    record["devices"] = devices
    record["not_shared_devices"] = [device for device in devices if device["status"] == GPU_COMPUTE_MODE_NOT_SHARED]
    if record["not_shared_devices"]:
        record["status"] = GPU_COMPUTE_MODE_NOT_SHARED
    elif not devices:
        record["unknown_reason"] = "nvidia-smi listed no GPU."
    elif any(device["status"] == GPU_COMPUTE_MODE_UNKNOWN for device in devices):
        record["unknown_reason"] = "A GPU reported no compute mode."
    else:
        record["status"] = GPU_COMPUTE_MODE_SHARED
    return record


__all__ = [
    "DEFAULT_PROBE_TIMEOUT_SECONDS",
    "GPU_COMPUTE_MODE_NOT_SHARED",
    "GPU_COMPUTE_MODE_PROBE_METHOD",
    "GPU_COMPUTE_MODE_SHARED",
    "GPU_COMPUTE_MODE_UNKNOWN",
    "SHARED_COMPUTE_MODE_NAME",
    "probe_gpu_compute_mode",
    "unknown_gpu_compute_mode",
]
