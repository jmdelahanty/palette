"""Planner option: plan the registry job, or defer it to one workstation rescan.

``job`` (the default) keeps each planner's registry job exactly as before.
``none`` leaves that one job out of the LSF plan and records, in the plan
JSON, that the registry update was deferred to a single workstation-side
``fisheye.utils.registry_rescan --reconcile-step-status`` over the listed
analysis Zarrs.  Nothing here writes or opens a registry.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

REGISTRY_UPDATE_JOB = "job"
REGISTRY_UPDATE_NONE = "none"
REGISTRY_UPDATE_CHOICES = (REGISTRY_UPDATE_JOB, REGISTRY_UPDATE_NONE)
DEFERRED_REGISTRY_UPDATE_SCHEMA_ID = "palette.deferred_registry_update"
DEFERRED_REGISTRY_UPDATE_SCHEMA_VERSION = 1
DEFERRED_REGISTRY_UPDATE_KEY = "deferred_registry_update"


def normalize_registry_update(value: object) -> str:
    """Return ``job`` or ``none``; refuse anything else."""

    text = str(value).strip().lower() if isinstance(value, str) else None
    if text not in REGISTRY_UPDATE_CHOICES:
        raise ValueError(
            f"registry_update must be one of {REGISTRY_UPDATE_CHOICES}; got {value!r}."
        )
    return text


def add_registry_update_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--registry-update",
        choices=REGISTRY_UPDATE_CHOICES,
        default=REGISTRY_UPDATE_JOB,
        help=(
            "job (default): plan this workflow's registry job as before. none: "
            "plan no registry job; the plan JSON lists the analysis Zarrs for one "
            "workstation-side registry_rescan --reconcile-step-status."
        ),
    )


def deferred_registry_update_record(
    *,
    registry_path: str | Path,
    analysis_zarrs: Sequence[str | Path],
    omitted_job_keys: Sequence[str],
) -> dict[str, Any]:
    """Plan-JSON record of a registry update left to the workstation."""

    zarrs = list(dict.fromkeys(str(path) for path in analysis_zarrs))
    if not zarrs:
        raise ValueError("A deferred registry update needs at least one analysis Zarr.")
    registry = str(registry_path)
    return {
        "schema_id": DEFERRED_REGISTRY_UPDATE_SCHEMA_ID,
        "schema_version": DEFERRED_REGISTRY_UPDATE_SCHEMA_VERSION,
        "registry_update": REGISTRY_UPDATE_NONE,
        "status": "deferred_to_workstation_rescan",
        "omitted_registry_job_keys": list(omitted_job_keys),
        "registry": registry,
        "analysis_zarrs": zarrs,
        "rescan_argv": [
            "scripts/py",
            "-m",
            "fisheye.utils.registry_rescan",
            "--registry",
            registry,
            "--fail-on-error",
            "--reconcile-step-status",
            *zarrs,
        ],
    }


__all__ = [
    "DEFERRED_REGISTRY_UPDATE_KEY",
    "DEFERRED_REGISTRY_UPDATE_SCHEMA_ID",
    "DEFERRED_REGISTRY_UPDATE_SCHEMA_VERSION",
    "REGISTRY_UPDATE_CHOICES",
    "REGISTRY_UPDATE_JOB",
    "REGISTRY_UPDATE_NONE",
    "add_registry_update_argument",
    "deferred_registry_update_record",
    "normalize_registry_update",
]
