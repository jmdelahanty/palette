"""Write sealed provider-behaviour task files for one campaign.

``python -m fisheye.utils.prepare_provider_behavior_chain_tasks --spec SPEC.json
--tasks-dir DIR [--apply]``

The campaign spec names, once, the exact source runs and output run names
every recording uses. This tool resolves the two per-recording facts a task
must freeze — the position run's manifest digest and the recording's nominal
frame rate — and seals one v4 task per recording with
:func:`fisheye.utils.materialize_provider_behavior_chain.build_receipted_task`.

The optional spec field ``position_body_frame_profile`` names the rule that
joins position rows to body-frame rows. Omitted, tasks are sealed as v4 (the
exact rule: both row sets must be identical). Set to
``position_restricted_to_body_frame_rows.v1``, tasks are sealed as v5 and the
chain drops position rows that have no body-frame row.

It reads recordings and writes only task files. It never resolves ``latest``,
never chooses a run for the operator, and never writes into a recording. All
recordings are prepared before any file is written, so one unusable recording
leaves ``tasks_dir`` untouched. An existing task file is kept when it is
byte-identical and refused when it differs: a different task needs a new
campaign directory.

``workflows/provider_behavior.smk`` drives the resulting directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping, Sequence

SPEC_SCHEMA = "palette.provider_behavior_campaign_spec.v1"
RESULT_SCHEMA = "palette.provider_behavior_campaign_tasks.v1"
EXIT_REFUSED = 65
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SELECTORS = frozenset({"latest", "latest_complete", "latest_pending", "authoritative_run"})
_SPEC_FIELDS = frozenset(
    {
        "schema",
        "campaign_id",
        "recordings_root",
        "recordings",
        "source_runs",
        "protocol_semantic_selection_run",
        "output_runs",
        "arena_id",
        "position_body_frame_profile",
    }
)
_SOURCE_FIELDS = frozenset({"position", "body_frame", "stimulus"})
_OUTPUT_FIELDS = frozenset(
    {
        "tracking",
        "motion",
        "swim_bouts",
        "stimulus_epochs_v1",
        "stimulus_epochs_v2",
        "epoch_summary",
    }
)
POSITION_PREFIX = "analysis/subject_position_runs/observation/"

RecordingFacts = Callable[[Path, str], tuple[str, float]]


class CampaignSpecError(ValueError):
    """The spec or a recording cannot produce a sealed task; nothing was written."""


def _run_name(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value):
        raise CampaignSpecError(f"{label} must be one run name matching {_SAFE_NAME.pattern}")
    if value in _SELECTORS:
        raise CampaignSpecError(f"{label} must name one concrete run, not the selector {value!r}")
    return value


def _names(value: Any, fields: frozenset[str], *, label: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise CampaignSpecError(f"{label} must contain exactly: {', '.join(sorted(fields))}")
    return {key: _run_name(value[key], label=f"{label}.{key}") for key in sorted(fields)}


def parse_spec(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise CampaignSpecError("the campaign spec must be a JSON object")
    if raw.get("schema") != SPEC_SCHEMA:
        raise CampaignSpecError(f"spec schema must be {SPEC_SCHEMA!r}")
    unknown = sorted(set(raw) - _SPEC_FIELDS)
    if unknown:
        raise CampaignSpecError(f"unknown spec field(s): {', '.join(unknown)}")
    root_text = raw.get("recordings_root")
    if not isinstance(root_text, str) or not Path(root_text).is_absolute():
        raise CampaignSpecError("recordings_root must be an absolute path")
    recordings = raw.get("recordings")
    if not isinstance(recordings, list) or not recordings:
        raise CampaignSpecError("recordings must be a non-empty list of recording ids")
    for recording in recordings:
        _run_name(recording, label="a recording id")
    if len(set(recordings)) != len(recordings):
        raise CampaignSpecError("recordings names a recording twice")
    arena_id = raw.get("arena_id", 0)
    if type(arena_id) is not int or arena_id < 0:
        raise CampaignSpecError("arena_id must be an integer >= 0")
    profile = raw.get("position_body_frame_profile")
    if profile is not None:
        from fisheye.utils.materialize_provider_behavior_chain import (
            POSITION_BODY_FRAME_PROFILES,
        )

        if profile not in POSITION_BODY_FRAME_PROFILES:
            raise CampaignSpecError(
                "position_body_frame_profile must be one of: "
                + ", ".join(sorted(POSITION_BODY_FRAME_PROFILES))
            )
    return {
        "position_body_frame_profile": profile,
        "campaign_id": _run_name(raw.get("campaign_id"), label="campaign_id"),
        "recordings_root": Path(root_text),
        "recordings": list(recordings),
        "source_runs": _names(raw.get("source_runs"), _SOURCE_FIELDS, label="source_runs"),
        "protocol_semantic_selection_run": _run_name(
            raw.get("protocol_semantic_selection_run"),
            label="protocol_semantic_selection_run",
        ),
        "output_runs": _names(raw.get("output_runs"), _OUTPUT_FIELDS, label="output_runs"),
        "arena_id": arena_id,
    }


def analysis_zarr_path(recordings_root: Path, recording_id: str) -> Path:
    return recordings_root / recording_id / "zarr" / f"{recording_id}_analysis.zarr"


def read_recording_facts(archive: Path, position_run_path: str) -> tuple[str, float]:
    """The position run's manifest digest and the recording's nominal FPS."""

    from fisheye.analysis_workflows.provider_recording_timing_authority import (
        load_provider_recording_timing_authority,
    )
    from fisheye.analysis_workflows.subject_position_source_handle import (
        load_subject_position_source_handle,
    )

    position = load_subject_position_source_handle(
        archive,
        position_run_path,
        expected_selector_eligible=False,
        use_consolidated=True,
    )
    timing = load_provider_recording_timing_authority(
        archive,
        required=True,
        use_consolidated=True,
    )
    assert timing is not None
    return str(position.manifest_sha256), float(timing.nominal_fps)


def build_tasks(
    spec: Mapping[str, Any],
    *,
    recording_facts: RecordingFacts | None = None,
) -> dict[str, dict[str, Any]]:
    """One sealed task per recording, or ``CampaignSpecError`` naming every failure."""

    recording_facts = recording_facts or read_recording_facts

    from fisheye.utils.materialize_provider_behavior_chain import (
        LINEAR_ONLY_DISPOSITION,
        build_receipted_task,
    )

    position_run_path = POSITION_PREFIX + spec["source_runs"]["position"]
    tasks: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for recording_id in spec["recordings"]:
        archive = analysis_zarr_path(spec["recordings_root"], recording_id)
        try:
            if not archive.is_dir():
                raise FileNotFoundError(f"no analysis Zarr at {archive}")
            manifest_sha256, fps = recording_facts(archive, position_run_path)
            tasks[recording_id] = build_receipted_task(
                {
                    "recording_id": recording_id,
                    "analysis_zarr": str(archive),
                    "source_runs": {
                        "position": {
                            "run_path": position_run_path,
                            "manifest_sha256": manifest_sha256,
                        },
                        "body_frame": spec["source_runs"]["body_frame"],
                        "stimulus": spec["source_runs"]["stimulus"],
                    },
                    "output_runs": dict(spec["output_runs"]),
                    "protocol_semantic_selection_run": spec[
                        "protocol_semantic_selection_run"
                    ],
                    "fps": fps,
                    "arena_id": spec["arena_id"],
                    "metric_disposition": LINEAR_ONLY_DISPOSITION,
                    # Naming the row rule seals a v5 task; omitting it keeps v4.
                    **(
                        {}
                        if spec.get("position_body_frame_profile") is None
                        else {
                            "position_body_frame_profile": spec[
                                "position_body_frame_profile"
                            ]
                        }
                    ),
                }
            )
        except (OSError, ValueError, KeyError) as exc:
            problems.append(f"{recording_id}: {type(exc).__name__}: {exc}")
    if problems:
        raise CampaignSpecError(
            f"{len(problems)} of {len(spec['recordings'])} recording(s) cannot be "
            "prepared:\n  " + "\n  ".join(problems)
        )
    return tasks


def _task_text(task: Mapping[str, Any]) -> str:
    return json.dumps(task, indent=2, sort_keys=True) + "\n"


def write_tasks(tasks: Mapping[str, Mapping[str, Any]], tasks_dir: Path) -> dict[str, str]:
    """Write every task, refusing first if any existing file differs."""

    outcomes: dict[str, str] = {}
    for recording_id, task in tasks.items():
        path = tasks_dir / f"{recording_id}.json"
        if not path.exists():
            outcomes[recording_id] = "written"
        elif path.read_text() == _task_text(task):
            outcomes[recording_id] = "unchanged"
        else:
            raise CampaignSpecError(
                f"{path} already holds a different task; use a new tasks directory"
            )
    tasks_dir.mkdir(parents=True, exist_ok=True)
    for recording_id, outcome in outcomes.items():
        if outcome == "written":
            path = tasks_dir / f"{recording_id}.json"
            temporary = path.with_name(f".{path.name}.tmp")
            temporary.write_text(_task_text(tasks[recording_id]))
            temporary.replace(path)
    return outcomes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="write the task files")
    args = parser.parse_args(argv)
    try:
        spec = parse_spec(json.loads(args.spec.read_text()))
        tasks = build_tasks(spec)
        outcomes = (
            write_tasks(tasks, args.tasks_dir.expanduser().resolve())
            if args.apply
            else {recording_id: "planned" for recording_id in tasks}
        )
    except (OSError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(
        json.dumps(
            {
                "schema": RESULT_SCHEMA,
                "campaign_id": spec["campaign_id"],
                "tasks_dir": str(args.tasks_dir),
                "applied": bool(args.apply),
                "task_count": len(tasks),
                "tasks": {
                    recording_id: {
                        "outcome": outcomes[recording_id],
                        "task_sha256": task["task_sha256"],
                        "fps": task["fps"],
                    }
                    for recording_id, task in tasks.items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CampaignSpecError",
    "SPEC_SCHEMA",
    "analysis_zarr_path",
    "build_tasks",
    "parse_spec",
    "read_recording_facts",
    "write_tasks",
]
