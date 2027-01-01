#!/usr/bin/env python3
"""Build and consume hash-bound pytest per-file duration baselines.

Sharding costs a test file by its recorded p75 runtime. A file edited since the
baseline was recorded keeps that runtime (see ``recorded_duration_seconds``);
only a file with no entry falls back to the source-size proxy, and no proxy
predicts those well, so refresh the baseline when ``--report`` shows many.

Refresh from the newest successful CI runs (needs an authenticated ``gh``).
Only full runs succeed and upload shard timings (docs/ci_modes.md): a fast
per-pull-request run skips the shards and ends with ``ci-required`` failing,
so it is never picked up here::

    scripts/py scripts/ci_pytest_timings.py --latest-successful-runs 6 \
        --skip-missing --source-ref "$(git rev-parse HEAD)" \
        --recorded-at-utc "$(date -u +%Y-%m-%dT%H:%M:%SZ)"

Report coverage of the current checkout (no network; low coverage never
fails, a corrupt baseline does, as it does in the shards)::

    scripts/py scripts/ci_pytest_timings.py --report
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
from typing import Mapping, Sequence


SCHEMA_ID = "palette.ci_pytest_duration_baseline"
SCHEMA_VERSION = 1
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE_PATH = Path(__file__).with_name(
    "ci_pytest_duration_baseline.json"
)
CI_WORKFLOW_FILE = "ci.yml"
DURATION_ARTIFACT_PATTERN = "pytest-duration-shard-*"
# Share of test files with no recorded runtime above which ``--report`` asks
# for a refresh. On 2026-12-24 the 21% of files with no entry held 36% of the
# measured test time and the longest shard ran 30 minutes instead of 19.
UNRECORDED_WARNING_FRACTION = 0.05

# Thin collector modules schedule unchanged cases from one non-collected helper.
# Include that helper in their effective source identity so timing evidence goes
# stale when the expensive case implementation changes.
RUNTIME_DEPENDENCIES_BY_TEST = {
    path: ("tests/unit/fisheye/refine_online_coordinate_contract_cases.py",)
    for path in (
        "tests/unit/fisheye/test_refine_online_coordinate_completion_validation.py",
        "tests/unit/fisheye/test_refine_online_coordinate_lifecycle_guards.py",
        "tests/unit/fisheye/test_refine_online_coordinate_lifecycle_rollback.py",
        "tests/unit/fisheye/test_refine_online_coordinate_loading.py",
        "tests/unit/fisheye/test_refine_online_coordinate_publication.py",
    )
}
RUNTIME_DEPENDENCIES_BY_TEST.update(
    {
        path: ("tests/unit/fisheye/mask_tail_apply_refresh_cases.py",)
        for path in (
            "tests/unit/fisheye/test_mask_tail_apply_refresh.py",
            "tests/unit/fisheye/test_mask_tail_apply_refresh_acceptance.py",
            "tests/unit/fisheye/test_mask_tail_apply_refresh_browser_tasks.py",
            "tests/unit/fisheye/test_mask_tail_apply_refresh_keypoint_batch.py",
        )
    }
)


def _sha256_file(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.digest()


def runtime_source_sha256(path: Path, *, repository_root: Path) -> str:
    """Hash one collector and any declared runtime-bearing helper modules."""

    repository_root = repository_root.resolve()
    relative = path.resolve().relative_to(repository_root).as_posix()
    sources = (relative, *RUNTIME_DEPENDENCIES_BY_TEST.get(relative, ()))
    digest = hashlib.sha256()
    for source in sources:
        source_path = repository_root / source
        encoded = source.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
        digest.update(_sha256_file(source_path))
    return digest.hexdigest()


def load_duration_baseline(path: Path = DEFAULT_BASELINE_PATH) -> dict[str, object]:
    """Load and minimally validate one checked-in duration baseline."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_id") != SCHEMA_ID
        or payload.get("schema_version") != SCHEMA_VERSION
        or not isinstance(payload.get("files"), dict)
    ):
        raise ValueError(f"Invalid pytest duration baseline schema: {path}")
    for relative, record in payload["files"].items():
        normalized = PurePosixPath(relative)
        if (
            not isinstance(relative, str)
            or normalized.is_absolute()
            or ".." in normalized.parts
            or not isinstance(record, dict)
        ):
            raise ValueError(f"Invalid pytest duration baseline path: {relative!r}")
        duration = record.get("duration_seconds_p75")
        if (
            not isinstance(duration, (int, float))
            or not math.isfinite(float(duration))
            or duration < 0
            or not isinstance(record.get("source_sha256"), str)
        ):
            raise ValueError(f"Invalid pytest duration record: {relative!r}")
    return payload


def _baseline_record(
    path: Path,
    *,
    repository_root: Path,
    baseline: Mapping[str, object],
) -> Mapping[str, object] | None:
    try:
        relative = path.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError:
        return None
    files = baseline.get("files")
    if not isinstance(files, Mapping):
        return None
    record = files.get(relative)
    return record if isinstance(record, Mapping) else None


def measured_duration_seconds(
    path: Path,
    *,
    repository_root: Path,
    baseline: Mapping[str, object],
) -> float | None:
    """Return hash-current p75 runtime, or ``None`` when stale or unrecorded."""

    record = _baseline_record(path, repository_root=repository_root, baseline=baseline)
    if record is None:
        return None
    if record.get("source_sha256") != runtime_source_sha256(
        path,
        repository_root=repository_root,
    ):
        return None
    duration = float(record["duration_seconds_p75"])
    return max(0.05, duration)


def recorded_duration_seconds(
    path: Path,
    *,
    repository_root: Path,
    baseline: Mapping[str, object],
) -> float | None:
    """Return the recorded p75 runtime even when the source has since changed.

    Scheduling only. Against six CI runs on 2026-12-24, the 129 files edited
    since the 2026-09-24 baseline were mis-costed by 5,536 s in total by the
    source-size proxy and by 392 s by their stale recorded runtime.
    """

    record = _baseline_record(path, repository_root=repository_root, baseline=baseline)
    if record is None:
        return None
    return max(0.05, float(record["duration_seconds_p75"]))


def baseline_coverage(
    test_files: Sequence[Path],
    *,
    repository_root: Path,
    baseline: Mapping[str, object],
) -> dict[str, list[str]]:
    """Classify test files as ``current``, ``stale`` or ``unrecorded``."""

    repository_root = repository_root.resolve()
    coverage: dict[str, list[str]] = {"current": [], "stale": [], "unrecorded": []}
    for path in test_files:
        relative = path.resolve().relative_to(repository_root).as_posix()
        arguments = {"repository_root": repository_root, "baseline": baseline}
        if measured_duration_seconds(path, **arguments) is not None:
            coverage["current"].append(relative)
        elif recorded_duration_seconds(path, **arguments) is not None:
            coverage["stale"].append(relative)
        else:
            coverage["unrecorded"].append(relative)
    return coverage


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("Cannot compute a percentile of no values")
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def build_duration_baseline(
    summary_paths: Sequence[Path],
    *,
    repository_root: Path,
    source_ref: str,
    recorded_at_utc: str,
    excluded_paths: Sequence[str] = (),
    skip_missing: bool = False,
    run_ids: Sequence[str] = (),
) -> dict[str, object]:
    """Build a deterministic p50/p75 baseline from shard summary artifacts.

    ``run_ids`` names the CI runs the summaries were downloaded from; it is
    recorded so the baseline can be rebuilt. Summaries passed as local files
    carry no run identity and leave it empty.
    """

    if not summary_paths:
        raise ValueError("At least one duration summary is required")
    durations: defaultdict[str, list[float]] = defaultdict(list)
    case_counts: defaultdict[str, list[int]] = defaultdict(list)
    for summary_path in summary_paths:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            summary.get("schema_id") != "palette.ci_pytest_file_durations"
            or summary.get("schema_version") != 1
            or not isinstance(summary.get("files"), dict)
        ):
            raise ValueError(f"Invalid pytest duration summary: {summary_path}")
        for relative, record in summary["files"].items():
            durations[relative].append(float(record["duration_seconds"]))
            case_counts[relative].append(int(record["testcase_count"]))

    repository_root = repository_root.resolve()
    files: dict[str, object] = {}
    excluded = set(excluded_paths)
    for relative in sorted(durations):
        if relative in excluded:
            continue
        path = repository_root / relative
        if not path.is_file():
            if skip_missing:
                # Pull-request runs time files that are not in this checkout.
                continue
            raise FileNotFoundError(f"Timed pytest collector is missing: {relative}")
        files[relative] = {
            "source_sha256": runtime_source_sha256(
                path,
                repository_root=repository_root,
            ),
            "source_bytes": path.stat().st_size,
            "testcase_count": max(case_counts[relative]),
            "sample_count": len(durations[relative]),
            "duration_seconds_p50": round(_percentile(durations[relative], 0.5), 6),
            "duration_seconds_p75": round(_percentile(durations[relative], 0.75), 6),
        }
    return {
        "schema_id": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "selection": {
            "marker_expression": "not gpu",
            "python_major_minor": "3.11",
            "junit_duration_report": "total",
        },
        "generated_from": {
            "recorded_at_utc": recorded_at_utc,
            "source_ref": source_ref,
            "ci_run_ids": sorted({int(run_id) for run_id in run_ids}),
            "summary_count": len(summary_paths),
            "minimum_file_sample_count": min(
                (int(record["sample_count"]) for record in files.values()),
                default=0,
            ),
        },
        "files": files,
    }


def _gh(arguments: Sequence[str]) -> str:
    return subprocess.run(
        ["gh", *arguments],
        check=True,
        capture_output=True,
        text=True,
        cwd=REPOSITORY_ROOT,
    ).stdout


def latest_successful_run_ids(count: int) -> list[str]:
    """Return the newest ``count`` successful CI run IDs of this repository."""

    if count <= 0:
        raise ValueError("count must be positive")
    listing = _gh(
        [
            "run", "list", "--workflow", CI_WORKFLOW_FILE, "--status", "success",
            "--limit", str(count), "--json", "databaseId",
        ]
    )
    return [str(run["databaseId"]) for run in json.loads(listing)]


def download_run_summaries(run_ids: Sequence[str], directory: Path) -> list[Path]:
    """Download the per-shard duration summaries of the given CI runs."""

    summaries: list[Path] = []
    for run_id in run_ids:
        if not run_id.isdigit():
            raise ValueError(f"Invalid CI run ID: {run_id!r}")
        target = directory / run_id
        _gh(
            [
                "run", "download", run_id, "--pattern", DURATION_ARTIFACT_PATTERN,
                "--dir", str(target),
            ]
        )
        found = sorted(target.glob("*/pytest-shard-*.json"))
        if not found:
            raise FileNotFoundError(f"CI run {run_id} has no duration summaries")
        summaries.extend(found)
    return summaries


def report_coverage(
    test_files: Sequence[Path],
    *,
    repository_root: Path,
    baseline: Mapping[str, object],
) -> str:
    """Describe how much of the checkout the baseline covers.

    Low coverage is reported, never raised. ``--report`` still exits nonzero
    on a baseline that ``load_duration_baseline`` rejects (unreadable JSON,
    wrong schema, an invalid record), exactly as the test shards do.
    """

    coverage = baseline_coverage(
        test_files, repository_root=repository_root, baseline=baseline
    )
    generated = baseline.get("generated_from")
    recorded_at = (
        generated.get("recorded_at_utc") if isinstance(generated, Mapping) else None
    )
    counts = ", ".join(f"{len(paths)} {name}" for name, paths in coverage.items())
    lines = [
        f"pytest duration baseline recorded {recorded_at}: "
        f"{len(test_files)} test files, {counts}"
    ]
    unrecorded = len(coverage["unrecorded"])
    if unrecorded > UNRECORDED_WARNING_FRACTION * len(test_files):
        prefix = "::warning::" if os.environ.get("GITHUB_ACTIONS") == "true" else ""
        lines.append(
            f"{prefix}{unrecorded} of {len(test_files)} test files have no recorded "
            "runtime, so CI shards are balanced by source size for them; refresh "
            "scripts/ci_pytest_duration_baseline.json (see scripts/ci_pytest_timings.py)"
        )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--summary", type=Path, action="append", default=[])
    parser.add_argument(
        "--run-id",
        action="append",
        default=[],
        help="CI run whose duration artifacts are downloaded with gh.",
    )
    parser.add_argument(
        "--latest-successful-runs",
        type=int,
        default=0,
        metavar="N",
        help="Also use the newest N successful CI runs.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--source-ref")
    parser.add_argument("--recorded-at-utc")
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Ignore timed files that are not in this checkout.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print baseline coverage of this checkout; fails only on a "
        "corrupt baseline.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.report:
        baseline = (
            load_duration_baseline(args.output)
            if args.output.is_file()
            else {"files": {}}
        )
        test_files = sorted((REPOSITORY_ROOT / "tests").rglob("test_*.py"))
        print(
            report_coverage(
                test_files, repository_root=REPOSITORY_ROOT, baseline=baseline
            )
        )
        return 0
    if not args.source_ref or not args.recorded_at_utc:
        parser.error("--source-ref and --recorded-at-utc are required")
    run_ids = list(args.run_id)
    if args.latest_successful_runs:
        run_ids.extend(
            run_id
            for run_id in latest_successful_run_ids(args.latest_successful_runs)
            if run_id not in run_ids
        )
    if not args.summary and not run_ids:
        parser.error("give --summary, --run-id or --latest-successful-runs")
    with tempfile.TemporaryDirectory() as download_root:
        summaries = [
            *args.summary,
            *download_run_summaries(run_ids, Path(download_root)),
        ]
        payload = build_duration_baseline(
            summaries,
            repository_root=REPOSITORY_ROOT,
            source_ref=args.source_ref,
            recorded_at_utc=args.recorded_at_utc,
            excluded_paths=args.exclude,
            skip_missing=args.skip_missing,
            run_ids=run_ids,
        )
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
