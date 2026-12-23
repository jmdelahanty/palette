"""Delete the flat ROI caches a keypoints-only plan built, after it validated.

This is the last job of a ``fisheye.cluster.keypoints.whole_recording`` plan
that built its own caches and asked for them to be removed.  It deletes only
the caches the plan lists as built by it.  A cache that existed before the
plan is never listed and never deleted.

Before anything is deleted it requires, in this order:

- the plan's own cleanup record, with the same allowed root it is run with;
- every listed target to be one whose cache the plan marks as planned and
  produced by one of the plan's cache build jobs;
- a report of the plan's candidate validation that says every target passed;
- each cache to match its planned binding and to lie under the allowed root
  (the preflight of the combined planner's cleanup, reused unchanged).

Without ``--apply`` it reports what it would delete.  It opens no registry.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from fisheye.cluster.keypoints.registry_finalize import (
    REPORT_SCHEMA as VALIDATION_REPORT_SCHEMA,
)
from fisheye.cluster.keypoints.roi_cache import (
    ROI_CACHE_BUILD_RECORD_KEY,
    ROI_CACHE_POLICY_BUILD_MISSING,
)
from fisheye.cluster.keypoints.whole_recording import (
    PLAN_SCHEMA,
    PRODUCER_PLAN_SCHEMA,
)
from fisheye.cluster.lsf import write_json_snapshot
from fisheye.cluster.lsf.runtime import RUNTIME_JOB_ID_TOKEN
from fisheye.cluster.whole_recording_analysis_cache_cleanup import (
    delete_cache_artifacts,
    preflight_cache_cleanup_targets,
)
from fisheye.shared.batch_logging import utc_now

CLEANUP_REPORT_SCHEMA = "palette.whole_recording_keypoint_roi_cache_cleanup.v1"


def _mapping(value: object, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a JSON object.")
    return value


def _plan_built_cache_records(
    plan: Mapping[str, Any], *, allowed_root: Path
) -> tuple[list[dict[str, Any]], Mapping[str, Any]]:
    """Return one cleanup record per cache the plan built, and its cleanup record."""

    build = _mapping(
        plan.get(ROI_CACHE_BUILD_RECORD_KEY), field=ROI_CACHE_BUILD_RECORD_KEY
    )
    if build.get("policy") != ROI_CACHE_POLICY_BUILD_MISSING:
        raise ValueError("This plan built no flat ROI cache; nothing may be deleted.")
    cleanup = build.get("cleanup")
    if not isinstance(cleanup, Mapping):
        raise ValueError("This plan did not schedule a flat ROI cache cleanup.")
    planned_root = Path(str(cleanup.get("allowed_root") or "")).expanduser().resolve()
    if (
        not str(cleanup.get("allowed_root") or "").strip()
        or planned_root != allowed_root
    ):
        raise ValueError(
            f"Cleanup allowed root {allowed_root} differs from the plan's "
            f"{cleanup.get('allowed_root')!r}."
        )
    target_ids = [str(value) for value in cleanup.get("target_ids") or ()]
    if not target_ids or len(set(target_ids)) != len(target_ids):
        raise ValueError("The plan's cleanup record must list unique built targets.")
    if sorted(target_ids) != sorted(
        str(v) for v in build.get("built_target_ids") or ()
    ):
        raise ValueError(
            "The plan's cleanup record does not list exactly the caches it built."
        )
    build_job_keys = {str(value) for value in build.get("build_job_keys") or ()}
    existing_ids = {str(value) for value in build.get("existing_target_ids") or ()}

    raw_targets = plan.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError("Whole-recording plan has no targets.")
    planned_by_id: dict[str, tuple[Mapping[str, Any], Mapping[str, Any]]] = {}
    for index, raw in enumerate(raw_targets, start=1):
        planned = _mapping(raw, field=f"targets[{index}]")
        target = _mapping(planned.get("target"), field=f"targets[{index}].target")
        cache = _mapping(planned.get("cache"), field=f"targets[{index}].cache")
        target_id = str(target.get("target_id") or "").strip()
        if not target_id or target_id in planned_by_id:
            raise ValueError("Plan target ids must be present and unique.")
        planned_by_id[target_id] = (target, cache)

    records: list[dict[str, Any]] = []
    for target_id in target_ids:
        if target_id not in planned_by_id:
            raise ValueError(f"Cleanup lists a target the plan lacks: {target_id!r}.")
        target, cache = planned_by_id[target_id]
        if (
            target_id in existing_ids
            or cache.get("availability") != "planned"
            or str(cache.get("producer_job_key") or "") not in build_job_keys
        ):
            raise ValueError(
                f"Refusing to delete the cache of {target_id!r}: the plan does "
                "not mark it as built by one of its own cache jobs."
            )
        records.append(
            {
                "target_id": target_id,
                "analysis_zarr": target.get("analysis_zarr"),
                "crop_run": cache.get("crop_run"),
                "roi_cache_manifest": cache.get("manifest_path"),
                "roi_cache_payload": cache.get("payload_path"),
                # A cache the plan built has no digest at plan time; the
                # preflight binds it by archive, crop run and contract instead.
                "roi_cache_manifest_sha256": None,
                "roi_cache_contract": {
                    "crop_signature": cache.get("crop_signature"),
                    "crop_revision": cache.get("crop_revision"),
                    "shape": cache.get("shape"),
                    "total_bytes": cache.get("total_bytes"),
                },
            }
        )
    return records, cleanup


def _require_validation_passed(
    plan: Mapping[str, Any], cleanup: Mapping[str, Any], *, plan_path: Path
) -> Path:
    """Return a candidate-validation report that says every target passed."""

    template = str(cleanup.get("validation_report_template") or "").strip()
    if RUNTIME_JOB_ID_TOKEN not in template:
        raise ValueError("The plan's cleanup record names no validation report.")
    target_count = len(plan["targets"])
    candidates = sorted(
        glob.glob(glob.escape(template).replace(RUNTIME_JOB_ID_TOKEN, "*"))
    )
    for candidate in candidates:
        try:
            report = json.loads(Path(candidate).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            isinstance(report, Mapping)
            and report.get("schema") == VALIDATION_REPORT_SCHEMA
            and report.get("status") == "ok"
            and report.get("errors") == []
            and report.get("plan_path") == str(plan_path)
            and report.get("target_count") == target_count
            and report.get("validated_count") == target_count
        ):
            return Path(candidate)
    raise RuntimeError(
        "Refusing flat ROI cache cleanup: no candidate-validation report says "
        f"every target of {plan_path} passed (looked at {len(candidates)})."
    )


def cleanup_plan_built_roi_caches(
    plan_path: Path,
    *,
    allowed_root: Path,
    apply: bool = False,
) -> dict[str, Any]:
    """Plan or execute deletion of the caches one keypoints-only plan built."""

    resolved_plan = plan_path.expanduser().resolve()
    resolved_root = allowed_root.expanduser().resolve()
    plan = _mapping(
        json.loads(resolved_plan.read_text(encoding="utf-8")), field="keypoint plan"
    )
    if plan.get("schema") not in {PLAN_SCHEMA, PRODUCER_PLAN_SCHEMA}:
        raise ValueError(
            f"Unsupported whole-recording keypoint plan schema in {resolved_plan}."
        )
    records, cleanup = _plan_built_cache_records(plan, allowed_root=resolved_root)
    validation_report = _require_validation_passed(
        plan, cleanup, plan_path=resolved_plan
    )
    artifacts = preflight_cache_cleanup_targets(records, allowed_root=resolved_root)
    payload_bytes = sum(item.payload_path.stat().st_size for item in artifacts)
    manifest_bytes = sum(item.manifest_path.stat().st_size for item in artifacts)
    deleted = delete_cache_artifacts(artifacts, allowed_root=resolved_root, apply=apply)
    build = plan[ROI_CACHE_BUILD_RECORD_KEY]
    return {
        "schema": CLEANUP_REPORT_SCHEMA,
        "status": "deleted" if apply else "planned",
        "completed_at_utc": utc_now(),
        "keypoint_plan": str(resolved_plan),
        "allowed_root": str(resolved_root),
        "validation_report": str(validation_report),
        "registry_access": "none",
        "cache_count": len(artifacts),
        "kept_existing_target_ids": list(build.get("existing_target_ids") or ()),
        "payload_bytes": int(payload_bytes),
        "manifest_bytes": int(manifest_bytes),
        "total_bytes": int(payload_bytes + manifest_bytes),
        "artifacts": [item.to_json() for item in artifacts],
        "deleted_paths": deleted,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--allowed-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output-json", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = cleanup_plan_built_roi_caches(
        args.plan, allowed_root=args.allowed_root, apply=bool(args.apply)
    )
    if args.output_json is not None:
        write_json_snapshot(args.output_json, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CLEANUP_REPORT_SCHEMA",
    "cleanup_plan_built_roi_caches",
    "main",
]
