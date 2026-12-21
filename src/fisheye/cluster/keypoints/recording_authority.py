"""Job commands that activate a recording's keypoint bundle and publish its successor.

The whole-recording planner runs these two commands, in this order, after the
job that publishes the four keypoint-v2 members and before subject-mask
finalization, so that masks are assigned from a keypoint coordinate successor
(the direct assignment profile).  Neither command re-implements activation or
successor logic:

``activation``
    Runs the existing ``fisheye.utils.activate_keypoint_v2_bundle`` command in
    plan mode and then, in the same process and with nothing in between that
    writes the archive, applies that exact plan file.  Before planning it reads
    the root authority directly (unconsolidated) and refuses an in-flight or
    crashed activation lease, and refuses to replace a different active bundle
    unless ``--replace-active-raw-run`` names that bundle's raw member.  Running
    it again once its bundle is active is a no-op success.

``successor``
    Waits (bounded) until the root authority read directly names exactly the
    planned bundle, then runs the existing
    ``fisheye.utils.publish_keypoint_coordinate_successor`` command in inspect
    mode and then with ``--apply``.  An existing target run is accepted only
    when it already is a complete successor of the planned raw member under the
    current authority; anything else is refused and nothing is deleted.

Both commands write their JSON documents under the plan's run root and write
no registry rows.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from fisheye.shared.json_safety import write_json_atomic
from fisheye.shared.zarr.keypoint_bundle_activation import (
    KEYPOINT_BUNDLE_AUTHORITY_ATTR,
    KEYPOINT_BUNDLE_AUTHORITY_GENERATION_ATTR,
    KEYPOINT_BUNDLE_AUTHORITY_LEASE_ATTR,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr_io import open_zarr_root

ACTIVATION_RESULT_SCHEMA_ID = "palette.whole_recording.keypoint_bundle_activation_job"
SUCCESSOR_RESULT_SCHEMA_ID = "palette.whole_recording.keypoint_coordinate_successor_job"
RESULT_SCHEMA_VERSION = 1
SUCCESSOR_RUN_PREFIX = "keypoints_coordinate_successor_"
RAW_RUN_PREFIX = "keypoints_"
MEMBER_ROLES = ("raw_keypoints", "keypoint_quality", "refined_keypoints", "body_frame")
# Bounded wait for the root authority written by the activation job to become
# visible to a job that started on another NFS client.  Close-to-open
# consistency normally makes it visible on the first read.
DEFAULT_AUTHORITY_VISIBILITY_ATTEMPTS = 6
DEFAULT_AUTHORITY_VISIBILITY_DELAY_SECONDS = 5.0
LEASE_RECOVERY_INSTRUCTIONS = (
    "A previous keypoint bundle activation died after taking its lease (root "
    "attribute 'keypoint_bundle_authority_lease'). Nothing was changed. Manual "
    "recovery: confirm no activation process is still running for this archive, "
    "then, holding the archive publication lock, remove only that root attribute "
    "(the lease is added on top of the prior attributes, so the prior authority "
    "and generation are left as they were), reconsolidate the root, check that "
    "the direct and consolidated views agree, and re-run this job."
)


class KeypointAuthorityJobRefused(RuntimeError):
    """The archive's authority state does not permit this job to proceed."""


def keypoint_coordinate_successor_run_name(raw_run: str) -> str:
    """Deterministic successor name for a whole-recording raw keypoint run.

    ``keypoints_<label>`` becomes ``keypoints_coordinate_successor_<label>``,
    the same form the clipped planner's canonical chain uses.
    """

    text = str(raw_run).strip()
    if not text.startswith(RAW_RUN_PREFIX) or len(text) == len(RAW_RUN_PREFIX):
        raise ValueError(
            f"Raw keypoint run {raw_run!r} does not have the planner's "
            f"{RAW_RUN_PREFIX!r} form."
        )
    if text.startswith(SUCCESSOR_RUN_PREFIX):
        raise ValueError(f"Raw keypoint run {raw_run!r} is already a successor name.")
    return SUCCESSOR_RUN_PREFIX + text[len(RAW_RUN_PREFIX) :]


def read_root_attrs_direct(analysis_zarr: Path) -> dict[str, Any]:
    """Root attributes from the direct ``zarr.json`` (never the consolidated view)."""

    root = open_zarr_root(
        Path(analysis_zarr).expanduser().resolve(), mode="r", use_consolidated=False
    )
    return dict(root.attrs)


def authority_summary(attrs: Mapping[str, Any]) -> dict[str, Any] | None:
    """Compact, digest-bound record of the root keypoint bundle authority."""

    authority = attrs.get(KEYPOINT_BUNDLE_AUTHORITY_ATTR)
    if authority is None:
        return None
    if not isinstance(authority, Mapping):
        raise KeypointAuthorityJobRefused("Root keypoint bundle authority is malformed.")
    members = authority.get("members")
    crop = authority.get("crop")
    run_ids: dict[str, Any] = {}
    for role in MEMBER_ROLES:
        member = members.get(role) if isinstance(members, Mapping) else None
        run_ids[role] = member.get("run_id") if isinstance(member, Mapping) else None
    return {
        "raw_run": run_ids["raw_keypoints"],
        "member_run_ids": run_ids,
        "crop_run": crop.get("run_id") if isinstance(crop, Mapping) else None,
        "generation": attrs.get(KEYPOINT_BUNDLE_AUTHORITY_GENERATION_ATTR),
        "authority_digest": canonical_json_sha256(dict(authority)),
    }


def _planned_members(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "member_run_ids": {
            "raw_keypoints": args.raw_run,
            "keypoint_quality": args.quality_run,
            "refined_keypoints": args.refined_run,
            "body_frame": args.body_frame_run,
        },
        "crop_run": args.crop_run,
    }


def _is_planned_bundle(summary: Mapping[str, Any] | None, planned: Mapping[str, Any]) -> bool:
    return bool(
        summary is not None
        and summary.get("member_run_ids") == planned["member_run_ids"]
        and summary.get("crop_run") == planned["crop_run"]
    )


def _member_flags(args: argparse.Namespace) -> list[str]:
    return [
        "--crop-run",
        args.crop_run,
        "--raw-run",
        args.raw_run,
        "--quality-run",
        args.quality_run,
        "--refined-run",
        args.refined_run,
        "--body-frame-run",
        args.body_frame_run,
    ]


def run_activation(args: argparse.Namespace) -> dict[str, Any]:
    """Guard, plan and apply one keypoint bundle activation inside one job."""

    from fisheye.utils import activate_keypoint_v2_bundle as activation_cli

    archive = Path(args.analysis_zarr).expanduser().resolve()
    planned = _planned_members(args)
    attrs = read_root_attrs_direct(archive)
    if KEYPOINT_BUNDLE_AUTHORITY_LEASE_ATTR in attrs:
        raise KeypointAuthorityJobRefused(LEASE_RECOVERY_INSTRUCTIONS)
    prior = authority_summary(attrs)
    replace = str(args.replace_active_raw_run or "").strip() or None
    if prior is None:
        decision = "no_prior_authority"
        if replace is not None:
            raise KeypointAuthorityJobRefused(
                f"--replace-active-raw-run {replace!r} was given but no keypoint "
                "bundle is active; the archive changed after planning."
            )
    elif _is_planned_bundle(prior, planned):
        decision = "planned_bundle_already_active"
    elif replace is not None and replace == prior["raw_run"]:
        decision = "replace_named_active_bundle"
    else:
        raise KeypointAuthorityJobRefused(
            f"Keypoint bundle with raw member {prior['raw_run']!r} is active in "
            f"{archive}; replacing it requires --replace-active-raw-run to name "
            "exactly that raw run (re-plan with --replace-active-keypoint-raw-run)."
        )

    plan_json = Path(args.plan_json).expanduser().resolve()
    apply_json = Path(args.apply_json).expanduser().resolve()
    base_argv = [str(archive), *_member_flags(args)]
    # Plan and apply are adjacent: nothing between them writes the archive.
    activation_cli.main([*base_argv, "--result-json", str(plan_json)])
    plan = json.loads(plan_json.read_text(encoding="utf-8"))
    payload = plan.get("payload") if isinstance(plan, Mapping) else None
    expected_prior_digest = prior["authority_digest"] if prior is not None else None
    if (
        not isinstance(payload, Mapping)
        or payload.get("prior_authority_present") is not (prior is not None)
        or payload.get("prior_authority_digest") != expected_prior_digest
    ):
        raise KeypointAuthorityJobRefused(
            "The root keypoint authority changed between the replacement check "
            "and the activation plan; nothing was activated."
        )
    activation_cli.main(
        [
            *base_argv,
            "--result-json",
            str(apply_json),
            "--apply",
            "--reviewed-plan",
            str(plan_json),
        ]
    )
    applied = json.loads(apply_json.read_text(encoding="utf-8"))
    status = applied.get("status") if isinstance(applied, Mapping) else None
    if status not in {"activated", "already_active"}:
        raise KeypointAuthorityJobRefused(f"Unexpected activation status {status!r}.")
    after = authority_summary(read_root_attrs_direct(archive))
    if not _is_planned_bundle(after, planned):
        raise KeypointAuthorityJobRefused(
            "The direct root authority does not name the planned bundle after activation."
        )
    consolidated = open_zarr_root(archive, mode="r", use_consolidated=True)
    consolidated_summary = authority_summary(dict(consolidated.attrs))
    if consolidated_summary != after:
        raise KeypointAuthorityJobRefused(
            "Consolidated root metadata does not show the activated keypoint "
            "authority; the published visibility step is incomplete."
        )
    return {
        "schema_id": ACTIVATION_RESULT_SCHEMA_ID,
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": status,
        "activation_performed": status == "activated",
        "analysis_zarr": str(archive),
        "planned_bundle": planned,
        "prior_authority": prior,
        "replacement_decision": decision,
        "replace_active_raw_run": replace,
        "authority_after": after,
        "plan_json": str(plan_json),
        "plan_payload_digest": plan.get("payload_digest"),
        "apply_json": str(apply_json),
        "consolidated_metadata_verified": True,
        "registry_updated": False,
        "plan_id": args.plan_id,
        "job_key": args.job_key,
    }


def wait_for_planned_authority(
    archive: Path,
    planned: Mapping[str, Any],
    *,
    attempts: int = DEFAULT_AUTHORITY_VISIBILITY_ATTEMPTS,
    delay_seconds: float = DEFAULT_AUTHORITY_VISIBILITY_DELAY_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Return the direct root authority once it names the planned bundle."""

    attempts = max(1, int(attempts))
    observed: dict[str, Any] | None = None
    lease = False
    for attempt in range(attempts):
        attrs = read_root_attrs_direct(archive)
        lease = KEYPOINT_BUNDLE_AUTHORITY_LEASE_ATTR in attrs
        observed = authority_summary(attrs)
        if not lease and _is_planned_bundle(observed, planned):
            return observed
        if attempt + 1 < attempts:
            sleep_fn(float(delay_seconds))
    if lease:
        raise KeypointAuthorityJobRefused(LEASE_RECOVERY_INSTRUCTIONS)
    if observed is None:
        raise KeypointAuthorityJobRefused(
            f"No keypoint bundle authority is visible in {archive} after "
            f"{attempts} direct reads; the activation job's commit is missing "
            "or not yet visible on this node."
        )
    raise KeypointAuthorityJobRefused(
        f"The active keypoint bundle in {archive} has raw member "
        f"{observed.get('raw_run')!r}, not the planned "
        f"{planned['member_run_ids']['raw_keypoints']!r}; refusing to publish a "
        "successor from another bundle."
    )


def _existing_successor(
    archive: Path, *, successor_run: str, raw_run: str
) -> dict[str, Any]:
    from fisheye.shared.subject_position_keypoint_source import (
        load_keypoint_coordinate_successor_admission,
    )

    run_path = f"keypoints_runs/{successor_run}"
    try:
        admission = load_keypoint_coordinate_successor_admission(
            archive, run_path=run_path
        )
    except Exception as exc:
        raise KeypointAuthorityJobRefused(
            f"{run_path} already exists but is not a complete coordinate "
            f"successor under the current keypoint authority ({exc}). Run names "
            "are create-only and this job deletes nothing: inspect it, and re-plan "
            "under a new run label to retry."
        ) from exc
    source = admission.successor_authority["payload"]["source"]["run_path"]
    if source != f"keypoints_runs/{raw_run}":
        raise KeypointAuthorityJobRefused(
            f"{run_path} already exists as the successor of {source!r}, not of "
            f"keypoints_runs/{raw_run}; refusing. Re-plan under a new run label."
        )
    return {
        "successor_authority_digest": admission.successor_authority_digest,
        "source_authority_digest": admission.active_keypoint_bundle_authority_digest,
        "manifest_digest": admission.manifest_digest,
    }


def run_successor(
    args: argparse.Namespace,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Publish the planned successor from the active bundle's raw member."""

    from fisheye.utils import publish_keypoint_coordinate_successor as successor_cli

    archive = Path(args.analysis_zarr).expanduser().resolve()
    planned = _planned_members(args)
    expected_name = keypoint_coordinate_successor_run_name(args.raw_run)
    if args.successor_run != expected_name:
        raise KeypointAuthorityJobRefused(
            f"Successor run {args.successor_run!r} differs from the planned name "
            f"{expected_name!r}."
        )
    authority = wait_for_planned_authority(
        archive,
        planned,
        attempts=int(args.authority_visibility_attempts),
        delay_seconds=float(args.authority_visibility_delay_seconds),
        sleep_fn=sleep_fn,
    )
    base: dict[str, Any] = {
        "schema_id": SUCCESSOR_RESULT_SCHEMA_ID,
        "schema_version": RESULT_SCHEMA_VERSION,
        "analysis_zarr": str(archive),
        "source_run": args.raw_run,
        "successor_run": args.successor_run,
        "active_authority": authority,
        "inspect_json": str(Path(args.inspect_json).expanduser().resolve()),
        "apply_json": str(Path(args.apply_json).expanduser().resolve()),
        "registry_updated": False,
        "plan_id": args.plan_id,
        "job_key": args.job_key,
    }
    if (archive / "keypoints_runs" / args.successor_run).exists():
        existing = _existing_successor(
            archive, successor_run=args.successor_run, raw_run=args.raw_run
        )
        return {**base, "status": "already_published", "existing": existing}
    common = [
        "--analysis-zarr",
        str(archive),
        "--source-run",
        args.raw_run,
        "--successor-run",
        args.successor_run,
        "--keypoint-model-path",
        str(args.keypoint_model_path),
    ]
    if successor_cli.main([*common, "--result-json", base["inspect_json"]]) != 0:
        raise KeypointAuthorityJobRefused(
            f"Successor inspection refused; see {base['inspect_json']}."
        )
    if successor_cli.main([*common, "--result-json", base["apply_json"], "--apply"]) != 0:
        raise KeypointAuthorityJobRefused(
            f"Successor publication failed; see {base['apply_json']}. A partial "
            "target run may remain; it is not deleted. Re-plan under a new run label."
        )
    return {**base, "status": "published"}


def require_assignment_successor(
    analysis_zarr: Path,
    *,
    successor_run: str,
    attempts: int = DEFAULT_AUTHORITY_VISIBILITY_ATTEMPTS,
    delay_seconds: float = DEFAULT_AUTHORITY_VISIBILITY_DELAY_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Admit the assignment successor (direct reads), with a short bounded retry."""

    from fisheye.shared.subject_position_keypoint_source import (
        load_keypoint_coordinate_successor_admission,
    )

    archive = Path(analysis_zarr).expanduser().resolve()
    run_path = f"keypoints_runs/{successor_run}"
    attempts = max(1, int(attempts))
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            admission = load_keypoint_coordinate_successor_admission(
                archive, run_path=run_path
            )
            return {
                "run_path": run_path,
                "successor_authority_digest": admission.successor_authority_digest,
                "source_authority_digest": (
                    admission.active_keypoint_bundle_authority_digest
                ),
            }
        except Exception as exc:  # noqa: BLE001 - re-raised below with context
            last = exc
            if attempt + 1 < attempts:
                sleep_fn(float(delay_seconds))
    raise KeypointAuthorityJobRefused(
        f"Assignment keypoint successor {run_path} in {archive} is not admitted "
        f"after {attempts} direct reads: {last}"
    )


def _add_member_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--analysis-zarr", required=True, type=Path)
    parser.add_argument("--crop-run", required=True)
    parser.add_argument("--raw-run", required=True)
    parser.add_argument("--quality-run", required=True)
    parser.add_argument("--refined-run", required=True)
    parser.add_argument("--body-frame-run", required=True)
    parser.add_argument("--apply-json", required=True, type=Path)
    parser.add_argument("--job-json", required=True, type=Path)
    parser.add_argument("--plan-id", default=None)
    parser.add_argument("--job-key", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    activation = commands.add_parser("activation")
    _add_member_arguments(activation)
    activation.add_argument("--plan-json", required=True, type=Path)
    activation.add_argument(
        "--replace-active-raw-run",
        default=None,
        help="Raw member of the active bundle this activation may replace.",
    )
    successor = commands.add_parser("successor")
    _add_member_arguments(successor)
    successor.add_argument("--successor-run", required=True)
    successor.add_argument("--keypoint-model-path", required=True, type=Path)
    successor.add_argument("--inspect-json", required=True, type=Path)
    successor.add_argument(
        "--authority-visibility-attempts",
        type=int,
        default=DEFAULT_AUTHORITY_VISIBILITY_ATTEMPTS,
    )
    successor.add_argument(
        "--authority-visibility-delay-seconds",
        type=float,
        default=DEFAULT_AUTHORITY_VISIBILITY_DELAY_SECONDS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    job_json = Path(args.job_json).expanduser().resolve()
    try:
        if args.command == "activation":
            result = run_activation(args)
        else:
            result = run_successor(args)
    except Exception as exc:
        failure = {
            "schema_id": (
                ACTIVATION_RESULT_SCHEMA_ID
                if args.command == "activation"
                else SUCCESSOR_RESULT_SCHEMA_ID
            ),
            "schema_version": RESULT_SCHEMA_VERSION,
            "status": "refused" if isinstance(exc, KeypointAuthorityJobRefused) else "failed",
            "analysis_zarr": str(args.analysis_zarr),
            "error": f"{type(exc).__name__}: {exc}",
            "plan_id": args.plan_id,
            "job_key": args.job_key,
        }
        write_json_atomic(job_json, failure)
        print(json.dumps(failure, sort_keys=True))
        return 1
    write_json_atomic(job_json, result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "KeypointAuthorityJobRefused",
    "authority_summary",
    "build_parser",
    "keypoint_coordinate_successor_run_name",
    "main",
    "read_root_attrs_direct",
    "require_assignment_successor",
    "run_activation",
    "run_successor",
    "wait_for_planned_authority",
]
