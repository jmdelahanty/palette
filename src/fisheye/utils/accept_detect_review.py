#!/usr/bin/env python3
"""Accept, or otherwise set, the review status of a refined detect run.

What an acceptance writes, and where. The status, the box binding beside it
and the frame-review contract are attributes of the run; the frame decisions
are a sibling group. None of these touches the store's root metadata file.

An approval of a run that holds the ``instances`` surface is written with a
box binding, and its status says so: ``box_binding_schema_version`` inside
the status (``fisheye.shared.detect_review_box_binding``). The field is in
every status this command writes with a binding and in no status written
before it existed, so a run whose status has it and which has no binding had
its binding removed.

One thing does: a training candidate's acceptance marks the store
``training_artifact_status: review_complete``, a root attribute. Setting a
root attribute through a store opened without consolidated metadata makes
zarr rewrite the root ``zarr.json`` without its consolidated metadata, even
when the value is the same. Readers that open a published crop run through
consolidated metadata (``bind_training_crop_materialization``, and so the
crop gate, keypoint and mask inference on the crops, and their publication)
then refuse the store, although the crop run was not touched. So the
attribute is written only when its value changes: the first acceptance of a
store writes it, before any crops exist; an acceptance on a store that is
already ``review_complete`` (a review accepted again, or a second run
accepted) leaves the root file alone.

A recovered store is different: it keeps the status its recovery published
and its consolidated metadata is refreshed after every acceptance.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import zarr

from fisheye.registry.db import Registry, RegistryPaths
from fisheye.shared.detect_review_box_binding import (
    BOX_BINDING_SCHEMA_VERSION,
    BOX_BINDING_STATUS_KEY,
    acceptance_binds_boxes,
    write_box_binding_at_acceptance,
)
from fisheye.shared.detect_review_basis import (
    REVIEW_BASES,
    REVIEW_BASIS_EVIDENCE_KEY,
    REVIEW_BASIS_KEY,
    REVIEW_BASIS_METHOD,
    review_basis_evidence,
)
from fisheye.shared.refined_detect_resolution import resolve_detect_review_target
from fisheye.shared.zarr.detect_frame_decisions import (
    DETECT_FRAME_DECISION_FAMILY,
    FRAME_REVIEW_CONTRACT_ATTR,
    FRAME_REVIEW_CONTRACT_ID,
    materialize_detect_frame_decision_run,
)
from fisheye.shared.zarr.training_base_frames import (
    RECOVERED_BASE_PUBLICATION_ATTR,
    read_training_base_frames,
)
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.shared.zarr_run_completion import is_run_complete_in_parent
from fisheye.training.detection_frame_supervision import (
    build_detection_frame_supervision_plan,
)
from fisheye.utils.detection_profile import write_detection_profile
from fisheye.registry.inline_refresh import sync_latest_detection_profile_for_zarr


def _approve_refined_detect_authority(
    *,
    zarr_path: Path,
    refined_run_name: str,
    reviewer: Optional[str],
    notes: Optional[str],
) -> dict[str, object]:
    """Route an approved review through the authoritative approval path (fail-closed)."""

    from fisheye.cli.palette import ApproveRequest, approve

    envelope = approve(
        ApproveRequest(
            recording=zarr_path,
            stage="refined_detect",
            run=refined_run_name,
            approved_by=reviewer,
            note=notes or "detect review sign-off",
            apply=True,
        )
    )
    if str(envelope.get("status") or "").strip().lower() != "ok":
        reason = envelope.get("reason_code") or "UNKNOWN"
        hints = envelope.get("next_hints") or []
        raise RuntimeError(
            "could not set authoritative refined detect run "
            f"{refined_run_name!r} for {zarr_path}: {reason}; hints={hints}"
        )
    return envelope


def _pick_refined_parent(root: zarr.Group) -> Optional[zarr.Group]:
    if "refined_detect_runs" in root:
        return root["refined_detect_runs"]
    if "refined_runs" in root:
        return root["refined_runs"]
    return None


def _pick_refined_parent_name(root: zarr.Group) -> Optional[str]:
    if "refined_detect_runs" in root:
        return "refined_detect_runs"
    if "refined_runs" in root:
        return "refined_runs"
    return None


def _select_refined_run(parent: zarr.Group, requested: Optional[str]) -> str:
    if requested:
        if requested in parent:
            return requested
        raise RuntimeError(f"Refined run '{requested}' not found.")
    latest = parent.attrs.get("latest")
    if latest and latest in parent:
        return str(latest)
    try:
        names = list(parent.group_keys())
    except Exception:
        names = list(parent.keys())
    if not names:
        raise RuntimeError("No refined runs available.")
    return sorted(names)[-1]


def _emit(result: dict[str, object], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, indent=2))
        return
    print(f"zarr_path: {result['zarr_path']}")
    print(f"refined_run: {result['refined_run']}")
    print(f"resolved_group: {result['resolved_group']}")
    print(f"state: {result['state']}")
    print(f"method: {result['method']}")
    print(f"intended_use: {result['intended_use']}")
    print(f"reviewer: {result.get('reviewer') or '—'}")
    if result.get("review_basis"):
        print(f"review_basis: {result['review_basis']}")
    profile_result = result.get("detection_profile")
    if isinstance(profile_result, dict):
        print(f"detection_profile: {profile_result.get('status')}")
        print(f"detection_profile_run: {profile_result.get('profile_run') or '—'}")
        registry_sync = profile_result.get("registry_sync")
        if isinstance(registry_sync, dict):
            print(f"detection_profile_registry_sync: {registry_sync.get('status')}")
    approval = result.get("authoritative_approval")
    if isinstance(approval, dict):
        print(
            f"authoritative_approval: {approval.get('status')} ({approval.get('run')})"
        )
    else:
        print("authoritative_approval: —")
    candidate_receipt = result.get("selector_ineligible_candidate_receipt")
    if isinstance(candidate_receipt, dict):
        print(
            "selector_ineligible_candidate_receipt: "
            f"{candidate_receipt.get('status')} "
            f"({candidate_receipt.get('frame_decision_path')})"
        )
    print(f"dry_run: {result['dry_run']}")


def _selector_ineligible_candidate_receipt(
    *,
    root: zarr.Group,
    refined_parent: zarr.Group,
    refined_run_name: str,
    refined_run: zarr.Group,
    resolved_group: Optional[str],
    dry_run: bool,
    review_basis: Optional[str] = None,
) -> dict[str, object]:
    """Finalize review evidence without creating a normal stage authority.

    ``review_basis`` is for a run that was never opened in a review session
    (``fisheye.shared.detect_review_basis``). Such a run carries no frame-review
    contract, so the contract is declared here, and only when every frame has
    a box: a frame without one would otherwise need a reviewed decision that
    nobody made.
    """

    if str(root.attrs.get("zarr_purpose") or "").strip().lower() != "training":
        raise RuntimeError(
            "Selector-ineligible candidate approval is limited to training-purpose Zarrs."
        )
    if root.attrs.get("stage_selector_eligible") is not False:
        raise RuntimeError(
            "Selector-ineligible candidate approval requires root "
            "stage_selector_eligible=false."
        )
    if refined_run.attrs.get("stage_selector_eligible") is not False:
        raise RuntimeError(
            "Selector-ineligible candidate approval requires the refined run "
            "to remain selector-ineligible."
        )
    if not is_run_complete_in_parent(
        refined_parent,
        refined_run,
        legacy_default=False,
    ):
        raise RuntimeError(
            "Selector-ineligible candidate approval requires a complete refined run."
        )
    if resolved_group != "refined" or "instances" not in refined_run:
        raise RuntimeError(
            "Selector-ineligible candidate approval requires the canonical "
            "refined instances surface."
        )
    contract_declared = (
        refined_run.attrs.get(FRAME_REVIEW_CONTRACT_ATTR) == FRAME_REVIEW_CONTRACT_ID
    )
    if not contract_declared and review_basis is None:
        raise RuntimeError(
            "Selector-ineligible candidate approval requires the exact frame-review contract."
        )
    if RECOVERED_BASE_PUBLICATION_ATTR in root.attrs:
        # A recovered frame base has no camera frames; its frame axis is the
        # downsampled frames (fisheye.shared.zarr.training_base_frames).
        n_frames = int(read_training_base_frames(root).frame_count)
    else:
        raw_video = root.get("raw_video")
        if raw_video is None or "images_full" not in raw_video:
            raise RuntimeError(
                "Selector-ineligible candidate approval requires raw_video/images_full."
            )
        n_frames = int(raw_video["images_full"].shape[0])
    if n_frames <= 0:
        raise RuntimeError("Training review frame axis must be positive.")
    declare_contract = not contract_declared
    if declare_contract:
        boxed = np.unique(
            np.asarray(refined_run["instances"]["frame_indices"][:], dtype=np.int64)
        )
        if not np.array_equal(boxed, np.arange(n_frames, dtype=np.int64)):
            missing = np.setdiff1d(np.arange(n_frames, dtype=np.int64), boxed)
            raise RuntimeError(
                f"A run accepted on a review basis needs a box on every frame; "
                f"{missing.size} of {n_frames} frames have none, starting with "
                f"{missing[:5].tolist()}. A frame without a box needs a reviewed "
                "decision, which only a review session records."
            )
        if not dry_run:
            refined_run.attrs[FRAME_REVIEW_CONTRACT_ATTR] = FRAME_REVIEW_CONTRACT_ID
    bbox_path = f"refined_detect_runs/{refined_run_name}/instances/bbox_norm_coords"
    frame_indices_path = (
        f"refined_detect_runs/{refined_run_name}/instances/frame_indices"
    )

    # Validate completeness before creating anything.  Missing decision state
    # is acceptable only when every frame already has a positive instance.
    plan = build_detection_frame_supervision_plan(
        root,
        bbox_path=bbox_path,
        frame_indices_path=frame_indices_path,
        n_frames=n_frames,
    )
    would_materialize = plan.source_decision_run_path is None
    if not dry_run:
        materialize_detect_frame_decision_run(
            root,
            source_refined_detect_run=refined_run_name,
            n_frames=n_frames,
        )
        plan = build_detection_frame_supervision_plan(
            root,
            bbox_path=bbox_path,
            frame_indices_path=frame_indices_path,
            n_frames=n_frames,
        )
        if plan.source_decision_run_path is None or plan.source_decision_digest is None:
            raise RuntimeError(
                "Candidate approval failed to materialize a bound frame-decision receipt."
            )

    return {
        "schema_id": "palette.selector_ineligible_detection_review_receipt",
        "schema_version": 1,
        "status": "would_finalize" if dry_run else "complete",
        "authority_scope": "selector_ineligible_training_candidate",
        "source_refined_detect_run": refined_run_name,
        "frame_decision_path": (
            plan.source_decision_run_path
            or f"{DETECT_FRAME_DECISION_FAMILY}/{refined_run_name}"
        ),
        "frame_decision_digest": plan.source_decision_digest,
        "frame_decision_would_materialize": bool(would_materialize),
        "frame_count": plan.frame_count,
        "instance_count": plan.instance_count,
        "positive_frame_count": plan.positive_frame_count,
        "negative_frame_count": plan.negative_frame_count,
        "parent_selectors_updated": False,
        "stage_selector_eligible": False,
        "metadata_mode": "direct_mutable",
    }


def _resolve_review_target(
    root: zarr.Group,
    refined_run_name: str,
    refined_run: zarr.Group,
    *,
    override_group: Optional[str],
) -> tuple[Optional[str], list[str]]:
    resolution = resolve_detect_review_target(
        root,
        refined_run_name=refined_run_name,
        refined_run=refined_run,
        override_group=override_group,
    )
    return resolution.resolved_group, list(resolution.preference_chain)


def _source_detection_path_for_profile(
    refined_parent_name: str,
    refined_run_name: str,
    refined_run: zarr.Group,
    *,
    target_group: Optional[str],
    resolved_group: Optional[str],
) -> Optional[str]:
    requested = (target_group or "").strip()
    resolved = (resolved_group or "").strip()
    if resolved == "refined" and "instances" in refined_run:
        return f"{refined_parent_name}/{refined_run_name}/instances"
    if (
        resolved == "refined"
        and "bbox_norm_coords" in refined_run
        and "frame_indices" in refined_run
    ):
        return f"{refined_parent_name}/{refined_run_name}"
    if requested and requested in refined_run:
        return f"{refined_parent_name}/{refined_run_name}/{requested}"
    if resolved == "manual":
        manual_latest = refined_run.attrs.get("manual_review_latest")
        if manual_latest and str(manual_latest) in refined_run:
            return f"{refined_parent_name}/{refined_run_name}/{manual_latest}"
    if resolved and resolved in refined_run:
        return f"{refined_parent_name}/{refined_run_name}/{resolved}"
    return None


def _resolve_registry_path(requested: Optional[Path]) -> Optional[Path]:
    if requested is not None:
        return requested.expanduser().resolve()
    inferred = RegistryPaths.from_env(Path.cwd()).path.expanduser().resolve()
    return inferred if inferred.exists() else None


def _write_profile_and_sync_registry(
    *,
    root: zarr.Group,
    zarr_path: Path,
    refined_parent_name: str,
    refined_run_name: str,
    refined_run: zarr.Group,
    target_group: Optional[str],
    resolved_group: Optional[str],
    profile_run: Optional[str],
    overwrite_profile: bool,
    registry_path: Optional[Path],
    sync_registry: bool,
    dry_run: bool,
) -> dict[str, object]:
    source_detection_path = _source_detection_path_for_profile(
        refined_parent_name,
        refined_run_name,
        refined_run,
        target_group=target_group,
        resolved_group=resolved_group,
    )
    result: dict[str, object] = {
        "enabled": True,
        "dry_run": bool(dry_run),
        "source_detection_path": source_detection_path,
        "profile_run": profile_run,
        "registry_sync": {"status": "skipped_dry_run" if dry_run else "skipped"},
    }
    if dry_run:
        result["status"] = "would_write"
        return result

    profile_result = write_detection_profile(
        root,
        zarr_path=zarr_path,
        run_name=profile_run,
        overwrite=overwrite_profile,
        source_detection_path=source_detection_path,
        refined_run=refined_run_name if source_detection_path is None else None,
    )
    result.update(
        {
            "status": "updated",
            "profile_run": profile_result.run_name,
            "source_detection_path": profile_result.source_detection_path,
            "source_detection_type": profile_result.source_detection_type,
            "source_detection_content_hash": profile_result.source_detection_content_hash,
        }
    )

    if not sync_registry:
        result["registry_sync"] = {"status": "skipped_disabled"}
        return result

    resolved_registry_path = _resolve_registry_path(registry_path)
    if resolved_registry_path is None:
        result["registry_sync"] = {"status": "skipped_no_registry"}
        return result

    registry = Registry(resolved_registry_path)
    try:
        sync_result = sync_latest_detection_profile_for_zarr(
            registry,
            zarr_path,
            root=root,
            profile_run=profile_result.run_name,
            apply=True,
        )
    finally:
        registry.close()
    sync_result.pop("payload", None)
    sync_result["registry_path"] = str(resolved_registry_path)
    result["registry_sync"] = sync_result
    return result


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Accept/update detect review status on refined detect runs with "
            "optional strict guardrails."
        )
    )
    parser.add_argument(
        "zarr_path", type=Path, help="Path to the recording .zarr directory."
    )
    parser.add_argument("--refined-run", help="Refined run name (default: latest).")
    parser.add_argument(
        "--target-group",
        help="Explicit detect source to approve (refined/manual/interpolated/filtered/raw or custom sparse group).",
    )
    parser.add_argument(
        "--state",
        default="approved",
        choices=["approved", "pending", "rejected", "needs_review"],
        help="Review state (default: approved).",
    )
    parser.add_argument(
        "--method",
        default="manual",
        choices=["manual", "algorithmic", "hybrid", "spotcheck"],
        help="Review method (default: manual).",
    )
    parser.add_argument(
        "--intended-use",
        choices=["training", "full_recording"],
        help="Intended use (required in strict mode).",
    )
    parser.add_argument("--reviewer", help="Reviewer name or identifier.")
    parser.add_argument("--notes", help="Optional notes.")
    parser.add_argument(
        "--profile-run",
        help="Optional detection-profile run name to write when approving training labels.",
    )
    parser.add_argument(
        "--overwrite-profile",
        action="store_true",
        help="Allow replacing an existing detection-profile run named by --profile-run.",
    )
    parser.add_argument(
        "--skip-detection-profile",
        action="store_true",
        help="Do not materialize analysis/detection_profile_runs when approving for training.",
    )
    parser.add_argument(
        "--selector-ineligible-candidate",
        action="store_true",
        help=(
            "Record approved training-review evidence and materialize the "
            "frame-decision receipt without setting an authoritative/latest "
            "selector. Requires a complete selector-ineligible training run."
        ),
    )
    parser.add_argument(
        "--review-basis",
        choices=list(REVIEW_BASES),
        help=(
            "Accept a run that was never opened in a review session, on a stated "
            "ground whose evidence the run's own record carries: "
            "recovered_historical_review (the unchanged reviewed boxes of a "
            "recovered store; method manual), derived_from_reviewed_keypoints "
            "(boxes placed by rule on reviewed keypoints; method algorithmic) or "
            "derived_from_reviewed_masks (boxes placed by rule on the centres of "
            "reviewed masks; method algorithmic). "
            "Requires --selector-ineligible-candidate, --notes and a box on every frame."
        ),
    )
    parser.add_argument(
        "--registry",
        type=Path,
        help=(
            "Optional registry SQLite path for automatic detection-profile sync. "
            "Defaults to PALETTE_REGISTRY_PATH/config only when that path already exists."
        ),
    )
    parser.add_argument(
        "--no-registry-sync",
        action="store_true",
        help="Write the Zarr detection profile but do not sync registry projection rows.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enable fail-closed review guardrails (reviewer/intended_use requirements).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve target and payload without writing zarr attrs.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON output."
    )
    args = parser.parse_args(argv)

    try:
        mode = "r" if args.dry_run else "a"
        root = open_zarr_group_direct(args.zarr_path, mode=mode)
        refined_parent = _pick_refined_parent(root)
        if refined_parent is None:
            raise RuntimeError("No refined_detect_runs found in archive.")

        refined_run_name = _select_refined_run(refined_parent, args.refined_run)
        refined_run = refined_parent[refined_run_name]

        resolved_group, preference_chain = _resolve_review_target(
            root,
            refined_run_name,
            refined_run,
            override_group=args.target_group,
        )

        if args.target_group and resolved_group is None:
            raise RuntimeError(
                f"Target group '{args.target_group}' could not be resolved."
            )
        if args.state == "approved" and resolved_group is None:
            raise RuntimeError(
                "Cannot set state=approved when no resolved detect group is available."
            )

        if args.strict:
            if not args.intended_use:
                raise RuntimeError("--intended-use is required in strict mode.")
            if args.state == "approved" and not args.reviewer:
                raise RuntimeError(
                    "--reviewer is required for approved state in strict mode."
                )
            if args.state == "rejected" and not args.notes:
                raise RuntimeError(
                    "--notes is required for rejected state in strict mode."
                )

        intended_use = args.intended_use or "training"
        if args.selector_ineligible_candidate:
            if args.state != "approved" or intended_use != "training":
                raise RuntimeError(
                    "--selector-ineligible-candidate requires "
                    "--state approved --intended-use training."
                )
            if not args.reviewer:
                raise RuntimeError(
                    "--selector-ineligible-candidate requires --reviewer."
                )
        basis_evidence: Optional[dict[str, object]] = None
        if args.review_basis:
            if not args.selector_ineligible_candidate:
                raise RuntimeError(
                    "--review-basis requires --selector-ineligible-candidate."
                )
            required_method = REVIEW_BASIS_METHOD[args.review_basis]
            if args.method != required_method:
                raise RuntimeError(
                    f"--review-basis {args.review_basis} is recorded with "
                    f"--method {required_method}, not {args.method}."
                )
            if not (args.notes or "").strip():
                raise RuntimeError(
                    "--review-basis requires --notes saying who decided to accept "
                    "the run on this basis, and when."
                )
            basis_evidence = review_basis_evidence(
                refined_run, args.review_basis, root=root
            )
            # The receipt below is an exact, validated document; what the basis
            # adds is recorded here and not in it.
            basis_evidence["frame_review_contract_declared_at_acceptance"] = (
                refined_run.attrs.get(FRAME_REVIEW_CONTRACT_ATTR) != FRAME_REVIEW_CONTRACT_ID
            )

        timestamp_utc = datetime.now(timezone.utc).isoformat()
        payload: dict[str, object] = {
            "state": args.state,
            "method": args.method,
            "intended_use": intended_use,
            "timestamp_utc": timestamp_utc,
            "timestamp": timestamp_utc,
            "resolved_group": resolved_group,
            "target_group": args.target_group or None,
            "preference_chain": preference_chain,
        }
        if args.reviewer:
            payload["reviewer"] = args.reviewer
        if args.notes:
            payload["notes"] = args.notes
        if args.review_basis:
            payload[REVIEW_BASIS_KEY] = args.review_basis
            payload[REVIEW_BASIS_EVIDENCE_KEY] = basis_evidence
        if acceptance_binds_boxes(refined_run, state=args.state):
            # This approval is written with a box binding, and says so.
            payload[BOX_BINDING_STATUS_KEY] = BOX_BINDING_SCHEMA_VERSION
        payload = {k: v for k, v in payload.items() if v is not None}

        authoritative_approval: Optional[dict[str, object]] = None
        selector_ineligible_candidate_receipt: Optional[dict[str, object]] = None
        if args.selector_ineligible_candidate:
            selector_ineligible_candidate_receipt = (
                _selector_ineligible_candidate_receipt(
                    root=root,
                    refined_parent=refined_parent,
                    refined_run_name=refined_run_name,
                    refined_run=refined_run,
                    resolved_group=resolved_group,
                    dry_run=bool(args.dry_run),
                    review_basis=args.review_basis,
                )
            )
            payload["authority_scope"] = "selector_ineligible_training_candidate"
            payload["selector_ineligible_candidate_receipt"] = (
                selector_ineligible_candidate_receipt
            )
            authoritative_approval = {
                "status": "deferred_selector_ineligible",
                "reason_code": "CANDIDATE_ONLY",
                "run": refined_run_name,
            }
            payload["authoritative_approval"] = authoritative_approval
        if not args.dry_run:
            if args.state == "approved" and not args.selector_ineligible_candidate:
                envelope = _approve_refined_detect_authority(
                    zarr_path=args.zarr_path.expanduser().resolve(),
                    refined_run_name=refined_run_name,
                    reviewer=args.reviewer,
                    notes=args.notes,
                )
                authoritative_approval = {
                    "status": envelope.get("status"),
                    "reason_code": envelope.get("reason_code"),
                    "run": envelope.get("run"),
                }
                payload["authoritative_approval"] = authoritative_approval
            refined_run.attrs["detect_review_status"] = payload
            # Beside the status, never inside it: which boxes this approval is of.
            write_box_binding_at_acceptance(refined_run, refined_run_name)
            recovered_base = RECOVERED_BASE_PUBLICATION_ATTR in root.attrs
            if (
                args.selector_ineligible_candidate
                and not recovered_base
                # Written only on change: any write of a root attribute drops
                # the root's consolidated metadata (module docstring).
                and root.attrs.get("training_artifact_status") != "review_complete"
            ):
                # A recovered store keeps the status its recovery published
                # ("complete"), which that store's own validator requires.
                root.attrs["training_artifact_status"] = "review_complete"
            if recovered_base:
                # Recovered stores are read through consolidated metadata.
                from fisheye.training.recovered_training_frame_base import (
                    refresh_recovered_store_metadata,
                )

                refresh_recovered_store_metadata(args.zarr_path.expanduser().resolve())

        detection_profile_result: dict[str, object] = {
            "enabled": False,
            "status": "skipped",
        }
        should_write_profile = (
            args.state == "approved"
            and intended_use == "training"
            and not bool(args.skip_detection_profile)
            and not bool(args.selector_ineligible_candidate)
        )
        if should_write_profile:
            refined_parent_name = _pick_refined_parent_name(root)
            if refined_parent_name is None:
                raise RuntimeError(
                    "No refined detect parent found while writing detection profile."
                )
            detection_profile_result = _write_profile_and_sync_registry(
                root=root,
                zarr_path=args.zarr_path.expanduser().resolve(),
                refined_parent_name=refined_parent_name,
                refined_run_name=refined_run_name,
                refined_run=refined_run,
                target_group=args.target_group,
                resolved_group=resolved_group,
                profile_run=args.profile_run,
                overwrite_profile=bool(args.overwrite_profile),
                registry_path=args.registry,
                sync_registry=not bool(args.no_registry_sync),
                dry_run=bool(args.dry_run),
            )

        result: dict[str, object] = {
            "zarr_path": str(args.zarr_path),
            "refined_run": refined_run_name,
            "resolved_group": resolved_group,
            "state": args.state,
            "method": args.method,
            "intended_use": intended_use,
            "reviewer": args.reviewer,
            "authoritative_approval": authoritative_approval,
            "selector_ineligible_candidate_receipt": (
                selector_ineligible_candidate_receipt
            ),
            "dry_run": bool(args.dry_run),
            "payload": payload,
            "detection_profile": detection_profile_result,
        }
        if args.review_basis:
            result["review_basis"] = args.review_basis
        _emit(result, as_json=bool(args.json))
        return 0
    except Exception as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
