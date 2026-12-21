"""Plan or apply technical activation of one published subject-mask bundle.

This is a thin command around the existing
:func:`~fisheye.shared.zarr.subject_mask_bundle_publication.activate_subject_mask_bundle`
so a bundle already imported inactive (for example by the clipped or
whole-recording planners) can be activated without re-entering the publisher.
The activation function, its validators, lease handling, single root commit
and consolidated-metadata finalization are used unchanged.

Activation selects the bundle as the root ``subject_mask_authority``.  It is a
technical selection, not reviewed acceptance: it does not imply any component
review (see the authority-acceptance checklist).  The command records who ran
it (planner job and plan id, or operator) in its result receipt; the root
envelope written by the existing function is not extended.

The default is a read-only plan; ``--apply`` performs the activation, following
the repository's activation-command convention (``activate_keypoint_v2_bundle``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import zarr

from fisheye.shared.json_safety import write_json_atomic
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR,
    SUBJECT_MASK_BUNDLE_FAMILY,
    SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE,
    SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR,
    activate_subject_mask_bundle,
    validate_subject_mask_bundle_candidate,
)
from fisheye.shared.zarr_io import open_zarr_root

RESULT_SCHEMA_ID = "palette.subject_mask.bundle_activation_command_result"
RESULT_SCHEMA_VERSION = 1
ACTIVATION_KIND = "technical_bundle_selection_not_reviewed_acceptance"
ACTOR_KINDS = ("planner_job", "operator")


class SubjectMaskBundleActivationRefused(RuntimeError):
    """The requested activation is not permitted in the archive's state."""


def _actor(
    *, actor_kind: str, plan_id: str | None, job_key: str | None
) -> dict[str, Any]:
    if actor_kind not in ACTOR_KINDS:
        raise ValueError(f"actor_kind must be one of {ACTOR_KINDS!r}.")
    if actor_kind == "planner_job" and not str(plan_id or "").strip():
        raise ValueError("A planner_job activation must name its plan id.")
    return {
        "kind": actor_kind,
        "plan_id": str(plan_id).strip() if plan_id else None,
        "job_key": str(job_key).strip() if job_key else None,
    }


def _authority_summary(attrs: Mapping[str, Any]) -> dict[str, Any] | None:
    authority = attrs.get(SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR)
    if authority is None:
        return None
    if not isinstance(authority, Mapping):
        raise SubjectMaskBundleActivationRefused(
            "Existing subject-mask authority is malformed."
        )
    return {
        "bundle_id": authority.get("bundle_id"),
        "bundle_manifest_digest": authority.get("bundle_manifest_digest"),
        "generation": attrs.get(SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR),
    }


def activate_recording_bundle(
    *,
    analysis_zarr: Path,
    bundle_id: str,
    apply: bool,
    actor_kind: str = "operator",
    plan_id: str | None = None,
    job_key: str | None = None,
    replace_active_bundle: str | None = None,
) -> dict[str, Any]:
    """Plan (default) or apply activation of one inactive published bundle.

    Refuses: a missing or incomplete bundle, a bundle that was activated
    before and has since been replaced (its bundle-level readiness flag is
    still set while another bundle is active), an in-flight activation lease,
    and replacing a different active bundle unless ``replace_active_bundle``
    names exactly that bundle.  A bundle that is already the active authority
    is reported and nothing is changed.
    """

    archive = analysis_zarr.expanduser().resolve()
    bundle_id = str(bundle_id).strip()
    if (
        not bundle_id
        or "/" in bundle_id
        or bundle_id in {".", ".."}
        or any(character.isspace() for character in bundle_id)
    ):
        raise ValueError("bundle_id must be one safe nonempty run id.")
    actor = _actor(actor_kind=actor_kind, plan_id=plan_id, job_key=job_key)
    # Mutable-archive read: direct metadata, never a consolidated view.
    root = open_zarr_root(archive, mode="r", use_consolidated=False)
    bundle_path = f"{SUBJECT_MASK_BUNDLE_FAMILY}/{bundle_id}"
    try:
        bundle = root[bundle_path]
    except KeyError as exc:
        raise SubjectMaskBundleActivationRefused(
            f"Subject-mask bundle {bundle_path} does not exist in {archive}."
        ) from exc
    if not isinstance(bundle, zarr.Group):
        raise SubjectMaskBundleActivationRefused(
            f"Subject-mask bundle {bundle_path} is not a group."
        )
    if SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR in root.attrs:
        raise SubjectMaskBundleActivationRefused(
            "A subject-mask bundle activation lease is present; run the "
            "existing activation recovery before activating another bundle."
        )
    prior = _authority_summary(root.attrs)
    manifest = bundle.attrs.get(SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE)
    manifest_digest = (
        manifest.get("payload_digest") if isinstance(manifest, Mapping) else None
    )
    base: dict[str, Any] = {
        "schema_id": RESULT_SCHEMA_ID,
        "schema_version": RESULT_SCHEMA_VERSION,
        "analysis_zarr": str(archive),
        "bundle_id": bundle_id,
        "activation_kind": ACTIVATION_KIND,
        "actor": actor,
        "prior_authority": prior,
    }

    if prior is not None and prior["bundle_id"] == bundle_id:
        # Idempotent re-run: revalidate read-only, change nothing.
        validation = validate_subject_mask_bundle_candidate(
            analysis_zarr=archive, bundle_id=bundle_id
        )
        if validation["bundle_manifest_digest"] != prior["bundle_manifest_digest"]:
            raise SubjectMaskBundleActivationRefused(
                "Active subject-mask authority names this bundle but binds a "
                "different manifest digest."
            )
        return {
            **base,
            "status": "already_active",
            "changed": False,
            "validation": validation,
            "authority": dict(root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR]),
        }

    if prior is not None and bundle.attrs.get(
        SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR
    ) is True:
        raise SubjectMaskBundleActivationRefused(
            f"Subject-mask bundle {bundle_id!r} was activated before and has "
            f"been superseded by {prior['bundle_id']!r}; refusing to reselect it."
        )
    if prior is not None and replace_active_bundle != prior["bundle_id"]:
        raise SubjectMaskBundleActivationRefused(
            f"Subject-mask bundle {prior['bundle_id']!r} is active; replacing it "
            "requires replace_active_bundle to name exactly that bundle."
        )
    if prior is None and replace_active_bundle is not None:
        raise SubjectMaskBundleActivationRefused(
            "replace_active_bundle was given but no subject-mask bundle is active."
        )

    if not apply:
        validation = validate_subject_mask_bundle_candidate(
            analysis_zarr=archive, bundle_id=bundle_id
        )
        return {
            **base,
            "status": "planned",
            "changed": False,
            "validation": validation,
            "would_replace": prior["bundle_id"] if prior is not None else None,
        }

    # The existing function validates the live bundle (the same deep gate the
    # publisher's --activate path uses), holds the archive lock and lease,
    # commits the single root authority and consolidates metadata.
    authority = activate_subject_mask_bundle(analysis_zarr=archive, bundle_id=bundle_id)
    consolidated = zarr.open_group(
        str(archive), mode="r", zarr_format=3, use_consolidated=True
    )
    if consolidated.attrs.get(SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR) != dict(authority):
        raise RuntimeError(
            "Consolidated metadata does not show the committed subject-mask authority."
        )
    return {
        **base,
        "status": "activated",
        "changed": True,
        "authority": dict(authority),
        "replaced": prior["bundle_id"] if prior is not None else None,
        "consolidated_metadata_verified": True,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plan or apply technical activation of one published, inactive "
            "subject-mask bundle. The default is read-only; --apply activates."
        )
    )
    parser.add_argument("--analysis-zarr", required=True, type=Path)
    parser.add_argument("--bundle-id", required=True)
    parser.add_argument("--result-json", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--actor-kind", choices=ACTOR_KINDS, default="operator"
    )
    parser.add_argument("--plan-id", default=None)
    parser.add_argument("--job-key", default=None)
    parser.add_argument(
        "--replace-active-bundle",
        default=None,
        help="Required to replace an active bundle; must name it exactly.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = activate_recording_bundle(
        analysis_zarr=args.analysis_zarr,
        bundle_id=str(args.bundle_id),
        apply=bool(args.apply),
        actor_kind=str(args.actor_kind),
        plan_id=args.plan_id,
        job_key=args.job_key,
        replace_active_bundle=args.replace_active_bundle,
    )
    write_json_atomic(args.result_json.expanduser().resolve(), result)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
