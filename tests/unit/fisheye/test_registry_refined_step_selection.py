"""Step-status selection for snapshot-bound keypoints and bundle-bound masks.

The fakes mirror the attributes of a recording processed by the current
keypoint-and-mask pipeline: an immutable refined-keypoint snapshot that binds
its raw run in ``source_bindings``, a finalizer worker draft beside the
published refined subject-mask core, and one complete, not-activated
subject-mask bundle.  No real recording store is opened.

The last two sections use real Zarr roots in ``tmp_path``: bundles published
and activated by the real subject-mask publishers (root
``subject_mask_authority``), and a keypoint coordinate successor whose lineage
record is stamped by its owner.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Optional

import pytest
import zarr

from fisheye.cluster.subject_masks.activate_recording_bundle import (
    activate_recording_bundle,
)
from fisheye.registry.maintenance import _build_recording_step_rows_from_root
from fisheye.registry.refined_step_selection import (
    is_refined_subject_mask_worker_draft,
    refined_keypoint_snapshot_source_run,
    refined_subject_mask_runs_without_worker_drafts,
)
from fisheye.shared.coordinate_record import (
    stamp_and_bind_persisted_coordinate_record,
)
from fisheye.shared.zarr.coordinate_successor_authority import (
    COORDINATE_SUCCESSOR_AUTHORITY_ATTR,
    COORDINATE_SUCCESSOR_AUTHORITY_DIGEST_ATTR,
    KEYPOINT_COORDINATE_SUCCESSOR_KIND,
    build_coordinate_successor_authority,
    stamp_coordinate_successor_authority,
)
from fisheye.shared.zarr.keypoint_schema import KeypointDimensions
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.refined_keypoint_manifest import (
    RefinedKeypointSourceBindings,
)
from fisheye.shared.zarr.refined_subject_mask_extensions import (
    REFINED_SUBJECT_MASK_DRAFT_AUDIT_MANIFEST_ATTRIBUTE,
)
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    build_subject_mask_bundle_manifest,
    resolve_active_subject_mask_bundle_from_root,
    validate_subject_mask_bundle_admission,
)
from tests.unit.fisheye import (
    test_activate_recording_subject_mask_bundle as bundle_fixture,
)
from tests.unit.fisheye import test_subject_mask_bundle_publication as small_bundle

RECORDING_IDENTITY = "source_recording_" + "1" * 64
RAW_KP = "keypoints_walkthrough_v1"
REFINED_KP = "refined_keypoints_walkthrough_v1"
RAW_SM = "subject_masks_unet_walkthrough_v1"
REFINED_SM = "refined_subject_masks_smart_finalizer_walkthrough_v1"
DRAFT_SM = f"{REFINED_SM}__worker_draft"
BUNDLE = "subject_mask_bundle_walkthrough_v1"
COMPLETE = {"status": "complete", "palette_run_completion_status": "complete"}
STRICT_PARENT = {"palette_completion_epoch": 1, "palette_store_epoch": 1}


class _FakeGroup:
    def __init__(self, *, attrs: Optional[Dict[str, object]] = None) -> None:
        self.attrs: Dict[str, object] = dict(attrs or {})
        self._children: Dict[str, "_FakeGroup"] = {}

    def add_group(
        self, name: str, *, attrs: Optional[Dict[str, object]] = None
    ) -> "_FakeGroup":
        group = _FakeGroup(attrs=attrs)
        self._children[name] = group
        return group

    def get(self, key: str):
        return self._children.get(key)

    def __contains__(self, key: str) -> bool:
        return key in self._children

    def __getitem__(self, key: str):
        return self._children[key]

    def keys(self):
        return self._children.keys()

    def group_keys(self):
        return list(self._children)


def _root() -> _FakeGroup:
    # ``has_raw_video`` false makes this a production dataset, as the real
    # analysis stores are: a step without a selected run reports ``na``.
    root = _FakeGroup(
        attrs={"recording_id": RECORDING_IDENTITY, "has_raw_video": False}
    )
    root.add_group("crop_runs", attrs=STRICT_PARENT).add_group(
        "crop_walkthrough_v1", attrs=COMPLETE
    )
    return root


def _step(root: object, step_name: str) -> Dict[str, object]:
    rows = _build_recording_step_rows_from_root(
        root=root,
        dataset_id="dataset_selection",
        recording_id="recording_selection",
        zarr_use="analysis",
        zarr_mtime_ns=None,
        source="pytest",
    )
    row = {str(row["step_name"]): row for row in rows}[step_name]
    return {
        "status": row["status"],
        "run_name": row["run_name"],
        "details": json.loads(str(row["details_json"])),
    }


# --------------------------------------------------------------------------
# Refined keypoints
# --------------------------------------------------------------------------


def _source_bindings(raw_run_id: str) -> Dict[str, object]:
    labels = ["head", "tail"]
    semantics = {
        "schema_id": "palette.keypoint.skeleton_semantics",
        "schema_version": 1,
        "skeleton_id": "pytest_head_tail",
        "kpt_shape": [2, 2],
        "keypoint_labels": labels,
        "nodes": [{"id": index, "name": label} for index, label in enumerate(labels)],
        "edges": [[0, 1]],
        "heading_computation": {"method": "tail_to_head"},
        "heading_computation_source": "pytest",
    }
    return RefinedKeypointSourceBindings(
        recording_identity=RECORDING_IDENTITY,
        raw_run_id=raw_run_id,
        raw_manifest_digest="a" * 64,
        raw_logical_content_digest="b" * 64,
        raw_row_signatures_digest="c" * 64,
        quality_run_id="keypoint_quality_walkthrough_v1",
        quality_manifest_digest="d" * 64,
        quality_logical_content_digest="e" * 64,
        quality_profile_digest="f" * 64,
        quality_source_row_signatures_digest="0" * 64,
        crop_run_id="crop_walkthrough_v1",
        crop_manifest_digest="1" * 64,
        crop_logical_content_digest="2" * 64,
        skeleton_id="pytest_head_tail",
        skeleton_digest=canonical_json_sha256(semantics),
        skeleton_semantics=semantics,
        coordinate_catalog_digest="3" * 64,
        dimensions=KeypointDimensions(
            n_frames=4,
            n_instances=4,
            n_keypoints=2,
            source_width=64,
            source_height=64,
        ),
    ).as_manifest()


def _snapshot_attrs(raw_run_id: str) -> Dict[str, object]:
    """Attributes of a complete refined-keypoint snapshot candidate."""

    bindings = _source_bindings(raw_run_id)
    return {
        **COMPLETE,
        "artifact_class": "reviewed_keypoint_authority_candidate",
        "artifact_mutability": "immutable_snapshot",
        "keypoint_authority": False,
        "production_candidate": True,
        "stage_selector_eligible": False,
        "source_bindings": bindings,
        "run_manifest": {"payload": {"source_bindings": copy.deepcopy(bindings)}},
    }


def _keypoint_root(snapshot_attrs: Dict[str, object]) -> _FakeGroup:
    root = _root()
    root.add_group("keypoints_runs", attrs=STRICT_PARENT).add_group(
        RAW_KP, attrs={**COMPLETE, "stage_selector_eligible": False}
    )
    root.add_group("refined_keypoints_runs", attrs=STRICT_PARENT).add_group(
        REFINED_KP, attrs=snapshot_attrs
    )
    return root


def test_refined_keypoints_bound_only_through_source_bindings_are_ok() -> None:
    row = _step(_keypoint_root(_snapshot_attrs(RAW_KP)), "refined_keypoints")

    assert row["status"] == "ok"
    assert row["run_name"] == REFINED_KP
    details = row["details"]
    assert details["reason"] == "present"
    assert details["latest_selector"] == "snapshot_source_match_sorted_fallback"
    assert details["source_keypoints_run"] == RAW_KP
    assert (
        details["source_keypoints_binding"] == "source_bindings.raw_keypoint_snapshot"
    )
    assert details["expected_source_keypoints_run"] == RAW_KP
    # The snapshot is a candidate: completion is reported, activation is not.
    assert details["authority_activation_state"] == "not_activated"


def test_refined_keypoints_bound_to_another_raw_run_are_not_ok() -> None:
    row = _step(
        _keypoint_root(_snapshot_attrs("keypoints_superseded_v0")),
        "refined_keypoints",
    )

    assert row["status"] == "na"
    assert row["run_name"] is None
    details = row["details"]
    assert details["reason"] == "stale_vs_latest_keypoints"
    assert details["latest_selector"] == "source_mismatch"
    assert details["latest_refined_run"] == REFINED_KP
    assert details["latest_refined_source_keypoints_run"] == "keypoints_superseded_v0"
    assert "authority_activation_state" not in details


def test_incomplete_refined_keypoint_snapshot_is_not_ok() -> None:
    attrs = _snapshot_attrs(RAW_KP)
    attrs.update({"status": "running", "palette_run_completion_status": "running"})
    root = _keypoint_root(attrs)

    row = _step(root, "refined_keypoints")

    assert row["status"] == "na"
    assert row["run_name"] is None
    refined_parent = root["refined_keypoints_runs"]
    assert (
        refined_keypoint_snapshot_source_run(refined_parent, refined_parent[REFINED_KP])
        is None
    )


@pytest.mark.parametrize("damage", ["noncanonical", "manifest_differs", "no_manifest"])
def test_unproven_snapshot_source_binding_is_not_a_binding(damage: str) -> None:
    attrs = _snapshot_attrs(RAW_KP)
    if damage == "noncanonical":
        attrs["source_bindings"] = {"raw_keypoint_snapshot": {"run_id": RAW_KP}}
        attrs["run_manifest"] = {
            "payload": {"source_bindings": copy.deepcopy(attrs["source_bindings"])}
        }
    elif damage == "manifest_differs":
        attrs["run_manifest"] = {
            "payload": {"source_bindings": _source_bindings("keypoints_other_v9")}
        }
    else:
        del attrs["run_manifest"]

    row = _step(_keypoint_root(attrs), "refined_keypoints")

    assert row["status"] == "na"
    assert row["run_name"] is None
    assert row["details"]["reason"] == "missing_source_keypoints_run"
    assert row["details"]["latest_selector"] == "source_mismatch_missing_attr"


def test_flat_source_attribute_keeps_precedence_over_source_bindings() -> None:
    attrs = _snapshot_attrs(RAW_KP)
    attrs["source_keypoints_run"] = "keypoints_superseded_v0"

    row = _step(_keypoint_root(attrs), "refined_keypoints")

    assert row["status"] == "na"
    assert row["details"]["reason"] == "stale_vs_latest_keypoints"
    assert (
        row["details"]["latest_refined_source_keypoints_run"]
        == "keypoints_superseded_v0"
    )


def test_historical_flat_attribute_refined_keypoints_row_is_unchanged() -> None:
    root = _root()
    root.add_group("keypoints_runs", attrs={"latest": "kp_001"}).add_group(
        "kp_001", attrs={"method": "traditional_pose"}
    )
    root.add_group(
        "refined_keypoints_runs", attrs={"latest": "refined_kp_001"}
    ).add_group(
        "refined_kp_001",
        attrs={"method": "refine_keypoints", "source_keypoints_run": "kp_001"},
    )

    row = _step(root, "refined_keypoints")

    assert row["status"] == "ok"
    assert row["run_name"] == "refined_kp_001"
    # Exact details: no key added by the snapshot route.
    assert row["details"] == {
        "reason": "present",
        "latest_selector": "source_match_latest_attr",
        "upstream": {"keypoints": "ok"},
        "expected_source_keypoints_run": "kp_001",
        "source_keypoints_run": "kp_001",
        "zarr_use": "analysis",
        "is_production": True,
        "has_raw_video_attr": False,
    }


# --------------------------------------------------------------------------
# Refined subject masks
# --------------------------------------------------------------------------


def _core_manifest(role: str, run_id: str) -> Dict[str, object]:
    return {
        "schema_id": "palette.subject_mask_core.run_manifest",
        "schema_version": 4,
        "payload_digest": canonical_json_sha256({"role": role, "run_id": run_id}),
    }


def _member(role: str, family: str, run_id: str) -> Dict[str, object]:
    return {
        "role": role,
        "family": family,
        "run_id": run_id,
        "run_path": f"{family}/{run_id}",
        "manifest_payload_digest": _core_manifest(role, run_id)["payload_digest"],
    }


def _add_bundle(
    root: _FakeGroup,
    *,
    bundle_id: str = BUNDLE,
    raw_run_id: str = RAW_SM,
    refined_run_id: str = REFINED_SM,
) -> _FakeGroup:
    members = {
        "raw": _member("raw", "subject_mask_runs", raw_run_id),
        "refined": _member("refined", "refined_subject_masks_runs", refined_run_id),
        "quality": _member("quality", "subject_mask_quality_runs", "quality_v1"),
        "presentation_cache": _member(
            "presentation_cache", "subject_mask_cache_runs", "cache_v1"
        ),
    }
    manifest = build_subject_mask_bundle_manifest(
        bundle_id=bundle_id,
        recording_identity=RECORDING_IDENTITY,
        members=members,
        cross_binding={"identity_policy": "pytest"},
        import_receipt_digests={role: "9" * 64 for role in members},
        metadata_digest="8" * 64,
    )
    parent = root.get("subject_mask_bundle_runs")
    if parent is None:
        parent = root.add_group("subject_mask_bundle_runs", attrs=STRICT_PARENT)
    return parent.add_group(
        bundle_id,
        attrs={
            **COMPLETE,
            "stage_selector_eligible": False,
            "subject_mask_bundle_selector_eligible": False,
            "member_run_paths": {
                role: member["run_path"] for role, member in members.items()
            },
            "run_manifest": manifest,
        },
    )


def _published_refined_attrs(run_id: str = REFINED_SM) -> Dict[str, object]:
    """A published refined core: sealed manifest, no flat source attribute."""

    return {
        **COMPLETE,
        "core_kind": "refined_dense_core",
        "shadow_only": True,
        "stage_selector_eligible": False,
        "source_run_path": f"refined_subject_masks_runs/{run_id}__worker_draft",
        "run_manifest": _core_manifest("refined", run_id),
    }


def _worker_draft_attrs() -> Dict[str, object]:
    """A finalizer worker draft: audit manifest, shard-collection source."""

    return {
        **COMPLETE,
        "stage_selector_eligible": False,
        "finalized_from_subject_mask_shards": True,
        "method": "smart_finalize_subject_masks_v1",
        "source_subject_mask_run": "subject_mask_shard_collection",
        REFINED_SUBJECT_MASK_DRAFT_AUDIT_MANIFEST_ATTRIBUTE: {"schema_version": 1},
    }


def _mask_root(*, with_bundle: bool = True) -> _FakeGroup:
    root = _root()
    root.add_group("subject_mask_runs", attrs=STRICT_PARENT).add_group(
        RAW_SM,
        attrs={
            **COMPLETE,
            "stage_selector_eligible": False,
            "run_manifest": _core_manifest("raw", RAW_SM),
        },
    )
    refined_parent = root.add_group(
        "refined_subject_masks_runs",
        attrs={"palette_completion_epoch": 2, "palette_store_epoch": 1},
    )
    refined_parent.add_group(REFINED_SM, attrs=_published_refined_attrs())
    refined_parent.add_group(DRAFT_SM, attrs=_worker_draft_attrs())
    if with_bundle:
        _add_bundle(root)
    return root


def test_bundle_bound_refined_subject_masks_are_ok_and_draft_is_never_selected() -> (
    None
):
    row = _step(_mask_root(), "refined_subject_masks")

    assert row["status"] == "ok"
    assert row["run_name"] == REFINED_SM
    details = row["details"]
    assert details["reason"] == "present"
    assert details["latest_selector"] == "subject_mask_bundle_member_inactive"
    assert details["authority_activation_state"] == "not_activated"
    assert details["source_subject_mask_run"] == RAW_SM
    assert details["source_subject_mask_binding"] == "subject_mask_bundle_manifest"
    assert details["expected_source_subject_mask_run"] == RAW_SM
    assert details["subject_mask_bundle_id"] == BUNDLE
    assert len(details["subject_mask_bundle_manifest_digest"]) == 64
    assert details["ignored_worker_draft_runs"] == [DRAFT_SM]
    assert "latest_refined_subject_masks_run" not in details


def test_bundle_bound_to_another_raw_run_is_not_ok() -> None:
    root = _mask_root(with_bundle=False)
    _add_bundle(root, raw_run_id="subject_masks_superseded_v0")

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "na"
    assert row["run_name"] is None
    details = row["details"]
    assert details["reason"] == "stale_vs_latest_subject_masks"
    assert details["latest_selector"] == "subject_mask_bundle_source_mismatch"
    assert details["latest_refined_subject_masks_run"] == REFINED_SM
    assert (
        details["latest_refined_subject_masks_source_run"]
        == "subject_masks_superseded_v0"
    )
    assert details["subject_mask_bundle_candidates"] == [
        {
            "bundle_id": BUNDLE,
            "raw_run": "subject_masks_superseded_v0",
            "refined_run": REFINED_SM,
            "state": "other_raw_run",
        }
    ]


def test_incomplete_bundle_is_not_ok() -> None:
    root = _mask_root()
    root["subject_mask_bundle_runs"][BUNDLE].attrs.update(
        {"status": "running", "palette_run_completion_status": "running"}
    )

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "na"
    assert row["run_name"] is None
    assert row["details"]["reason"] == "subject_mask_bundle_incomplete"
    assert row["details"]["latest_selector"] == "subject_mask_bundle_unusable"


def test_incomplete_refined_member_is_not_ok() -> None:
    root = _mask_root()
    root["refined_subject_masks_runs"][REFINED_SM].attrs.update(
        {"status": "failed", "palette_run_completion_status": "failed"}
    )

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "na"
    assert row["run_name"] is None
    assert row["details"]["reason"] == "subject_mask_bundle_refined_member_incomplete"
    assert row["details"]["latest_selector"] == "subject_mask_bundle_unusable"


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("refined_changed", "subject_mask_bundle_refined_member_changed"),
        ("raw_changed", "subject_mask_bundle_raw_member_changed"),
        ("refined_missing", "subject_mask_bundle_refined_member_missing"),
        ("refined_is_draft", "subject_mask_bundle_refined_member_is_worker_draft"),
        ("other_recording", "subject_mask_bundle_recording_identity_mismatch"),
        ("selector_eligible", "subject_mask_bundle_individually_selector_eligible"),
        ("tampered_manifest", "subject_mask_bundle_manifest_invalid"),
    ],
)
def test_bundle_that_no_longer_describes_its_members_is_not_ok(
    damage: str, reason: str
) -> None:
    root = _mask_root()
    refined_parent = root["refined_subject_masks_runs"]
    bundle = root["subject_mask_bundle_runs"][BUNDLE]
    if damage == "refined_changed":
        refined_parent[REFINED_SM].attrs["run_manifest"] = _core_manifest(
            "refined", "rewritten"
        )
    elif damage == "raw_changed":
        root["subject_mask_runs"][RAW_SM].attrs["run_manifest"] = _core_manifest(
            "raw", "rewritten"
        )
    elif damage == "refined_missing":
        del refined_parent._children[REFINED_SM]
    elif damage == "refined_is_draft":
        refined_parent[REFINED_SM].attrs[
            REFINED_SUBJECT_MASK_DRAFT_AUDIT_MANIFEST_ATTRIBUTE
        ] = {"schema_version": 1}
    elif damage == "other_recording":
        root.attrs["recording_id"] = "source_recording_" + "2" * 64
    elif damage == "selector_eligible":
        bundle.attrs["stage_selector_eligible"] = True
    else:
        manifest = copy.deepcopy(bundle.attrs["run_manifest"])
        manifest["payload"]["members"]["raw"]["run_id"] = "subject_masks_forged"
        bundle.attrs["run_manifest"] = manifest

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "na"
    assert row["run_name"] is None
    assert row["details"]["reason"] == reason
    assert row["details"]["latest_selector"] == "subject_mask_bundle_unusable"
    assert DRAFT_SM in row["details"]["ignored_worker_draft_runs"]


def test_two_bundles_with_different_refined_members_are_not_guessed() -> None:
    root = _mask_root()
    other = f"{REFINED_SM}_retry"
    root["refined_subject_masks_runs"].add_group(
        other, attrs=_published_refined_attrs(other)
    )
    _add_bundle(root, bundle_id=f"{BUNDLE}_retry", refined_run_id=other)

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "na"
    assert row["run_name"] is None
    assert row["details"]["reason"] == "ambiguous_subject_mask_bundle_members"
    assert row["details"]["latest_selector"] == "subject_mask_bundle_ambiguous"


def test_two_bundles_that_seal_the_same_refined_member_agree() -> None:
    root = _mask_root()
    _add_bundle(root, bundle_id=f"{BUNDLE}_requality")

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "ok"
    assert row["run_name"] == REFINED_SM
    details = row["details"]
    assert details["latest_selector"] == "subject_mask_bundle_member_inactive"
    assert details["subject_mask_bundle_ids"] == [BUNDLE, f"{BUNDLE}_requality"]
    assert "subject_mask_bundle_id" not in details


def test_unreadable_bundle_is_not_ok_and_does_not_fail_the_dataset() -> None:
    root = _mask_root()
    # A post-cutover parent without a completion epoch makes the completion
    # check raise; the bundle is reported unusable instead.
    del root["subject_mask_bundle_runs"].attrs["palette_completion_epoch"]

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "na"
    assert row["run_name"] is None
    assert row["details"]["reason"] == "subject_mask_bundle_unreadable"
    assert row["details"]["latest_selector"] == "subject_mask_bundle_unusable"


def test_root_subject_mask_authority_is_not_second_guessed_by_bundle_route() -> None:
    root = _mask_root()
    # An envelope its owner's resolver does not accept: nothing is chosen in
    # its place, although one usable bundle binds the only raw run.
    root.attrs["subject_mask_authority"] = {"bundle_id": BUNDLE}

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "na"
    assert row["run_name"] is None
    details = row["details"]
    assert details["reason"] == "subject_mask_authority_unresolved"
    assert details["latest_selector"] == "subject_mask_authority_unresolved"
    assert details["root_subject_mask_authority_present"] is True
    assert "authority_activation_state" not in details
    assert details["subject_mask_authority_errors"] == [
        "SubjectMaskBundleAuthorityError: Subject-mask bundle authority fields "
        "are not exact."
    ]
    raw = _step(root, "subject_masks")
    assert raw["status"] == "na"
    assert raw["run_name"] is None
    assert raw["details"]["reason"] == "subject_mask_authority_unresolved"


def test_historical_flat_attribute_refined_subject_masks_row_is_unchanged() -> None:
    root = _root()
    root.add_group(
        "subject_mask_runs", attrs={"latest": "subject_masks_001"}
    ).add_group("subject_masks_001", attrs={"method": "subject_mask_threshold_lr_v1"})
    refined_parent = root.add_group(
        "refined_subject_masks_runs", attrs={"latest": "refined_subject_masks_001"}
    )
    refined_parent.add_group(
        "refined_subject_masks_001",
        attrs={
            "method": "refine_subject_masks",
            "source_subject_mask_run": "subject_masks_001",
        },
    )

    visible, hidden = refined_subject_mask_runs_without_worker_drafts(refined_parent)
    row = _step(root, "refined_subject_masks")

    # Without a worker draft the resolver receives the very same parent.
    assert visible is refined_parent
    assert hidden == ()
    assert row["status"] == "ok"
    assert row["run_name"] == "refined_subject_masks_001"
    assert row["details"] == {
        "reason": "present",
        "latest_selector": "source_match_latest_attr",
        "upstream": {"subject_masks": "ok"},
        "expected_source_subject_mask_run": "subject_masks_001",
        "source_subject_mask_run": "subject_masks_001",
        "zarr_use": "analysis",
        "is_production": True,
        "has_raw_video_attr": False,
    }


def test_flat_attribute_selection_is_not_displaced_by_an_inactive_bundle() -> None:
    root = _mask_root()
    refined_parent = root["refined_subject_masks_runs"]
    refined_parent.attrs["latest"] = "refined_subject_masks_editable_v1"
    refined_parent.add_group(
        "refined_subject_masks_editable_v1",
        attrs={**COMPLETE, "source_subject_mask_run": RAW_SM},
    )

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "ok"
    assert row["run_name"] == "refined_subject_masks_editable_v1"
    details = row["details"]
    assert details["latest_selector"] == "source_match_latest_attr"
    assert details["source_subject_mask_run"] == RAW_SM
    for bundle_key in (
        "authority_activation_state",
        "ignored_worker_draft_runs",
        "source_subject_mask_binding",
        "subject_mask_bundle_id",
    ):
        assert bundle_key not in details


def test_flat_attribute_route_ignores_a_worker_draft_that_sorts_last() -> None:
    root = _mask_root(with_bundle=False)
    refined_parent = root["refined_subject_masks_runs"]
    refined_parent[REFINED_SM].attrs["source_subject_mask_run"] = RAW_SM

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "ok"
    assert row["run_name"] == REFINED_SM
    assert row["details"]["latest_selector"] == "source_match_sorted_fallback"
    assert row["details"]["source_subject_mask_run"] == RAW_SM


def test_worker_draft_alone_is_never_reported_as_a_run() -> None:
    root = _mask_root(with_bundle=False)
    del root["refined_subject_masks_runs"]._children[REFINED_SM]

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "na"
    assert row["run_name"] is None
    assert DRAFT_SM not in json.dumps(row["details"])


def test_published_run_without_bundle_or_flat_attribute_is_not_ok() -> None:
    row = _step(_mask_root(with_bundle=False), "refined_subject_masks")

    assert row["status"] == "na"
    assert row["run_name"] is None
    assert row["details"]["reason"] == "missing_source_subject_mask_run"
    assert row["details"]["latest_refined_subject_masks_run"] == REFINED_SM


def test_worker_draft_is_identified_by_its_audit_manifest_not_its_name() -> None:
    retry_draft = _FakeGroup(attrs=_worker_draft_attrs())
    published = _FakeGroup(attrs=_published_refined_attrs())
    sealed_in_place = _FakeGroup(
        attrs={**_worker_draft_attrs(), "stage_selector_eligible": True}
    )
    historical = _FakeGroup(attrs={"source_subject_mask_run": "subject_masks_001"})

    assert is_refined_subject_mask_worker_draft(retry_draft)
    assert not is_refined_subject_mask_worker_draft(published)
    assert not is_refined_subject_mask_worker_draft(sealed_in_place)
    assert not is_refined_subject_mask_worker_draft(historical)


# --------------------------------------------------------------------------
# The same layout in a real Zarr store
# --------------------------------------------------------------------------


def _write_groups(fake: _FakeGroup, group: zarr.Group) -> None:
    group.attrs.update(fake.attrs)
    for name, child in fake._children.items():
        _write_groups(child, group.create_group(name))


def test_snapshot_and_bundle_selection_on_a_real_zarr_root(tmp_path: Path) -> None:
    """The draft-hiding parent view and both routes work on ``zarr.Group``."""

    fake = _mask_root()
    keypoints = _keypoint_root(_snapshot_attrs(RAW_KP))
    for family in ("keypoints_runs", "refined_keypoints_runs"):
        fake._children[family] = keypoints[family]
    # The store epoch is then read from the root through the parent's store,
    # which the draft-hiding view must hand through unchanged.
    fake.attrs["palette_store_epoch"] = 1
    del fake["refined_subject_masks_runs"].attrs["palette_store_epoch"]
    store_path = tmp_path / "recording_analysis.zarr"
    _write_groups(fake, zarr.open_group(str(store_path), mode="w"))

    root = zarr.open_group(str(store_path), mode="r", use_consolidated=False)
    refined_keypoints = _step(root, "refined_keypoints")
    refined_masks = _step(root, "refined_subject_masks")

    assert refined_keypoints["status"] == "ok"
    assert refined_keypoints["run_name"] == REFINED_KP
    assert (
        refined_keypoints["details"]["latest_selector"]
        == "snapshot_source_match_sorted_fallback"
    )
    assert refined_masks["status"] == "ok"
    assert refined_masks["run_name"] == REFINED_SM
    assert (
        refined_masks["details"]["latest_selector"]
        == "subject_mask_bundle_member_inactive"
    )
    assert refined_masks["details"]["ignored_worker_draft_runs"] == [DRAFT_SM]

    # Without the bundle the flat resolver sees the parent through the view:
    # the published run is "latest", the draft stays invisible.
    visible, hidden = refined_subject_mask_runs_without_worker_drafts(
        root["refined_subject_masks_runs"]
    )
    assert hidden == (DRAFT_SM,)
    assert sorted(visible.group_keys()) == [REFINED_SM]
    assert DRAFT_SM not in visible
    assert visible.attrs["palette_completion_epoch"] == 2
    assert visible.store is root["refined_subject_masks_runs"].store


# --------------------------------------------------------------------------
# Root ``subject_mask_authority`` on a store written by the real publishers
# --------------------------------------------------------------------------

# Three bundles, as on the first recording that had one chosen among several:
# the activated bundle's raw run is not the alphabetically last raw run.
MASK_LABELS = ("walkthrough", "pad512", "component")
ACTIVE_LABEL = "component"
LAST_LABEL = sorted(MASK_LABELS)[-1]
SHAPE_OF_LATEST = "subject_shape_canary_v1"
SHAPE_OF_ACTIVE = "subject_shape_component_canary_v1"
AUTHORITY_DETAIL_KEYS = (
    "root_subject_mask_authority_present",
    "subject_mask_authority_errors",
    "subject_mask_authority_generation",
    "subject_mask_bundle_id",
    "subject_mask_bundle_manifest_digest",
)
BASE_DETAILS = {
    "zarr_use": "analysis",
    "is_production": True,
    "has_raw_video_attr": False,
}


def _published_mask_store(tmp_path: Path, *, activate: Optional[str]) -> Path:
    """Three real bundle publications and, optionally, one real activation."""

    archive = small_bundle._analysis_archive(tmp_path)
    root = zarr.open_group(str(archive), mode="a", zarr_format=3)
    root.attrs["has_raw_video"] = False
    crop_parent = root.create_group("crop_runs")
    crop_parent.attrs.update(STRICT_PARENT)
    crop_parent.create_group("crop_walkthrough_v1").attrs.update(COMPLETE)
    for label in MASK_LABELS:
        bundle_fixture._publish(archive, tmp_path, label)
    if activate is not None:
        result = activate_recording_bundle(
            analysis_zarr=archive, bundle_id=f"bundle_{activate}", apply=True
        )
        assert result["status"] == "activated"
    return archive


def _add_subject_shape_runs(archive: Path) -> None:
    """``latest`` reads the last bundle's refined run and a second run reads
    the activated bundle's, as on the recording this was found on."""

    root = zarr.open_group(str(archive), mode="a", use_consolidated=False)
    parent = root.require_group("analysis").create_group("subject_shape_runs")
    parent.attrs.update(
        {**STRICT_PARENT, "latest": SHAPE_OF_LATEST, "latest_complete": SHAPE_OF_LATEST}
    )
    parent.create_group(SHAPE_OF_LATEST).attrs.update(
        {
            **COMPLETE,
            "stage_selector_eligible": True,
            "source_refined_subject_masks_run": f"refined_{LAST_LABEL}",
        }
    )
    parent.create_group(SHAPE_OF_ACTIVE).attrs.update(
        {
            **COMPLETE,
            "stage_selector_eligible": False,
            "source_refined_subject_masks_run": f"refined_{ACTIVE_LABEL}",
        }
    )


def _open(archive: Path) -> zarr.Group:
    return zarr.open_group(str(archive), mode="r", use_consolidated=False)


def _edit(archive: Path) -> zarr.Group:
    return zarr.open_group(str(archive), mode="a", use_consolidated=False)


def test_never_activated_bundles_keep_the_sorted_fallback_rows(tmp_path: Path) -> None:
    """No root envelope: the rows are what they were before this route."""

    archive = _published_mask_store(tmp_path, activate=None)
    _add_subject_shape_runs(archive)
    root = _open(archive)
    assert "subject_mask_authority" not in root.attrs

    raw = _step(root, "subject_masks")
    refined = _step(root, "refined_subject_masks")
    shape = _step(root, "subject_shape")

    assert raw["status"] == "ok"
    assert raw["run_name"] == f"raw_{LAST_LABEL}"
    assert raw["details"]["reason"] == "present"
    assert raw["details"]["latest_selector"] == "sorted_fallback"
    assert raw["details"]["upstream"] == {"crop": "ok"}
    for key in AUTHORITY_DETAIL_KEYS:
        assert key not in raw["details"]
    assert refined["status"] == "ok"
    assert refined["run_name"] == f"refined_{LAST_LABEL}"
    details = refined["details"]
    assert details["reason"] == "present"
    assert details["latest_selector"] == "subject_mask_bundle_member_inactive"
    assert details["authority_activation_state"] == "not_activated"
    assert details["source_subject_mask_run"] == f"raw_{LAST_LABEL}"
    assert details["source_subject_mask_binding"] == "subject_mask_bundle_manifest"
    assert details["subject_mask_bundle_id"] == f"bundle_{LAST_LABEL}"
    assert "subject_mask_authority_generation" not in details
    assert "root_subject_mask_authority_present" not in details
    assert shape["status"] == "ok"
    assert shape["run_name"] == SHAPE_OF_LATEST
    assert shape["details"]["latest_selector"] == "latest_attr"


@pytest.mark.parametrize(
    ("parent_attrs", "runs", "expected_run", "expected_selector"),
    [
        (
            {"latest": "subject_masks_001"},
            {"subject_masks_001": {}, "subject_masks_zzz": {}},
            "subject_masks_001",
            "latest_attr",
        ),
        (
            {"latest": "subject_masks_gone", "latest_complete": "subject_masks_001"},
            {"subject_masks_001": {}, "subject_masks_zzz": {}},
            "subject_masks_001",
            "latest_complete",
        ),
        (
            # The registry has no ``authoritative_run`` route for mask rows:
            # the attribute is not read and the row follows ``latest``.
            {"latest": "subject_masks_zzz", "authoritative_run": "subject_masks_001"},
            {"subject_masks_001": {}, "subject_masks_zzz": {}},
            "subject_masks_zzz",
            "latest_attr",
        ),
        (
            # Unstamped legacy parent: the completion owner's reverse-name scan.
            {},
            {"subject_masks_001": {}, "subject_masks_zzz": {}},
            "subject_masks_zzz",
            "latest_complete",
        ),
        (
            STRICT_PARENT,
            {
                "subject_masks_001": COMPLETE,
                "subject_masks_zzz": {"palette_run_completion_status": "running"},
            },
            "subject_masks_001",
            "sorted_fallback",
        ),
    ],
)
def test_raw_subject_mask_selection_without_root_authority_is_unchanged(
    tmp_path: Path,
    parent_attrs: Dict[str, object],
    runs: Dict[str, Dict[str, object]],
    expected_run: str,
    expected_selector: str,
) -> None:
    fake = _root()
    parent = fake.add_group("subject_mask_runs", attrs=parent_attrs)
    for name, attrs in runs.items():
        parent.add_group(
            name, attrs={"method": "subject_mask_threshold_lr_v1", **attrs}
        )
    store_path = tmp_path / "recording_analysis.zarr"
    _write_groups(fake, zarr.open_group(str(store_path), mode="w"))

    for root in (fake, _open(store_path)):
        row = _step(root, "subject_masks")
        assert row["status"] == "ok"
        assert row["run_name"] == expected_run
        # Exact details: no key added by the authority route.
        assert row["details"] == {
            **BASE_DETAILS,
            "reason": "present",
            "latest_selector": expected_selector,
            "upstream": {"crop": "ok"},
        }


def test_store_without_subject_mask_runs_or_authority_is_unchanged() -> None:
    row = _step(_root(), "subject_masks")

    assert row["status"] == "na"
    assert row["run_name"] is None
    assert row["details"] == {
        **BASE_DETAILS,
        "reason": "production_dataset",
        "latest_selector": "none",
        "upstream": {"crop": "ok"},
    }


def test_activation_lease_without_an_authority_keeps_the_unchanged_rows(
    tmp_path: Path,
) -> None:
    """A first activation in flight has committed nothing: nothing changes."""

    archive = _published_mask_store(tmp_path, activate=None)
    before = [
        _step(_open(archive), step)
        for step in ("subject_masks", "refined_subject_masks")
    ]
    _edit(archive).attrs["subject_mask_authority_lease"] = {"owner_uuid": "pytest"}

    after = [
        _step(_open(archive), step)
        for step in ("subject_masks", "refined_subject_masks")
    ]

    assert after == before
    assert after[0]["details"]["latest_selector"] == "sorted_fallback"


def test_activated_bundle_selects_its_raw_member_not_the_last_run_by_name(
    tmp_path: Path,
) -> None:
    archive = _published_mask_store(tmp_path, activate=ACTIVE_LABEL)
    root = _open(archive)
    authority = root.attrs["subject_mask_authority"]
    assert authority["bundle_id"] == f"bundle_{ACTIVE_LABEL}"
    assert sorted(root["subject_mask_runs"].group_keys())[-1] == f"raw_{LAST_LABEL}"

    row = _step(root, "subject_masks")

    assert row["status"] == "ok"
    assert row["run_name"] == f"raw_{ACTIVE_LABEL}"
    details = row["details"]
    assert details["reason"] == "present"
    assert details["latest_selector"] == "subject_mask_authority"
    assert details["subject_mask_authority_generation"] == 1
    assert details["subject_mask_bundle_id"] == f"bundle_{ACTIVE_LABEL}"
    assert (
        details["subject_mask_bundle_manifest_digest"]
        == authority["bundle_manifest_digest"]
    )
    assert "subject_mask_authority_errors" not in details
    assert "root_subject_mask_authority_present" not in details


def test_activated_bundle_selects_its_refined_member(tmp_path: Path) -> None:
    archive = _published_mask_store(tmp_path, activate=ACTIVE_LABEL)
    root = _open(archive)
    authority = root.attrs["subject_mask_authority"]

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "ok"
    assert row["run_name"] == f"refined_{ACTIVE_LABEL}"
    details = row["details"]
    assert details["reason"] == "present"
    assert details["latest_selector"] == "subject_mask_authority"
    assert details["upstream"] == {"subject_masks": "ok"}
    assert details["expected_source_subject_mask_run"] == f"raw_{ACTIVE_LABEL}"
    assert details["source_subject_mask_run"] == f"raw_{ACTIVE_LABEL}"
    assert details["source_subject_mask_binding"] == "subject_mask_bundle_manifest"
    assert details["subject_mask_authority_generation"] == 1
    assert details["subject_mask_bundle_id"] == f"bundle_{ACTIVE_LABEL}"
    assert (
        details["subject_mask_bundle_manifest_digest"]
        == authority["bundle_manifest_digest"]
    )
    # An activated member is not reported as a never-activated candidate.
    assert "authority_activation_state" not in details
    assert "subject_mask_bundle_candidates" not in details
    assert "root_subject_mask_authority_present" not in details


def test_subject_shape_follows_the_activated_refined_member(tmp_path: Path) -> None:
    archive = _published_mask_store(tmp_path, activate=ACTIVE_LABEL)
    _add_subject_shape_runs(archive)

    row = _step(_open(archive), "subject_shape")

    assert row["status"] == "ok"
    assert row["run_name"] == SHAPE_OF_ACTIVE
    details = row["details"]
    assert details["reason"] == "present"
    assert details["upstream"] == {"refined_subject_masks": "ok"}
    assert details["source_freshness_state"] == "fresh"
    assert details["expected_source_refined_subject_masks_run"] == (
        f"refined_{ACTIVE_LABEL}"
    )
    # ``latest`` still names the run derived from the other bundle.
    assert details["latest_run"] == SHAPE_OF_LATEST
    assert details["latest_selector"] == "source_match_sorted_fallback"


def test_replacing_the_active_bundle_moves_both_rows(tmp_path: Path) -> None:
    archive = _published_mask_store(tmp_path, activate=ACTIVE_LABEL)
    result = activate_recording_bundle(
        analysis_zarr=archive,
        bundle_id="bundle_pad512",
        apply=True,
        replace_active_bundle=f"bundle_{ACTIVE_LABEL}",
    )
    assert result["status"] == "activated"
    root = _open(archive)

    raw = _step(root, "subject_masks")
    refined = _step(root, "refined_subject_masks")

    assert (raw["status"], raw["run_name"]) == ("ok", "raw_pad512")
    assert (refined["status"], refined["run_name"]) == ("ok", "refined_pad512")
    assert raw["details"]["subject_mask_authority_generation"] == 2
    assert refined["details"]["subject_mask_authority_generation"] == 2


def _tamper_authority(archive: Path, damage: str) -> None:
    root = _edit(archive)
    authority = copy.deepcopy(dict(root.attrs["subject_mask_authority"]))
    bundle_path = f"subject_mask_bundle_runs/bundle_{ACTIVE_LABEL}"
    raw_path = f"subject_mask_runs/raw_{ACTIVE_LABEL}"
    if damage == "lease":
        root.attrs["subject_mask_authority_lease"] = {"owner_uuid": "pytest"}
    elif damage == "not_an_object":
        root.attrs["subject_mask_authority"] = f"bundle_{ACTIVE_LABEL}"
    elif damage == "generation":
        root.attrs["subject_mask_authority_generation"] = 7
    elif damage == "manifest_digest":
        authority["bundle_manifest_digest"] = "0" * 64
        root.attrs["subject_mask_authority"] = authority
    elif damage == "names_another_bundle":
        authority["bundle_id"] = f"bundle_{LAST_LABEL}"
        authority["bundle_path"] = f"subject_mask_bundle_runs/bundle_{LAST_LABEL}"
        root.attrs["subject_mask_authority"] = authority
    elif damage == "missing_bundle":
        authority["bundle_id"] = "bundle_gone"
        authority["bundle_path"] = "subject_mask_bundle_runs/bundle_gone"
        root.attrs["subject_mask_authority"] = authority
    elif damage == "members_differ":
        authority["members"]["raw"]["run_id"] = f"raw_{LAST_LABEL}"
        authority["members"]["raw"]["run_path"] = f"subject_mask_runs/raw_{LAST_LABEL}"
        root.attrs["subject_mask_authority"] = authority
    elif damage == "extra_field":
        authority["reviewed"] = True
        root.attrs["subject_mask_authority"] = authority
    elif damage == "bundle_not_ready":
        root[bundle_path].attrs["subject_mask_bundle_selector_eligible"] = False
    elif damage == "raw_member_not_ready":
        root[raw_path].attrs["subject_mask_bundle_selector_eligible"] = False
    elif damage == "raw_member_manifest_changed":
        manifest = copy.deepcopy(dict(root[raw_path].attrs["run_manifest"]))
        manifest["payload_digest"] = "0" * 64
        root[raw_path].attrs["run_manifest"] = manifest
    elif damage == "raw_member_incomplete":
        root[raw_path].attrs.update(
            {"status": "failed", "palette_run_completion_status": "failed"}
        )
    elif damage == "bundle_incomplete":
        root[bundle_path].attrs.update(
            {"status": "running", "palette_run_completion_status": "running"}
        )
    elif damage == "other_recording":
        root.attrs["recording_id"] = "recording_002"
    else:  # pragma: no cover - a typo in the parametrization
        raise AssertionError(damage)


@pytest.mark.parametrize(
    "damage",
    [
        "lease",
        "not_an_object",
        "generation",
        "manifest_digest",
        "names_another_bundle",
        "missing_bundle",
        "members_differ",
        "extra_field",
        "bundle_not_ready",
        "raw_member_not_ready",
        "raw_member_manifest_changed",
        "raw_member_incomplete",
        "bundle_incomplete",
        "other_recording",
    ],
)
def test_root_authority_that_does_not_validate_is_reported_not_replaced_by_name_order(
    tmp_path: Path, damage: str
) -> None:
    archive = _published_mask_store(tmp_path, activate=ACTIVE_LABEL)
    _add_subject_shape_runs(archive)
    _tamper_authority(archive, damage)
    root = _open(archive)

    raw = _step(root, "subject_masks")
    refined = _step(root, "refined_subject_masks")
    shape = _step(root, "subject_shape")

    for row in (raw, refined):
        assert row["status"] == "na"
        assert row["run_name"] is None
        details = row["details"]
        assert details["reason"] == "subject_mask_authority_unresolved"
        assert details["latest_selector"] == "subject_mask_authority_unresolved"
        assert details["root_subject_mask_authority_present"] is True
        assert details["subject_mask_authority_errors"]
        assert all(
            isinstance(error, str) and error
            for error in details["subject_mask_authority_errors"]
        )
        assert "subject_mask_authority_generation" not in details
    assert shape["status"] == "na"
    assert shape["run_name"] is None
    assert shape["details"]["reason"] == "upstream_refined_subject_masks_missing"


def test_activated_refined_member_that_became_incomplete_is_not_ok(
    tmp_path: Path,
) -> None:
    """The raw member stays selected; the refined member is diagnosed."""

    archive = _published_mask_store(tmp_path, activate=ACTIVE_LABEL)
    _edit(archive)[f"refined_subject_masks_runs/refined_{ACTIVE_LABEL}"].attrs.update(
        {"status": "failed", "palette_run_completion_status": "failed"}
    )
    root = _open(archive)

    raw = _step(root, "subject_masks")
    refined = _step(root, "refined_subject_masks")

    assert (raw["status"], raw["run_name"]) == ("ok", f"raw_{ACTIVE_LABEL}")
    assert raw["details"]["latest_selector"] == "subject_mask_authority"
    assert refined["status"] == "na"
    assert refined["run_name"] is None
    assert refined["details"]["reason"] == (
        "subject_mask_bundle_refined_member_incomplete"
    )
    assert refined["details"]["latest_selector"] == "subject_mask_bundle_unusable"
    assert refined["details"]["root_subject_mask_authority_present"] is True
    # The other bundles keep their diagnosis against the selected raw run.
    states = {
        candidate["bundle_id"]: candidate["state"]
        for candidate in refined["details"]["subject_mask_bundle_candidates"]
    }
    assert states == {
        f"bundle_{ACTIVE_LABEL}": "refined_member_incomplete",
        "bundle_pad512": "other_raw_run",
        f"bundle_{LAST_LABEL}": "other_raw_run",
    }


def test_owner_resolver_reads_the_committed_authority_of_an_open_root(
    tmp_path: Path,
) -> None:
    archive = _published_mask_store(tmp_path, activate=ACTIVE_LABEL)
    root = _open(archive)

    resolved = resolve_active_subject_mask_bundle_from_root(root)

    assert resolved is not None
    assert resolved["bundle_id"] == f"bundle_{ACTIVE_LABEL}"
    assert resolved["generation"] == 1
    assert resolved["authority"] == dict(root.attrs["subject_mask_authority"])
    assert resolved["bundle_manifest_digest"] == (
        root.attrs["subject_mask_authority"]["bundle_manifest_digest"]
    )
    assert {
        role: member["run_path"] for role, member in resolved["members"].items()
    } == {
        "raw": f"subject_mask_runs/raw_{ACTIVE_LABEL}",
        "refined": f"refined_subject_masks_runs/refined_{ACTIVE_LABEL}",
        "quality": f"subject_mask_quality_runs/quality_{ACTIVE_LABEL}",
    }
    # The same bundle the owner's path-based consumer admission admits.
    admission = validate_subject_mask_bundle_admission(
        analysis_zarr=archive, bundle_id=str(resolved["bundle_id"])
    )
    assert admission["bundle_manifest_digest"] == resolved["bundle_manifest_digest"]


def test_owner_resolver_returns_none_without_a_root_authority(tmp_path: Path) -> None:
    archive = _published_mask_store(tmp_path, activate=None)

    assert resolve_active_subject_mask_bundle_from_root(_open(archive)) is None


# --------------------------------------------------------------------------
# Eye angles read from a keypoint coordinate successor
# --------------------------------------------------------------------------

KP_RAW = "keypoints_component_canary_v1"
KP_OTHER_RAW = "keypoints_pad512_canary_v2"
KP_REFINED = "refined_keypoints_component_canary_v1"
KP_SUCCESSOR = "keypoints_coordinate_successor_component_canary_v1"
KP_SOURCE_AUTHORITY_KIND = "committed_root_keypoint_bundle_authority_v1"
EYE_RUN = "eye_angles_v6_component_canary_v1"


def _sealed_manifest(role: str, run_id: str) -> Dict[str, object]:
    payload = {
        "run_id": run_id,
        "logical_content": {"digest": canonical_json_sha256({"content": run_id})},
    }
    return {
        "schema_id": f"pytest.{role}.run_manifest",
        "schema_version": 1,
        "payload_digest": canonical_json_sha256(payload),
        "payload": payload,
    }


def _sealed_run_attrs(role: str, run_id: str) -> Dict[str, object]:
    return {
        **COMPLETE,
        "production_candidate": True,
        "stage_selector_eligible": False,
        "run_manifest": _sealed_manifest(role, run_id),
    }


def _keypoint_bundle_root() -> _FakeGroup:
    """A root whose keypoint rows are selected by ``keypoint_bundle_authority``."""

    root = _FakeGroup(
        attrs={"recording_id": RECORDING_IDENTITY, "has_raw_video": False}
    )
    specs = {
        "crop": ("crop_runs", "crop_geometry_walkthrough_v1"),
        "raw_keypoints": ("keypoints_runs", KP_RAW),
        "keypoint_quality": ("keypoint_quality_runs", "keypoint_quality_v1"),
        "refined_keypoints": ("refined_keypoints_runs", KP_REFINED),
        "body_frame": ("analysis/body_frame_runs", "body_frame_v1"),
    }
    declarations: Dict[str, Dict[str, object]] = {}
    for role, (parent_path, run_id) in specs.items():
        parent = root
        for part in parent_path.split("/"):
            child = parent.get(part)
            if child is None:
                child = parent.add_group(
                    part, attrs=STRICT_PARENT if part.endswith("_runs") else None
                )
            parent = child
        attrs = _sealed_run_attrs(role, run_id)
        parent.add_group(run_id, attrs=attrs)
        manifest = attrs["run_manifest"]
        declaration: Dict[str, object] = {
            "run_id": run_id,
            "run_path": f"{parent_path}/{run_id}",
            "manifest_payload_digest": manifest["payload_digest"],
            "manifest_document_digest": canonical_json_sha256(manifest),
        }
        if role != "crop":
            declaration["role"] = role
        declarations[role] = declaration
    root.attrs["keypoint_bundle_authority_generation"] = 2
    root.attrs["keypoint_bundle_authority"] = {
        "schema_id": "palette.keypoint.bundle_authority",
        "schema_version": 1,
        "generation": 2,
        "base_generation": 1,
        "policy": "sealed_four_surface_root_authority_then_consolidated_visibility_v1",
        "activation_plan_payload_digest": "a" * 64,
        "prior_authority_present": True,
        "prior_authority_digest": "c" * 64,
        "crop": declarations.pop("crop"),
        "members": declarations,
        "activated_at_utc": "2026-12-21T02:21:58+00:00",
        "activation_owner_uuid": "b" * 32,
    }
    # A second raw run that is not a member of the active bundle.
    root["keypoints_runs"].add_group(
        KP_OTHER_RAW, attrs=_sealed_run_attrs("raw_keypoints", KP_OTHER_RAW)
    )
    return root


def _successor_store(
    tmp_path: Path,
    *,
    eye_source: str = KP_SUCCESSOR,
    stamp: bool = True,
    source_run: str = KP_RAW,
    sealed_generation: int = 2,
    drop_active_bundle: bool = False,
) -> Path:
    """A real Zarr root with one successor run and one eye-angle run.

    The successor's lineage record and its coordinate record are written by
    their owners' own stamping functions; no validator is replaced.
    """

    fake = _keypoint_bundle_root()
    fake["keypoints_runs"].add_group(
        KP_SUCCESSOR, attrs=_sealed_run_attrs("raw_keypoints", KP_SUCCESSOR)
    )
    fake["analysis"].add_group("eye_angle_runs", attrs=STRICT_PARENT).add_group(
        EYE_RUN,
        attrs={
            **COMPLETE,
            "stage_selector_eligible": False,
            "method": "ellipse_and_centroid_eye_angles",
            "method_version": "eye_angle_analysis.v6",
            "source_keypoints_run": eye_source,
        },
    )
    store_path = tmp_path / "recording_analysis.zarr"
    _write_groups(fake, zarr.open_group(str(store_path), mode="w"))
    root = _edit(store_path)
    if stamp:
        run = root[f"keypoints_runs/{KP_SUCCESSOR}"]
        coordinate = stamp_and_bind_persisted_coordinate_record(
            run,
            {"schema_id": "pytest.keypoint_coordinate_context", "schema_version": 1},
            attr_name="keypoint_coordinate_context",
        )
        sealed_authority = copy.deepcopy(dict(root.attrs["keypoint_bundle_authority"]))
        sealed_authority["generation"] = sealed_generation
        sealed_authority["base_generation"] = sealed_generation - 1
        stamp_coordinate_successor_authority(
            run,
            build_coordinate_successor_authority(
                kind=KEYPOINT_COORDINATE_SUCCESSOR_KIND,
                source_family="keypoints_runs",
                source_run_path=f"keypoints_runs/{source_run}",
                source_manifest=dict(
                    root[f"keypoints_runs/{source_run}"].attrs["run_manifest"]
                ),
                source_authority_kind=KP_SOURCE_AUTHORITY_KIND,
                source_authority=sealed_authority,
                successor_family="keypoints_runs",
                successor_run_path=f"keypoints_runs/{KP_SUCCESSOR}",
                payload_equivalence={"policy": "pytest"},
                coordinate_records={
                    "context": {
                        "record_ref": coordinate.record_ref,
                        "record_sha256": coordinate.record_sha256,
                    }
                },
            ),
        )
    if drop_active_bundle:
        # The same runs selected through the families' own selectors.
        del root.attrs["keypoint_bundle_authority"]
        del root.attrs["keypoint_bundle_authority_generation"]
        for family, run_id in (
            ("crop_runs", "crop_geometry_walkthrough_v1"),
            ("keypoints_runs", KP_RAW),
            ("refined_keypoints_runs", KP_REFINED),
        ):
            root[family].attrs.update({"latest": run_id, "latest_complete": run_id})
            root[f"{family}/{run_id}"].attrs["stage_selector_eligible"] = True
        root[f"refined_keypoints_runs/{KP_REFINED}"].attrs[
            "source_keypoints_run"
        ] = KP_RAW
    return store_path


EYE_OK_DETAILS = {
    **BASE_DETAILS,
    "reason": "present",
    "analysis_family": "eye_angle_runs",
    "latest_selector": "sorted_fallback",
    "upstream": {"keypoints": "ok", "refined_keypoints": "ok", "subject_shape": "na"},
    "run_state": "complete",
    "method": "ellipse_and_centroid_eye_angles",
    "method_version": "eye_angle_analysis.v6",
    "source_freshness_state": "fresh",
    "expected_source_refs": {"source_keypoints_run": KP_REFINED},
    "expected_source_keypoints_run": KP_REFINED,
}
EYE_STALE_DETAILS = {
    **BASE_DETAILS,
    "reason": "stale_vs_latest_refined_keypoints",
    "analysis_family": "eye_angle_runs",
    "latest_selector": "source_mismatch",
    "upstream": EYE_OK_DETAILS["upstream"],
    "source_freshness_state": "stale",
    "expected_source_refs": {"source_keypoints_run": KP_REFINED},
    "expected_source_keypoints_run": KP_REFINED,
    "actual_source_refs": {"source_keypoints_run": KP_SUCCESSOR},
    "source_ref_mismatches": [
        {
            "attr": "source_keypoints_run",
            "stage": "refined_keypoints",
            "expected": KP_REFINED,
            "actual": KP_SUCCESSOR,
        }
    ],
    "latest_run": EYE_RUN,
}


def test_eye_angles_that_read_refined_keypoints_are_unchanged(tmp_path: Path) -> None:
    root = _open(_successor_store(tmp_path, eye_source=KP_REFINED))
    assert _step(root, "refined_keypoints")["run_name"] == KP_REFINED

    row = _step(root, "eye_angles")

    assert row["status"] == "ok"
    assert row["run_name"] == EYE_RUN
    assert row["details"] == {
        **EYE_OK_DETAILS,
        "source_keypoints_run": KP_REFINED,
        "actual_source_refs": {"source_keypoints_run": KP_REFINED},
    }


def test_eye_angles_that_read_a_run_without_a_lineage_record_stay_stale(
    tmp_path: Path,
) -> None:
    """The row is unchanged, although the run is named like a successor.

    A run is a successor by its lineage record, never by its name.
    """

    row = _step(_open(_successor_store(tmp_path, stamp=False)), "eye_angles")

    assert row["status"] == "na"
    assert row["run_name"] is None
    assert row["details"] == EYE_STALE_DETAILS


def test_eye_angles_from_a_successor_of_the_active_raw_keypoints_are_fresh(
    tmp_path: Path,
) -> None:
    store_path = _successor_store(tmp_path)
    root = _open(store_path)
    assert _step(root, "keypoints")["run_name"] == KP_RAW
    assert _step(root, "refined_keypoints")["run_name"] == KP_REFINED
    successor_attrs = root[f"keypoints_runs/{KP_SUCCESSOR}"].attrs

    row = _step(root, "eye_angles")

    assert row["status"] == "ok"
    assert row["run_name"] == EYE_RUN
    assert row["details"] == {
        **EYE_OK_DETAILS,
        "source_keypoints_run": KP_SUCCESSOR,
        "actual_source_refs": {"source_keypoints_run": KP_SUCCESSOR},
        "accepted_derived_source_refs": {
            "source_keypoints_run": {
                "binding": "keypoint_coordinate_successor",
                "run_path": f"keypoints_runs/{KP_SUCCESSOR}",
                "derived_from_run_path": f"keypoints_runs/{KP_RAW}",
                "coordinate_successor_authority_digest": successor_attrs[
                    COORDINATE_SUCCESSOR_AUTHORITY_DIGEST_ATTR
                ],
                "keypoint_bundle_authority_digest": canonical_json_sha256(
                    dict(root.attrs["keypoint_bundle_authority"])
                ),
                "keypoint_bundle_authority_generation": 2,
            }
        },
    }


def _refused_eye_row(root: object) -> str:
    """Assert the stale row is otherwise unchanged; return the refusal reason."""

    row = _step(root, "eye_angles")
    assert row["status"] == "na"
    assert row["run_name"] is None
    details = dict(row["details"])
    (refusal,) = details.pop("derived_source_ref_refusals")
    assert details == EYE_STALE_DETAILS
    assert set(refusal) == {"attr", "actual", "binding", "reason"}
    assert refusal["attr"] == "source_keypoints_run"
    assert refusal["actual"] == KP_SUCCESSOR
    assert refusal["binding"] == "keypoint_coordinate_successor"
    return str(refusal["reason"])


def test_successor_of_a_run_that_is_not_the_selected_raw_run_stays_stale(
    tmp_path: Path,
) -> None:
    store_path = _successor_store(tmp_path, source_run=KP_OTHER_RAW)

    reason = _refused_eye_row(_open(store_path))

    assert reason == "successor_source_is_not_the_selected_raw_keypoint_run"


def test_successor_sealed_under_a_replaced_bundle_authority_stays_stale(
    tmp_path: Path,
) -> None:
    store_path = _successor_store(tmp_path, sealed_generation=1)

    reason = _refused_eye_row(_open(store_path))

    assert reason == "successor_sealed_under_another_keypoint_bundle_authority"


def test_successor_without_an_active_keypoint_bundle_stays_stale(
    tmp_path: Path,
) -> None:
    store_path = _successor_store(tmp_path, drop_active_bundle=True)
    root = _open(store_path)
    assert _step(root, "keypoints")["run_name"] == KP_RAW
    assert _step(root, "refined_keypoints")["run_name"] == KP_REFINED

    reason = _refused_eye_row(root)

    assert reason == "successor_sealed_under_another_keypoint_bundle_authority"


@pytest.mark.parametrize(
    "damage",
    ["record_tampered", "record_digest", "coordinate_record_changed", "source_changed"],
)
def test_successor_whose_lineage_record_no_longer_validates_stays_stale(
    tmp_path: Path, damage: str
) -> None:
    store_path = _successor_store(tmp_path)
    root = _edit(store_path)
    run = root[f"keypoints_runs/{KP_SUCCESSOR}"]
    if damage == "record_tampered":
        document = copy.deepcopy(dict(run.attrs[COORDINATE_SUCCESSOR_AUTHORITY_ATTR]))
        document["payload"]["source"]["run_path"] = f"keypoints_runs/{KP_OTHER_RAW}"
        run.attrs[COORDINATE_SUCCESSOR_AUTHORITY_ATTR] = document
    elif damage == "record_digest":
        run.attrs[COORDINATE_SUCCESSOR_AUTHORITY_DIGEST_ATTR] = "0" * 64
    elif damage == "coordinate_record_changed":
        run.attrs["keypoint_coordinate_context"] = {
            "schema_id": "pytest.keypoint_coordinate_context",
            "schema_version": 2,
        }
    else:
        # The raw member the record names was rewritten after publication:
        # the committed bundle authority no longer validates at all, and the
        # keypoint rows fail closed as they did before.
        source = root[f"keypoints_runs/{KP_RAW}"]
        source.attrs["run_manifest"] = _sealed_manifest("raw_keypoints", "rewritten")
        with pytest.raises(ValueError, match="manifest changed"):
            _step(_open(store_path), "eye_angles")
        return

    reason = _refused_eye_row(_open(store_path))

    assert reason.startswith("successor_lineage_record_invalid: ")


def test_incomplete_successor_stays_stale(tmp_path: Path) -> None:
    store_path = _successor_store(tmp_path)
    _edit(store_path)[f"keypoints_runs/{KP_SUCCESSOR}"].attrs.update(
        {"status": "failed", "palette_run_completion_status": "failed"}
    )

    reason = _refused_eye_row(_open(store_path))

    assert reason == "successor_run_incomplete"
