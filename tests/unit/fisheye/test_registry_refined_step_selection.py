"""Step-status selection for snapshot-bound keypoints and bundle-bound masks.

The fakes mirror the attributes of a recording processed by the current
keypoint-and-mask pipeline: an immutable refined-keypoint snapshot that binds
its raw run in ``source_bindings``, a finalizer worker draft beside the
published refined subject-mask core, and one complete, not-activated
subject-mask bundle.  No real store is opened.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Optional

import pytest
import zarr

from fisheye.registry.maintenance import _build_recording_step_rows_from_root
from fisheye.registry.refined_step_selection import (
    is_refined_subject_mask_worker_draft,
    refined_keypoint_snapshot_source_run,
    refined_subject_mask_runs_without_worker_drafts,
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
)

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
    # Only presence is read: the registry has no resolver for the envelope.
    root.attrs["subject_mask_authority"] = {"bundle_id": BUNDLE}

    row = _step(root, "refined_subject_masks")

    assert row["status"] == "na"
    assert row["run_name"] is None
    details = row["details"]
    assert details["reason"] == "subject_mask_authority_unresolved"
    assert details["latest_selector"] == "subject_mask_authority_unresolved"
    assert details["root_subject_mask_authority_present"] is True
    assert "authority_activation_state" not in details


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
