"""Step-status selection for snapshot-bound refined keypoints.

The fakes mirror the attributes of a recording processed by the current
keypoint pipeline: an immutable refined-keypoint snapshot that binds its raw
run in ``source_bindings``.  No real store is opened.
"""

from __future__ import annotations

import copy
import json
from typing import Dict, Optional

import pytest

from fisheye.registry.maintenance import _build_recording_step_rows_from_root
from fisheye.registry.refined_step_selection import (
    refined_keypoint_snapshot_source_run,
)
from fisheye.shared.zarr.keypoint_schema import KeypointDimensions
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.refined_keypoint_manifest import (
    RefinedKeypointSourceBindings,
)

RECORDING_IDENTITY = "source_recording_" + "1" * 64
RAW_KP = "keypoints_walkthrough_v1"
REFINED_KP = "refined_keypoints_walkthrough_v1"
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


def _step(root: _FakeGroup, step_name: str) -> Dict[str, object]:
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
