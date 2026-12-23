"""Native training stores for the head-source option of the native tail review.

Shared by ``test_native_mask_tail_head_source.py``. ``build_native_store``
with ``layout="union"`` reproduces the existing native integration fixture
(``tests/integration/fisheye/test_native_mask_tail_review.py``) exactly; the
``"named_eyes"`` layout adds separately named, approved eye channels.
"""

from __future__ import annotations

import json
import hashlib

import numpy as np
import zarr

from fisheye.shared.recovered_training_review_contract import initial_contract_digest

APPROVED = {"state": "approved", "method": "manual", "intended_use": "training"}
NAMED_EYE_LABELS = ["subject_body", "swim_bladder", "eye_left", "eye_right"]
POSE_LABELS = [
    "eye_right",
    "snout_tip",
    "swim_bladder",
    "eye_left",
    "left_pectoral_fin_tip",
]


def _disk(xx, yy, x, y, r2):
    return ((xx - x) ** 2 + (yy - y) ** 2) <= r2


def build_native_store(path, *, layout="named_eyes", with_pose=True, empty_eye_row=None):
    """Write one native training store; return its path.

    ``named_eyes``: three rows (crop rows 2, 0, 1), body/swim/eye channels with
    exact integer pixel-centre centroids at swim (64, 43), eye_left (58, 26)
    and eye_right (70, 26). ``empty_eye_row`` clears that row's eye_left.
    """
    root = zarr.open_group(str(path), mode="w", use_consolidated=False)
    root.attrs.update(zarr_purpose="training", recording_id="native")
    crop = root.create_group("crop_runs/crop")
    if layout == "union":
        crop.create_array("roi_images", data=np.zeros((2, 128, 128), np.uint8))
        crop.create_array("frame_indices", data=np.array([17, 29], np.int64))
        crop.create_array("roi_coordinates_full", data=np.array([[10, 20], [30, 40]]))
        crop.create_array("bbox_norm_coords", data=np.ones((2, 4), np.float32) / 2)
        crop.create_array("detection_source", data=np.zeros(2, np.int8))
        yy, xx = np.mgrid[:128, :128]
        body = ((xx - 64) / 15) ** 2 + ((yy - 68) / 44) ** 2 <= 1
        swim = ((xx - 64) / 8) ** 2 + ((yy - 46) / 9) ** 2 <= 1
        labels = ["subject_body", "eyes_union", "swim_bladder"]
        masks = np.repeat(np.stack([body, swim, swim])[None], 2, axis=0).astype(np.uint8)
        mask_rows, mask_frames = np.array([1, 0], np.int64), np.array([29, 17], np.int64)
        points = np.array(
            [
                [[74, 34], [64, 25], [64, 46], [54, 34], [80, 50]],
                [[74, 34], [64, 26], [64, 46], [54, 34], [81, 50]],
            ],
            np.float32,
        )
        pose_rows, pose_frames = np.arange(2, dtype=np.int64), np.array([17, 29], np.int64)
    elif layout == "named_eyes":
        yy, xx = np.mgrid[:128, :128]
        body = ((xx - 64) / 13) ** 2 + ((yy - 60) / 48) ** 2 <= 1
        swim = ((xx - 64) / 7) ** 2 + ((yy - 43) / 9) ** 2 <= 1
        left = _disk(xx, yy, 58, 26, 9)
        right = _disk(xx, yy, 70, 26, 9)
        images = np.repeat((body * 100).astype(np.uint8)[None], 3, axis=0)
        crop.create_array("roi_images", data=images)
        crop.create_array("frame_indices", data=np.array([11, 23, 35], np.int64))
        crop.create_array(
            "roi_coordinates_full", data=np.array([[10, 20], [30, 40], [50, 60]])
        )
        crop.create_array("bbox_norm_coords", data=np.ones((3, 4), np.float32) / 2)
        crop.create_array("detection_source", data=np.zeros(3, np.int8))
        labels = list(NAMED_EYE_LABELS)
        masks = np.repeat(
            np.stack([body, swim, left, right])[None], 3, axis=0
        ).astype(np.uint8)
        if empty_eye_row is not None:
            masks[empty_eye_row, labels.index("eye_left")] = 0
        mask_rows, mask_frames = np.array([2, 0, 1], np.int64), np.array([35, 11, 23], np.int64)
        points = np.array(
            [
                [[70, 26], [64, 13], [64, 43], [58, 26], [80, 50]],
                [[70, 26], [64, 14], [64, 43], [58, 26], [81, 50]],
                [[70, 26], [64, 15], [64, 43], [58, 26], [82, 50]],
            ],
            np.float32,
        )
        pose_rows, pose_frames = np.arange(3, dtype=np.int64), np.array([11, 23, 35], np.int64)
    else:
        raise ValueError(layout)
    mask = root.create_group("refined_subject_masks_runs/masks")
    mask.attrs.update(
        source_crop_run="crop",
        mask_labels=labels,
        label_schema_id="subject_v1_union" if layout == "union" else "subject_v1_named_eyes",
        component_review_statuses={name: APPROVED for name in labels},
        palette_run_completion_status="complete",
    )
    mask.create_array("masks_roi", data=masks)
    mask.create_array("available_channels", data=np.ones(len(labels), bool))
    mask.create_array("source_crop_row_ids", data=mask_rows)
    mask.create_array("frame_indices", data=mask_frames)
    families = ["crop_runs", "refined_subject_masks_runs"]
    if with_pose:
        pose = root.create_group("refined_keypoints_runs/pose")
        pose.attrs.update(
            source_crop_run="crop",
            keypoint_labels=list(POSE_LABELS),
            keypoint_review_status=APPROVED,
            palette_run_completion_status="complete",
        )
        pose.create_array("keypoints_roi", data=points)
        pose.create_array("source_crop_row_ids", data=pose_rows)
        pose.create_array("frame_indices", data=pose_frames)
        families.append("refined_keypoints_runs")
    for family in families:
        root[family].attrs.update(latest="unchanged", authoritative_run="unchanged")
    return path


# The declared invariant attrs: exactly those bound by
# ``initial_contract_digest``. Publication receipts, owners and timestamps are
# operational and differ on every run.
CONTRACT_KEYS = (
    "schema_id",
    "schema_version",
    "stage_selector_eligible",
    "coordinate_system",
    "frame_index_domain",
    "sensor_pixel_origin_available",
    "row_count",
    "source_bindings",
    "source_crop_run",
    "mask_labels",
    "label_schema_id",
    "method",
    "pose_schema",
    "skeleton_id",
    "keypoint_labels",
    "kpt_shape",
    "keypoint_origin_codes",
    "derivation_recipe",
    "source_subject_mask_run",
    "source_mask_sha256",
    "source_seed_run",
    "training_row_policy",
    "mask_edit_policy",
    "recovery_payload_mutability",
    "recovered_review_qc",
    "initial_array_sha256",
)


def _normalized(value, archive):
    text = json.dumps(value, sort_keys=True, default=str)
    return json.loads(text.replace(str(archive), "<archive>"))


def payload_fingerprint(archive, result):
    """Path-independent identity of a published (or planned) native payload.

    Covers every run's contract attrs including its initial array digests
    (source bindings with the archive path normalized), the review tasks and
    the reported counts/failures. Run timestamps, publication receipts and
    provenance are operational and excluded.
    """
    doc = {
        "status": result["status"],
        "source_bindings": _normalized(result["source_bindings"], archive),
        "paths": result["paths"],
    }
    if result["status"] == "planned":
        doc["row_count"] = result["row_count"]
    else:
        root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
        runs = {}
        for key, path in sorted(result["paths"].items()):
            group = root[path]
            attrs = dict(group.attrs)
            runs[key] = _normalized(
                {name: attrs.get(name) for name in CONTRACT_KEYS}, archive
            )
            # The digest itself binds the absolute archive path; record that
            # it still validates rather than its path-dependent value.
            runs[key]["initial_contract_valid"] = (
                initial_contract_digest(group) == attrs["initial_contract_sha256"]
            )
        doc["runs"] = runs
        doc["tasks"] = _normalized(result["tasks"], archive)
        doc["counts"] = {
            name: result.get(name)
            for name in (
                "row_count",
                "keypoint_count",
                "snout_valid_count",
                "tail_valid_count",
                "training_eligible_count",
            )
        }
        doc["failures"] = _normalized(result["failures"], archive)
    return hashlib.sha256(
        json.dumps(doc, sort_keys=True, default=str).encode()
    ).hexdigest()
