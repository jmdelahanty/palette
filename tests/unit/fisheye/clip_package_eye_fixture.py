"""Shard-collection store with eyes and keypoints for clip-package tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import zarr

from tests.unit.fisheye.test_finalize_subject_masks import (
    _build_sharded_subject_mask_root,
)


def build_clip_package_source(path: Path) -> Path:
    root = _build_sharded_subject_mask_root(path)
    for shard in root["subject_mask_shard_runs"].group_keys():
        run = root["subject_mask_shard_runs"][shard]
        probs = np.asarray(run["mask_probs_roi"][:])
        probs[:, 1] = 0
        probs[:, 1, 1:4, 1:4] = 255
        probs[:, 1, 1:4, 6:9] = 255
        run["mask_probs_roi"][:] = probs
    kp_parent = root.require_group("keypoints_runs")
    kp = kp_parent.create_group("kp_collection")
    kp.attrs["keypoint_labels"] = ["swim_bladder", "eye_left", "eye_right"]
    kp.create_array(
        "keypoints_roi",
        data=np.asarray(
            [
                [[5.0, 8.0], [2.0, 2.0], [7.0, 2.0]],
                [[5.0, 8.0], [2.0, 2.0], [7.0, 2.0]],
            ],
            dtype=np.float32,
        ),
    )
    kp.create_array("detection_success", data=np.ones(2, dtype=bool))
    kp.create_array("source_crop_row_ids", data=np.asarray([0, 1], dtype=np.int64))
    return path
