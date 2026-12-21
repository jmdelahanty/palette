"""One per-point keypoint origin codebook, shared by every keypoint run.

Moving the codes into ``fisheye.shared.keypoint_origin`` must leave every
codebook a producer already writes byte for byte the same: the recovered
review-contract digest binds ``keypoint_origin_codes``.
"""

import json

import numpy as np
import pytest
import zarr

from fisheye.shared.keypoint_origin import (
    EXISTING_KEYPOINT_CODE,
    KEYPOINT_ORIGIN_CODES,
    MANUAL_CODE,
    MANUAL_NOT_VISIBLE_CODE,
    MODEL_PREDICTION,
    MODEL_PREDICTION_CODE,
    keypoint_origin_codebook,
)
from fisheye.training.mask_tail_keypoints import ORIGIN_CODES
from fisheye.tune.recovered_keypoint_review import record_point_edits

from tests.unit.fisheye.test_mask_tail_successor_v2 import _build_archive

RECOVERED_CODEBOOK = {"missing": 0, "recovered_head": 1, "mask_derived": 2, "manual": 3}
NATIVE_CODEBOOK = {**RECOVERED_CODEBOOK, "existing_keypoint": 4}


def test_codebook_is_append_only_and_unique():
    assert dict(KEYPOINT_ORIGIN_CODES) == {
        **NATIVE_CODEBOOK,
        "model_prediction": 5,
        "manual_not_visible": 6,
    }
    assert len(set(KEYPOINT_ORIGIN_CODES.values())) == len(KEYPOINT_ORIGIN_CODES)
    assert (
        MANUAL_CODE,
        EXISTING_KEYPOINT_CODE,
        MODEL_PREDICTION_CODE,
        MANUAL_NOT_VISIBLE_CODE,
    ) == (3, 4, 5, 6)
    with pytest.raises(TypeError):
        KEYPOINT_ORIGIN_CODES["model_prediction"] = 6  # type: ignore[index]


def test_codebook_builder_is_order_independent_and_refuses_unknown_names():
    assert keypoint_origin_codebook(MODEL_PREDICTION, "manual", "missing") == {
        "missing": 0,
        "manual": 3,
        "model_prediction": 5,
    }
    assert list(keypoint_origin_codebook("manual", "missing")) == ["missing", "manual"]
    with pytest.raises(ValueError, match="model_output"):
        keypoint_origin_codebook("missing", "model_output")


def test_existing_recovered_codebook_bytes_are_unchanged():
    assert json.dumps(ORIGIN_CODES) == json.dumps(RECOVERED_CODEBOOK)


@pytest.mark.parametrize(
    ("native", "expected"),
    [(False, RECOVERED_CODEBOOK), (True, NATIVE_CODEBOOK)],
    ids=["recovered", "native"],
)
def test_review_payload_writes_the_same_codebook_as_before(tmp_path, native, expected):
    path = tmp_path / "training.zarr"
    result = _build_archive(path, native=native)
    root = zarr.open_group(str(path), mode="r", use_consolidated=False)
    for key in ("seed", "pose_edit"):
        run = root[result["paths"][key]]
        codebook = dict(run.attrs["keypoint_origin_codes"])
        assert json.dumps(codebook) == json.dumps(expected)
        origins = np.asarray(run["keypoint_origin"][:])
        assert set(np.unique(origins).tolist()) <= set(codebook.values())
    seed = np.asarray(root[result["paths"]["seed"]]["keypoint_origin"][:])
    # Native runs carry the head and snout from the source run as existing_keypoint.
    assert bool(np.any(seed == EXISTING_KEYPOINT_CODE)) is native


def test_point_edits_still_record_manual_origin():
    refined = {
        "keypoints_roi": np.zeros((1, 3, 2), np.float32),
        "keypoint_origin": np.full((1, 3), MODEL_PREDICTION_CODE, np.int8),
        "keypoint_manual_edit": np.zeros((1, 3), bool),
    }
    old = refined["keypoints_roi"][0].copy()
    new = old.copy()
    new[1] = [5, 5]
    record_point_edits(refined, 0, old, new)
    assert refined["keypoint_origin"][0].tolist() == [5, 3, 5]
    assert refined["keypoint_manual_edit"][0].tolist() == [False, True, False]
