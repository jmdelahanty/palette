"""Mask-derived tail points in the stored keypoint convention (continuous pixel edge).

The historical recipes keep their ids and outputs byte for byte; the
``continuous_pixel_edge`` recipes shift head points into the raster geometry
and its outputs back out by exactly half a pixel.
"""

import hashlib
import json

import numpy as np
import pytest
import zarr

from fisheye.training.mask_tail_apply_refresh import (
    regenerate_training_tail_version,
    validate_completed_tail_version,
)
from fisheye.training.mask_tail_keypoints import (
    CONTINUOUS_KEYPOINT_HEAD_ORIENTATION,
    CONTINUOUS_PIXEL_EDGE_POINTS,
    CONTINUOUS_RECIPE_IDS,
    HEAD_ANCHORED_RECIPE_ID,
    LEGACY_RECIPE,
    LEGACY_SCHEMA_NAME,
    RASTER_INDEX_POINTS,
    RECIPE,
    VISIBLE_ENDPOINT_RECIPE_ID,
    derive_tail_seed,
    mask_centroid_head_points,
    recipe_for_schema,
    recipe_point_convention,
    recipe_with_visible_endpoint,
    registered_recipe,
)
from fisheye.analysis.subject_shape_runs import HEAD_ANCHORED_CENTERLINE_METHOD
from fisheye.training.recover_merged_subject_masks import (
    _version_point_convention,
    validate_initial_payload,
)
from fisheye.training.recover_merged_training_recording import _sha256_array
from fisheye.training.recovered_mask_review_payload import (
    array_hashes,
    build_review_payload,
    run_paths,
)

LABELS = ("subject_body", "swim_bladder", "eye_left", "eye_right")
MASK_DERIVED = np.r_[3:14, 18]
CONTINUOUS = CONTINUOUS_PIXEL_EDGE_POINTS


def _fish(kind="straight"):
    yy, xx = np.mgrid[:128, :128]
    body = ((xx - 64) / 13) ** 2 + ((yy - 60) / 48) ** 2 <= 1
    if kind == "tilted":
        body = ((xx - 64 - 0.3 * (yy - 60)) / 13) ** 2 + ((yy - 60) / 48) ** 2 <= 1
    swim = ((xx - 64) / 7) ** 2 + ((yy - 43) / 9) ** 2 <= 1
    left = (xx - 58) ** 2 + (yy - 26) ** 2 <= 9
    right = (xx - 70) ** 2 + (yy - 26) ** 2 <= 9
    return np.stack([body, swim, left, right])[None].astype(np.uint8)


def test_recipe_ids_old_unchanged_new_named():
    assert recipe_for_schema("head_tail11_fins_v2") is RECIPE
    assert recipe_for_schema(LEGACY_SCHEMA_NAME) is LEGACY_RECIPE
    assert "stored_point_convention" not in RECIPE
    assert RECIPE["id"] == "recovered_head_oriented_subject_shape_snout_tail11_arclength_v2"
    assert recipe_with_visible_endpoint("head_tail11_fins_v2")["id"] == VISIBLE_ENDPOINT_RECIPE_ID
    assert registered_recipe(
        "head_tail11_fins_v2", method=HEAD_ANCHORED_CENTERLINE_METHOD
    )["id"] == HEAD_ANCHORED_RECIPE_ID
    new = [
        recipe_for_schema(LEGACY_SCHEMA_NAME, point_convention=CONTINUOUS),
        recipe_for_schema("head_tail11_fins_v2", point_convention=CONTINUOUS),
        recipe_with_visible_endpoint("head_tail11_fins_v2", point_convention=CONTINUOUS),
        registered_recipe(
            "head_tail11_fins_v2", method=HEAD_ANCHORED_CENTERLINE_METHOD,
            point_convention=CONTINUOUS,
        ),
    ]
    assert [r["id"] for r in new] == list(CONTINUOUS_RECIPE_IDS.values())
    assert len(set(CONTINUOUS_RECIPE_IDS.values()) | set(CONTINUOUS_RECIPE_IDS)) == 8
    for recipe in new:
        assert recipe["stored_point_convention"] == CONTINUOUS
        assert recipe["orientation"] == CONTINUOUS_KEYPOINT_HEAD_ORIENTATION
        assert recipe_point_convention(recipe) == CONTINUOUS
    assert recipe_point_convention(RECIPE) == RASTER_INDEX_POINTS
    assert recipe_point_convention(None) == RASTER_INDEX_POINTS
    with pytest.raises(ValueError, match="Unknown mask-derived point convention"):
        recipe_point_convention({**RECIPE, "stored_point_convention": "bogus"})


@pytest.mark.parametrize("kind", ["straight", "tilted"])
@pytest.mark.parametrize("method", ["legacy", HEAD_ANCHORED_CENTERLINE_METHOD])
def test_matching_head_conventions_shift_every_mask_derived_point_by_half_a_pixel(kind, method):
    masks = _fish(kind)
    raster_head = mask_centroid_head_points(masks, LABELS) - np.float32(0.5)
    old = derive_tail_seed(masks, LABELS, raster_head, method=method)
    new = derive_tail_seed(
        masks, LABELS, raster_head + np.float32(0.5), method=method,
        point_convention=CONTINUOUS,
    )
    assert old["tail_valid"].all() and np.array_equal(old["tail_valid"], new["tail_valid"])
    # Head points are stored as given.
    np.testing.assert_array_equal(new["keypoints_roi"][:, :3], raster_head + np.float32(0.5))
    # Mask-derived points: exactly +0.5 (up to one float32 ulp).
    shift = new["keypoints_roi"][:, MASK_DERIVED] - old["keypoints_roi"][:, MASK_DERIVED]
    np.testing.assert_allclose(shift, 0.5, rtol=0, atol=1e-5)
    for name in ("tail_base_polyline_xy", "swim_caudal_anchor_xy"):
        np.testing.assert_allclose(new[name] - old[name], 0.5, rtol=0, atol=1e-5)
    for name in ("tail_arc_length_px", "tail_spline_u", "keypoint_origin", "snout_valid"):
        np.testing.assert_array_equal(new[name], old[name])
    assert list(new["tail_failure_reason"]) == list(old["tail_failure_reason"])
    # The inside-body lookup tests the same pixels.
    np.testing.assert_array_equal(
        np.rint(new["keypoints_roi"][:, 3:14] - 0.5), np.rint(old["keypoints_roi"][:, 3:14])
    )


def test_a_station_at_a_pixel_centre_is_stored_at_plus_half():
    masks = _fish("straight")
    raster_head = mask_centroid_head_points(masks, LABELS) - np.float32(0.5)
    old = derive_tail_seed(masks, LABELS, raster_head)
    new = derive_tail_seed(masks, LABELS, raster_head + np.float32(0.5), point_convention=CONTINUOUS)
    # The straight fish's midline runs through the centres of column 64.
    np.testing.assert_array_equal(old["keypoints_roi"][0, 3:14, 0], np.full(11, 64.0))
    np.testing.assert_array_equal(new["keypoints_roi"][0, 3:14, 0], np.full(11, 64.5))
    assert old["keypoints_roi"][0, 13].tolist() == [64.0, 100.0]
    assert new["keypoints_roi"][0, 13].tolist() == [64.5, 100.5]
    assert old["keypoints_roi"][0, 18].tolist() == [64.0, 11.5]
    assert new["keypoints_roi"][0, 18].tolist() == [64.5, 12.0]


def test_same_head_numbers_under_both_recipes_move_the_geometry_slightly():
    """What changes for a real store: the same stored heads, old vs new recipe."""
    straight, tilted = _fish("straight"), _fish("tilted")
    residuals = {}
    for name, masks in (("straight", straight), ("tilted", tilted)):
        head = mask_centroid_head_points(masks, LABELS)
        old = derive_tail_seed(masks, LABELS, head)
        new = derive_tail_seed(masks, LABELS, head, point_convention=CONTINUOUS)
        residuals[name] = (
            new["keypoints_roi"][0, 3:14] - old["keypoints_roi"][0, 3:14] - 0.5,
            new["keypoints_roi"][0, 18] - old["keypoints_roi"][0, 18] - 0.5,
        )
    stations, snout = residuals["straight"]
    assert np.abs(stations).max() <= 0.002
    # The snout estimator picks a neighbouring contour pixel (1 px in x).
    assert np.abs(snout).max() == 0.5
    stations, snout = residuals["tilted"]
    assert np.abs(stations[2:]).max() < 0.1  # most stations move < 0.1 px
    assert np.abs(stations).max() < 0.6  # the stations nearest the tail base, about 0.5 px
    assert np.abs(snout).max() == 0.0


def _archive(path, *, native, point_convention):
    root = zarr.open_group(str(path), mode="w", use_consolidated=False)
    root.attrs.update(
        zarr_purpose="training", recording_id="rec", stage_selector_eligible=False,
        schema_id="palette.training.merged_pose_detect_recovery_source.v1",
    )
    masks = np.repeat(_fish("tilted")[:, [0, 2, 1]], 2, axis=0)
    masks[:, 1] |= _fish()[:, 3]  # eyes_union = left | right
    arrays = {
        "roi_images": np.repeat((masks[:, 0] * 100).astype(np.uint8), 1, axis=0),
        "masks_roi": masks,
        "head_keypoints_roi": np.array([[[64.5, 43.5], [58.5, 26.5], [70.5, 26.5]]] * 2, np.float32),
        "frame_indices": np.array([15, 31]),
        "source_merged_row": np.array([200, 300]),
        "source_pose_local_row": np.array([3, 5]),
        "source_bbox_norm_coords": np.zeros((2, 4)),
        "detection_source": np.zeros(2, np.int8),
        "target_valid_channels": np.ones((2, 3), bool),
    }
    binding = {
        "mask_run": "original", "recording_id": "rec",
        "mask_run_attrs": {"label_schema_id": "subject_v1_union"},
    }
    if native:
        arrays["source_training_crop_row_ids"] = np.array([8, 2])
        arrays["source_keypoints_roi"] = arrays["head_keypoints_roi"].copy()
        binding.update(
            source_kind="native_reviewed_training_masks_v1", keypoint_run="old_pose",
            source_array_sha256={"keypoints": _sha256_array(arrays["source_keypoints_roi"])},
            source_keypoint_labels=["swim_bladder", "eye_left", "eye_right"],
        )
    kwargs = {} if point_convention is None else {"point_convention": point_convention}
    result = build_review_payload(
        root, arrays, ("subject_body", "eyes_union", "swim_bladder"), binding,
        version="v1", native=native, **kwargs,
    )
    return root, result


def _payload_digest(root, result):
    doc = {
        key: {
            "initial_array_sha256": dict(root[path].attrs["initial_array_sha256"]),
            "derivation_recipe": root[path].attrs.get("derivation_recipe"),
            "keypoint_origin_codes": root[path].attrs.get("keypoint_origin_codes"),
        }
        for key, path in sorted(result["paths"].items())
    }
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()


# build_review_payload's default (the historical recipes) on the fixture
# above, captured on unmodified main (34ba0b6a5).
MAIN_PAYLOAD_DIGESTS = {
    False: "e2e17d33e3422fdfbde09c242945203cb332a983c1cbecb5e0ab08312eca1b9b",
    True: "afaea3bde69a149c4e9cbdb503ffaa764522fcf5356ddc1524cf90e73a9206c3",
}


@pytest.mark.parametrize("native", [False, True], ids=["recovered", "native"])
def test_payload_builder_default_reproduces_main_and_new_versions_record_new_ids(tmp_path, native):
    root, old = _archive(tmp_path / "old.zarr", native=native, point_convention=None)
    assert _payload_digest(root, old) == MAIN_PAYLOAD_DIGESTS[native]
    explicit_root, explicit = _archive(
        tmp_path / "explicit.zarr", native=native, point_convention=RASTER_INDEX_POINTS
    )
    assert _payload_digest(explicit_root, explicit) == MAIN_PAYLOAD_DIGESTS[native]
    new_root, new = _archive(tmp_path / "new.zarr", native=native, point_convention=CONTINUOUS)
    recipe = new_root[new["paths"]["seed"]].attrs["derivation_recipe"]
    assert recipe["id"] == CONTINUOUS_RECIPE_IDS[RECIPE["id"]]
    old_points = np.asarray(root[old["paths"]["seed"]]["keypoints_roi"][:])
    new_points = np.asarray(new_root[new["paths"]["seed"]]["keypoints_roi"][:])
    np.testing.assert_array_equal(new_points[:, :3], old_points[:, :3])
    assert np.isfinite(new_points[:, 3:14]).all()
    for path in new["paths"].values():
        assert validate_initial_payload(tmp_path / "new.zarr" / path)["valid"]


def test_recovered_resume_keeps_the_published_convention(tmp_path):
    path = tmp_path / "old.zarr"
    _archive(path, native=False, point_convention=None)
    assert _version_point_convention(path, run_paths("v1")) == RASTER_INDEX_POINTS
    assert _version_point_convention(path, run_paths("v2")) == CONTINUOUS
    new_path = tmp_path / "new.zarr"
    _archive(new_path, native=False, point_convention=CONTINUOUS)
    assert _version_point_convention(new_path, run_paths("v1")) == CONTINUOUS


@pytest.mark.parametrize("successor_format", ["v1", "v2", "v3"])
@pytest.mark.parametrize("native", [False, True], ids=["recovered", "native"])
@pytest.mark.parametrize("convention", [RASTER_INDEX_POINTS, CONTINUOUS])
def test_successor_keeps_its_source_convention(tmp_path, monkeypatch, native, convention, successor_format):
    from fisheye.training import mask_tail_apply_refresh as refresh_mod

    monkeypatch.setattr(refresh_mod, "DEFAULT_SUCCESSOR_FORMAT", successor_format)
    path = tmp_path / "archive.zarr"
    root, initial = _archive(path, native=native, point_convention=convention)
    before = {key: array_hashes(root[p]) for key, p in initial["paths"].items()}
    mask = root[initial["paths"]["mask_edit"]]
    mask.attrs["edit_revision"] = 1
    body = np.asarray(mask["masks_roi"][1, 0])
    body[100:104, 60:62] = 0  # a correction near the tail
    mask["masks_roi"][1, 0] = body
    result = regenerate_training_tail_version(
        archive=path,
        refined_mask_run=initial["paths"]["mask_edit"].split("/")[1],
        refined_keypoint_run=initial["paths"]["pose_edit"].split("/")[1],
        apply_id="apply-one",
        expected_mask_revision=1,
    )
    current = zarr.open_group(str(path), mode="r", use_consolidated=False)
    recipe = current[result["paths"]["seed"]].attrs["derivation_recipe"]
    assert recipe_point_convention(recipe) == convention
    expected_id = HEAD_ANCHORED_RECIPE_ID if successor_format == "v3" else RECIPE["id"]
    if convention == CONTINUOUS:
        expected_id = CONTINUOUS_RECIPE_IDS[expected_id]
    assert recipe["id"] == expected_id
    # The successor's mask-derived points are its own derivation, in its
    # convention, from the corrected masks and the carried head points.
    seed = current[result["paths"]["seed"]]
    head = np.asarray(seed["keypoints_roi"][:, :3])
    masks = np.asarray(current[result["paths"]["mask"]]["masks_roi"][:])
    labels = tuple(current[result["paths"]["mask"]].attrs["mask_labels"])
    if successor_format != "v3":
        derived = derive_tail_seed(masks, labels, head, point_convention=convention)
        np.testing.assert_array_equal(
            np.asarray(seed["keypoints_roi"][:, 3:14]), derived["keypoints_roi"][:, 3:14]
        )
    # Every earlier child is untouched and still validates; the successor
    # validates as a completed version.
    for key, p in initial["paths"].items():
        assert array_hashes(current[p]) == before[key] or key in ("mask_edit",)
        if key not in ("mask_edit", "pose_edit"):
            assert validate_initial_payload(path / p)["valid"]
    validate_completed_tail_version(
        archive=path, version=result["version"], source_bindings=result["source_bindings"]
    )
