"""Merged detect export contract v5: per-source image transforms and box space.

Design: docs/design/2026-12-09-training-image-letterbox/README.md, section 4.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import zarr

from fisheye.diagnostics.prepare_detect_training import DatasetManifest, TrainingManifest
from fisheye.shared.zarr import training_image_storage
from fisheye.shared.zarr.training_image_storage import (
    RIG_DETECTOR_LETTERBOX_RECIPE_ID,
    apply_training_image_transform,
    sampled_training_downsample_transform,
    source_to_stored_boxes,
    training_image_transform_v2,
)
from fisheye.utils.export_detect_training_zarr import (
    MERGED_BBOX_COORDINATE_SPACE,
    MERGED_DETECT_EXPORT_CONTRACT_VERSION,
    UNDECLARED_SAME_ASPECT_TRANSFORM_KIND,
    _export_merged,
    validate_merged_training_zarr,
)

LANE_SOURCE_HW = (1792, 4512)
STORED_HW = (640, 640)
LANE_SOURCE_BOXES = ("source_image", 4512, 1792)
BBOX_PATH = "refined_detect_runs/reviewed/instances/bbox_norm_coords"
REGISTERED_RECIPES = training_image_storage.TRAINING_IMAGE_RECIPES


@pytest.fixture(autouse=True)
def _rig_recipe_marked_proven(monkeypatch: pytest.MonkeyPatch) -> None:
    """Treat the rig recipe as proven, so these tests reach the geometry.

    The registered recipe is unproven until it reproduces Orange's fixture, and
    the export refuses it; the two ``unproven`` tests below restore it.
    """

    proven = {
        recipe_id: dataclasses.replace(recipe, proven_by_fixture=True)
        for recipe_id, recipe in REGISTERED_RECIPES.items()
    }
    monkeypatch.setattr(training_image_storage, "TRAINING_IMAGE_RECIPES", proven)


def _write_source(
    path: Path,
    *,
    images: np.ndarray,
    boxes: np.ndarray,
    key_base: int,
    root_hw: Optional[tuple[int, int]] = None,
    raw_transform: Optional[dict[str, Any]] = None,
    images_ds_transform: Optional[dict[str, Any]] = None,
    images_full_shape: Optional[tuple[int, int, int]] = None,
    original_resolution: Optional[tuple[int, int]] = None,
    box_space: Optional[tuple[str, int, int]] = None,
) -> None:
    """One positive box per frame, frames 0..F-1.

    ``box_space`` is (bbox_norm_reference_space, reference width, reference
    height), as refined_detect_curation writes it on the instances group.
    """

    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    if root_hw is not None:
        root.attrs.update({"height": int(root_hw[0]), "width": int(root_hw[1])})
    raw = root.create_group("raw_video")
    raw.attrs.update({"pixel_contract_name": "test_gray_uint8_v1", "decode_backend": "test"})
    if raw_transform is not None:
        raw.attrs["downsample_transform"] = raw_transform
    if original_resolution is not None:
        raw.attrs["original_resolution"] = list(original_resolution)
    images_ds = raw.create_array(
        "images_ds", data=images, chunks=(1, images.shape[1], images.shape[2])
    )
    if images_ds_transform is not None:
        images_ds.attrs["source_to_stored_transform"] = images_ds_transform
    if images_full_shape is not None:
        raw.create_array(
            "images_full",
            shape=images_full_shape,
            dtype=np.uint8,
            chunks=(1, images_full_shape[1], images_full_shape[2]),
        )
    count = int(boxes.shape[0])
    parent = root.create_group("refined_detect_runs")
    parent.attrs["latest"] = "reviewed"
    instances = parent.create_group("reviewed").create_group("instances")
    if box_space is not None:
        instances.attrs.update(
            {
                "bbox_norm_reference_space": box_space[0],
                "bbox_norm_reference_width": box_space[1],
                "bbox_norm_reference_height": box_space[2],
            }
        )
    instances.create_array("bbox_norm_coords", data=boxes.astype(np.float32))
    instances.create_array("frame_indices", data=np.arange(count, dtype=np.int64))
    instances.create_array("source_kind_codes", data=np.full(count, 3, dtype=np.int8))
    instances.create_array("manual_edit_flags", data=np.ones(count, dtype=bool))
    instances.create_array(
        "refined_row_ids", data=np.arange(count, dtype=np.int64) + key_base
    )
    instances.create_array("source_detect_row_index", data=np.full(count, -1, dtype=np.int32))
    instances.create_array(
        "instance_key", data=np.arange(count, dtype=np.uint64) + np.uint64(key_base)
    )


def _dataset(path: Path, name: str, shape_hw: tuple[int, int]) -> DatasetManifest:
    return DatasetManifest(
        name=name,
        zarr_path=str(path),
        dataset_id=name,
        session_uuid=name,
        crop_run=None,
        bbox_array_path=BBOX_PATH,
        detection_source_type="refined",
        detection_source_path="refined_detect_runs/reviewed/instances",
        includes_interpolated=False,
        input_format="gray",
        images_ds_shape=list(shape_hw),
        total_bboxes=0,
        invalid_bboxes=0,
    )


def _export(tmp_path: Path, datasets: list[DatasetManifest]) -> Path:
    manifest_path = tmp_path / "detect.manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    out = tmp_path / "merged.zarr"
    manifest = TrainingManifest(
        created_at_utc="2026-12-11T00:00:00+00:00",
        task="detect",
        source_type="refined",
        input_format="gray",
        imgsz=list(datasets[0].images_ds_shape),
        datasets=datasets,
        provenance_policy="warn",
        set_name="letterbox_test",
        set_version=1,
        set_id="detect_letterbox_test_v001",
    )
    _export_merged(
        manifest=manifest,
        manifest_path=manifest_path,
        out_zarr=out,
        merged_dataset_id=None,
        overwrite=True,
        train_ratio=0.5,
        val_ratio=0.5,
        test_ratio=0.0,
        seed=7,
        include_rgb=False,
        copy_batch_size=2,
        invocation={},
    )
    return out


def _merged_boxes(out: Path) -> np.ndarray:
    root = zarr.open_group(str(out), mode="r")
    latest = root["refined_detect_runs"].attrs["latest"]
    # The merged surface stores float64; the export writes float32 values.
    return np.asarray(
        root[f"refined_detect_runs/{latest}/instances/bbox_norm_coords"][:]
    ).astype(np.float32)


def _lane_transform() -> dict[str, Any]:
    return training_image_transform_v2(
        source_hw=LANE_SOURCE_HW,
        target_hw=STORED_HW,
        recipe_id=RIG_DETECTOR_LETTERBOX_RECIPE_ID,
    )


SQUARE_BOXES = np.asarray(
    [[0.25, 0.30, 0.05, 0.06], [0.71, 0.42, 0.031, 0.031], [0.5, 0.5, 0.1, 0.2]],
    dtype=np.float32,
)


def test_undeclared_square_source_exports_identical_boxes(tmp_path: Path) -> None:
    source = tmp_path / "square.zarr"
    _write_source(
        source,
        images=np.zeros((3, 8, 8), dtype=np.uint8),
        boxes=SQUARE_BOXES,
        key_base=100,
        root_hw=(4512, 4512),
    )
    out = _export(tmp_path, [_dataset(source, "square", (8, 8))])

    assert _merged_boxes(out).tobytes() == SQUARE_BOXES.tobytes()
    validate_merged_training_zarr(out, expected_input_format="gray", expected_total_samples=3)
    root = zarr.open_group(str(out), mode="r")
    export = root.attrs["training_export"]
    assert export["merged_export_contract_version"] == MERGED_DETECT_EXPORT_CONTRACT_VERSION
    assert export["bbox_coordinate_space"] == MERGED_BBOX_COORDINATE_SPACE
    assert list(root["source_index/source_image_transform_kind"][:]) == [
        UNDECLARED_SAME_ASPECT_TRANSFORM_KIND
    ]
    assert list(root["source_index/source_image_transform_json"][:]) == [""]
    assert np.asarray(root["source_index/source_frame_shape_hw"][:]).tolist() == [[4512, 4512]]
    assert root["source_index"].attrs["mapping_version"] == 3


@pytest.mark.parametrize("preserve_aspect", [False, True])
def test_unpadded_v1_source_exports_identical_boxes(
    tmp_path: Path, preserve_aspect: bool
) -> None:
    # A square source: a v1 direct resize and a v1 letterbox are both unpadded.
    transform = sampled_training_downsample_transform(
        source_hw=(4512, 4512), target_hw=(8, 8), method="area", preserve_aspect=preserve_aspect
    )
    assert transform["padding_tblr"] == [0, 0, 0, 0]
    source = tmp_path / "v1.zarr"
    _write_source(
        source,
        images=np.zeros((3, 8, 8), dtype=np.uint8),
        boxes=SQUARE_BOXES,
        key_base=100,
        raw_transform=transform,
        images_ds_transform=transform,
        images_full_shape=(3, 4512, 4512),
    )
    out = _export(tmp_path, [_dataset(source, "v1", (8, 8))])

    assert _merged_boxes(out).tobytes() == SQUARE_BOXES.tobytes()
    root = zarr.open_group(str(out), mode="r")
    assert list(root["source_index/source_image_transform_kind"][:]) == ["v1"]
    assert json.loads(str(root["source_index/source_image_transform_json"][:][0])) == transform
    validate_merged_training_zarr(out, expected_input_format="gray", expected_total_samples=3)


def test_padded_v1_letterbox_source_boxes_move_into_the_stored_image(tmp_path: Path) -> None:
    transform = sampled_training_downsample_transform(
        source_hw=(16, 32), target_hw=(8, 8), method="area", preserve_aspect=True
    )
    assert transform["padding_tblr"] == [2, 2, 0, 0]
    source = tmp_path / "v1_pad.zarr"
    boxes = np.asarray([[0.5, 0.5, 0.25, 0.5]], dtype=np.float32)
    _write_source(
        source,
        images=np.zeros((1, 8, 8), dtype=np.uint8),
        boxes=boxes,
        key_base=100,
        raw_transform=transform,
        images_ds_transform=transform,
        box_space=("source_image", 32, 16),
    )
    out = _export(tmp_path, [_dataset(source, "v1_pad", (8, 8))])

    # Source rows 0..16 fill stored rows 2..6, so a box half the source height
    # tall is a quarter of the stored height tall.
    np.testing.assert_allclose(_merged_boxes(out), [[0.5, 0.5, 0.25, 0.25]], atol=1e-7)


def _lane_frame_with_blob(x0: int, y0: int, size: int) -> np.ndarray:
    """A smooth spot centred on the box [x0, x0+size) x [y0, y0+size).

    Smooth, so that Orange's point sampling (one source position per stored
    pixel) does not quantise its centroid. Pixel index i has its centre at
    i + 0.5, so the spot is centred on index x0 + size/2 - 0.5.
    """

    ys, xs = np.mgrid[0 : LANE_SOURCE_HW[0], 0 : LANE_SOURCE_HW[1]]
    cx, cy = x0 + size / 2 - 0.5, y0 + size / 2 - 0.5
    spot = 255.0 * np.exp(-(((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * 40.0**2)))
    return np.rint(spot).astype(np.uint8)


def test_rig_letterbox_boxes_land_on_the_blob_in_the_stored_image(tmp_path: Path) -> None:
    transform = _lane_transform()
    blobs = [(2000, 900, 141), (300, 300, 141), (4100, 1400, 141)]
    frames = [_lane_frame_with_blob(*blob) for blob in blobs]
    images = np.stack([apply_training_image_transform(frame, transform) for frame in frames])
    source_h, source_w = LANE_SOURCE_HW
    boxes = np.asarray(
        [
            [(x0 + size / 2) / source_w, (y0 + size / 2) / source_h, size / source_w, size / source_h]
            for x0, y0, size in blobs
        ],
        dtype=np.float32,
    )
    source = tmp_path / "lane.zarr"
    _write_source(
        source,
        images=images,
        boxes=boxes,
        key_base=100,
        root_hw=LANE_SOURCE_HW,
        raw_transform=transform,
        images_ds_transform=transform,
        box_space=LANE_SOURCE_BOXES,
    )
    out = _export(tmp_path, [_dataset(source, "lane", STORED_HW)])

    merged = _merged_boxes(out)
    np.testing.assert_array_equal(
        merged, source_to_stored_boxes(boxes, transform).astype(np.float32)
    )
    root = zarr.open_group(str(out), mode="r")
    latest = root["refined_detect_runs"].attrs["latest"]
    stored_images = np.asarray(root["raw_video/images_ds"][:], dtype=np.float64)
    box_frames = np.asarray(root[f"refined_detect_runs/{latest}/instances/frame_indices"][:])
    source_frame_idx = np.asarray(root["source_index/source_frame_idx"][:])
    ys, xs = np.mgrid[0:640, 0:640]
    content = (ys >= 193) & (ys < 447)
    for merged_row, merged_frame in enumerate(box_frames.tolist()):
        source_row = int(source_frame_idx[merged_frame])
        # Only the blob: the padding is gray 114 and the content background 0.
        image = np.where(content, stored_images[merged_frame], 0.0)
        weight = image.sum()
        # Intensity centroid in the usual convention (pixel centres at +0.5).
        centroid = ((xs + 0.5) * image).sum() / weight, ((ys + 0.5) * image).sum() / weight
        cx, cy = float(merged[merged_row, 0]) * 640, float(merged[merged_row, 1]) * 640
        # Without the half-pixel term the error would be 0.43 stored px.
        assert abs(cx - centroid[0]) < 0.05 and abs(cy - centroid[1]) < 0.05, (
            source_row,
            (cx, cy),
            centroid,
        )
        # Content rows 193..446; the larva never sits in the padding.
        assert 193 <= cy < 447


def test_mixed_square_and_lane_sources_record_each_transform(tmp_path: Path) -> None:
    square = tmp_path / "square.zarr"
    _write_source(
        square,
        images=np.zeros((3, 640, 640), dtype=np.uint8),
        boxes=SQUARE_BOXES,
        key_base=100,
        root_hw=(4512, 4512),
    )
    transform = _lane_transform()
    lane_boxes = np.asarray([[0.5, 0.5, 141 / 4512, 141 / 1792]], dtype=np.float32)
    lane = tmp_path / "lane.zarr"
    _write_source(
        lane,
        images=np.full((1, 640, 640), 114, dtype=np.uint8),
        boxes=lane_boxes,
        key_base=200,
        root_hw=LANE_SOURCE_HW,
        raw_transform=transform,
        images_ds_transform=transform,
        box_space=LANE_SOURCE_BOXES,
    )
    out = _export(
        tmp_path, [_dataset(square, "square", STORED_HW), _dataset(lane, "lane", STORED_HW)]
    )

    merged = _merged_boxes(out)
    root = zarr.open_group(str(out), mode="r")
    dataset_idx = np.asarray(root["source_index/source_instance_dataset_idx"][:])
    assert merged[dataset_idx == 0].tobytes() == SQUARE_BOXES.tobytes()
    np.testing.assert_array_equal(
        merged[dataset_idx == 1], source_to_stored_boxes(lane_boxes, transform).astype(np.float32)
    )
    assert list(root["source_index/source_image_transform_kind"][:]) == [
        UNDECLARED_SAME_ASPECT_TRANSFORM_KIND,
        RIG_DETECTOR_LETTERBOX_RECIPE_ID,
    ]
    assert root.attrs["training_export"]["source_image_transform_kinds"] == [
        UNDECLARED_SAME_ASPECT_TRANSFORM_KIND,
        RIG_DETECTOR_LETTERBOX_RECIPE_ID,
    ]
    validate_merged_training_zarr(out, expected_input_format="gray", expected_total_samples=4)


def _refused(tmp_path: Path, match: str, **source_kwargs: Any) -> None:
    source = tmp_path / "refused.zarr"
    images = source_kwargs.pop("images", np.zeros((1, 640, 640), dtype=np.uint8))
    _write_source(
        source,
        images=images,
        boxes=np.asarray([[0.5, 0.5, 0.1, 0.1]], dtype=np.float32),
        key_base=100,
        **source_kwargs,
    )
    with pytest.raises(ValueError, match=match):
        _export(tmp_path, [_dataset(source, "refused", tuple(images.shape[1:]))])
    assert not (tmp_path / "merged.zarr").exists()


def test_refuses_undeclared_source_whose_aspect_differs(tmp_path: Path) -> None:
    _refused(tmp_path, "differ in aspect ratio", root_hw=LANE_SOURCE_HW)


def test_refuses_undeclared_square_source_letterboxed_into_a_non_square_image(
    tmp_path: Path,
) -> None:
    # The shape of the 52 older per-recording stores: a square frame stored
    # 768x1280 with no recorded transform.
    _refused(
        tmp_path,
        "differ in aspect ratio",
        images=np.zeros((1, 768, 1280), dtype=np.uint8),
        root_hw=(4512, 4512),
    )


def test_refuses_undeclared_source_without_a_recorded_frame_size(tmp_path: Path) -> None:
    _refused(tmp_path, "no recorded source frame size")


def test_refuses_disagreeing_recorded_frame_sizes(tmp_path: Path) -> None:
    _refused(
        tmp_path,
        "recorded source frame sizes disagree",
        root_hw=(4512, 4512),
        images_full_shape=(1, 1792, 4512),
    )


def test_refuses_transforms_that_disagree_between_raw_and_images_ds(tmp_path: Path) -> None:
    other = sampled_training_downsample_transform(
        source_hw=LANE_SOURCE_HW, target_hw=STORED_HW, method="area", preserve_aspect=True
    )
    _refused(
        tmp_path,
        "recorded image transforms disagree",
        raw_transform=_lane_transform(),
        images_ds_transform=other,
    )


def test_refuses_a_hand_edited_pad_value(tmp_path: Path) -> None:
    tampered = dict(_lane_transform(), padding_value_uint8=115)
    _refused(tmp_path, "does not equal recipe", raw_transform=tampered)


def test_refuses_a_transform_for_another_stored_size(tmp_path: Path) -> None:
    transform = training_image_transform_v2(
        source_hw=LANE_SOURCE_HW, target_hw=(320, 320), recipe_id=RIG_DETECTOR_LETTERBOX_RECIPE_ID
    )
    _refused(tmp_path, "stored shape", raw_transform=transform)


def test_refuses_a_transform_for_another_source_frame(tmp_path: Path) -> None:
    _refused(
        tmp_path,
        "recorded source frame",
        raw_transform=_lane_transform(),
        root_hw=(4512, 4512),
    )


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("bbox_coordinate_space", "source_image_normalized_cxcywh", "bbox_coordinate_space"),
        ("kind", "v1", "kind 'v1'"),
        ("transform", "pad", "does not equal recipe"),
    ],
)
def test_validator_refuses_tampered_v5_records(
    tmp_path: Path, path: str, value: str, message: str
) -> None:
    transform = _lane_transform()
    source = tmp_path / "lane.zarr"
    _write_source(
        source,
        images=np.full((1, 640, 640), 114, dtype=np.uint8),
        boxes=np.asarray([[0.5, 0.5, 0.03, 0.08]], dtype=np.float32),
        key_base=100,
        root_hw=LANE_SOURCE_HW,
        raw_transform=transform,
        images_ds_transform=transform,
        box_space=LANE_SOURCE_BOXES,
    )
    out = _export(tmp_path, [_dataset(source, "lane", STORED_HW)])
    root = zarr.open_group(str(out), mode="r+")
    if path == "bbox_coordinate_space":
        export = dict(root.attrs["training_export"])
        export["bbox_coordinate_space"] = value
        root.attrs["training_export"] = export
    elif path == "kind":
        root["source_index/source_image_transform_kind"][0] = value
    else:
        root["source_index/source_image_transform_json"][0] = json.dumps(
            dict(transform, padding_value_uint8=0)
        )
    with pytest.raises(ValueError, match=message):
        validate_merged_training_zarr(out, expected_input_format="gray")


def _lane_source_kwargs(**overrides: Any) -> dict[str, Any]:
    transform = _lane_transform()
    kwargs: dict[str, Any] = {
        "root_hw": LANE_SOURCE_HW,
        "raw_transform": transform,
        "images_ds_transform": transform,
        "box_space": LANE_SOURCE_BOXES,
    }
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize(
    "box_space",
    [
        None,
        ("inference_image", 640, 640),
        ("source_image", 640, 640),
        ("source_image", 4512, 4512),
    ],
)
def test_refuses_to_move_boxes_not_declared_source_normalised(
    tmp_path: Path, box_space: Optional[tuple[str, int, int]]
) -> None:
    # The palm-3 review stores hold boxes on the 640 canvas; mapping them again
    # would move every box.
    _refused(
        tmp_path,
        "must be declared normalised to the source frame",
        **_lane_source_kwargs(box_space=box_space),
    )


def test_identity_source_needs_no_declared_box_space(tmp_path: Path) -> None:
    source = tmp_path / "square.zarr"
    _write_source(
        source,
        images=np.zeros((3, 8, 8), dtype=np.uint8),
        boxes=SQUARE_BOXES,
        key_base=100,
        root_hw=(4512, 4512),
        box_space=("inference_image", 640, 640),
    )
    out = _export(tmp_path, [_dataset(source, "square", (8, 8))])
    assert _merged_boxes(out).tobytes() == SQUARE_BOXES.tobytes()


def test_refuses_undeclared_source_whose_only_frame_size_is_root_attrs_equal_to_stored(
    tmp_path: Path,
) -> None:
    _refused(tmp_path, "cannot distinguish a resize from a stretch", root_hw=STORED_HW)


def test_original_resolution_is_frame_size_evidence(tmp_path: Path) -> None:
    source = tmp_path / "square.zarr"
    _write_source(
        source,
        images=np.zeros((3, 8, 8), dtype=np.uint8),
        boxes=SQUARE_BOXES,
        key_base=100,
        original_resolution=(4512, 4512),
    )
    out = _export(tmp_path, [_dataset(source, "square", (8, 8))])
    root = zarr.open_group(str(out), mode="r")
    assert np.asarray(root["source_index/source_frame_shape_hw"][:]).tolist() == [[4512, 4512]]


def test_refuses_original_resolution_that_disagrees_with_root_attrs(tmp_path: Path) -> None:
    _refused(
        tmp_path,
        "recorded source frame sizes disagree",
        root_hw=(4512, 4512),
        original_resolution=LANE_SOURCE_HW,
    )


def test_declared_stretch_is_exported_and_flagged(tmp_path: Path) -> None:
    transform = sampled_training_downsample_transform(
        source_hw=LANE_SOURCE_HW, target_hw=STORED_HW, method="area", preserve_aspect=False
    )
    source = tmp_path / "stretch.zarr"
    boxes = np.asarray([[0.5, 0.5, 141 / 4512, 141 / 1792]], dtype=np.float32)
    _write_source(
        source,
        images=np.zeros((1, 640, 640), dtype=np.uint8),
        boxes=boxes,
        key_base=100,
        raw_transform=transform,
        images_ds_transform=transform,
        original_resolution=LANE_SOURCE_HW,
    )
    out = _export(tmp_path, [_dataset(source, "stretch", STORED_HW)])

    assert _merged_boxes(out).tobytes() == boxes.tobytes()
    root = zarr.open_group(str(out), mode="r")
    assert np.asarray(root["source_index/source_image_aspect_changed"][:]).tolist() == [True]
    assert root.attrs["training_export"]["source_image_aspect_changed"] == [True]
    validate_merged_training_zarr(out, expected_input_format="gray")


def test_validator_refuses_a_cleared_aspect_changed_flag(tmp_path: Path) -> None:
    transform = sampled_training_downsample_transform(
        source_hw=LANE_SOURCE_HW, target_hw=STORED_HW, method="area", preserve_aspect=False
    )
    source = tmp_path / "stretch.zarr"
    _write_source(
        source,
        images=np.zeros((1, 640, 640), dtype=np.uint8),
        boxes=np.asarray([[0.5, 0.5, 0.03, 0.08]], dtype=np.float32),
        key_base=100,
        raw_transform=transform,
        original_resolution=LANE_SOURCE_HW,
    )
    out = _export(tmp_path, [_dataset(source, "stretch", STORED_HW)])
    root = zarr.open_group(str(out), mode="r+")
    root["source_index/source_image_aspect_changed"][0] = False
    with pytest.raises(ValueError, match="source_image_aspect_changed must be True"):
        validate_merged_training_zarr(out, expected_input_format="gray")


def test_unproven_rig_recipe_is_refused_before_the_export_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(training_image_storage, "TRAINING_IMAGE_RECIPES", REGISTERED_RECIPES)
    transform = _lane_transform()
    _refused(
        tmp_path,
        "has not yet reproduced",
        images=np.full((1, 640, 640), 114, dtype=np.uint8),
        root_hw=LANE_SOURCE_HW,
        raw_transform=transform,
        images_ds_transform=transform,
        box_space=LANE_SOURCE_BOXES,
    )


def test_validator_refuses_a_merged_set_holding_an_unproven_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transform = _lane_transform()
    source = tmp_path / "lane.zarr"
    _write_source(
        source,
        images=np.full((1, 640, 640), 114, dtype=np.uint8),
        boxes=np.asarray([[0.5, 0.5, 0.03, 0.08]], dtype=np.float32),
        key_base=100,
        root_hw=LANE_SOURCE_HW,
        raw_transform=transform,
        images_ds_transform=transform,
        box_space=LANE_SOURCE_BOXES,
    )
    out = _export(tmp_path, [_dataset(source, "lane", STORED_HW)])
    validate_merged_training_zarr(out, expected_input_format="gray")
    monkeypatch.setattr(training_image_storage, "TRAINING_IMAGE_RECIPES", REGISTERED_RECIPES)
    with pytest.raises(ValueError, match="has not yet reproduced"):
        validate_merged_training_zarr(out, expected_input_format="gray")
