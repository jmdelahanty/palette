"""The COCO conversion of a merged subject-mask training export, for a promptable (SAM 3) trainer.

Design: docs/design/2026-12-23-sam3-retrain-export/README.md. Stores come from
real writers (seed, editable run, applied edit, approval), the export is the
real export, and every expectation is checked against the export's own arrays.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import zarr

from fisheye.shared.mask_rle import decode_binary_mask_rle
from fisheye.training import subject_mask_training_zarr_to_coco as coco
from fisheye.tune import refined_subject_mask_review as review
from fisheye.utils.export_subject_mask_training_zarr import (
    SubjectMergeSourceSpec,
    export_merged_subject_mask_training_zarr_from_sources,
)
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye import _retrain_export_fixtures as rx
from tests.unit.fisheye.test_export_subject_mask_seed_validity import _approve_all

LABELS = list(rx.LABELS)
EYE, FISH, BLADDER = 2, 1, 3


@pytest.fixture
def stores(tmp_path: Path) -> dict[str, Path]:
    stores = rx.reviewed_stores(tmp_path)
    # recB row 1: a person erased the swim bladder and applied it (a reviewed, truly absent part).
    summary = review.write_refined_subject_mask_edit(
        stores["recB"], refined_run=rx.REFINED_RUN, component_name="swim_bladder", roi_index=1,
        mask=np.zeros((64, 64), dtype=np.uint8), expected_row_revision=0)
    assert summary["ok"] is True
    _approve_all(stores["recB"], rx.REFINED_RUN)
    return stores


@pytest.fixture
def exported(tmp_path: Path, stores: dict[str, Path]) -> dict:
    out = tmp_path / "datasets" / "set_merged.zarr"
    summary = rx.export(stores, out)
    return {"path": out, "digest": summary["export_tree_digest"]["tree_sha256"]}


@pytest.fixture
def converted(tmp_path: Path, exported: dict) -> dict:
    out = tmp_path / "coco_out"
    manifest = coco.convert_subject_mask_training_zarr_to_coco(
        exported["path"], expected_tree_sha256=exported["digest"], out_dir=out)
    return {"out": out, "manifest": manifest, **exported}


def _split(out: Path, split: str) -> dict:
    return json.loads((out / "coco" / split / "_annotations.coco.json").read_text())


def _export_arrays(path: Path) -> dict:
    root = zarr.open_group(str(path), mode="r", use_consolidated=False)
    return {
        "masks": np.asarray(root[f"subject_mask_runs/{rx.EXPORT_RUN}/masks_roi"][:]),
        "valid": np.asarray(root[f"subject_mask_runs/{rx.EXPORT_RUN}/target_valid_channels"][:]),
        "images": np.asarray(root[f"crop_runs/{rx.EXPORT_RUN}/roi_images"][:]),
        "owner": np.asarray(root["source_index/source_dataset_idx"][:]),
    }


def _image(document: dict, export_row: int) -> dict | None:
    return next((image for image in document["images"] if image["export_row"] == export_row), None)


def _annotations(document: dict, image_id: int) -> dict:
    return {item["palette_label"]: item for item in document["annotations"] if item["image_id"] == image_id}


def test_an_empty_unedited_seed_is_neither_annotated_nor_supervised(converted) -> None:
    arrays = _export_arrays(converted["path"])
    assert not arrays["valid"][2, 1] and not arrays["valid"][2, 2]  # recA row 2: one eye seeded, both empty
    train = _split(converted["out"], "train")
    image = _image(train, 2)
    labels = _annotations(train, image["id"])
    assert "eye_left" not in labels and "eye_right" not in labels
    assert "eye_left" not in image["supervised_labels"] and "eye_right" not in image["supervised_labels"]
    assert EYE not in image["labelled_category_ids"]
    # The swim bladder a person drew on that empty seed row is annotated, with the body.
    assert image["labelled_category_ids"] == [FISH, BLADDER]
    assert set(labels) == {"subject_body", "swim_bladder"}
    assert image["supervised_labels"] == ["subject_body", "swim_bladder"]


def test_a_row_with_no_supervised_part_is_not_written(converted) -> None:
    arrays = _export_arrays(converted["path"])
    assert not arrays["valid"][3].any()  # row 3: too many detections of everything
    train = _split(converted["out"], "train")
    assert _image(train, 3) is None
    assert not (converted["out"] / "coco" / "train" / "row_000003.png").exists()
    assert converted["manifest"]["splits"]["train"]["rows_without_supervision"] == 2  # recA and recB row 3


def test_one_valid_eye_alone_does_not_supervise_the_eye_category(tmp_path, stores) -> None:
    # recA row 2 seeded no eyes; a person draws only the right eye and applies it.
    summary = review.write_refined_subject_mask_edit(
        stores["recA"], refined_run=rx.REFINED_RUN, component_name="eye_right", roi_index=2,
        mask=fx.disk(fx.EYE_LOWER_XY, 3).astype(np.uint8), expected_row_revision=0)
    assert summary["ok"] is True
    _approve_all(stores["recA"], rx.REFINED_RUN)
    path = tmp_path / "one_eye.zarr"
    digest = rx.export(stores, path)["export_tree_digest"]["tree_sha256"]
    arrays = _export_arrays(path)
    assert arrays["valid"][2, 2] and not arrays["valid"][2, 1] and arrays["masks"][2, 2].any()
    manifest = coco.convert_subject_mask_training_zarr_to_coco(path, expected_tree_sha256=digest,
                                                               out_dir=tmp_path / "c")
    train = _split(tmp_path / "c", "train")
    image = _image(train, 2)
    assert EYE not in image["labelled_category_ids"]
    assert "eye_right" not in image["supervised_labels"]
    assert "eye_right" not in _annotations(train, image["id"])
    assert manifest["label_counts"]["eye_right"]["valid_but_category_unsupervised"] == 1


def test_one_eye_marked_absent_and_the_other_drawn_supervises_the_eye_category_with_one_instance(
    tmp_path, stores
) -> None:
    """The absent mark (docs/design/2026-12-24-mask-absent-mark): a marked part is "supervised, no instance"."""

    # recA row 2 seeded no eyes; a person draws the right eye and marks the left one absent.
    summary = review.write_refined_subject_mask_edit(
        stores["recA"], refined_run=rx.REFINED_RUN, component_name="eye_right", roi_index=2,
        mask=fx.disk(fx.EYE_LOWER_XY, 3).astype(np.uint8), expected_row_revision=0)
    assert summary["ok"] is True
    root = zarr.open_group(str(stores["recA"]), mode="r+", use_consolidated=False)
    source, refined = review.prepare_refined_subject_run(root, subject_run="seed_001", refined_run=rx.REFINED_RUN)
    batch = np.asarray(refined.group["masks_roi"][2:3], dtype=np.uint8)
    assert not batch[0, 1].any()
    review._apply_refined_subject_roi_rows(
        source=source, refined=refined, roi_indices=[2], edited_masks_batch=batch,
        component_names=("eye_left",), marked_absent=[True])
    _approve_all(stores["recA"], rx.REFINED_RUN)
    path = tmp_path / "absent_eye.zarr"
    digest = rx.export(stores, path)["export_tree_digest"]["tree_sha256"]
    arrays = _export_arrays(path)
    assert arrays["valid"][2, 1] and arrays["valid"][2, 2]
    assert not arrays["masks"][2, 1].any() and arrays["masks"][2, 2].any()
    manifest = coco.convert_subject_mask_training_zarr_to_coco(path, expected_tree_sha256=digest,
                                                               out_dir=tmp_path / "c")
    train = _split(tmp_path / "c", "train")
    image = _image(train, 2)
    assert EYE in image["labelled_category_ids"]
    assert "eye_left" in image["supervised_labels"] and "eye_right" in image["supervised_labels"]
    assert image["supervised_empty_labels"] == ["eye_left"]
    labels = _annotations(train, image["id"])
    assert "eye_right" in labels and "eye_left" not in labels
    eye_instances = [item for item in train["annotations"]
                     if item["image_id"] == image["id"] and item["category_id"] == EYE]
    assert len(eye_instances) == 1 and eye_instances[0]["palette_label"] == "eye_right"
    assert manifest["label_counts"]["eye_left"]["supervised_empty"] == 1


def test_a_reviewed_truly_absent_part_is_supervised_with_no_instance(converted) -> None:
    arrays = _export_arrays(converted["path"])
    row = 5 + 1  # recB row 1
    assert arrays["valid"][row, 3] and not arrays["masks"][row, 3].any()
    image = _image(_split(converted["out"], "train"), row)
    assert BLADDER in image["labelled_category_ids"]
    assert image["supervised_empty_labels"] == ["swim_bladder"]
    assert "swim_bladder" not in _annotations(_split(converted["out"], "train"), image["id"])
    assert converted["manifest"]["label_counts"]["swim_bladder"]["supervised_empty"] == 1


def test_a_held_out_recording_lands_only_in_test(converted) -> None:
    train = _split(converted["out"], "train")
    test = _split(converted["out"], "test")
    assert {image["source_recording"] for image in train["images"]} == {"recA", "recB"}
    assert {image["source_recording"] for image in test["images"]} == {"recC"}
    assert {image["source_dataset_id"] for image in test["images"]} == {"ds_recC"}
    assert not (converted["out"] / "coco" / "val").exists()
    assert converted["manifest"]["splits"]["val"] == {
        "rows": 0, "images": 0, "annotations": 0, "rows_without_supervision": 0, "written": False}


def test_annotations_and_images_are_exactly_the_exports(converted) -> None:
    arrays = _export_arrays(converted["path"])
    seen_rows = set()
    for split in ("train", "test"):
        document = _split(converted["out"], split)
        assert [item["name"] for item in document["categories"]] == ["fish", "eye", "swim bladder"]
        for image in document["images"]:
            row = image["export_row"]
            seen_rows.add(row)
            pixels = np.asarray(Image.open(converted["out"] / "coco" / split / image["file_name"]))
            assert np.array_equal(pixels, arrays["images"][row])
            labels = _annotations(document, image["id"])
            for channel, label in enumerate(LABELS):
                if label in labels:
                    segmentation = labels[label]["segmentation"]
                    decoded = decode_binary_mask_rle(segmentation["counts"], segmentation["size"])
                    assert np.array_equal(decoded, arrays["masks"][row, channel])
                    assert labels[label]["area"] == float(arrays["masks"][row, channel].sum())
                    assert label in image["supervised_labels"] and arrays["valid"][row, channel]
                elif label in image["supervised_labels"]:
                    assert label in image["supervised_empty_labels"]
                    assert not arrays["masks"][row, channel].any() and arrays["valid"][row, channel]
                else:
                    category = coco.LABEL_PROMPTS[label]
                    partners = [i for i, name in enumerate(LABELS) if coco.LABEL_PROMPTS[name] == category]
                    assert not all(arrays["valid"][row, i] for i in partners)
    # Every row with any supervised category is written exactly once.
    expected = {row for row in range(arrays["valid"].shape[0]) if arrays["valid"][row].any()}
    assert seen_rows == expected


def test_bbox_and_area_match_pycocotools(converted) -> None:
    mask_util = pytest.importorskip("pycocotools.mask")
    document = _split(converted["out"], "train")
    for item in document["annotations"]:
        image = next(img for img in document["images"] if img["id"] == item["image_id"])
        rle = mask_util.frPyObjects(item["segmentation"], image["height"], image["width"])
        assert mask_util.toBbox(rle).tolist() == item["bbox"]
        assert float(mask_util.area(rle)) == item["area"]


def test_the_manifest_carries_the_export_and_its_source_digests(converted) -> None:
    manifest = converted["manifest"]
    root = zarr.open_group(str(converted["path"]), mode="r", use_consolidated=False)
    export = root.attrs["training_export"]
    assert manifest["schema"] == "palette.subject_mask_coco_conversion.v1"
    assert manifest["input"]["export_tree_digest"] == rx.tree_digest(converted["path"])
    assert manifest["input"]["source_training_selection_digests"] == export["source_training_selection_digests"]
    assert manifest["input"]["selection_receipt"] == export["selection_receipt"]
    assert manifest["input"]["split"]["test_recordings"] == ["recC"]
    assert manifest["conversion"]["empty_supervised_rule"] == "supervised_no_instance"
    assert manifest["output"]["tree_digest"] == rx.tree_digest(converted["out"] / "coco")
    on_disk = json.loads((converted["out"] / "conversion_manifest.json").read_text())
    assert on_disk == manifest
    totals = {split: manifest["splits"][split]["annotations"] for split in ("train", "test")}
    assert totals == {split: len(_split(converted["out"], split)["annotations"]) for split in totals}
    assert coco.verify_subject_mask_coco_conversion(
        converted["out"], export_tree_sha256=converted["digest"])["verified"] is True


def test_the_same_export_converts_to_the_same_output(tmp_path, converted) -> None:
    again = tmp_path / "again"
    manifest = coco.convert_subject_mask_training_zarr_to_coco(
        converted["path"], expected_tree_sha256=converted["digest"], out_dir=again)
    assert manifest["output"]["tree_digest"] == converted["manifest"]["output"]["tree_digest"]
    first = {k: v for k, v in converted["manifest"].items() if k != "created_at_utc"}
    assert {k: v for k, v in manifest.items() if k != "created_at_utc"} == first


def test_a_tampered_conversion_does_not_verify(converted) -> None:
    with pytest.raises(coco.CocoConversionError, match="was converted from export digest"):
        coco.verify_subject_mask_coco_conversion(converted["out"], export_tree_sha256="0" * 64)
    image = next((converted["out"] / "coco" / "train").glob("row_*.png"))
    image.write_bytes(image.read_bytes() + b"\0")
    with pytest.raises(coco.CocoConversionError, match="no longer matches"):
        coco.verify_subject_mask_coco_conversion(converted["out"])


def test_a_non_export_input_is_refused(tmp_path, stores) -> None:
    with pytest.raises(coco.CocoConversionError, match="is not a merged export written by"):
        coco.convert_subject_mask_training_zarr_to_coco(
            stores["recA"], expected_tree_sha256="0" * 64, out_dir=tmp_path / "x")
    with pytest.raises(coco.CocoConversionError, match="no such folder"):
        coco.convert_subject_mask_training_zarr_to_coco(
            tmp_path / "missing.zarr", expected_tree_sha256="0" * 64, out_dir=tmp_path / "y")
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()


def test_a_digest_mismatch_is_refused(tmp_path, exported) -> None:
    with pytest.raises(coco.CocoConversionError, match="not the expected"):
        coco.convert_subject_mask_training_zarr_to_coco(
            exported["path"], expected_tree_sha256="0" * 64, out_dir=tmp_path / "x")
    assert not (tmp_path / "x").exists()
    assert not list(tmp_path.glob(".x.partial-*"))


def test_an_existing_output_folder_is_refused(tmp_path, exported) -> None:
    out = tmp_path / "exists"
    out.mkdir()
    with pytest.raises(FileExistsError):
        coco.convert_subject_mask_training_zarr_to_coco(
            exported["path"], expected_tree_sha256=exported["digest"], out_dir=out)
    assert list(out.iterdir()) == []


def test_a_union_schema_export_is_refused(tmp_path, stores) -> None:
    out = tmp_path / "union.zarr"
    export_merged_subject_mask_training_zarr_from_sources(
        source_specs=[SubjectMergeSourceSpec(stores["recA"], subject_run=rx.REFINED_RUN,
                                             stage_group="refined_subject_masks_runs")],
        out_zarr=out, subject_label_schema="subject_v1_union", run_name=rx.EXPORT_RUN)
    with pytest.raises(coco.CocoConversionError, match="subject_v1_lr"):
        coco.convert_subject_mask_training_zarr_to_coco(
            out, expected_tree_sha256=rx.tree_digest(out)["tree_sha256"], out_dir=tmp_path / "x")


def test_the_cli_converts(tmp_path, exported, capsys) -> None:
    out = tmp_path / "cli"
    assert coco.main([str(exported["path"]), str(out), "--expected-tree-sha256", exported["digest"]]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["output"]["tree_digest"] == rx.tree_digest(out / "coco")


def test_the_conversion_imports_neither_sam3_nor_pycocotools() -> None:
    source = Path(coco.__file__).read_text(encoding="utf-8")
    assert "import sam3" not in source and "from sam3" not in source
    assert "pycocotools" not in source.replace("no ``pycocotools``", "")


# --- review of PR #653 -----------------------------------------------------------------


def test_a_failure_part_way_leaves_nothing_behind(tmp_path, exported, monkeypatch) -> None:
    real = coco._write_png
    calls = []

    def fail_ninth(*args):
        calls.append(1)
        if len(calls) == 9:
            raise OSError("disk full")
        return real(*args)

    monkeypatch.setattr(coco, "_write_png", fail_ninth)
    with pytest.raises(OSError, match="disk full"):
        coco.convert_subject_mask_training_zarr_to_coco(
            exported["path"], expected_tree_sha256=exported["digest"], out_dir=tmp_path / "cc")
    assert not (tmp_path / "cc").exists()
    assert not list(tmp_path.glob(".cc.partial-*"))


def test_an_export_changed_while_converting_is_refused(tmp_path, exported, monkeypatch) -> None:
    real = coco._convert_split

    def change_after_first_split(export, split, *args, **kwargs):
        result = real(export, split, *args, **kwargs)
        if split == "train":
            root = zarr.open_group(str(exported["path"]), mode="r+", use_consolidated=False)
            root.attrs["note"] = "changed while converting"
        return result

    monkeypatch.setattr(coco, "_convert_split", change_after_first_split)
    with pytest.raises(coco.CocoConversionError, match="changed while it was converted"):
        coco.convert_subject_mask_training_zarr_to_coco(
            exported["path"], expected_tree_sha256=exported["digest"], out_dir=tmp_path / "cc")
    assert not (tmp_path / "cc").exists()


def test_an_export_holding_a_symlinked_folder_is_refused(tmp_path, exported) -> None:
    import shutil

    chunks = exported["path"] / "subject_mask_runs" / rx.EXPORT_RUN / "masks_roi" / "c"
    moved = tmp_path / "masks_elsewhere"
    shutil.move(str(chunks), str(moved))
    chunks.symlink_to(moved, target_is_directory=True)
    with pytest.raises(coco.CocoConversionError, match="cannot contain symlinks"):
        coco.convert_subject_mask_training_zarr_to_coco(
            exported["path"], expected_tree_sha256=exported["digest"], out_dir=tmp_path / "cc")


@pytest.mark.parametrize("rgb", [False, True])
def test_non_square_masks_and_images_convert_exactly(tmp_path, rgb) -> None:
    rng = np.random.default_rng(0)
    rows, height, width = 40, 20, 37
    images = rng.integers(0, 256, (rows, height, width, 3) if rgb else (rows, height, width), dtype=np.uint8)
    masks = (rng.random((rows, 4, height, width)) > 0.7).astype(np.uint8)
    masks[5, 3] = 0
    valid = rng.random((rows, 4)) > 0.2
    root = zarr.open_group(str(tmp_path / "mem.zarr"), mode="w", use_consolidated=False)
    root.create_group("crop_runs").create_group("r").create_array("roi_images", data=images)
    run = root.create_group("subject_mask_runs").create_group("r")
    run.create_array("masks_roi", data=masks)
    run.create_array("target_valid_channels", data=valid)
    root.create_group("source_index").create_array("source_dataset_idx", data=np.zeros(rows, dtype=np.int64))
    export = coco._Export(tmp_path / "mem.zarr", {}, "r", "r", list(coco.LABEL_PROMPTS), root)
    lineage = {key: ["a"] for key in ("source_dataset_ids", "source_recordings", "source_zarr_paths",
                                      "source_runs", "source_crop_runs")}
    counts = {label: dict.fromkeys(("rows", "target_valid", "supervised", "annotated", "supervised_empty",
                                    "valid_but_category_unsupervised"), 0) for label in export.labels}
    selected = np.sort(rng.permutation(rows)[:35])
    coco._convert_split(export, "train", selected, tmp_path / "train", lineage, counts)
    document = json.loads((tmp_path / "train" / "_annotations.coco.json").read_text())
    by_id = {image["id"]: image for image in document["images"]}
    for item in document["annotations"]:
        image = by_id[item["image_id"]]
        channel = list(coco.LABEL_PROMPTS).index(item["palette_label"])
        assert item["segmentation"]["size"] == [height, width]
        decoded = decode_binary_mask_rle(item["segmentation"]["counts"], item["segmentation"]["size"])
        assert np.array_equal(decoded, masks[image["export_row"], channel])
    for image in document["images"]:
        assert (image["height"], image["width"]) == (height, width)
        assert np.array_equal(np.asarray(Image.open(tmp_path / "train" / image["file_name"])),
                              images[image["export_row"]])
        flags = valid[image["export_row"]]
        expected = [1] * bool(flags[0]) + [2] * bool(flags[1] and flags[2]) + [3] * bool(flags[3])
        assert image["labelled_category_ids"] == expected
