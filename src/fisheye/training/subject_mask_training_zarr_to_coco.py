"""Convert one merged subject-mask training export into the COCO layout a promptable (SAM 3) trainer reads.

Design: docs/design/2026-12-23-sam3-retrain-export/README.md.

Input: a merged export written by ``fisheye.utils.export_subject_mask_training_zarr``
(``subject_v1_lr``), named with its expected tree digest. Output: a new
folder (refused if it exists)::

    <out>/coco/<split>/_annotations.coco.json
    <out>/coco/<split>/row_<export row>.png
    <out>/conversion_manifest.json        (palette.subject_mask_coco_conversion.v1)

Nothing scientific is chosen here: labels, splits and per-row validity come
from the export. The fixed rules (version 1 of this conversion):

- Categories are the prompts of ``sam3_text_prompts_v1`` (1 ``fish``, 2
  ``eye``, 3 ``swim bladder``); ``subject_body`` is fish, ``eye_left`` and
  ``eye_right`` are both eye, ``swim_bladder`` is swim bladder.
- A category is supervised for an image only where the export marks every
  label of that category valid (``target_valid_channels``). Eye needs both
  eyes valid: one eye alone would teach the model that the other eye is not
  an eye.
- One annotation per supervised, non-empty (row, label), its mask exactly the
  export's mask (no component filtering), as uncompressed COCO RLE with the
  label in ``palette_label``.
- A supervised label whose mask is empty is "supervised, no instance": the
  category is listed in the image's ``labelled_category_ids`` and has no
  annotation, so a partial-label loader trains it as absent there. The export
  marks such a row valid only when a person approved it and the row was not an
  empty, unedited seed.
- A category that is not supervised is left out of ``labelled_category_ids``;
  a partial-label loader then neither rewards nor penalises it. A row with no
  supervised category is not written at all.
- No repetition or sampling: one image per exported row. Sampling is the
  trainer's business.

The conversion imports no ``sam3`` and no ``pycocotools``; RLE comes from
``fisheye.shared.mask_rle``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from PIL import Image
import zarr

from fisheye.segmentation.promptable_mask_prompt_recipes import prompt_recipe
from fisheye.shared.batch_logging import utc_now
from fisheye.shared.mask_rle import encode_binary_mask_rle
from fisheye.shared.training_selection_digest import EXPORT_SOURCE_DIGESTS_KEY
from fisheye.shared.zarr.benchmark_fixture import TREE_DIGEST_SCHEMA_ID, inventory_tree

CONVERSION_SCHEMA = "palette.subject_mask_coco_conversion.v1"
TOOL = "fisheye.training.subject_mask_training_zarr_to_coco"
EXPORT_TOOL = "fisheye.utils.export_subject_mask_training_zarr"
LABEL_SCHEMA_ID = "subject_v1_lr"
PROMPT_RECIPE_ID = "sam3_text_prompts_v1"
# Palette label -> prompt key of PROMPT_RECIPE_ID.
LABEL_PROMPTS: Mapping[str, str] = {
    "subject_body": "fish",
    "eye_left": "eye",
    "eye_right": "eye",
    "swim_bladder": "swim_bladder",
}
SUPERVISION_RULE = "category_supervised_only_where_every_label_of_it_is_target_valid"
EMPTY_SUPERVISED_RULE = "supervised_no_instance"
MASK_RULE = "export_mask_exactly_uncompressed_coco_rle"
DATA_DIR = "coco"
MANIFEST_NAME = "conversion_manifest.json"
ANNOTATIONS_NAME = "_annotations.coco.json"
SPLITS = ("train", "val", "test")
_ROW_BLOCK = 256
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class CocoConversionError(ValueError):
    """The export cannot be converted as asked, or a conversion does not verify."""


def _fail(message: str) -> None:
    raise CocoConversionError(message)


def _categories() -> List[Dict[str, Any]]:
    recipe = prompt_recipe(PROMPT_RECIPE_ID)
    return [{"id": index + 1, "name": text, "prompt_key": key}
            for index, (key, text) in enumerate(recipe.prompts)]


def _tree_digest(path: Path) -> Dict[str, Any]:
    try:
        inventory = inventory_tree(path)
    except ValueError as exc:  # a symlink, whose target the digest would not cover
        _fail(f"{path} cannot be digested: {exc}")
    return {"digest_schema_id": TREE_DIGEST_SCHEMA_ID, "tree_sha256": inventory.tree_sha256,
            "file_count": inventory.file_count, "byte_count": inventory.apparent_bytes}


def _strings(array: Any) -> List[str]:
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in np.asarray(array[:]).tolist()]


def _bbox(mask: np.ndarray) -> List[float]:
    ys, xs = np.nonzero(mask)
    x0, y0 = int(xs.min()), int(ys.min())
    return [float(x0), float(y0), float(int(xs.max()) - x0 + 1), float(int(ys.max()) - y0 + 1)]


@dataclass(frozen=True)
class _Export:
    path: Path
    attrs: Mapping[str, Any]
    run: str
    crop_run: str
    labels: List[str]
    root: zarr.Group


def _open_export(path: Path) -> _Export:
    from fisheye.utils.export_subject_mask_training_zarr import validate_merged_subject_mask_training_zarr

    if not path.is_dir():
        _fail(f"{path} is not a merged subject-mask training export (no such folder)")
    try:
        root = zarr.open_group(str(path), mode="r", use_consolidated=False)
    except Exception as exc:  # noqa: BLE001 - any unreadable input is refused the same way
        _fail(f"{path} is not a readable Zarr group: {exc}")
    attrs = root.attrs.get("training_export")
    if not isinstance(attrs, Mapping) or attrs.get("tool") != EXPORT_TOOL:
        _fail(f"{path} is not a merged export written by {EXPORT_TOOL}")
    try:
        validate_merged_subject_mask_training_zarr(path, expected_label_schema_id=LABEL_SCHEMA_ID)
    except ValueError as exc:
        _fail(f"{path} does not validate as a {LABEL_SCHEMA_ID} training export: {exc}")
    run = str(root["subject_mask_runs"].attrs["latest"])
    crop_run = str(root["crop_runs"].attrs["latest"])
    labels = [str(label) for label in attrs.get("mask_labels") or []]
    if labels != list(LABEL_PROMPTS):
        _fail(f"{path}: mask labels {labels} are not {list(LABEL_PROMPTS)}")
    return _Export(path=path, attrs=dict(attrs), run=run, crop_run=crop_run, labels=labels, root=root)


def _write_png(path: Path, image: np.ndarray) -> None:
    if image.dtype != np.uint8:
        _fail(f"roi_images must be uint8, not {image.dtype}")
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]
    if image.ndim == 2 or (image.ndim == 3 and image.shape[-1] == 3):
        # uint8 (H, W) is written as 8-bit gray, (H, W, 3) as RGB, pixel for pixel.
        Image.fromarray(np.ascontiguousarray(image)).save(path, format="PNG")
    else:
        _fail(f"roi_images rows of shape {image.shape} are neither gray nor RGB")


def _convert_split(export: _Export, split: str, rows: np.ndarray, split_dir: Path,
                   lineage: Mapping[str, Any], counts: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    root = export.root
    images_array = root["crop_runs"][export.crop_run]["roi_images"]
    masks_array = root["subject_mask_runs"][export.run]["masks_roi"]
    valid_array = root["subject_mask_runs"][export.run]["target_valid_channels"]
    index = root["source_index"]
    owner = np.asarray(index["source_dataset_idx"][:], dtype=np.int64)
    per_row = {name: np.asarray(index[name][:]) for name in (
        "source_roi_idx", "source_frame_idx", "source_refined_row_ids", "source_detect_row_index")
        if name in index}
    categories = _categories()
    category_of = {item["prompt_key"]: item["id"] for item in categories}
    label_category = [category_of[LABEL_PROMPTS[label]] for label in export.labels]
    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    skipped = 0
    split_dir.mkdir(parents=True)
    for start in range(0, len(rows), _ROW_BLOCK):
        block = np.asarray(rows[start:start + _ROW_BLOCK], dtype=np.int64)
        pixels = np.asarray(images_array.get_orthogonal_selection((block,)))
        masks = np.asarray(masks_array.get_orthogonal_selection((block,)))
        valid = np.asarray(valid_array.get_orthogonal_selection((block,)), dtype=bool)
        if masks.size and int(masks.max()) > 1:
            _fail(f"{export.path}: masks_roi holds values other than 0 and 1")
        for offset, row in enumerate(block.tolist()):
            supervised_categories = sorted({
                category for category in set(label_category)
                if all(valid[offset, channel] for channel, cat in enumerate(label_category) if cat == category)
            })
            for channel, label in enumerate(export.labels):
                tally = counts[label]
                tally["rows"] += 1
                tally["target_valid"] += int(valid[offset, channel])
                if valid[offset, channel] and label_category[channel] not in supervised_categories:
                    tally["valid_but_category_unsupervised"] += 1
            if not supervised_categories:
                skipped += 1
                continue
            image_id = len(images) + 1
            file_name = f"row_{row:06d}.png"
            _write_png(split_dir / file_name, pixels[offset])
            supervised = [label for channel, label in enumerate(export.labels)
                          if label_category[channel] in supervised_categories]
            empty: List[str] = []
            for channel, label in enumerate(export.labels):
                if label not in supervised:
                    continue
                mask = masks[offset, channel]
                counts[label]["supervised"] += 1
                if not mask.any():
                    empty.append(label)
                    counts[label]["supervised_empty"] += 1
                    continue
                counts[label]["annotated"] += 1
                height, width = (int(v) for v in mask.shape)
                annotations.append({
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": label_category[channel],
                    "palette_label": label,
                    "bbox": _bbox(mask),
                    "area": float(int(np.count_nonzero(mask))),
                    "segmentation": {"size": [height, width],
                                     "counts": [int(v) for v in encode_binary_mask_rle(mask).tolist()]},
                    "iscrowd": 0,
                })
            source = int(owner[row])
            height, width = (int(v) for v in pixels[offset].shape[:2])
            images.append({
                "id": image_id,
                "file_name": file_name,
                "width": width,
                "height": height,
                "labelled_category_ids": supervised_categories,
                "supervised_labels": supervised,
                "supervised_empty_labels": empty,
                "export_row": int(row),
                "source_dataset_id": lineage["source_dataset_ids"][source],
                "source_recording": (lineage["source_recordings"][source]
                                     if lineage["source_recordings"] is not None else None),
                "source_zarr_path": lineage["source_zarr_paths"][source],
                "source_run": lineage["source_runs"][source],
                "source_crop_run": lineage["source_crop_runs"][source],
                **{name: int(values[row]) for name, values in per_row.items()},
            })
    document = {
        "info": {"palette_schema": CONVERSION_SCHEMA, "split": split, "partial_labels": True,
                 "supervised_categories_field": "labelled_category_ids"},
        "categories": [{"id": item["id"], "name": item["name"]} for item in categories],
        "images": images,
        "annotations": annotations,
    }
    (split_dir / ANNOTATIONS_NAME).write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    return {"rows": int(len(rows)), "images": len(images), "annotations": len(annotations),
            "rows_without_supervision": skipped}


def convert_subject_mask_training_zarr_to_coco(
    export_path: Path | str, *, expected_tree_sha256: str, out_dir: Path | str
) -> Dict[str, Any]:
    """Convert one merged ``subject_v1_lr`` export; returns the conversion manifest."""

    from fisheye.shared.run_provenance import git_identity

    export_path = Path(export_path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    if not _SHA256.fullmatch(str(expected_tree_sha256)):
        _fail("expected_tree_sha256 must be 64 lowercase hex characters")
    if out_dir.exists():
        raise FileExistsError(f"output already exists: {out_dir}")
    export = _open_export(export_path)
    before = _tree_digest(export_path)
    if before["tree_sha256"] != expected_tree_sha256:
        _fail(f"{export_path} has tree digest {before['tree_sha256']}, not the expected {expected_tree_sha256}")

    root = export.root
    index = root["source_index"]
    split_record = export.attrs.get("split") if isinstance(export.attrs.get("split"), Mapping) else {}
    recordings = split_record.get("source_recordings") if split_record.get("strategy") == "by_recording" else None
    lineage = {
        "source_dataset_ids": _strings(index["source_dataset_id"]),
        "source_zarr_paths": _strings(index["source_zarr_path"]),
        "source_runs": _strings(index["source_run_name"]),
        "source_crop_runs": _strings(index["source_crop_run"]),
        "source_recordings": list(recordings) if recordings is not None else None,
    }
    staging = out_dir.parent / f".{out_dir.name}.partial-{os.getpid()}"
    if staging.exists():
        _fail(f"a partial conversion is in the way: {staging}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        counts = {label: {"rows": 0, "target_valid": 0, "supervised": 0, "annotated": 0, "supervised_empty": 0,
                          "valid_but_category_unsupervised": 0} for label in export.labels}
        splits: Dict[str, Any] = {}
        for split in SPLITS:
            rows = np.sort(np.asarray(root["splits"][f"{split}_indices"][:], dtype=np.int64))
            if rows.size == 0:
                splits[split] = {"rows": 0, "images": 0, "annotations": 0, "rows_without_supervision": 0,
                                 "written": False}
                continue
            splits[split] = {**_convert_split(export, split, rows, staging / DATA_DIR / split, lineage, counts),
                             "written": True}
        after = _tree_digest(export_path)
        if after != before:
            _fail(f"{export_path} changed while it was converted")
        identity = git_identity()
        manifest = {
            "schema": CONVERSION_SCHEMA,
            "tool": TOOL,
            "code": {"git_sha": identity.get("git_sha"), "git_dirty": identity.get("git_dirty")},
            "created_at_utc": utc_now(),
            "input": {
                "export_path": str(export_path),
                "export_tree_digest": before,
                "export_tool": export.attrs.get("tool"),
                "export_created_at_utc": export.attrs.get("created_at_utc"),
                "export_run": export.run,
                "label_schema_id": export.attrs.get("label_schema_id"),
                "split": dict(split_record),
                "source_dataset_ids": lineage["source_dataset_ids"],
                "records_source_selection": isinstance(export.attrs.get(EXPORT_SOURCE_DIGESTS_KEY), list),
                EXPORT_SOURCE_DIGESTS_KEY: export.attrs.get(EXPORT_SOURCE_DIGESTS_KEY),
                "selection_receipt": export.attrs.get("selection_receipt"),
            },
            "conversion": {
                "prompt_recipe_id": PROMPT_RECIPE_ID,
                "categories": _categories(),
                "label_prompts": dict(LABEL_PROMPTS),
                "supervision_rule": SUPERVISION_RULE,
                "empty_supervised_rule": EMPTY_SUPERVISED_RULE,
                "mask_rule": MASK_RULE,
                "rows_without_supervision": "not_written",
                "repetition": "none",
            },
            "splits": splits,
            "label_counts": counts,
            "output": {"data_dir": DATA_DIR, "tree_digest": _tree_digest(staging / DATA_DIR)},
        }
        (staging / MANIFEST_NAME).write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        staging.rename(out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def verify_subject_mask_coco_conversion(
    out_dir: Path | str, *, export_tree_sha256: Optional[str] = None
) -> Dict[str, Any]:
    """Re-hash a conversion's data folder against its manifest; optionally require its input export digest."""

    out_dir = Path(out_dir).expanduser().resolve()
    try:
        manifest = json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _fail(f"{out_dir} has no readable {MANIFEST_NAME}: {exc}")
    if not isinstance(manifest, Mapping) or manifest.get("schema") != CONVERSION_SCHEMA:
        _fail(f"{out_dir}/{MANIFEST_NAME} is not a {CONVERSION_SCHEMA} manifest")
    output = manifest.get("output") if isinstance(manifest.get("output"), Mapping) else {}
    # The data folder is always OUT/coco; a manifest cannot point the digest elsewhere.
    if output.get("data_dir") != DATA_DIR:
        _fail(f"{out_dir}/{MANIFEST_NAME} names data folder {output.get('data_dir')!r}, not {DATA_DIR!r}")
    data = (out_dir / DATA_DIR).resolve()
    if data.parent != out_dir or not data.is_dir():
        _fail(f"{out_dir}: the data folder {DATA_DIR!r} is missing or outside the conversion folder")
    now = _tree_digest(data)
    if now != manifest["output"]["tree_digest"]:
        _fail(f"{out_dir}: the converted data no longer matches its manifest")
    recorded = manifest["input"]["export_tree_digest"]["tree_sha256"]
    if export_tree_sha256 is not None and recorded != export_tree_sha256:
        _fail(f"{out_dir} was converted from export digest {recorded}, not {export_tree_sha256}")
    return {"verified": True, "output_tree_digest": now, "export_tree_sha256": recorded}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("export", type=Path, help="Merged subject_v1_lr training export (a .zarr folder).")
    parser.add_argument("out_dir", type=Path, help="New output folder; refused if it exists.")
    parser.add_argument("--expected-tree-sha256", required=True,
                        help="The export's palette.tree_sha256.path_size_content.v1 digest "
                             "(export_tree_digest in the export's summary).")
    args = parser.parse_args(argv)
    manifest = convert_subject_mask_training_zarr_to_coco(
        args.export, expected_tree_sha256=args.expected_tree_sha256, out_dir=args.out_dir)
    print(json.dumps({"out_dir": str(Path(args.out_dir).resolve()), "splits": manifest["splits"],
                      "label_counts": manifest["label_counts"], "output": manifest["output"]},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
