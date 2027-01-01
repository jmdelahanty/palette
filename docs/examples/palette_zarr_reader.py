"""Standalone, read-only reader for Palette training sets and model predictions.

Needs only ``numpy`` and ``zarr>=3`` (no Palette install). Every store is opened
``mode="r"``; nothing is ever written. Guide: ``docs/training_data_for_collaborators.md``.

Two entry points:

* ``TrainingSet(path)``: a merged training Zarr (what a model was trained on).
  ``ts.image(i)``, ``ts.labels(i)``, ``ts.source(i)``, ``ts.splits["train"]``.
* ``read_shapes(zarr_path, run_path, rows)``: mask-derived midline B-splines,
  tail samples/curvature and body frame from ``analysis/subject_shape_runs``.
* ``LabelRun(zarr_path, run_path)``: labelled keypoints in one recording's
  ``*_training.zarr`` with their crop images (every skeleton, including ones
  with no merged set). Use ``lr.usable_rows``, and for a mask-derived version
  (``lr.mask_derived``) check the catalogue first: see ``LabelRun``.
* ``read_detections`` / ``read_keypoints`` / ``read_masks``: one recording's
  model outputs. Pass the Zarr path and the read path that the catalogue's
  ``recording_reads.csv`` gives for it. This module never chooses a run itself:
  Palette's own resolvers made that choice when the catalogue was built.

Coordinate conventions returned here:

* detection boxes ``bbox_img_xyxy``: source-camera pixels, x0, y0, x1, y1 (half-open);
* training-set detect boxes: normalised cx, cy, w, h on the stored image;
* keypoints ``keypoints_img``: source-camera pixels (x, y); ``keypoints_roi``: crop pixels,
  with pixel (i, j) centred at (i + 0.5, j + 0.5). Exception: the mask-derived tail and
  snout points of an older mask-derived version (``LabelRun.point_convention``);
* masks: ``(C, H, W)`` uint8 {0, 1} in crop pixels, placed at ``crop_xywh`` in the frame.

Command line::

    python palette_zarr_reader.py summary PATH_TO_ZARR [READ_PATH]
"""

from __future__ import annotations

import json
import sys
from typing import Iterable, Any

import numpy as np
import zarr


def open_root(path: str) -> zarr.Group:
    """Open a Palette Zarr read-only.

    ``use_consolidated=False`` reads each group's own ``zarr.json``: correct
    for every Palette store, including the ones that were never consolidated.
    """

    return zarr.open_group(path, mode="r", use_consolidated=False)


def _latest(parent: zarr.Group) -> zarr.Group:
    name = parent.attrs.get("latest")
    if not name:
        names = sorted(n for n, _ in parent.groups())
        if len(names) != 1:
            raise ValueError(f"{parent.path}: no 'latest' attr and {len(names)} runs; pass a run explicitly")
        name = names[0]
    return parent[str(name)]


def _rows_for(offsets: np.ndarray, frame: int) -> slice:
    return slice(int(offsets[frame]), int(offsets[frame + 1]))


# ---------------------------------------------------------------------------
# Merged training sets
# ---------------------------------------------------------------------------


class TrainingSet:
    """A merged training Zarr: ``task`` is ``detect``, ``pose`` or ``subject_masks``."""

    def __init__(self, path: str):
        self.path = path
        self.root = open_root(path)
        export = dict(self.root.attrs.get("training_export") or {})
        self.set_id = export.get("set_id")
        self.export = export
        self.splits = {
            name.removesuffix("_indices"): np.asarray(arr[:])
            for name, arr in self.root["splits"].arrays()
        }
        if "subject_mask_runs" in self.root:
            self.task = "subject_masks"
            self._crop = _latest(self.root["crop_runs"])
            self._masks = _latest(self.root["subject_mask_runs"])
            self.channel_names = list(self._masks.attrs["mask_labels"])
            self._images = self._crop["roi_images"]
        elif "keypoints_runs" in self.root:
            self.task = "pose"
            self._crop = _latest(self.root["crop_runs"])
            self._kp = _latest(self.root["keypoints_runs"])
            self.keypoint_names = list(self._kp.attrs.get("keypoint_labels") or [])
            self.skeleton_id = self._kp.attrs.get("skeleton_id")
            edges = self._kp.attrs.get("keypoint_skeleton") or self._kp.attrs.get("skeleton")
            self.skeleton_edges = [tuple(e) for e in edges] if edges else None
            self._images = self._crop["roi_images"]
            self._keypoints = np.asarray(self._kp["keypoints_roi"][:])
            self._box_only = np.asarray(self._kp["keypoint_box_only"][:])
            # Per point: 2 placed, 0 no position. The stored x, y are then not
            # a label: NaN for a point marked not visible, 0 on a box-only row.
            # Sets exported before 2026-12-24 have no such array: every point
            # of a row with keypoints is placed.
            self._visibility = (
                np.asarray(self._kp["keypoint_visibility"][:])
                if "keypoint_visibility" in self._kp
                else None
            )
            # Some older sets name fewer landmarks than they store columns
            # (e.g. pose_cedar_shadow_pose_traditional_v2_v002: 5 columns, 3 names).
            # Unnamed columns must not be guessed.
            self.keypoint_names_complete = len(self.keypoint_names) == self._keypoints.shape[1]
        else:
            self.task = "detect"
            self._images = self.root["raw_video/images_ds"]
            if "refined_detect_runs" in self.root:
                # Current exporter: frame axis, any number of boxes per image (CSR offsets).
                inst = _latest(self.root["refined_detect_runs"])["instances"]
                self._boxes = np.asarray(inst["bbox_norm_coords"][:])
                self._offsets = np.asarray(inst["frame_offsets"][:])
                self.layout = "frame_axis"
            else:
                # Older exporter (detect v001-v004): one box row per image row.
                run = _latest(self.root["crop_runs"])
                boxes = np.asarray(run["bbox_norm_coords"][:])
                image_rows = np.asarray(run["frame_indices"][:])
                order = np.argsort(image_rows, kind="stable")
                self._boxes = boxes[order]
                counts = np.bincount(image_rows, minlength=self._images.shape[0])
                self._offsets = np.concatenate([[0], np.cumsum(counts)])
                self.layout = "crop_runs_one_box_per_row"
        self.n = int(self._images.shape[0])

    def __len__(self) -> int:
        return self.n

    def image(self, i: int) -> np.ndarray:
        """uint8 grayscale image, full range (0-255), shape (H, W)."""

        return np.asarray(self._images[int(i)])

    def labels(self, i: int) -> dict[str, Any]:
        i = int(i)
        if self.task == "detect":
            return {"boxes_cxcywh_norm": self._boxes[_rows_for(self._offsets, i)]}
        if self.task == "pose":
            if self._visibility is not None:
                visibility = self._visibility[i]
            else:
                visibility = np.full(
                    self._keypoints.shape[1], 0 if self._box_only[i] else 2, dtype=np.uint8
                )
            return {
                "keypoints_xy_roi_px": self._keypoints[i],
                # Use only the points whose visibility is 2.
                "keypoint_visibility": visibility,
                "keypoint_names": self.keypoint_names,
                "box_only": bool(self._box_only[i]),
            }
        return {
            "masks": np.asarray(self._masks["masks_roi"][i]),
            "valid_channels": np.asarray(self._masks["target_valid_channels"][i]),
            "channel_names": self.channel_names,
        }

    def source(self, i: int) -> dict[str, Any]:
        """Where row ``i`` came from: source Zarr and frame index in that source."""

        idx = self.root["source_index"]
        k = int(idx["source_dataset_idx"][int(i)])
        out = {
            "source_dataset_id": str(idx["source_dataset_id"][k]),
            "source_zarr_path": str(idx["source_zarr_path"][k]),
        }
        for name in ("source_frame_idx", "source_acquisition_frame_index"):
            if name in idx:
                out[name] = int(idx[name][int(i)])
        return out


# ---------------------------------------------------------------------------
# Labelled keypoints inside per-recording training zarrs
# ---------------------------------------------------------------------------


# Keypoint versions whose tail and snout points were computed from masks.
MASK_DERIVED_SCHEMA_IDS = (
    "palette.training.recovered_mask_tail_review.v1",
    "palette.training.native_mask_tail_review.v1",
)
# The eleven tail landmarks and the snout tip: the points a mask-derived
# version computes from the body mask.
MASK_DERIVED_TAIL_AND_SNOUT = (
    "tail_base", *(f"tail_point_{i:02d}" for i in range(1, 10)), "tail_tip", "snout_tip",
)


class LabelRun:
    """One labelled keypoint run in a per-recording ``*_training.zarr``, with the
    crop images it was drawn on. This is where skeletons without a merged set
    (10-point ``traditional_v3``, 19-point ``head_tail11_fins``) live.

    Which rows are labels: ``usable_rows``. It is empty unless ``review_state``
    is ``approved`` (a reviewer accepted the run), and then holds the rows whose
    ``usable_keypoints`` is true. ``needs_review`` runs and runs with no review
    state are seeds or unfinished labelling.

    Mask-derived versions (``mask_derived`` is true) need two more checks that
    this reader cannot make on its own:

    * **Was a mask corrected after the points were computed?** The store keeps
      the old points and marks nothing. Read ``mask_derivation_status`` for
      this run in the catalogue's ``runs.csv`` and use the version only when it
      is ``current``. That answer is Palette's own and holds for the day the
      catalogue was built.
    * **Point convention.** ``point_convention`` is ``continuous_pixel_edge``
      when every stored point follows the usual convention (pixel (i, j)
      centred at (i + 0.5, j + 0.5)). ``raster_index`` means the points this
      version computed from the body mask and nobody moved since are 0.5 px up
      and left of that: ``raster_index_points()`` marks them. Nothing is
      shifted here.
    """

    def __init__(self, zarr_path: str, run_path: str):
        self.root = open_root(zarr_path)
        group = self.root[run_path]
        attrs = dict(group.attrs)
        self.run_path = run_path
        self.schema_id = attrs.get("schema_id")
        self.mask_derived = self.schema_id in MASK_DERIVED_SCHEMA_IDS
        recipe = attrs.get("derivation_recipe")
        self.point_convention = (
            (recipe.get("stored_point_convention") if isinstance(recipe, dict) else None) or "raster_index"
        ) if self.mask_derived else None
        codes = attrs.get("keypoint_origin_codes")
        # Origin name -> code, as this run declares it (for ``extra["keypoint_origin"]``).
        self.origin_codes = dict(codes) if isinstance(codes, dict) else None
        self.skeleton_id, self.keypoint_names = _skeleton(attrs)
        review = attrs.get("keypoint_review_status") or attrs.get("review_status")
        self.review = review if isinstance(review, dict) else None
        self.review_state = self.review.get("state") if self.review else None
        self.keypoints_roi = np.asarray(group["keypoints_roi"][:])
        self.n = int(self.keypoints_roi.shape[0])
        self.keypoint_names_complete = bool(self.keypoint_names) and len(self.keypoint_names) == self.keypoints_roi.shape[1]
        present = {name for name, _ in group.arrays()}
        self.frame_indices = np.asarray(group["frame_indices"][:]) if "frame_indices" in present else None
        self.extra = _load(group, ("keypoint_origin", "keypoint_manual_edit", "training_eligible", "usable_keypoints", "keypoints_img"))
        crop_run = attrs.get("source_crop_run")
        self._crop = self.root[f"crop_runs/{crop_run}"] if crop_run else None
        self._crop_rows = (
            np.asarray(group["source_crop_row_ids"][:]) if "source_crop_row_ids" in present else np.arange(self.n)
        )

    def __len__(self) -> int:
        return self.n

    @property
    def usable_rows(self) -> np.ndarray:
        """Row indices that are labels: an approved run's ``usable_keypoints`` rows.

        Empty for a run that is not approved or stores no ``usable_keypoints``.
        For a mask-derived version, also check the catalogue's
        ``mask_derivation_status`` (see the class docstring).
        """

        usable = self.extra.get("usable_keypoints")
        if self.review_state != "approved" or usable is None:
            return np.zeros(0, dtype=np.int64)
        return np.flatnonzero(np.asarray(usable).astype(bool))

    def raster_index_points(self) -> np.ndarray:
        """Boolean (rows, K): points stored 0.5 px up and left of the usual convention.

        True where this is a mask-derived version with ``point_convention ==
        "raster_index"``, the landmark is a tail landmark or the snout tip, and
        its ``keypoint_origin`` is still ``mask_derived`` (a point a person
        placed or moved is in the usual convention). All False otherwise.
        Raises when such a version does not record what is needed to tell.
        """

        out = np.zeros(self.keypoints_roi.shape[:2], dtype=bool)
        if self.point_convention != "raster_index":
            return out
        origin = self.extra.get("keypoint_origin")
        code = (self.origin_codes or {}).get("mask_derived")
        if origin is None or code is None or not self.keypoint_names_complete:
            raise ValueError(
                f"{self.run_path}: mask-derived version without keypoint_origin, its codes or "
                "landmark names; cannot tell which points are in the raster-index convention"
            )
        columns = [k for k, name in enumerate(self.keypoint_names) if name in MASK_DERIVED_TAIL_AND_SNOUT]
        out[:, columns] = np.asarray(origin)[:, columns] == code
        return out

    def image(self, i: int) -> np.ndarray:
        """The uint8 crop that ``keypoints_roi[i]`` is drawn on."""

        if self._crop is None or "roi_images" not in self._crop:
            raise ValueError(f"{self.run_path}: its crop run stores no roi_images")
        return np.asarray(self._crop["roi_images"][int(self._crop_rows[int(i)])])

    def crop_origin_xy(self, i: int) -> np.ndarray | None:
        """Full-frame pixel position of the crop's top-left corner, if stored."""

        if self._crop is None or "roi_coordinates_full" not in self._crop:
            return None
        return np.asarray(self._crop["roi_coordinates_full"][int(self._crop_rows[int(i)])])


# ---------------------------------------------------------------------------
# Per-recording model outputs
# ---------------------------------------------------------------------------


def _load(group: zarr.Group, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    present = {name for name, _ in group.arrays()}
    return {name: np.asarray(group[name][:]) for name in names if name in present}


def read_detections(zarr_path: str, read_path: str) -> dict[str, Any]:
    """Boxes for every frame. ``frame_offsets`` (or ``frame_row_offsets``) is CSR:
    rows for frame f are ``offsets[f]:offsets[f+1]``; ``frame_indices`` gives each row's frame."""

    group = open_root(zarr_path)[read_path]
    out: dict[str, Any] = _load(
        group,
        (
            "frame_indices", "frame_offsets", "frame_row_offsets", "bbox_img_xyxy",
            "bbox_norm_coords", "confidence_scores", "scores", "class_ids",
            "instance_key", "source_kind_codes", "manual_edit_flags",
        ),
    )
    out["bbox_norm_reference_space"] = group.attrs.get("bbox_norm_reference_space")
    return out


def _skeleton(attrs: dict[str, Any]) -> tuple[str | None, list[str] | None]:
    bound = ((attrs.get("source_bindings") or {}).get("skeleton") or {})
    sem = bound.get("semantics") or {}
    schema = attrs.get("pose_schema") or {}
    sid = attrs.get("skeleton_id") or schema.get("skeleton_id") or bound.get("skeleton_id")
    labels = attrs.get("keypoint_labels") or schema.get("keypoint_labels") or sem.get("keypoint_labels")
    return sid, (list(labels) if labels else None)


def read_keypoints(zarr_path: str, read_path: str) -> dict[str, Any]:
    """Keypoints per detection row. ``keypoint_names`` is None when the run
    never recorded them; do not assume an order in that case."""

    group = open_root(zarr_path)[read_path]
    out: dict[str, Any] = _load(
        group,
        (
            "frame_indices", "frame_row_offsets", "keypoints_img", "keypoints_roi",
            "keypoint_confidences", "keypoint_valid", "usable_keypoints", "refined_success",
            "detection_success", "instance_key", "source_crop_row_ids",
        ),
    )
    out["skeleton_id"], out["keypoint_names"] = _skeleton(dict(group.attrs))
    columns = next((out[n].shape[1] for n in ("keypoints_img", "keypoints_roi") if n in out), None)
    out["keypoint_names_complete"] = bool(out["keypoint_names"]) and len(out["keypoint_names"]) == columns
    return out


def read_masks(zarr_path: str, read_path: str, rows: Any) -> dict[str, Any]:
    """Dense masks for the given row indices (a slice or an index array).
    Masks are large: always read a subset.

    ``component_review_states`` maps each channel to its review state when the
    run records one (review is per component for the whole run, not per row).

    ``label_valid`` matters for label runs in a ``*_training.zarr``. A run
    made from a promptable-model seed (SAM 3) stores ``seed_valid``: False
    where the model found nothing. Approving a component does not turn those
    rows into labels, so there an empty mask means "unknown", never "nothing
    there". ``label_valid`` is (n, C) bool, True where the mask is a label:
    ``seed_valid`` on the seed run itself (``subject_mask_runs``), and
    ``seed_valid | edit_applied`` on an editable run (a person who drew and
    applied a row makes it a label). It is ``None`` when the run stores no
    seed validity; ``mask_seed_validity_status`` in the catalogue's
    ``runs.csv`` then says whether that is because the run is not from a seed
    or because a seed-derived run lost it (``refused``: use none of its rows).
    """

    root = open_root(zarr_path)
    group = root[read_path]
    if "masks_roi" not in group:
        raise ValueError(f"{read_path} has no dense masks_roi; ask for a dense copy of this run")
    if isinstance(rows, slice):
        sel = np.arange(*rows.indices(group["masks_roi"].shape[0]))
    else:
        sel = np.asarray(rows, dtype=np.int64)
    out: dict[str, Any] = {
        "rows": sel,
        "masks": np.asarray(group["masks_roi"].get_orthogonal_selection((sel,))),
        "channel_names": list(group.attrs.get("mask_labels") or []),
    }
    for name in ("frame_indices", "source_acquisition_frame_index", "instance_key", "source_crop_row_ids"):
        if name in group:
            out[name] = np.asarray(group[name].get_orthogonal_selection((sel,)))
    statuses = group.attrs.get("component_review_statuses")
    out["component_review_states"] = (
        {str(k): (v.get("state") if isinstance(v, dict) else None) for k, v in statuses.items()}
        if isinstance(statuses, dict)
        else None
    )
    out["label_valid"] = _seed_label_validity(group, read_path, sel, out["channel_names"], out)
    if "source_crop_xywh" in group:
        out["crop_xywh"] = np.asarray(group["source_crop_xywh"].get_orthogonal_selection((sel,)))
    elif "source_crop_row_ids" in out and group.attrs.get("source_crop_run"):
        crop = root[f"crop_runs/{group.attrs['source_crop_run']}"]
        crop_rows = out["source_crop_row_ids"]
        xy = np.asarray(crop["roi_coordinates_full"].get_orthogonal_selection((crop_rows,)))
        if "roi_sizes_full" in crop:
            wh = np.asarray(crop["roi_sizes_full"].get_orthogonal_selection((crop_rows,)))
        else:
            wh = np.tile(out["masks"].shape[-1:-3:-1], (len(sel), 1))
        out["crop_xywh"] = np.concatenate([xy, wh], axis=1)
    return out


def _seed_label_validity(group: zarr.Group, read_path: str, sel: np.ndarray, channels: list, out: dict) -> Any:
    """``label_valid`` for ``read_masks``; also stores the arrays it was made from in ``out``."""

    if "seed_valid" not in group:
        return None
    seed_run = read_path.strip("/").split("/")[0] == "subject_mask_runs"
    record = group.attrs.get("seed_validity_contract" if seed_run else "seed_validity")
    if not isinstance(record, dict):
        raise ValueError(f"{read_path} stores seed_valid without its record; do not read it as labels")
    if not seed_run and list(record.get("components") or []) != list(channels):
        raise ValueError(f"{read_path}: seed validity components differ from the mask channels")
    seed_valid = np.asarray(group["seed_valid"].get_orthogonal_selection((sel,))).astype(bool)
    if seed_valid.ndim != 2 or seed_valid.shape[1] != len(channels):
        raise ValueError(f"{read_path}: seed_valid has shape {seed_valid.shape}, not (rows, {len(channels)})")
    out["seed_valid"] = seed_valid
    if seed_run:
        return seed_valid
    if "edit_applied" not in group:
        raise ValueError(f"{read_path} stores seed_valid but no edit_applied; do not read it as labels")
    edited = np.asarray(group["edit_applied"].get_orthogonal_selection((sel,))).astype(bool)
    if edited.shape != seed_valid.shape:
        raise ValueError(f"{read_path}: edit_applied has shape {edited.shape}, not {seed_valid.shape}")
    out["edit_applied"] = edited
    return seed_valid | edited


SHAPE_FIELDS = (
    "source_acquisition_frame_index",
    "instance_key",
    "components/subject_body/bspline_valid",
    "components/subject_body/bspline_sample_xy",
    "components/subject_body/snout_tip_xy",
    "components/subject_body/tail_base_xy",
    "components/subject_body/tail_tip_xy",
    "components/subject_body/tail_sample_valid",
    "components/subject_body/tail_sample_xy",
    "components/subject_body/tail_curvature_px_inv",
    "components/subject_body/centerline_curvature_px_inv",
    "body_frame/valid",
    "body_frame/heading_deg",
    "body_frame/origin_xy",
)


def read_shapes(zarr_path: str, run_path: str, rows: Any, fields: Iterable[str] = SHAPE_FIELDS) -> dict[str, Any]:
    """Mask-derived midline splines and body geometry from an
    ``analysis/subject_shape_runs/<run>``, for the given rows (slice or index
    array). One row per mask row of the source refined-mask run. Check the
    run's ``point_coordinate_space`` attr: ``source_camera_image_px`` means
    full-frame camera pixels. Use a ``*_valid`` flag before each value.

    ``attrs["stored_point_convention"]`` is what the run itself records about
    its points: ``continuous_pixel_edge`` (pixel (i, j) centred at
    (i + 0.5, j + 0.5)) on runs of method ``..._bundle_v13`` and later. It is
    ``None`` on older runs, which record nothing; ``None`` does not mean
    pixel-edge. For those, ``stored_point_convention`` in the catalogue's
    ``runs.csv`` gives Palette's answer by method. Nothing is shifted here."""

    group = open_root(zarr_path)[run_path]
    first = next(iter(fields))
    n = group[first].shape[0]
    sel = np.arange(*rows.indices(n)) if isinstance(rows, slice) else np.asarray(rows, dtype=np.int64)
    out: dict[str, Any] = {"rows": sel, "attrs": {
        k: group.attrs.get(k) for k in (
            "method", "point_coordinate_space", "source_refined_subject_masks_run",
            "source_component_review_states", "stage_selector_eligible",
            "stored_point_convention",
        )
    }}
    for name in fields:
        if name in group:
            out[name] = np.asarray(group[name].get_orthogonal_selection((sel,)))
    return out


# ---------------------------------------------------------------------------


def summary(path: str, read_path: str | None = None) -> dict[str, Any]:
    root = open_root(path)
    if read_path is None and "training_export" in root.attrs:
        ts = TrainingSet(path)
        info: dict[str, Any] = {
            "set_id": ts.set_id, "task": ts.task, "rows": ts.n,
            "splits": {k: int(v.size) for k, v in ts.splits.items()},
            "image_shape": list(ts.image(0).shape),
        }
        if ts.task == "pose":
            info.update(
                skeleton_id=ts.skeleton_id,
                keypoint_names=ts.keypoint_names,
                keypoint_columns=int(ts._keypoints.shape[1]),
                keypoint_names_complete=ts.keypoint_names_complete,
            )
        if ts.task == "subject_masks":
            info.update(channel_names=ts.channel_names)
        if ts.task == "detect":
            info.update(layout=ts.layout)
        info["first_row_source"] = ts.source(0)
        return info
    if read_path is None:
        return {"groups": sorted(n for n, _ in root.groups())}
    group = root[read_path]
    return {
        "read_path": read_path,
        "arrays": {n: [list(a.shape), str(a.dtype)] for n, a in group.arrays()},
        "attrs": sorted(group.attrs),
    }


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "summary":
        print(__doc__)
        raise SystemExit(2)
    print(json.dumps(summary(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None), indent=2, default=str))
