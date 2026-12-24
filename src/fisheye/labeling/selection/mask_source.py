"""Open a subject-mask run as a source of rows to select from. Read-only."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import zarr

from fisheye.shared.mask_probability_encoding import decode_probability_values
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr_run_completion import is_run_complete_in_parent


def array_digest(values: object) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _take(array: Any, rows: object) -> np.ndarray:
    return np.asarray(array.oindex[np.asarray(rows, dtype=np.int64)])


@dataclass(frozen=True)
class MaskSelectionSource:
    """One subject-mask run and the row identity a selection is recorded against.

    ``frames[i]`` is the acquisition frame of mask row ``i`` and
    ``crop_rows[i]`` its row in the crop run. ``editable`` is true for training
    zarrs, where labelers can edit the rows in place; published analysis zarrs
    are read-only and their rows must be copied out before anyone edits them.
    """

    path: Path
    root: Any
    raw: Any
    crop: Any
    crop_rows: np.ndarray
    frames: np.ndarray
    labels: tuple[str, ...]
    probability_encoding: object
    threshold: float
    editable: bool
    identity: dict[str, Any]
    # The admitted subject-mask bundle for an analysis zarr; None for a training
    # zarr. Not part of ``identity``: ``identity["authority_digest"]`` binds it.
    bound: Any = None

    @property
    def row_count(self) -> int:
        return int(self.frames.shape[0])

    def component_index(self, component: str) -> int:
        if component not in self.labels:
            raise ValueError(
                f"Component {component!r} is not in this mask run "
                f"(it has {', '.join(self.labels)})."
            )
        return self.labels.index(component)

    def read_masks(self, rows: object) -> tuple[np.ndarray, np.ndarray | None]:
        """Return ``(masks, probabilities)`` for ``rows``; probabilities may be None."""

        probabilities = None
        if "mask_probs_roi" in self.raw:
            probabilities = decode_probability_values(
                _take(self.raw["mask_probs_roi"], rows),
                encoding=self.probability_encoding,
                source_path=self.raw.path,
            )
        if "masks_roi" in self.raw:
            masks = _take(self.raw["masks_roi"], rows).astype(np.uint8)
        elif probabilities is not None:
            masks = (probabilities >= self.threshold).astype(np.uint8)
        else:
            from fisheye.shared.mask_store import open_mask_store

            masks = open_mask_store(self.raw).read_dense(rows=rows)
        return masks, probabilities

    def stored_area_px(self, rows: object, component: str) -> np.ndarray | None:
        """Per-row mask area from the run's stored metrics, or None if not stored."""

        metrics = self.raw.get("metrics")
        if metrics is None or "area_px" not in metrics:
            return None
        area = _take(metrics["area_px"], rows)
        return np.asarray(area[:, self.component_index(component)], dtype=np.float64)


def open_mask_selection_source(
    path: str | Path, subject_run: str | None = None
) -> MaskSelectionSource:
    """Open ``path`` read-only and check that mask rows join to crop rows.

    A published analysis zarr is read through its activated subject-mask bundle;
    naming a different ``subject_run`` there is refused. A training zarr needs a
    complete ``subject_mask_runs/<run>`` (the named run, else the latest).
    """

    resolved = Path(path).expanduser().resolve()
    # Training drafts are mutable and need direct metadata; published analysis
    # zarrs are read through their consolidated generation.
    root_meta = json.loads((resolved / "zarr.json").read_text())
    editable = root_meta.get("attributes", {}).get("zarr_purpose") == "training"
    root = zarr.open_group(str(resolved), mode="r", use_consolidated=not editable)
    authority_digest = None
    bound = None
    if root.attrs.get("subject_mask_authority"):
        from fisheye.shared.zarr.subject_mask_bundle_coordinate_authority import (
            load_recording_subject_mask_coordinate_authority,
        )

        bound = load_recording_subject_mask_coordinate_authority(resolved)
        chosen = bound.raw_run_path.split("/")[-1]
        if subject_run is not None and chosen != subject_run:
            raise ValueError(
                "The requested subject run differs from the admitted mask bundle "
                f"({chosen})."
            )
        raw, crop = bound.raw_run, bound.crop_run
        crop_run = bound.crop_run_path.split("/")[-1]
        schema = bound.raw_manifest["payload"]["logical_schema"]
        labels = list(schema["components"]["labels"])
        encoding = schema.get("probability_encoding")
        threshold = schema.get("threshold", 0.5)
        authority_digest = bound.authority_digest
    else:
        parent = root.get("subject_mask_runs")
        if parent is None:
            raise ValueError(f"{resolved} has no subject_mask_runs.")
        chosen = (
            subject_run
            or parent.attrs.get("latest_complete")
            or parent.attrs.get("latest")
        )
        if not chosen or chosen not in parent:
            raise ValueError("An existing subject_run is required.")
        raw = parent[chosen]
        if not is_run_complete_in_parent(parent, raw, legacy_default=False):
            raise ValueError(f"subject_mask_runs/{chosen} is not complete.")
        from fisheye.tune.refined_subject_mask_review import (
            _load_source_subject_mask_run,
        )

        crop_run = _load_source_subject_mask_run(root, chosen).crop_run
        crop = root[f"crop_runs/{crop_run}"]
        labels = list(raw.attrs["mask_labels"])
        encoding = raw.attrs.get("probabilities_encoding")
        threshold = raw.attrs.get(
            "mask_probability_threshold", raw.attrs.get("probability_threshold", 0.5)
        )

    row_count = (
        int(raw["source_crop_row_ids"].shape[0])
        if "source_crop_row_ids" in raw
        else int(raw["masks_roi"].shape[0])
    )
    crop_rows = (
        np.asarray(raw["source_crop_row_ids"][:], dtype=np.int64)
        if "source_crop_row_ids" in raw
        else np.arange(row_count, dtype=np.int64)
    )
    crop_frames = np.asarray(crop["frame_indices"][:], dtype=np.int64)
    if (
        crop_rows.shape != (row_count,)
        or np.any(crop_rows < 0)
        or np.any(crop_rows >= len(crop_frames))
        or len(np.unique(crop_rows)) != row_count
    ):
        raise ValueError("Invalid mask-to-crop row identity.")
    # ``frames`` (and so ``frame_array`` and ``frame_identity_digest``) prefer
    # acquisition frames, as before. Each frame array the mask run carries is
    # compared with the crop's array of the same meaning: on a training store
    # the crop's ``frame_indices`` are store-local rows and its acquisition
    # frames are ``source_acquisition_frame_index``; on an analysis zarr the
    # crop's ``frame_indices`` are acquisition frames.
    frame_name = (
        "source_acquisition_frame_index"
        if "source_acquisition_frame_index" in raw
        else "frame_indices"
    )
    frames = np.asarray(raw[frame_name][:], dtype=np.int64)
    if "frame_indices" in raw and not np.array_equal(
        np.asarray(raw["frame_indices"][:], dtype=np.int64), crop_frames[crop_rows]
    ):
        raise ValueError("Mask and crop frame identities differ.")
    if "source_acquisition_frame_index" in raw:
        crop_acquisition = (
            np.asarray(crop["source_acquisition_frame_index"][:], dtype=np.int64)
            if "source_acquisition_frame_index" in crop
            else crop_frames
        )
        if len(crop_acquisition) != len(crop_frames) or not np.array_equal(
            frames, crop_acquisition[crop_rows]
        ):
            raise ValueError("Mask and crop frame identities differ.")
    if "instance_key" in raw and not np.array_equal(
        raw["instance_key"][:], _take(crop["instance_key"], crop_rows)
    ):
        raise ValueError("Mask and crop instance keys differ.")

    identity = {
        "path": str(resolved),
        "editable": bool(editable),
        "subject_run": str(chosen),
        "crop_run": str(crop_run),
        "recording_id": str(
            root.attrs.get("recording_id")
            or resolved.name.removesuffix("_analysis.zarr").removesuffix(
                "_training.zarr"
            )
        ),
        # The name labeling tasks use for this recording. A store built by the
        # training_store chain carries an opaque ``recording_id`` (a source
        # hash) next to the readable ``recording_name``; every other task on
        # such a store is filed under the name.
        "recording_name": str(
            root.attrs.get("recording_name")
            or root.attrs.get("recording_id")
            or resolved.name.removesuffix("_analysis.zarr").removesuffix(
                "_training.zarr"
            )
        ),
        "row_count": row_count,
        "frame_array": frame_name,
        "root_attrs_digest": canonical_json_sha256(dict(root.attrs)),
        "raw_attrs_digest": canonical_json_sha256(dict(raw.attrs)),
        "crop_attrs_digest": canonical_json_sha256(dict(crop.attrs)),
        "authority_digest": authority_digest,
        "frame_identity_digest": array_digest(frames),
        "crop_row_identity_digest": array_digest(crop_rows),
    }
    return MaskSelectionSource(
        path=resolved,
        root=root,
        raw=raw,
        crop=crop,
        crop_rows=crop_rows,
        frames=frames,
        labels=tuple(str(label) for label in labels),
        probability_encoding=encoding,
        threshold=float(threshold),
        editable=bool(editable),
        identity=identity,
        bound=bound,
    )
