"""Exact logical arrays and byte-planned storage for merged keypoint training.

``SCHEMA_VERSION`` history:

- 3: the immutable merged export (leakage-grouped splits, frame mapping v3).
- 4 (2026-12-24): adds ``keypoints_runs/<run>/keypoint_visibility`` (uint8
  (N, K); 2 = placed, 0 = no position). A point a person marked not visible
  is NaN in ``keypoints_roi``; the points of a box-only row stay 0, as
  before. No other array changes dtype, shape, layout or bytes;
  ``keypoints_roi`` and ``bbox_norm_coords`` differ from version 3 only on
  rows with a point marked not visible, which version 3 refused to export. A
  version 3 export has no such array and reads as "every point of a full row
  placed" (``fisheye.shared.zarr.merged_keypoint_visibility``).

The legacy record (``palette.legacy_merged_keypoint_training_storage``, the
non-immutable ``--merge`` layout) went from 1 to 2 with the same array.

A reader must not guess at a set written under a version newer than the
newest it knows: :func:`newer_storage_version_problem` says so, and the
trainer's loader and the merged-export validator refuse such a set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Any, Mapping

import zarr

from fisheye.shared.zarr.array_contracts import (
    BOOL,
    FLOAT32,
    INT8,
    INT32,
    INT64,
    UINT8,
    ArrayContract,
    DTypeContract,
)
from fisheye.shared.zarr.array_factory import (
    create_array_from_plan,
    validate_array_metadata_declaration_from_plan,
)
from fisheye.shared.zarr.storage_intent import AccessPattern, StoragePlan, WriteMode
from fisheye.shared.zarr.storage_planner import plan_storage
from fisheye.shared.zarr.storage_profiles import (
    TRAINING_RANDOM_ROW_IMMUTABLE_V1,
    StorageProfile,
)

SCHEMA_ID = "palette.merged_keypoint_training"
SCHEMA_VERSION = 4
LEGACY_SCHEMA_ID = "palette.legacy_merged_keypoint_training_storage"
LEGACY_SCHEMA_VERSION = 2
# The newest version of each ``training_export.storage`` record this code
# reads. A set that declares a newer one is refused, not read on a guess.
NEWEST_KNOWN_STORAGE_VERSIONS: Mapping[str, int] = {
    SCHEMA_ID: SCHEMA_VERSION,
    LEGACY_SCHEMA_ID: LEGACY_SCHEMA_VERSION,
}
# The version of each record from which a set carries ``keypoint_visibility``.
FIRST_STORAGE_VERSION_WITH_KEYPOINT_VISIBILITY: Mapping[str, int] = {
    SCHEMA_ID: 4,
    LEGACY_SCHEMA_ID: 2,
}


def declared_storage_version(storage_declaration: Any) -> tuple[str, int] | None:
    """``(schema_id, schema_version)`` of a ``training_export.storage`` record this code knows, else None.

    None for a set with no storage record, a record of another schema, or a
    version that is not a number: those are read as they always were.
    """

    if not isinstance(storage_declaration, Mapping):
        return None
    schema_id = storage_declaration.get("schema_id")
    if schema_id not in NEWEST_KNOWN_STORAGE_VERSIONS:
        return None
    try:
        version = int(storage_declaration.get("schema_version"))
    except (TypeError, ValueError):
        return None
    return str(schema_id), version


def newer_storage_version_problem(storage_declaration: Any) -> str | None:
    """Why a merged keypoint set cannot be read by this code for its storage version; None when it can."""

    declared = declared_storage_version(storage_declaration)
    if declared is None:
        return None
    schema_id, version = declared
    newest = int(NEWEST_KNOWN_STORAGE_VERSIONS[schema_id])
    if version <= newest:
        return None
    return (
        f"this merged keypoint set declares storage {schema_id} version {version}; "
        f"the newest version this code reads is {newest}. Update the trainer "
        "checkout (Palette) to one that reads that version before using the set."
    )


@dataclass(frozen=True)
class PlannedTrainingArray:
    path: str
    contract: ArrayContract
    plan: StoragePlan
    fill_value: Any

    def as_manifest(self) -> dict[str, object]:
        return {
            "path": self.path,
            "logical_contract": self.contract.as_manifest(),
            "storage_plan": self.plan.as_dict(),
            "fill_value": self.fill_value,
        }


def _contract(
    path: str,
    *,
    dtype: DTypeContract,
    shape_template: tuple[str | int, ...],
    axis_names: tuple[str, ...],
    description: str,
    coordinate_space: str | None = None,
) -> ArrayContract:
    return ArrayContract(
        schema_id=f"{SCHEMA_ID}.{path.replace('/', '.')}",
        schema_version=SCHEMA_VERSION,
        dtype=dtype,
        shape_template=shape_template,
        axis_names=axis_names,
        description=description,
        coordinate_space=coordinate_space,
    )


def plan_merged_keypoint_training_arrays(
    *,
    run_name: str,
    n_samples: int,
    roi_shape: tuple[int, ...],
    keypoint_shape: tuple[int, int],
    n_sources: int,
    split_counts: Mapping[str, int],
    profile: StorageProfile = TRAINING_RANDOM_ROW_IMMUTABLE_V1,
) -> dict[str, PlannedTrainingArray]:
    if len(roi_shape) not in {2, 3}:
        raise ValueError(f"roi_shape must have rank 2 or 3, got {roi_shape!r}.")
    if len(keypoint_shape) != 2 or int(keypoint_shape[1]) != 2:
        raise ValueError(f"keypoint_shape must be (K,2), got {keypoint_shape!r}.")
    dimensions = {
        "N": int(n_samples),
        "K": int(keypoint_shape[0]),
        "S": int(n_sources),
        "N_train": int(split_counts.get("train", 0)),
        "N_val": int(split_counts.get("val", 0)),
        "N_test": int(split_counts.get("test", 0)),
    }
    if any(value < 0 for value in dimensions.values()):
        raise ValueError("Merged keypoint training dimensions cannot be negative.")

    roi_axes = ("sample", "roi_y", "roi_x") + (
        ("channel",) if len(roi_shape) == 3 else ()
    )
    roi_template: tuple[str | int, ...] = ("N", *roi_shape)
    specs: list[tuple[str, ArrayContract, tuple[int, ...], AccessPattern, Any]] = [
        (
            f"crop_runs/{run_name}/roi_images",
            _contract(
                "crop_runs.roi_images",
                dtype=UINT8,
                shape_template=roi_template,
                axis_names=roi_axes,
                description="Zero-padded, never-resized keypoint training pixels.",
                coordinate_space="training_roi_pixels",
            ),
            (n_samples, *roi_shape),
            AccessPattern.PER_ROW,
            0,
        ),
        (
            f"crop_runs/{run_name}/bbox_norm_coords",
            _contract(
                "crop_runs.bbox_norm_coords",
                dtype=FLOAT32,
                shape_template=("N", 4),
                axis_names=("sample", "xywh"),
                description="Pose-training bounding boxes on the output ROI canvas.",
                coordinate_space="training_roi_normalized",
            ),
            (n_samples, 4),
            AccessPattern.WINDOWED,
            0.0,
        ),
        (
            f"crop_runs/{run_name}/crop_bbox_norm_coords",
            _contract(
                "crop_runs.crop_bbox_norm_coords",
                dtype=FLOAT32,
                shape_template=("N", 4),
                axis_names=("sample", "xywh"),
                description="Source crop-stage bounding-box provenance.",
            ),
            (n_samples, 4),
            AccessPattern.WINDOWED,
            0.0,
        ),
        (
            f"crop_runs/{run_name}/frame_indices",
            _contract(
                "crop_runs.frame_indices",
                dtype=INT64,
                shape_template=("N",),
                axis_names=("sample",),
                description="Dense merged sample indices.",
            ),
            (n_samples,),
            AccessPattern.WINDOWED,
            0,
        ),
        (
            f"crop_runs/{run_name}/detection_source",
            _contract(
                "crop_runs.detection_source",
                dtype=INT8,
                shape_template=("N",),
                axis_names=("sample",),
                description="Detection-source code retained from crop lineage.",
            ),
            (n_samples,),
            AccessPattern.WINDOWED,
            0,
        ),
        (
            f"keypoints_runs/{run_name}/keypoints_roi",
            _contract(
                "keypoints_runs.keypoints_roi",
                dtype=FLOAT32,
                shape_template=("N", "K", 2),
                axis_names=("sample", "keypoint", "xy"),
                description="Reviewed keypoints translated onto the output ROI canvas.",
                coordinate_space="training_roi_pixels",
            ),
            (n_samples, *keypoint_shape),
            AccessPattern.WINDOWED,
            0.0,
        ),
        (
            f"keypoints_runs/{run_name}/detection_success",
            _contract(
                "keypoints_runs.detection_success",
                dtype=BOOL,
                shape_template=("N",),
                axis_names=("sample",),
                description="Whether the row has usable full keypoint supervision.",
            ),
            (n_samples,),
            AccessPattern.WINDOWED,
            False,
        ),
        (
            f"keypoints_runs/{run_name}/keypoint_box_only",
            _contract(
                "keypoints_runs.keypoint_box_only",
                dtype=BOOL,
                shape_template=("N",),
                axis_names=("sample",),
                description="Whether the row contributes box-only supervision.",
            ),
            (n_samples,),
            AccessPattern.WINDOWED,
            False,
        ),
        (
            f"keypoints_runs/{run_name}/keypoint_visibility",
            _contract(
                "keypoints_runs.keypoint_visibility",
                dtype=UINT8,
                shape_template=("N", "K"),
                axis_names=("sample", "keypoint"),
                description=(
                    "Per point: 2 placed, 0 no position (NaN coordinates for a point "
                    "marked not visible, 0 on a box-only row)."
                ),
            ),
            (n_samples, int(keypoint_shape[0])),
            AccessPattern.WINDOWED,
            0,
        ),
    ]
    for name, dtype, description in (
        ("source_dataset_idx", INT32, "Source-dataset ordinal per merged row."),
        (
            "source_sample_row_index",
            INT64,
            "Frame index in the source training archive's local frame domain.",
        ),
        (
            "source_acquisition_frame_index",
            INT64,
            "Frame index in the original acquisition-camera domain.",
        ),
        ("source_roi_idx", INT64, "Source ROI row per merged row."),
        (
            "source_refined_row_ids",
            INT64,
            "Stable refined-row identity per merged row.",
        ),
        (
            "source_detect_row_index",
            INT32,
            "Source detection-row lineage per merged row.",
        ),
    ):
        specs.append(
            (
                f"source_index/{name}",
                _contract(
                    f"source_index.{name}",
                    dtype=dtype,
                    shape_template=("N",),
                    axis_names=("sample",),
                    description=description,
                ),
                (n_samples,),
                AccessPattern.WINDOWED,
                -1 if name == "source_detect_row_index" else 0,
            )
        )
    for split_name, dimension_name in (
        ("train_indices", "N_train"),
        ("val_indices", "N_val"),
        ("test_indices", "N_test"),
    ):
        specs.append(
            (
                f"splits/{split_name}",
                _contract(
                    f"splits.{split_name}",
                    dtype=INT64,
                    shape_template=(dimension_name,),
                    axis_names=("split_row",),
                    description=f"Fixed merged-row indices for {split_name.removesuffix('_indices')}.",
                ),
                (dimensions[dimension_name],),
                AccessPattern.EAGER,
                0,
            )
        )

    planned: dict[str, PlannedTrainingArray] = {}
    for path, contract, shape, access, fill_value in specs:
        plan = plan_storage(
            contract.storage_intent(
                shape=shape,
                access=access,
                write_mode=WriteMode.IMMUTABLE,
                dimensions=dimensions,
                name=path,
            ),
            profile,
        )
        planned[path] = PlannedTrainingArray(
            path=path,
            contract=contract,
            plan=plan,
            fill_value=fill_value,
        )
    return planned


def create_planned_training_array(
    group: zarr.Group,
    *,
    name: str,
    planned: PlannedTrainingArray,
) -> zarr.Array:
    return create_array_from_plan(
        group,
        name=name,
        contract=planned.contract,
        plan=planned.plan,
        fill_value=planned.fill_value,
    )


def validate_merged_keypoint_training_storage(
    archive: str | Path,
    *,
    plans: Mapping[str, PlannedTrainingArray],
) -> tuple[str, ...]:
    root = Path(archive).expanduser().resolve()
    errors: list[str] = []
    for path, planned in plans.items():
        metadata_path = root.joinpath(*path.split("/"), "zarr.json")
        if not metadata_path.is_file():
            errors.append(f"{path}: direct zarr.json is missing")
            continue
        try:
            declaration = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{path}: cannot read direct metadata: {exc}")
            continue
        for error in validate_array_metadata_declaration_from_plan(
            declaration,
            contract=planned.contract,
            plan=planned.plan,
            fill_value=planned.fill_value,
        ):
            errors.append(f"{path}: {error}")
    return tuple(errors)


def storage_plan_manifest(
    plans: Mapping[str, PlannedTrainingArray],
) -> dict[str, object]:
    profile_ids = {planned.plan.profile_id for planned in plans.values()}
    if len(profile_ids) != 1:
        raise ValueError("Merged keypoint training arrays must use one storage profile")
    return {
        "schema_id": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "profile_id": next(iter(profile_ids)),
        "arrays": {path: plans[path].as_manifest() for path in sorted(plans)},
        "variable_width_metadata_arrays": [
            "source_index/source_dataset_id",
            "source_index/source_zarr_path",
            "source_index/source_roi_transform_json",
            "source_index/source_frame_mapping_json",
            "source_index/leakage_group_id",
            "source_index/leakage_group_source",
        ],
    }


__all__ = [
    "FIRST_STORAGE_VERSION_WITH_KEYPOINT_VISIBILITY",
    "LEGACY_SCHEMA_ID",
    "LEGACY_SCHEMA_VERSION",
    "NEWEST_KNOWN_STORAGE_VERSIONS",
    "SCHEMA_ID",
    "SCHEMA_VERSION",
    "declared_storage_version",
    "newer_storage_version_problem",
    "PlannedTrainingArray",
    "create_planned_training_array",
    "plan_merged_keypoint_training_arrays",
    "storage_plan_manifest",
    "validate_merged_keypoint_training_storage",
]
