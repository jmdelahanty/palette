"""Test helper: write a minimal VALID ``analysis/eye_geometry_runs`` run.

For tests only.  It writes, into a fresh Zarr archive under ``tmp_path``, the
smallest upstream it needs (a signed pixel crop run with instance keys, a raw
subject-mask run carrying a recorded pixel digest and its row arrays, and a
refined subject-mask run with a core ``run_manifest``, a scientific identity
that chains to the raw run, and row arrays), then an eye-geometry run through
the contract module's own writer mechanics.  The
upstream groups are stubs: only the attrs and arrays the eye-geometry contract
binds are present.  Nothing here measures pixels or masks; ellipse values are
synthetic.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import zarr

from fisheye.shared.eye_geometry_run_contract import (
    DECODE_BACKEND_CALLER_ARRAYS,
    EYE_GEOMETRY_COMPONENT_ORDER,
    UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST,
    build_coordinates_binding,
    build_eye_geometry_execution_record,
    build_eye_geometry_scientific_identity,
    build_pixel_provider_record,
    build_pixel_source_binding,
    build_refined_source_binding,
    build_row_identity_binding,
    create_eye_geometry_run_group,
    encode_eye_geometry_reasons,
    eye_geometry_run_path,
    seal_eye_geometry_run,
    stamp_eye_geometry_run_manifest,
    write_eye_geometry_row_identity,
)
from fisheye.shared.mask_geometry import DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1
from fisheye.shared.roi_pixel_contract import (
    ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
    SOURCE_PIXELS_ACQUISITION_CROP_VIDEO,
)
from fisheye.shared.subject_mask_attempt import build_subject_mask_scientific_identity
from fisheye.shared.subject_shape_coordinate_publication import project_subject_shape_ellipses
from fisheye.shared.zarr.crop_consumer import build_crop_run_reference
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
    SUBJECT_MASK_CORE_RUN_MANIFEST_SCHEMA_ID,
)

FIXTURE_RUN_NAME = "eye_geometry_2026-12-21_00-00-00"
FIXTURE_REFINED_RUN = "refined_fixture"
FIXTURE_RAW_RUN = "raw_fixture"
FIXTURE_OWNER_UUID = "0123456789abcdef0123456789abcdef"
FIXTURE_COMMIT = "f" * 40
FIXTURE_ROI_SHAPE = (8, 8)
FIXTURE_CROP_RUN = "crop_fixture"


@dataclass
class EyeGeometryRunFixture:
    path: Path
    root: Any
    run_name: str
    refined_run_name: str
    raw_run_path: str
    row_count: int
    pixels: np.ndarray
    arrays: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def run(self) -> Any:
        return self.root[eye_geometry_run_path(self.run_name)]


def restamp_record(node: Any, attr: str, record: Mapping[str, Any]) -> None:
    """Replace one record attr and its matching ``<attr>_sha256`` (for tamper tests)."""

    node.attrs.update({attr: dict(record), f"{attr}_sha256": canonical_json_sha256(record)})


def reseal_manifest(fixture: EyeGeometryRunFixture) -> str:
    return stamp_eye_geometry_run_manifest(fixture.run)


# The descriptor the pre-release writer (commit 88d4e6df and earlier) stored,
# written out literally so these tests do not depend on the contract's copy.
PRE_RELEASE_ELLIPSE_DESCRIPTOR = {
    "geometry_type": "ellipse_cxcy_wh_angle",
    "components": ["center_x", "center_y", "width", "height", "angle"],
    "units": ["px", "px", "px", "px", "deg"],
    "pixel_convention": "continuous",
    "profile_id": "source_camera_image_px.top_left_y_down.v1",
    "width_height_semantics": "full_axis_lengths_major_then_minor",
    "angle_semantics": "major_axis_degrees_0_to_180_y_down",
}


@contextmanager
def pre_release_descriptor_writer(monkeypatch: Any):
    """Inside the block the contract's writer behaves as the pre-release one.

    It stores ``PRE_RELEASE_ELLIPSE_DESCRIPTOR`` wherever the descriptor is
    written (scientific identity coordinates, component attrs, authority) and,
    like the pre-release code, has no pre-release refusal; eye angles v7
    admits such a run as the pre-release v7 did.  Leaving the block
    restores the current contract, which must refuse what was written.
    """

    from fisheye.analysis import eye_angle_analysis
    from fisheye.shared import eye_geometry_run_contract as contract

    with monkeypatch.context() as patch:
        # The contract and eye angles v7 (which imports the names) alike.
        for module in (contract, eye_angle_analysis):
            patch.setattr(module, "EYE_GEOMETRY_ELLIPSE_DESCRIPTOR", dict(PRE_RELEASE_ELLIPSE_DESCRIPTOR))
            patch.setattr(module, "EYE_GEOMETRY_PRE_RELEASE_ELLIPSE_DESCRIPTOR", {"never": "matches"})
        yield


def _synthetic_eye_rows(row_count: int, component: str) -> dict[str, np.ndarray]:
    """ROI-local ellipses, QC and reasons; a few rows fail with real reasons."""

    rows = np.arange(row_count, dtype=np.float32)
    side = 0.0 if component == "eye_left" else 10.0
    params = np.stack(
        [
            3.0 + side + 0.1 * rows,
            4.0 + 0.1 * rows,
            np.full(row_count, 6.0, np.float32),
            np.full(row_count, 3.0, np.float32),
            (15.0 * rows) % 180.0,
        ],
        axis=1,
    ).astype(np.float32)
    success = np.ones(row_count, dtype=bool)
    reasons: list[str | None] = [None] * row_count
    reference_level = np.full(row_count, 120.0, np.float32)
    weight_sum = np.full(row_count, 900.0, np.float32)
    positive = np.full(row_count, 30, np.int32)
    reference_count = np.full(row_count, 60, np.int32)
    failures = (
        {2: "empty_mask"} if component == "eye_left" else {1: "ellipse_insufficient_foreground_support"}
    )
    if row_count > 4 and component == "eye_left":
        failures[4] = "insufficient_weighted_support"
    for row, reason in failures.items():
        if row >= row_count:
            continue
        success[row] = False
        reasons[row] = reason
        params[row] = np.nan
        if reason == "insufficient_weighted_support":
            positive[row] = 5  # QC reached before the failure is kept
        else:
            reference_level[row] = np.nan
            weight_sum[row] = np.nan
            positive[row] = -1
            reference_count[row] = -1
    return {
        "ellipse_params": params,
        "ellipse_success": success,
        "failure_reason_bytes": encode_eye_geometry_reasons(reasons),
        "reference_level": reference_level,
        "weight_sum": weight_sum,
        "positive_weight_pixel_count": positive,
        "reference_pixel_count": reference_count,
    }


def write_fixture_pixel_crop(root: Any, instance_key: np.ndarray, *, crop_run: str = FIXTURE_CROP_RUN) -> dict[str, Any]:
    """A signed acquisition crop-video crop run whose rows are ``instance_key`` in order.

    Holds only what the contract's pixel trace reads (instance keys, the
    signed authority attrs); returns its crop run reference.
    """

    crop = root.require_group(f"crop_runs/{crop_run}")
    crop.attrs.update(
        {
            "source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO,
            "crop_signature": f"{crop_run}-signature",
            "crop_revision": 1,
        }
    )
    if "instance_key" not in crop:
        crop.create_array("instance_key", data=np.asarray(instance_key, dtype=np.uint64))
    return build_crop_run_reference(crop, run_id=crop_run)


def write_fixture_mask_rows(mask_run: Any, instance_key: np.ndarray) -> None:
    """Row arrays a raw mask run carries: its instance keys and pixel crop rows."""

    keys = np.asarray(instance_key, dtype=np.uint64)
    for name, values in (
        ("instance_key", keys),
        ("source_crop_row_ids", np.arange(keys.size, dtype=np.int64)),
    ):
        if name in mask_run:
            del mask_run[name]
        mask_run.create_array(name, data=values)


def _write_upstream(root: Any, *, row_count: int, pixels_sha256: str, record_pixel_digest: bool) -> dict[str, np.ndarray]:
    raw_path = f"subject_mask_runs/{FIXTURE_RAW_RUN}"
    raw = root.require_group(raw_path)
    raw_identity = build_subject_mask_scientific_identity(
        stage_kind="raw_subject_mask",
        model={"role": "fixture"},
        crop={"run_id": "crop_fixture"},
        pixels=(
            {"decoded_pixels_sha256": pixels_sha256, "decoded_dtype": "uint8"}
            if record_pixel_digest
            else {"decoded_dtype": "uint8"}
        ),
        row_identity={"row_count": row_count},
        inference_contract={"segmenter": "fixture"},
        schema_version=1,
    )
    raw.attrs["subject_mask_scientific_identity"] = raw_identity
    if record_pixel_digest:
        raw.attrs["source_roi_pixels_sha256"] = pixels_sha256

    rows = {
        "instance_key": (np.arange(row_count, dtype=np.uint64) + np.uint64(1000)),
        "source_crop_row_ids": np.arange(row_count, dtype=np.int64),
        "source_acquisition_frame_index": np.arange(row_count, dtype=np.int64) * 2 + 7,
        "frame_row_offsets": np.arange(row_count + 1, dtype=np.int64),
    }
    write_fixture_mask_rows(raw, rows["instance_key"])
    write_fixture_pixel_crop(root, rows["instance_key"])
    refined = root.require_group(f"refined_subject_masks_runs/{FIXTURE_REFINED_RUN}")
    for name, values in rows.items():
        refined.create_array(name, data=values, chunks=values.shape)
    payload = {
        "run_id": FIXTURE_REFINED_RUN,
        "arrays": {name: canonical_json_sha256(values.tolist()) for name, values in rows.items()},
    }
    refined.attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE] = {
        "schema_id": SUBJECT_MASK_CORE_RUN_MANIFEST_SCHEMA_ID,
        "schema_version": 5,
        "payload": payload,
        "payload_digest": canonical_json_sha256(payload),
    }
    refined.attrs["subject_mask_scientific_identity"] = build_subject_mask_scientific_identity(
        stage_kind="refined_subject_mask",
        model={"role": "deterministic_refinement_policy"},
        crop={"run_id": "crop_fixture"},
        pixels={
            "semantic_input": "raw_subject_mask_surface",
            "source_input_binding": {
                "run_path": raw_path,
                "scientific_identity_digest": raw_identity["digest"],
            },
        },
        row_identity={"row_count": row_count},
        inference_contract={"method": "fixture"},
        schema_version=1,
    )
    return rows


def write_eye_geometry_run_fixture(
    path: Path,
    *,
    row_count: int = 6,
    record_pixel_digest: bool = True,
    seed: int = 0,
    pixel_provider: Mapping[str, Any] | None = None,
) -> EyeGeometryRunFixture:
    """Write a complete, valid, selector-ineligible eye-geometry run at ``path``.

    ``record_pixel_digest=False`` models masks that predate the pixel digest:
    the run is valid but ``pixels_verified`` is False with reason
    ``mask_run_records_no_pixel_digest``.  The pixels are caller arrays, so
    the run records a custom provider passed as a Python callable unless
    ``pixel_provider`` says otherwise.
    """

    root = zarr.open_group(str(path), mode="w")
    pixels = np.random.default_rng(seed).integers(
        0, 256, size=(row_count, *FIXTURE_ROI_SHAPE), dtype=np.uint8
    )
    pixels_sha256 = hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()
    rows = _write_upstream(
        root, row_count=row_count, pixels_sha256=pixels_sha256, record_pixel_digest=record_pixel_digest
    )
    recipe = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1
    run = create_eye_geometry_run_group(
        root,
        FIXTURE_RUN_NAME,
        row_count=row_count,
        owner_uuid=FIXTURE_OWNER_UUID,
        refined_run_name=FIXTURE_REFINED_RUN,
        recipe=recipe,
    )
    write_eye_geometry_row_identity(
        run,
        instance_key=rows["instance_key"],
        source_crop_row_ids=rows["source_crop_row_ids"],
        source_acquisition_frame_index=rows["source_acquisition_frame_index"],
    )
    offsets = np.stack(
        [100.0 + np.arange(row_count), 200.0 + 2.0 * np.arange(row_count)], axis=1
    ).astype(np.float64)
    written: dict[str, np.ndarray] = {}
    for component in EYE_GEOMETRY_COMPONENT_ORDER:
        values = _synthetic_eye_rows(row_count, component)
        values["ellipse_params"] = project_subject_shape_ellipses(
            values["ellipse_params"], offsets, values["ellipse_success"]
        )
        for name, array in values.items():
            run[f"components/{component}/{name}"][...] = array
            written[f"components/{component}/{name}"] = array
    pixel_source = build_pixel_source_binding(
        pixel_contract_name=ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
        crop_run_reference=build_crop_run_reference(
            root[f"crop_runs/{FIXTURE_CROP_RUN}"], run_id=FIXTURE_CROP_RUN
        ),
        decode_backend=DECODE_BACKEND_CALLER_ARRAYS,
        comparisons=[
            {
                "row_start": 0,
                "row_stop": row_count,
                "mask_run_path": f"subject_mask_runs/{FIXTURE_RAW_RUN}",
                "mask_run_recorded_pixels_sha256": pixels_sha256 if record_pixel_digest else None,
                "consumed_pixels_sha256": pixels_sha256,
            }
        ],
        unverified_reason=None if record_pixel_digest else UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST,
    )
    identity = build_eye_geometry_scientific_identity(
        recipe=recipe,
        refined_source=build_refined_source_binding(root, FIXTURE_REFINED_RUN),
        pixel_source=pixel_source,
        row_identity=build_row_identity_binding(run, root),
        coordinates=build_coordinates_binding(offsets),
        pixel_provider=(
            build_pixel_provider_record("custom", "python_callable_not_named")
            if pixel_provider is None
            else pixel_provider
        ),
    )
    seal_eye_geometry_run(
        root,
        FIXTURE_RUN_NAME,
        scientific_identity=identity,
        execution=build_eye_geometry_execution_record(
            producing_commit=FIXTURE_COMMIT, producing_commit_dirty=False, fisheye_version=None
        ),
        run_provenance={
            "git_sha": FIXTURE_COMMIT,
            "config_hash": "b" * 64,
            "params": {"recipe_id": recipe.recipe_id},
            "input_run_ids": {"refined_subject_masks_runs": FIXTURE_REFINED_RUN},
            "command": "eye-geometry-run-fixture",
            "fisheye_version": None,
        },
    )
    return EyeGeometryRunFixture(
        path=Path(path),
        root=root,
        run_name=FIXTURE_RUN_NAME,
        refined_run_name=FIXTURE_REFINED_RUN,
        raw_run_path=f"subject_mask_runs/{FIXTURE_RAW_RUN}",
        row_count=row_count,
        pixels=pixels,
        arrays={**{k: v for k, v in rows.items() if k != "frame_row_offsets"}, **written},
    )
