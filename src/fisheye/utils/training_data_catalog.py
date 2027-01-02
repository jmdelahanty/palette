"""Read-only catalogue of Palette training data, models and per-recording predictions.

Writes plain CSV tables plus ``catalog.json`` into ``--out-dir`` so that people
without a Palette environment (collaborators on campus) can find training sets,
skeletons, models and model outputs, then read the Zarrs with nothing but
``zarr`` and ``numpy`` (see ``docs/examples/palette_zarr_reader.py``).

Read-only contract:

* the registry is opened with ``sqlite3`` and a ``mode=ro`` URI, never through
  ``Registry()`` (which applies migrations on open);
* Zarr stores are only listed through their ``zarr.json`` files, or opened with
  ``mode="r"``; nothing under the store roots is written;
* the only files written are the tables under ``--out-dir``.

Which run a consumer should read is decided by Palette's own resolvers, not by
this module: ``resolve_detection_read_source`` for detections and
``discover_stage_availability`` for refined keypoints and refined subject masks
(which honour the root ``keypoint_bundle_authority`` / ``subject_mask_authority``
envelopes). Per-recording stores are opened unconsolidated because analysis
archives are mutable; the chosen metadata mode is recorded in ``catalog.json``.

Whether a mask-derived keypoint version is still current with its masks is
likewise Palette's own answer (``check_mask_derivation``, the check training
export applies). Nothing in a store marks a row whose mask was corrected
later, so a reader without Palette can only learn it from ``runs.csv``; the
answer holds for the day the catalogue was built.

The same goes for mask runs made from a promptable-model seed (SAM 3): an
approved component covers rows the model left empty and nobody drew, so a row
is a label only where Palette's seed-validity rule says so
(``training_row_validity``). ``runs.csv`` records whether each mask run is
from a seed, how many rows per component are labels, and a refusal when a
seed-derived run lost its validity.

Usage::

    scripts/py -m fisheye.utils.training_data_catalog --out-dir DIR [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import os
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from fisheye.shared.keypoint_motion_authority import (
    KeypointMotionAuthorityError,
    keypoint_source_crop_run_from_attributes,
)
from fisheye.shared.orange_crop_compression import crop_run_source_compression

# v2 (2026-12-23) adds the MASK_DERIVATION_COLUMNS to runs.csv; v3 (same day)
# adds the MASK_SEED_COLUMNS; v4 (2026-12-24) adds the CROP_COMPRESSION_COLUMNS.
# v5 (2026-12-25) adds no column: stored_point_convention, until then filled
# only for mask-derived keypoint versions, is also filled for
# analysis/subject_shape_runs rows (see subject_shape_point_convention), so a
# blank cell on such a row means something different from v4. Nothing else
# changed.
CATALOG_SCHEMA = "palette.training_data_catalog.v5"
MASK_RUN_FAMILIES = ("subject_mask_runs", "refined_subject_masks_runs")
DEFAULT_REGISTRY = Path("/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite")
DEFAULT_RECORDINGS_ROOT = Path("/groups/johnson/johnsonlab/jeremy/recordings")
DEFAULT_TRAINING_ROOTS = (
    Path("/groups/johnson/johnsonlab/jeremy/training/datasets"),
    Path("/groups/johnson/johnsonlab/jeremy/recordings/.palette_benchmarks/training"),
)

# family -> candidate relative array paths whose first axis is the row count.
FAMILY_PRIMARY_ARRAYS: Mapping[str, tuple[str, ...]] = {
    "detect_runs": ("bbox_img_xyxy", "bbox_norm_coords"),
    "refined_detect_runs": (
        "instances/bbox_img_xyxy",
        "instances/bbox_norm_coords",
        "bbox_img_xyxy",
        "bbox_norm_coords",
        "manual/bbox_norm_coords",
        "refined/bbox_norm_coords",
    ),
    "crop_runs": ("roi_coordinates_full", "bbox_img_xyxy", "bbox_norm_coords", "roi_images"),
    "keypoints_runs": ("keypoints_roi", "keypoints_img"),
    "refined_keypoints_runs": ("keypoints_roi", "keypoints_img"),
    "subject_mask_runs": ("masks_roi", "mask_probs_roi"),
    "refined_subject_masks_runs": ("masks_roi", "mask_bitpacked/masks_packed"),
    "eye_masks_runs": ("masks_roi", "mask_probs_roi"),
    "refined_eye_masks_runs": ("masks_roi", "mask_bitpacked/masks_packed"),
    # Mask-derived midline splines, body frame and component geometry.
    "analysis/subject_shape_runs": (
        "components/subject_body/bspline_sample_xy",
        "components/subject_body/centerline_xy",
    ),
}
# Set folders that are not training data yet. Name the reason; remove the entry
# when the set is built and registered.
EXCLUDED_SET_DIRS: Mapping[str, str] = {
    "detect_omnifin0_palm3_lanes_v001": "palm-3 labels await Jeremy's review; set unbuilt and unregistered",
}
LEGACY_FAMILIES = frozenset({"eye_masks_runs", "refined_eye_masks_runs"})
ZARR_KIND_SUFFIXES = (
    ("_merged.zarr", "merged_training_set"),
    ("_recovered_training.zarr", "recovered_training"),
    ("_clipped_training.zarr", "clipped_training"),
    ("_training.zarr", "training"),
    ("_analysis.zarr", "analysis"),
)
TRAIT_COLUMNS = (
    "pigmentation_phenotype",
    "pigment_pattern_status",
    "melanophore_status",
    "iridophore_status",
    "xanthophore_status",
    "optical_transparency",
)


# --------------------------------------------------------------------------- io


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _attrs(group_dir: Path) -> dict[str, Any]:
    meta = _read_json(group_dir / "zarr.json") or {}
    attrs = meta.get("attributes")
    return attrs if isinstance(attrs, dict) else {}


def _array_shape(array_dir: Path) -> list[int] | None:
    meta = _read_json(array_dir / "zarr.json")
    if not meta or meta.get("node_type") != "array":
        return None
    shape = meta.get("shape")
    return [int(v) for v in shape] if isinstance(shape, list) else None


def _child_groups(group_dir: Path) -> list[str]:
    try:
        names = sorted(os.listdir(group_dir))
    except OSError:
        return []
    out = []
    for name in names:
        meta = _read_json(group_dir / name / "zarr.json")
        if meta and meta.get("node_type") == "group":
            out.append(name)
    return out


def zarr_kind(path: Path) -> str:
    name = path.name
    for suffix, kind in ZARR_KIND_SUFFIXES:
        if name.endswith(suffix):
            return kind
    return "other"


def _jsonish(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return json.dumps(value, sort_keys=True, default=str)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _jsonish(row.get(key)) for key in columns})
    tmp.replace(path)


# ----------------------------------------------------------------- discovery


def discover_recording_zarrs(recordings_root: Path) -> list[Path]:
    """Per-recording Zarr roots: ``<rec>/zarr/*.zarr`` and one level deeper."""

    found: set[Path] = set()
    for pattern in ("*/zarr/*.zarr", "*/zarr/*/*.zarr"):
        for path in recordings_root.glob(pattern):
            if (path / "zarr.json").is_file():
                found.add(path)
    return sorted(found)


def discover_merged_training_zarrs(training_roots: Iterable[Path]) -> list[Path]:
    found: set[Path] = set()
    for root in training_roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.zarr"):
            if any(part in EXCLUDED_SET_DIRS for part in path.relative_to(root).parts):
                continue
            if (path / "zarr.json").is_file() and _attrs(path).get("zarr_purpose") == "training":
                if "training_export" in _attrs(path):
                    found.add(path)
    return sorted(found)


def _keypoint_skeleton(attrs: Mapping[str, Any]) -> tuple[str | None, list[str] | None]:
    schema = attrs.get("pose_schema")
    schema = schema if isinstance(schema, Mapping) else {}
    # Modern (v2 storage) runs bind the skeleton under source_bindings.skeleton.
    bindings = attrs.get("source_bindings")
    bound = bindings.get("skeleton") if isinstance(bindings, Mapping) else None
    bound = bound if isinstance(bound, Mapping) else {}
    semantics = bound.get("semantics") if isinstance(bound.get("semantics"), Mapping) else {}
    skeleton_id = (
        attrs.get("skeleton_id") or schema.get("skeleton_id") or bound.get("skeleton_id") or semantics.get("skeleton_id")
    )
    labels = attrs.get("keypoint_labels") or schema.get("keypoint_labels") or semantics.get("keypoint_labels")
    if skeleton_id is None and schema.get("name"):
        skeleton_id = f"pose_schema:{schema['name']}"
    return (str(skeleton_id) if skeleton_id else None, list(labels) if labels else None)


def _root_authority_members(root_attrs: Mapping[str, Any]) -> set[str]:
    members: set[str] = set()
    for key in ("keypoint_bundle_authority", "subject_mask_authority"):
        envelope = root_attrs.get(key)
        if not isinstance(envelope, Mapping):
            continue
        raw_members = envelope.get("members")
        values: Iterable[Any]
        if isinstance(raw_members, Mapping):
            values = raw_members.values()
        elif isinstance(raw_members, list):
            values = raw_members
        else:
            values = ()
        for member in values:
            if isinstance(member, Mapping) and member.get("run_path"):
                members.add(str(member["run_path"]).strip("/"))
            elif isinstance(member, str):
                members.add(member.strip("/"))
    return members


def _source_run(family: str, attrs: Mapping[str, Any]) -> str | None:
    """The run this one was derived from, for the families where it is bound:
    mask-fitted shapes name their refined mask run; keypoint runs name their
    crop run through the shared keypoint lineage accessor."""

    if family == "analysis/subject_shape_runs":
        return attrs.get("source_refined_subject_masks_run")
    if "keypoints" in family:
        try:
            return keypoint_source_crop_run_from_attributes(attrs)
        except KeypointMotionAuthorityError:
            return None
    return None


# Which ruler a subject-shape run's stored points are on, by its method. Both
# are labelled ``continuous`` in the store; only the bundle v13 successor holds
# what that label means. Mirrors the profile constants in
# ``fisheye.shared.subject_shape_coordinate_publication`` (a test keeps the two
# in step); spelled out here because this module reads attrs from ``zarr.json``
# without importing the analysis stack.
SUBJECT_SHAPE_METHOD_POINT_CONVENTION = {
    "subject_shape_from_refined_masks_v11": "raster_index",
    "subject_shape_from_recording_mask_bundle_v12": "raster_index",
    "subject_shape_from_recording_mask_bundle_v13": "continuous_pixel_edge",
}


# The run attr a bundle v13 run records (``SUBJECT_SHAPE_STORED_POINT_CONVENTION_ATTR``
# in the publication module; the same test keeps the name in step).
SUBJECT_SHAPE_STORED_POINT_CONVENTION_ATTR = "stored_point_convention"


def subject_shape_point_convention(attrs: Mapping[str, Any]) -> str | None:
    """``raster_index`` or ``continuous_pixel_edge`` for a known method, else None.

    Nothing is inferred from stored point values or from an older method name.
    A bundle v13 run also records the ruler in its own attrs. The catalogue
    scans every run in a store, including ones no validator admitted, so the
    method's ruler is stated only when the run's own record does not contradict
    it. Otherwise the cell is ``error: ...`` and names both; the run is never
    repaired:

    - the run records a ruler that differs from its method's;
    - the method's ruler is ``continuous_pixel_edge`` and the run records none
      (every maintained edge-ruler run records it);
    - the run records a ruler and its method is not in the table.
    """

    method = attrs.get("method")
    by_method = SUBJECT_SHAPE_METHOD_POINT_CONVENTION.get(str(method))
    recorded = attrs.get(SUBJECT_SHAPE_STORED_POINT_CONVENTION_ATTR)
    if recorded is None:
        if by_method == "continuous_pixel_edge":
            return (
                f"error: method {method!r} stores {by_method} points, but the run records no "
                f"{SUBJECT_SHAPE_STORED_POINT_CONVENTION_ATTR}"
            )[:300]
        return by_method
    if by_method is None:
        return (
            f"error: the run records {SUBJECT_SHAPE_STORED_POINT_CONVENTION_ATTR}={recorded!r}, "
            f"but method {method!r} is not one this catalogue knows the ruler of"
        )[:300]
    if recorded != by_method:
        return (
            f"error: the run records {SUBJECT_SHAPE_STORED_POINT_CONVENTION_ATTR}={recorded!r}, "
            f"but method {method!r} stores {by_method} points"
        )[:300]
    return by_method


class _AttrsOnly:
    """A run's attrs as read from its ``zarr.json``, for readers that take a group."""

    def __init__(self, attrs: Mapping[str, Any]):
        self.attrs = attrs


def crop_compression_columns(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """What a crop run records about the compression of the crop video its pixels came from.

    Lossless and constant-QP crops share one pixel-format name, so the name
    alone does not say whether the pixels were compressed. The answer is
    ``fisheye.shared.orange_crop_compression.crop_run_source_compression``'s
    (the one reader every consumer uses; it reads the run's attrs only):
    ``recorded`` with kind ``lossless`` or ``constant_qp`` and the QP,
    ``not_recorded`` (kind ``unknown``) when the run says nothing, or
    ``not_admitted`` when what it records is not an admitted rule. Nothing is
    inferred from dates, file names or videos.
    """

    try:
        read = crop_run_source_compression(_AttrsOnly(attrs))
    except Exception as exc:  # the run's two records disagree; recorded, never repaired
        return {
            "declared_roi_pixel_contract_name": attrs.get("roi_pixel_contract_name"),
            "crop_source_compression_status": "error",
            "crop_source_compression_reason": f"{type(exc).__name__}: {exc}"[:300],
        }
    return {
        # The name the run itself declares; lossless and constant-QP runs can share it.
        "declared_roi_pixel_contract_name": attrs.get("roi_pixel_contract_name"),
        "crop_source_compression_status": read["status"],
        "crop_source_compression_kind": read["kind"],
        "crop_source_compression_qp": read["qp"],
        "crop_source_compression_rule": read["rule"],
        "crop_source_compression_reason": read["refusal"],
    }


def scan_runs(zarr_path: Path) -> list[dict[str, Any]]:
    """One row per run in every prediction/label family of one Zarr root."""

    root_attrs = _attrs(zarr_path)
    authority_members = _root_authority_members(root_attrs)
    rows: list[dict[str, Any]] = []
    for family, candidates in FAMILY_PRIMARY_ARRAYS.items():
        family_dir = zarr_path / family
        if not (family_dir / "zarr.json").is_file():
            continue
        parent = _attrs(family_dir)
        for run in _child_groups(family_dir):
            run_dir = family_dir / run
            attrs = _attrs(run_dir)
            primary, shape = None, None
            for rel in candidates:
                shape = _array_shape(run_dir / rel)
                if shape is not None:
                    primary = rel
                    break
            skeleton_id, labels = (None, None)
            if "keypoints" in family:
                skeleton_id, labels = _keypoint_skeleton(attrs)
            run_path = f"{family}/{run}"
            review = attrs.get("review_status") or attrs.get("keypoint_review_status")
            components = attrs.get("component_review_statuses")
            rows.append(
                {
                    "family": family,
                    "run": run,
                    "run_path": run_path,
                    "legacy_family": family in LEGACY_FAMILIES,
                    "primary_array": primary,
                    "n_rows": shape[0] if shape else None,
                    "array_shape": shape,
                    "completion_status": attrs.get("palette_run_completion_status"),
                    "stage_selector_eligible": attrs.get("stage_selector_eligible"),
                    "is_latest": parent.get("latest") == run,
                    "is_latest_complete": parent.get("latest_complete") == run,
                    "is_authoritative_run": parent.get("authoritative_run") == run,
                    "in_root_authority_bundle": run_path in authority_members,
                    "skeleton_id": skeleton_id,
                    "n_keypoints": (
                        len(labels)
                        if labels
                        else (shape[1] if shape and "keypoints" in family and len(shape) >= 3 else None)
                    ),
                    "keypoint_labels": labels,
                    "mask_labels": attrs.get("mask_labels"),
                    "label_schema_id": attrs.get("label_schema_id"),
                    "run_schema_id": attrs.get("schema_id"),
                    # Mask review is per component per run, not per row.
                    "component_review_states": (
                        {
                            str(name): (status.get("state") if isinstance(status, Mapping) else None)
                            for name, status in components.items()
                        }
                        if family in MASK_RUN_FAMILIES and isinstance(components, Mapping)
                        else None
                    ),
                    "artifact_mutability": attrs.get("artifact_mutability"),
                    "review_status": review,
                    "review_state": review.get("state") if isinstance(review, Mapping) else None,
                    "review_reviewer": review.get("reviewer") if isinstance(review, Mapping) else None,
                    "edit_revision": attrs.get("edit_revision"),
                    "method": attrs.get("method"),
                    "source_run": _source_run(family, attrs),
                    "point_coordinate_space": attrs.get("point_coordinate_space") or attrs.get("coordinate_system"),
                    **(crop_compression_columns(attrs) if family == "crop_runs" else {}),
                    **(
                        {"stored_point_convention": subject_shape_point_convention(attrs)}
                        if family == "analysis/subject_shape_runs"
                        else {}
                    ),
                }
            )
    return rows


def resolve_read_paths(zarr_path: Path) -> dict[str, Any]:
    """What Palette's own resolvers say a consumer should read in this store."""

    out: dict[str, Any] = {}
    try:
        import zarr

        from fisheye.shared.refined_detect_resolution import resolve_detection_read_source

        root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
        if "detect_runs" in root or "refined_detect_runs" in root:
            res = resolve_detection_read_source(root)
            out["detections_read_path"] = res.detection_path
            out["detections_kind"] = res.detection_kind
            out["detections_source_detect_run"] = res.source_detect_run
    except Exception as exc:  # resolver refusals are recorded, never repaired
        out["detections_error"] = f"{type(exc).__name__}: {exc}"[:300]
    try:
        from fisheye.analysis_workflows.availability import discover_stage_availability
    except Exception as exc:  # pragma: no cover - import failure is environmental
        out["keypoints_error"] = out["masks_error"] = f"import failed: {exc}"[:300]
        return out
    for stage, prefix, family_dirs in (
        ("refined_keypoints", "keypoints", ("refined_keypoints_runs", "keypoints_runs")),
        ("refined_subject_masks", "masks", ("refined_subject_masks_runs",)),
    ):
        if not any((zarr_path / name).is_dir() for name in family_dirs):
            continue
        try:
            status = discover_stage_availability(zarr_path, stage)
            read_path = status.artifact_path if status.available else None
            if read_path and read_path.startswith("subject_mask_bundle_runs/"):
                # A bundle is a pointer; consumers read its refined member's dense masks_roi.
                members = _attrs(zarr_path / read_path).get("member_run_paths")
                out["masks_bundle_path"] = read_path
                read_path = members.get("refined") if isinstance(members, Mapping) else None
            out[f"{prefix}_read_path"] = read_path
            out[f"{prefix}_reason"] = status.reason
        except Exception as exc:
            out[f"{prefix}_error"] = f"{type(exc).__name__}: {exc}"[:300]
    return out


def resolve_mask_derivation(zarr_path: Path, runs: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Per mask-derived keypoint version: is it still current with its masks?

    The tail and snout points of such a version were computed from masks.
    When a mask is corrected afterwards the store keeps the old points, keeps
    ``usable_keypoints``/``training_eligible`` true and marks nothing, so only
    a pixel comparison can tell. That comparison is
    ``fisheye.training.mask_derivation_currency.check_mask_derivation``, the
    one training export refuses on; this function records its answer and
    never recomputes or repairs it. ``stored_point_convention`` is what the
    version's own ``derivation_recipe`` declares (``raster_index`` when it
    declares none: mask-derived points 0.5 px up and left of the stored
    keypoint convention).
    """

    def failed(exc: Exception) -> dict[str, Any]:
        return {"mask_derivation_status": "error", "mask_derivation_reason": f"{type(exc).__name__}: {exc}"[:300]}

    try:
        import zarr

        from fisheye.training.mask_derivation_currency import check_mask_derivation
        from fisheye.training.mask_tail_keypoints import recipe_point_convention

        root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    except Exception as exc:  # recorded per run, never repaired
        return {run: failed(exc) for run in runs}
    out: dict[str, dict[str, Any]] = {}
    for run in runs:
        try:
            check = check_mask_derivation(root, run)
            row: dict[str, Any] = {
                "mask_derivation_status": check.status,
                "mask_derivation_outdated_rows": len(check.outdated_rows),
                "mask_derivation_reason": check.reason,
            }
        except Exception as exc:
            row = failed(exc)
        try:
            recipe = root[f"refined_keypoints_runs/{run}"].attrs.get("derivation_recipe")
            row["stored_point_convention"] = recipe_point_convention(recipe)
        except Exception as exc:
            row["stored_point_convention"] = f"error: {type(exc).__name__}: {exc}"[:300]
        out[run] = row
    return out


def resolve_mask_seed_validity(
    zarr_path: Path, runs: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Per mask run: is it from a promptable-model seed, and which rows are labels?

    Review state is per component per run, so approving a component of a
    seeded run also "approves" rows the model left empty and nobody drew.
    Those rows are unknown, not absent. The rule is
    ``fisheye.shared.subject_mask_seed_validity.training_row_validity``, the
    one training export applies; this function records its answer per run and
    never recomputes or repairs it:

    * ``not_from_a_seed``: the run carries no seed validity and no seed in its
      provenance; the seed rule restricts no row;
    * ``from_a_seed``: a row and component is a label only where the rule says
      so (``seed_valid`` on the seed run, ``seed_valid | edit_applied`` on an
      editable or assembled run); ``mask_seed_label_rows`` counts those rows
      per component;
    * ``refused``: a seed-derived run without usable validity. Export refuses
      it; none of its rows may be read as labels.

    Whether a run is from a seed is what was *written* on it (the seed rule).
    Separately, rows whose crop pixels have no named format are not labels,
    for a seeded run and a never-seeded run alike
    (``rows_excluded_for_unnamed_crop_pixels``): a never-seeded run with such
    rows stays ``not_from_a_seed``, and for any run with such rows
    ``mask_seed_validity_reason`` says how many and which (for a seeded run
    ``mask_seed_label_rows`` already leaves them out). The catalogue has no
    column of its own for this; the reason column, otherwise filled only for
    ``refused`` and ``error``, carries it.

    ``runs`` are ``scan_runs`` rows of the mask families.
    """

    def failed(status: str, exc: Exception) -> dict[str, Any]:
        return {"mask_seed_validity_status": status, "mask_seed_validity_reason": f"{type(exc).__name__}: {exc}"[:300]}

    keys = [str(row["run_path"]) for row in runs]
    try:
        import numpy as np
        import zarr

        from fisheye.shared.subject_mask_seed_validity import SeedValidityError, training_row_validity_detail

        root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    except Exception as exc:  # recorded per run, never repaired
        return {key: failed("error", exc) for key in keys}
    out: dict[str, dict[str, Any]] = {}
    for row in runs:
        key = str(row["run_path"])
        labels = [str(name) for name in row.get("mask_labels") or []]
        try:
            detail = training_row_validity_detail(
                root[key], stage_group=str(row["family"]), mask_labels=labels,
                rows=int(row["n_rows"] or 0), label=key,
            )
        except SeedValidityError as exc:
            out[key] = failed("refused", exc)
            continue
        except Exception as exc:
            out[key] = failed("error", exc)
            continue
        # From a seed or not is what was written on the run; the rows its crop run
        # excludes for unnamed pixels are said beside it, whichever it is.
        if detail.written is None:
            out[key] = {"mask_seed_validity_status": "not_from_a_seed"}
        else:
            valid = detail.valid
            out[key] = {
                "mask_seed_validity_status": "from_a_seed",
                "mask_seed_label_rows": {name: int(valid[:, index].sum()) for index, name in enumerate(labels)},
            }
        exclusion = detail.exclusion
        if exclusion.excluded_row_count:
            excluded = [int(index) for index in np.flatnonzero(exclusion.excluded_rows)]
            reasons = ", ".join(f"{name}: {count}" for name, count in sorted(exclusion.excluded_row_reasons.items()))
            out[key]["mask_seed_validity_reason"] = (
                f"rows_excluded_for_unnamed_crop_pixels: {len(excluded)} of {int(exclusion.excluded_rows.shape[0])} "
                f"rows {excluded[:20]}{' ...' if len(excluded) > 20 else ''} are not labels: their crop pixels "
                f"have no named format (crop run {exclusion.crop_run}, rule {exclusion.crop_rule}; {reasons})"
            )[:300]
    return out


# -------------------------------------------------------------------- registry


def open_registry_readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _rows(conn: sqlite3.Connection, sql: str) -> list[dict[str, Any]]:
    try:
        return [dict(row) for row in conn.execute(sql)]
    except sqlite3.Error:
        return []


def registry_models(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    runs = _rows(
        conn,
        """
        select r.run_id, r.task_type, r.set_id, r.status, r.skeleton_id, r.created_utc,
               r.model_path, r.model_sha256, r.manifest_path, r.config_path,
               coalesce(m.final_metrics_json, r.final_metrics_json) as final_metrics_json,
               m.best_metric_name, m.best_metric_value, m.best_epoch,
               m.input_shape, m.img_h, m.img_w, m.input_channels, m.input_color_space,
               m.label_schema_id, m.mask_labels_json
        from training_runs r left join training_models m using (run_id)
        order by r.task_type, r.created_utc
        """,
    )
    onnx = defaultdict(list)
    for row in _rows(conn, "select run_id, path, manifest_path, nms_conf, nms_iou, nms_topk from onnx_models"):
        onnx[row["run_id"]].append(row)
    deploy = defaultdict(list)
    for row in _rows(
        conn,
        "select run_id, precision, target_gpu_name, status, engine_path from model_deployment_artifacts",
    ):
        deploy[row["run_id"]].append(row)
    for row in runs:
        # best_metric_* is filled only for U-Net runs; YOLO detect/pose keep their
        # best.pt metrics in final_metrics_json, tagged with metrics_source.
        try:
            metrics = json.loads(row.get("final_metrics_json") or "null")
        except ValueError:
            metrics = None
        row["metrics_source"] = metrics.get("metrics_source") if isinstance(metrics, Mapping) else None
        exports = onnx.get(row["run_id"], [])
        row["onnx_paths"] = [item["path"] for item in exports]
        row["onnx_manifest_paths"] = [item["manifest_path"] for item in exports if item["manifest_path"]]
        row["onnx_nms"] = [
            {"conf": item["nms_conf"], "iou": item["nms_iou"], "topk": item["nms_topk"]} for item in exports
        ]
        row["deployment_artifacts"] = deploy.get(row["run_id"], [])
    return runs


def registry_training_sets(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in _rows(conn, "select set_id, task_type, skeleton_id, dataset_ids_json, created_utc from training_sets"):
        try:
            ids = json.loads(row.get("dataset_ids_json") or "[]")
        except ValueError:
            ids = []
        row["registered_source_count"] = len(ids) if isinstance(ids, list) else None
        out[row["set_id"]] = row
    return out


def registry_skeletons(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return _rows(
        conn,
        "select skeleton_id, name, kpt_shape_json, keypoint_labels_json, edges_json, spec_sha256 "
        "from pose_skeleton_specs order by skeleton_id",
    )


def registry_dataset_index(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    return {
        row["zarr_path"]: row
        for row in _rows(conn, "select dataset_id, recording_id, zarr_path, status, zarr_use from datasets")
        if row.get("zarr_path")
    }


def registry_subjects(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    subjects = _rows(conn, "select * from recording_subject_overview order by recording_id, subject_id")
    traits: dict[tuple[str, str], dict[str, Any]] = defaultdict(dict)
    for row in _rows(
        conn,
        "select recording_id, subject_id, trait_name, trait_value, value_origin "
        "from recording_subject_trait_resolved",
    ):
        key = (row["recording_id"], row["subject_id"])
        traits[key][row["trait_name"]] = row["trait_value"]
        traits[key][f"{row['trait_name']}_origin"] = row["value_origin"]
    for row in subjects:
        row.update(traits.get((row.get("recording_id"), row.get("subject_id")), {}))
    return subjects


def registry_schema_version(conn: sqlite3.Connection) -> int | None:
    rows = _rows(conn, "select max(version) as v from schema_version")
    return rows[0]["v"] if rows else None


# ---------------------------------------------------------------- assembling


def describe_training_set(path: Path, registered: Mapping[str, Mapping[str, Any]], models_by_set: Mapping[str, list[str]]) -> dict[str, Any]:
    attrs = _attrs(path)
    export = attrs.get("training_export") if isinstance(attrs.get("training_export"), Mapping) else {}
    set_id = export.get("set_id") or path.name.removesuffix("_merged.zarr").removesuffix(".zarr")
    if (path / "subject_mask_runs").is_dir():
        task = "subject_masks"
    elif (path / "keypoints_runs").is_dir():
        task = "pose"
    elif (path / "eye_masks_runs").is_dir():
        task = "eye_masks_legacy"
    else:
        task = "detect"
    if task == "detect":
        layout = "refined_detect_instances_frame_axis" if (path / "refined_detect_runs").is_dir() else "crop_runs_one_box_per_row"
    else:
        layout = task
    splits = {name: (_array_shape(path / "splits" / f"{name}_indices") or [None])[0] for name in ("train", "val", "test")}
    image_shape = None
    for rel in ("raw_video/images_ds",):
        image_shape = _array_shape(path / rel)
    skeleton_id = labels = mask_labels = None
    run_rows = scan_runs(path)
    for row in run_rows:
        if row["family"] in ("crop_runs",) and image_shape is None and row["array_shape"] and row["primary_array"] == "roi_images":
            image_shape = row["array_shape"]
        if row["family"] == "keypoints_runs":
            skeleton_id, labels = row["skeleton_id"], row["keypoint_labels"]
        if row["family"] in ("subject_mask_runs", "eye_masks_runs"):
            mask_labels = row["mask_labels"]
    if image_shape is None:
        for parent in ("crop_runs",):
            for run in _child_groups(path / parent):
                image_shape = image_shape or _array_shape(path / parent / run / "roi_images")
    n_rows = (splits["train"] or 0) + (splits["val"] or 0) + (splits["test"] or 0)
    reg = registered.get(str(set_id), {})
    set_dir = path.parent.parent if path.parent.name == "zarr" else path.parent
    data_card = set_dir / f"{set_id}.data_card.json"
    notes = []
    if set_dir.name != str(set_id):
        notes.append(f"zarr sits in folder {set_dir.name!r}, not a folder named after its set_id")
    if not reg:
        notes.append("not registered in training_sets")
    return {
        "set_id": set_id,
        "set_dir": str(set_dir),
        "notes": "; ".join(notes) or None,
        "task": task,
        "label_layout": layout,
        "merged_zarr": str(path),
        "n_rows": n_rows or (image_shape[0] if image_shape else None),
        "n_train": splits["train"],
        "n_val": splits["val"],
        "n_test": splits["test"],
        "split_strategy": (export.get("split") or {}).get("strategy") if isinstance(export.get("split"), Mapping) else None,
        "image_shape": image_shape,
        "skeleton_id": skeleton_id,
        "keypoint_labels": labels,
        "mask_labels": mask_labels,
        "registered": bool(reg),
        "registry_task_type": reg.get("task_type"),
        "registered_source_count": reg.get("registered_source_count"),
        "trained_model_run_ids": models_by_set.get(str(set_id), []),
        "data_card": str(data_card) if data_card.is_file() else None,
        "consolidated_metadata": bool((_read_json(path / "zarr.json") or {}).get("consolidated_metadata")),
    }


def summarize_skeletons(
    run_rows: Sequence[Mapping[str, Any]],
    registry_specs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Keypoint data per skeleton, split by where it lives.

    Row counts are not label counts: a training-zarr run may hold unreviewed
    seeds, and analysis-zarr runs (raw or refined) are model output.
    """

    def blank(skeleton_id: str, n_keypoints: int | None, labels: Any) -> dict[str, Any]:
        return {
            "skeleton_id": skeleton_id,
            "n_keypoints": n_keypoints,
            "keypoint_labels": labels,
            "in_registry": False,
            "registry_specs_same_labels": set(),
            "merged_set_rows": 0,
            "merged_training_sets": set(),
            "training_zarr_runs": 0,
            "training_zarr_rows": 0,
            "approved_label_runs": 0,
            "approved_label_rows": 0,
            "training_zarrs": set(),
            "analysis_zarr_runs": 0,
            "analysis_zarr_rows": 0,
            "analysis_zarrs": set(),
        }

    agg: dict[tuple[str, int | None], dict[str, Any]] = {}
    for row in run_rows:
        if "keypoints" not in str(row.get("family")):
            continue
        key = (str(row.get("skeleton_id") or "unrecorded"), row.get("n_keypoints"))
        entry = agg.setdefault(key, blank(key[0], key[1], row.get("keypoint_labels")))
        if entry["keypoint_labels"] is None and row.get("keypoint_labels"):
            entry["keypoint_labels"] = row["keypoint_labels"]
        n = int(row.get("n_rows") or 0)
        kind = row.get("zarr_kind")
        zarr_path = str(row.get("zarr_path"))
        if kind == "merged_training_set":
            if row.get("family") == "keypoints_runs":
                entry["merged_set_rows"] += n
                entry["merged_training_sets"].add(zarr_path)
        elif kind == "analysis":
            entry["analysis_zarr_runs"] += 1
            entry["analysis_zarr_rows"] += n
            entry["analysis_zarrs"].add(zarr_path)
        else:
            entry["training_zarr_runs"] += 1
            entry["training_zarr_rows"] += n
            entry["training_zarrs"].add(zarr_path)
            if row.get("family") == "refined_keypoints_runs" and row.get("review_state") == "approved":
                entry["approved_label_runs"] += 1
                entry["approved_label_rows"] += n
    for spec in registry_specs:
        labels = json.loads(spec["keypoint_labels_json"]) if spec.get("keypoint_labels_json") else None
        shape = json.loads(spec["kpt_shape_json"]) if spec.get("kpt_shape_json") else None
        key = (str(spec["skeleton_id"]), shape[0] if shape else None)
        entry = agg.setdefault(key, blank(key[0], key[1], labels))
        entry["in_registry"] = True
        entry["registry_name"] = spec.get("name")
        entry["registry_edges"] = spec.get("edges_json")
        for other in agg.values():
            if labels and other["keypoint_labels"] == labels and other is not entry:
                other["registry_specs_same_labels"].add(str(spec["skeleton_id"]))
    out = []
    for entry in agg.values():
        for name in ("merged_training_sets", "registry_specs_same_labels"):
            entry[name] = sorted(entry[name])
        for name in ("training_zarrs", "analysis_zarrs"):
            entry[f"n_{name}"] = len(entry.pop(name))
        out.append(entry)
    return sorted(out, key=lambda e: (e["skeleton_id"], e["n_keypoints"] or 0))


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# Filled only for mask-derived keypoint versions (see resolve_mask_derivation),
# except stored_point_convention, which is also filled for subject-shape runs
# from their method (see subject_shape_point_convention);
# run_schema_id is the run's own schema_id attr and is filled for every run.
MASK_DERIVATION_COLUMNS = (
    "run_schema_id", "stored_point_convention", "mask_derivation_status",
    "mask_derivation_outdated_rows", "mask_derivation_reason",
)
# component_review_states is read from the run's own attrs for every mask run;
# the other three are filled by resolve_mask_seed_validity.
MASK_SEED_COLUMNS = (
    "component_review_states", "mask_seed_validity_status", "mask_seed_label_rows",
    "mask_seed_validity_reason",
)
# Filled for every crop run from its own attrs (see crop_compression_columns).
CROP_COMPRESSION_COLUMNS = (
    "declared_roi_pixel_contract_name", "crop_source_compression_status", "crop_source_compression_kind", "crop_source_compression_qp",
    "crop_source_compression_rule", "crop_source_compression_reason",
)
RUN_COLUMNS = (
    "recording_dir", "recording_id", "dataset_id", "zarr_kind", "zarr_path", "family", "run",
    "run_path", "legacy_family", "primary_array", "n_rows", "array_shape", "completion_status",
    "stage_selector_eligible", "is_latest", "is_latest_complete", "is_authoritative_run",
    "in_root_authority_bundle", "skeleton_id", "n_keypoints", "keypoint_labels", "mask_labels",
    "label_schema_id", "artifact_mutability", "review_state", "review_reviewer", "review_status",
    "edit_revision", "method", "source_run", "point_coordinate_space",
    *MASK_DERIVATION_COLUMNS,
    *MASK_SEED_COLUMNS,
    *CROP_COMPRESSION_COLUMNS,
)
READ_COLUMNS = (
    "recording_dir", "recording_id", "dataset_id", "zarr_kind", "zarr_path",
    "detections_read_path", "detections_kind", "detections_source_detect_run", "detections_error",
    "keypoints_read_path", "keypoints_reason", "keypoints_error",
    "masks_read_path", "masks_bundle_path", "masks_reason", "masks_error",
    "has_keypoint_bundle_authority", "has_subject_mask_authority", "source_video_relative_path",
)
SET_COLUMNS = (
    "set_id", "set_dir", "notes", "task", "label_layout", "merged_zarr", "n_rows", "n_train", "n_val", "n_test",
    "split_strategy", "image_shape", "skeleton_id", "keypoint_labels", "mask_labels", "registered",
    "registry_task_type", "registered_source_count", "trained_model_run_ids", "data_card",
    "consolidated_metadata",
)
MODEL_COLUMNS = (
    "run_id", "task_type", "set_id", "status", "skeleton_id", "created_utc", "model_path",
    "model_sha256", "best_metric_name", "best_metric_value", "best_epoch", "input_shape", "img_h",
    "img_w", "input_channels", "input_color_space", "label_schema_id", "mask_labels_json",
    "onnx_paths", "onnx_manifest_paths", "onnx_nms", "deployment_artifacts", "manifest_path",
    "config_path", "metrics_source", "final_metrics_json",
)
SKELETON_COLUMNS = (
    "skeleton_id", "n_keypoints", "keypoint_labels", "in_registry", "registry_name",
    "registry_edges", "registry_specs_same_labels", "merged_set_rows", "merged_training_sets",
    "training_zarr_runs", "training_zarr_rows", "n_training_zarrs", "approved_label_runs",
    "approved_label_rows", "analysis_zarr_runs",
    "analysis_zarr_rows", "n_analysis_zarrs",
)
SUBJECT_COLUMNS = (
    "recording_id", "subject_id", "dataset_id", "species", "line_strain", "genotype", "cross_id",
    "dpf_at_acquisition", "sex", "dish_id", "recording_started_utc", "recording_type",
    "recording_subtype", "behavior_mode", "protocol_name", "rig_id", "arena_id", "camera_id",
    *TRAIT_COLUMNS,
    *(f"{name}_origin" for name in TRAIT_COLUMNS),
)


def _progress(iterable: Sequence[Path], label: str) -> Iterator[Path]:
    total = len(iterable)
    for index, item in enumerate(iterable, 1):
        if index == 1 or index % 50 == 0 or index == total:
            print(f"[{label}] {index}/{total}", file=sys.stderr, flush=True)
        yield item


def build_catalog(
    *,
    out_dir: Path,
    registry: Path,
    recordings_root: Path,
    training_roots: Sequence[Path],
    limit: int | None = None,
    resolve: bool = True,
) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    for root in (recordings_root, *training_roots, registry.parent):
        root = root.resolve()
        if out_dir == root or root in out_dir.parents:
            raise SystemExit(f"refusing to write the catalogue inside a store root: {out_dir}")
    conn = open_registry_readonly(registry)
    models = registry_models(conn)
    models_by_set: dict[str, list[str]] = defaultdict(list)
    for row in models:
        models_by_set[str(row.get("set_id"))].append(str(row["run_id"]))
    registered_sets = registry_training_sets(conn)
    dataset_index = registry_dataset_index(conn)

    recording_zarrs = discover_recording_zarrs(recordings_root)
    if limit is not None:
        recording_zarrs = recording_zarrs[:limit]
    merged = discover_merged_training_zarrs(training_roots)

    mask_derived_schemas: tuple[str, ...] = ()
    if resolve:
        from fisheye.training.mask_derivation_currency import MASK_DERIVED_SCHEMAS

        mask_derived_schemas = tuple(MASK_DERIVED_SCHEMAS)
    run_rows: list[dict[str, Any]] = []
    read_rows: list[dict[str, Any]] = []
    for zarr_path in _progress(recording_zarrs, "recordings"):
        reg = dataset_index.get(str(zarr_path), {})
        base = {
            "recording_dir": zarr_path.parent.parent.name
            if zarr_path.parent.name == "zarr"
            else zarr_path.parent.parent.parent.name,
            "recording_id": reg.get("recording_id"),
            "dataset_id": reg.get("dataset_id"),
            "zarr_kind": zarr_kind(zarr_path),
            "zarr_path": str(zarr_path),
        }
        runs = scan_runs(zarr_path)
        if resolve:
            derived = [
                row["run"]
                for row in runs
                if row["family"] == "refined_keypoints_runs" and row["run_schema_id"] in mask_derived_schemas
            ]
            answers = resolve_mask_derivation(zarr_path, derived) if derived else {}
            for row in runs:
                if row["family"] == "refined_keypoints_runs" and row["run"] in answers:
                    row.update(answers[row["run"]])
            mask_runs = [row for row in runs if row["family"] in MASK_RUN_FAMILIES]
            seed_answers = resolve_mask_seed_validity(zarr_path, mask_runs) if mask_runs else {}
            for row in mask_runs:
                row.update(seed_answers.get(row["run_path"], {}))
        run_rows.extend({**base, **row} for row in runs)
        if not runs:
            continue
        root_attrs = _attrs(zarr_path)
        video = root_attrs.get("source_video_metadata")
        locator = video.get("locator") if isinstance(video, Mapping) else None
        read = {
            **base,
            "has_keypoint_bundle_authority": "keypoint_bundle_authority" in root_attrs,
            "has_subject_mask_authority": "subject_mask_authority" in root_attrs,
            "source_video_relative_path": locator.get("relative_path") if isinstance(locator, Mapping) else None,
        }
        if resolve:
            read.update(resolve_read_paths(zarr_path))
        read_rows.append(read)

    set_rows = [describe_training_set(path, registered_sets, models_by_set) for path in _progress(merged, "training sets")]
    seen = {row["set_id"] for row in set_rows}
    for set_id, reg in sorted(registered_sets.items()):
        if set_id not in seen:
            set_rows.append(
                {
                    "set_id": set_id,
                    "task": reg.get("task_type"),
                    "label_layout": None,
                    "notes": "registered, but no merged zarr found under the training roots",
                    "registered": True,
                    "registry_task_type": reg.get("task_type"),
                    "registered_source_count": reg.get("registered_source_count"),
                    "skeleton_id": reg.get("skeleton_id"),
                    "trained_model_run_ids": models_by_set.get(set_id, []),
                }
            )
    merged_run_rows = []
    for path in merged:
        for row in scan_runs(path):
            merged_run_rows.append({"zarr_kind": "merged_training_set", "zarr_path": str(path), **row})
    skeletons = summarize_skeletons([*run_rows, *merged_run_rows], registry_skeletons(conn))
    subjects = registry_subjects(conn)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "training_sets.csv", set_rows, SET_COLUMNS)
    _write_csv(out_dir / "models.csv", models, MODEL_COLUMNS)
    _write_csv(out_dir / "skeletons.csv", skeletons, SKELETON_COLUMNS)
    _write_csv(out_dir / "runs.csv", [*run_rows, *merged_run_rows], RUN_COLUMNS)
    _write_csv(out_dir / "recording_reads.csv", read_rows, READ_COLUMNS)
    _write_csv(out_dir / "subjects.csv", subjects, SUBJECT_COLUMNS)
    meta = {
        "schema": CATALOG_SCHEMA,
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "palette_commit": _git_commit(),
        "registry_path": str(registry),
        "registry_schema_version": registry_schema_version(conn),
        "registry_opened": "sqlite3 mode=ro URI",
        "zarr_metadata_mode": "zarr.json direct reads; resolvers open stores mode='r', use_consolidated=False",
        "recordings_root": str(recordings_root),
        "training_roots": [str(p) for p in training_roots],
        "excluded_set_dirs": dict(EXCLUDED_SET_DIRS),
        "limit": limit,
        "resolvers": {
            "detections": "fisheye.shared.refined_detect_resolution.resolve_detection_read_source",
            "keypoints": "fisheye.analysis_workflows.availability.discover_stage_availability('refined_keypoints')",
            "masks": "fisheye.analysis_workflows.availability.discover_stage_availability('refined_subject_masks')",
            "mask_derivation": "fisheye.training.mask_derivation_currency.check_mask_derivation",
            "mask_seed_validity": "fisheye.shared.subject_mask_seed_validity.training_row_validity",
        }
        if resolve
        else None,
        "counts": {
            "recording_zarrs_scanned": len(recording_zarrs),
            "recording_zarrs_with_runs": len(read_rows),
            "runs": len(run_rows) + len(merged_run_rows),
            "crop_runs_by_source_compression": dict(
                sorted(
                    (kind, sum(1 for row in run_rows if row.get("crop_source_compression_kind") == kind))
                    for kind in {row.get("crop_source_compression_kind") for row in run_rows} - {None}
                )
            ),
            "mask_runs_by_seed_validity": dict(
                sorted(
                    (status, sum(1 for row in run_rows if row.get("mask_seed_validity_status") == status))
                    for status in {row.get("mask_seed_validity_status") for row in run_rows} - {None}
                )
            ),
            "mask_derived_keypoint_versions": dict(
                sorted(
                    (status, sum(1 for row in run_rows if row.get("mask_derivation_status") == status))
                    for status in {row.get("mask_derivation_status") for row in run_rows} - {None}
                )
            ),
            "training_sets": len(set_rows),
            "models": len(models),
            "skeletons": len(skeletons),
            "subjects": len(subjects),
        },
        "tables": [
            "training_sets.csv", "models.csv", "skeletons.csv", "runs.csv", "recording_reads.csv", "subjects.csv",
        ],
    }
    tmp = out_dir / "catalog.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(out_dir / "catalog.json")
    conn.close()
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for the CSV tables and catalog.json.")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY, help="Registry SQLite file (opened read-only).")
    parser.add_argument("--recordings-root", type=Path, default=DEFAULT_RECORDINGS_ROOT)
    parser.add_argument("--training-root", type=Path, action="append", dest="training_roots", help="Repeatable; defaults to the two /groups training roots.")
    parser.add_argument("--limit", type=int, default=None, help="Scan only the first N recording Zarrs (smoke runs).")
    parser.add_argument("--no-resolve", action="store_true", help="Skip Palette's run resolvers (metadata listing only).")
    args = parser.parse_args(argv)
    meta = build_catalog(
        out_dir=args.out_dir,
        registry=args.registry,
        recordings_root=args.recordings_root,
        training_roots=tuple(args.training_roots or DEFAULT_TRAINING_ROOTS),
        limit=args.limit,
        resolve=not args.no_resolve,
    )
    print(json.dumps(meta["counts"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
