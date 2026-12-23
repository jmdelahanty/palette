"""Single owner of the ``analysis/eye_geometry_runs`` persisted contract.

An eye-geometry run stores, per eye and row, the moment-equivalent ellipse
of the eye mask: centre, two axis lengths and angle derived from weighted
second-order image moments of the refined eye mask's pixels (weights from the
crop pixels those masks were inferred from), with a registered recipe from
:mod:`fisheye.shared.mask_geometry`.  No ellipse is fitted to an outline; the
lengths describe the spread of the weighted pixels, not the eye's extent
(``EYE_GEOMETRY_ELLIPSE_DESCRIPTOR`` states this in machine-readable form).

It reuses the numeric layout subject shape already publishes and eye
angles already read: per eye ``ellipse_params`` float32 ``[row, 5]``
(``ellipse_cxcy_wh_angle``: px, px, px, px, deg; NaN-filled) and
``ellipse_success`` bool, plus the subject-shape failure-reason codec (UTF-8,
null-terminated, 64 bytes).  Centres are source-camera pixels, translated with
the subject-shape translation-only rule (``add_row_xy_to_center_only``);
axes and angles are unchanged by that translation.

This module defines the layout (names, dtypes, shapes, fill values, chunk and
shard grid), the run attributes and identity records, the run manifest, the
detached authority record a consumer binds, and the validator.  It computes
nothing from pixels or masks.  Runs are selector-ineligible candidates: no
function here sets ``latest``, ``latest_complete`` or ``authoritative_run``.

Readers inspecting a run that may still be written must open the archive with
``use_consolidated=False`` (AGENTS.md, consolidated metadata read policy).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from fisheye.shared.coordinate_frame_record import (
    ARRAY_PAYLOAD_CANONICALIZATION,
    array_payload_sha256,
    array_values_sha256,
)
from fisheye.shared.coordinate_identity import (
    OBSERVATION_INSTANCE_DOMAIN,
    ROW_IDENTITY_CONTRACT_ATTR,
    ROW_IDENTITY_CONTRACT_DIGEST_ATTR,
    RowIdentityContractError,
    build_row_identity_contract,
    load_row_identity_contract_attrs,
    load_row_identity_key_attrs,
    stamp_and_bind_row_identity_contract,
    validate_stamped_row_identity,
)
from fisheye.shared.coordinate_reference import canonical_node_path
from fisheye.shared.detect_reason_codec import decode_reason_bytes
from fisheye.shared.mask_geometry import (
    DARKNESS_WEIGHTED_FAILURE_REASONS,
    DarknessWeightedEyeGeometryRecipe,
    registered_eye_geometry_recipe,
)
from fisheye.shared.roi_pixel_contract import (
    ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
    ORANGE_MONO_PYNVVC_LUMA_HYBRID_CONTRACT_NAME,
)
from fisheye.shared.run_provenance import RUN_PROVENANCE_ATTR
from fisheye.shared.subject_mask_chunks import SUBJECT_MASK_METRIC_ROW_CHUNK
from fisheye.shared.zarr.crop_consumer import (
    CROP_RUN_REFERENCE_SCHEMA_ID,
    authoritative_crop_roi_pixel_contract,
    build_crop_run_reference,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
    SUBJECT_MASK_CORE_RUN_MANIFEST_SCHEMA_ID,
    read_persisted_subject_mask_core_source_receipt,
)
from fisheye.shared.zarr_run_completion import (
    AUTHORITATIVE_RUN_ATTR,
    RUN_COMPLETED_AT_ATTR,
    RUN_COMPLETION_CONTRACT,
    RUN_COMPLETION_CONTRACT_ATTR,
    RUN_COMPLETION_STATUS_ATTR,
    RUN_LATEST_COMPLETE_ATTR,
    RUN_NAME_ATTR,
    RUN_STAGE_ATTR,
    RUN_STARTED_AT_ATTR,
    RUN_STATUS_COMPLETE,
    RUN_STATUS_RUNNING,
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)

# ---------------------------------------------------------------------------
# Family, identity constants
# ---------------------------------------------------------------------------

EYE_GEOMETRY_RUNS_PARENT = "analysis/eye_geometry_runs"
EYE_GEOMETRY_STAGE_NAME = "analysis.eye_geometry_runs"
EYE_GEOMETRY_RUN_SCHEMA_ID = "analysis.eye_geometry_runs"
EYE_GEOMETRY_RUN_SCHEMA_VERSION = 1
EYE_GEOMETRY_METHOD = "eye_geometry_from_refined_masks_and_crop_pixels_v1"
EYE_GEOMETRY_METHOD_VERSION = 1
EYE_GEOMETRY_COMPONENT_ORDER = ("eye_left", "eye_right")
EYE_GEOMETRY_COMPONENT_SCHEMA_ID = "analysis.eye_geometry_component_v1"

EYE_GEOMETRY_OWNER_ATTR = "eye_geometry_publication_owner_uuid"
EYE_GEOMETRY_CANDIDATE_STATUS_ATTR = "eye_geometry_candidate_status"
EYE_GEOMETRY_PIXELS_VERIFIED_CANDIDATE = "pixels_verified_candidate"
EYE_GEOMETRY_PIXELS_UNVERIFIED_CANDIDATE = "pixels_unverified_candidate"
EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR = "eye_geometry_scientific_identity"
EYE_GEOMETRY_EXECUTION_ATTR = "eye_geometry_execution"
EYE_GEOMETRY_MANIFEST_ATTR = "eye_geometry_run_manifest"
# Record/digest attr pairs follow the coordinate-record grammar:
# ``<attr>`` holds the canonical JSON record, ``<attr>_sha256`` its digest.
_DIGEST_SUFFIX = "_sha256"

EYE_GEOMETRY_SCIENTIFIC_IDENTITY_SCHEMA_ID = "palette.eye_geometry_scientific_identity"
EYE_GEOMETRY_EXECUTION_SCHEMA_ID = "palette.eye_geometry_execution"
EYE_GEOMETRY_MANIFEST_SCHEMA_ID = "palette.eye_geometry_run_manifest"
EYE_GEOMETRY_REFINED_SOURCE_SCHEMA_ID = "palette.eye_geometry_refined_source_binding"
EYE_GEOMETRY_PIXEL_SOURCE_SCHEMA_ID = "palette.eye_geometry_pixel_binding"
EYE_GEOMETRY_ROW_IDENTITY_SCHEMA_ID = "palette.eye_geometry_row_identity_binding"
EYE_GEOMETRY_RECORD_SCHEMA_VERSION = 1

EYE_GEOMETRY_RUN_AUTHORITY_SCHEMA_ID = "palette.eye_geometry_run_authority"
EYE_GEOMETRY_RUN_AUTHORITY_SCHEMA_VERSION = 1
EYE_GEOMETRY_RUN_AUTHORITY_SCOPE = (
    "eye_geometry_run_exact_digest_bound_completed_selector_ineligible_candidate_only"
)

# The refined run is bound by its core run_manifest payload digest (which seals
# the mask payload the geometry read) plus its scientific identity digest
# (whose pixels.source_input_binding chains to the raw run's pixel digest).
REFINED_ANCHOR_CORE_RUN_MANIFEST = "core_run_manifest_payload_digest"
REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR = "subject_mask_scientific_identity"
MASK_RUN_SOURCE_ROI_PIXELS_SHA256_ATTR = "source_roi_pixels_sha256"

# Pixel binding grammar.  The digest grammar is the one mask inference uses
# for ``decoded_pixels_sha256``: SHA-256 over the concatenated uint8 C-order
# ROI rows in row order, with no header.
PIXEL_DIGEST_GRAMMAR = "sha256_concatenated_uint8_c_order_roi_rows_in_row_order_v1"
PIXEL_VALUE_MAPPING = "identity_no_range_stretch"
ADMITTED_PIXEL_CONTRACT_NAMES = frozenset(
    {
        ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
        ORANGE_MONO_PYNVVC_LUMA_HYBRID_CONTRACT_NAME,
    }
)
# Closed v1 vocabulary for an unverified (candidate-only) pixel binding.  A
# digest MISMATCH is never "unverified": the producer must refuse it.
UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST = "mask_run_records_no_pixel_digest"
UNVERIFIED_MASK_RUN_DIGEST_SCOPE_NOT_TRACED = "mask_run_pixel_digest_scope_not_traced"
PIXELS_UNVERIFIED_REASONS = frozenset(
    {
        UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST,
        UNVERIFIED_MASK_RUN_DIGEST_SCOPE_NOT_TRACED,
    }
)
# Closed v1 vocabulary: how the consumed uint8 rows were obtained.  The pixel
# provider supplies it, and it must name what actually produced the bytes.
# Equality with the pixels mask inference consumed is proven only where a
# recorded digest matches; an unverified run records which decoder produced
# its pixels.
DECODE_BACKEND_FLAT_ROI_CACHE = "flat_roi_cache_stored_uint8_bytes_v1"
DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA = "pynvvc_luma_sequential_v1"
DECODE_BACKEND_INJECTED_FRAME_READER = "caller_injected_crop_video_frame_reader_v1"
DECODE_BACKEND_CALLER_ARRAYS = "caller_supplied_uint8_arrays_v1"
PIXEL_DECODE_BACKENDS = frozenset(
    {
        # Every row from one verified flat ROI cache bound to the pixel crop run.
        DECODE_BACKEND_FLAT_ROI_CACHE,
        # The acquisition crop video decoded by CropImageSource's own
        # sequential PyNvVideoCodec luma reader (``pynvvc_luma``, the decoder
        # mask inference uses), luma plane copied as stored; hybrid
        # supplemental rows come from the crop run's own payload-verified
        # supplemental flat ROI cache.
        DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA,
        # The acquisition crop video read by a frame reader the caller injected
        # through CropImageSource's ``acquisition_crop_reader_factory`` hook
        # (tests): never the production decoder.
        DECODE_BACKEND_INJECTED_FRAME_READER,
        # Arrays handed over by the caller (tests, in-memory providers).
        DECODE_BACKEND_CALLER_ARRAYS,
    }
)
# Which pixel provider produced a run's pixels, recorded by the producer from
# what it actually used (never from anything the provider declares about
# itself), as the scientific identity's ``pixel_provider`` record
# ``{"kind", "factory"}``.  ``verified_pixel_reader``: the producer built the
# verified pixel reader itself (``factory`` None).  ``custom``: the producer
# was handed a provider factory; ``factory`` is the ``module:factory`` string
# it loaded (command line ``--pixel-provider``, or a string passed to apply)
# or, for a Python callable, the stated placeholder.  The digest comparison
# covers a custom provider's ``pixels`` only, never its ``in_frame`` map, so
# eye angles v7 refuses a custom-provider run unless explicitly allowed.
PIXEL_PROVIDER_KIND_VERIFIED_READER = "verified_pixel_reader"
PIXEL_PROVIDER_KIND_CUSTOM = "custom"
PIXEL_PROVIDER_KINDS = frozenset({PIXEL_PROVIDER_KIND_VERIFIED_READER, PIXEL_PROVIDER_KIND_CUSTOM})
PIXEL_PROVIDER_FACTORY_PYTHON_CALLABLE = "python_callable_not_named"
_PIXEL_PROVIDER_FACTORY_SPEC_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
)
_PIXEL_PROVIDER_KEYS = frozenset({"kind", "factory"})
# A run written before the provider record existed (never released): refused
# by name, no compatibility reading.
EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_ISSUE = "pre_release_no_pixel_provider_record"
EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_MESSAGE = (
    "this eye-geometry run records no pixel provider: it was written before "
    "eye-geometry runs recorded which pixel provider (the verified pixel reader "
    "or a custom provider) produced their pixels; it is refused and must be "
    "re-made with the current eye-geometry code (there is no compatibility "
    "reading of pre-release runs)"
)

# Backends an injected acquisition crop frame-reader factory may declare (its
# ``decode_backend`` attribute).  The PyNvVC and flat-cache names are never
# declarable: they are recorded only for the paths that really produce them.
INJECTED_FRAME_READER_DECODE_BACKENDS = frozenset({DECODE_BACKEND_INJECTED_FRAME_READER})

# Coordinates: the same numeric layout as subject shape's ellipse arrays.
ELLIPSE_CENTER_COORDINATE_SPACE = "source_camera_image_px"
ELLIPSE_CENTER_TRANSLATION_POLICY = "add_row_xy_to_center_only"
ELLIPSE_TRANSFORM_POLICY = "translation_only_roi_to_source_camera_v1"
# The fields that must agree with subject shape's ``ellipse_params`` for one
# numeric layout to hold (eye angles v7 reads both through the v6 kernel):
# the canonical coordinate geometry type, components, units, pixel convention
# and coordinate profile subject shape publishes for its ellipse arrays, and
# the angle convention (degrees of the major axis in [0, 180), y down).
# ``geometry_type`` names that five-component layout in the closed canonical
# coordinate vocabulary; it does not say how the numbers were estimated.
EYE_GEOMETRY_SUBJECT_SHAPE_SHARED_ELLIPSE_LAYOUT: dict[str, Any] = {
    "geometry_type": "ellipse_cxcy_wh_angle",
    "components": ["center_x", "center_y", "width", "height", "angle"],
    "units": ["px", "px", "px", "px", "deg"],
    "pixel_convention": "continuous",
    "profile_id": "source_camera_image_px.top_left_y_down.v1",
    "angle_semantics": "major_axis_degrees_0_to_180_y_down",
}
# What the five numbers are.  Subject shape fits an ellipse to the mask
# outline (cv2.fitEllipse); an eye-geometry run does not fit anything: its
# numbers are the ellipse with the same weighted second-order image moments
# as the recipe-weighted pixels of the eye mask.  Centre = weighted centroid;
# width/height = 4 * sqrt(eigenvalues) of the weighted position covariance,
# major then minor (the convention under which a uniformly filled ellipse
# gets its true full axis lengths; for a weighted region they measure the
# spread of the weighted pixels, not the eye's extent); angle = the principal
# (largest-eigenvalue) axis, same convention as subject shape's.
EYE_GEOMETRY_ELLIPSE_DESCRIPTOR: dict[str, Any] = {
    "geometry_type": "ellipse_cxcy_wh_angle",
    "components": ["center_x", "center_y", "width", "height", "angle"],
    "units": ["px", "px", "px", "px", "deg"],
    "pixel_convention": "continuous",
    "profile_id": "source_camera_image_px.top_left_y_down.v1",
    "ellipse_kind": "moment_equivalent_ellipse_same_weighted_second_moments_not_fitted",
    "estimator": "recipe_weighted_second_order_image_moments_of_eye_mask_pixels",
    "center_semantics": "weighted_centroid",
    "width_height_semantics": "4_sqrt_weighted_position_covariance_eigenvalues_major_then_minor",
    "width_height_meaning": (
        "spread_of_weighted_pixels_not_eye_extent_equal_to_full_axis_lengths_"
        "only_for_a_uniformly_filled_ellipse"
    ),
    "angle_semantics": "major_axis_degrees_0_to_180_y_down",
    "angle_axis": "principal_axis_largest_eigenvalue_of_weighted_position_covariance",
}
# The descriptor runs were written with before this correction (never
# released).  Kept only so such a run is refused with a message that names
# the cause; there is no compatibility reading of it.
EYE_GEOMETRY_PRE_RELEASE_ELLIPSE_DESCRIPTOR: dict[str, Any] = {
    "geometry_type": "ellipse_cxcy_wh_angle",
    "components": ["center_x", "center_y", "width", "height", "angle"],
    "units": ["px", "px", "px", "px", "deg"],
    "pixel_convention": "continuous",
    "profile_id": "source_camera_image_px.top_left_y_down.v1",
    "width_height_semantics": "full_axis_lengths_major_then_minor",
    "angle_semantics": "major_axis_degrees_0_to_180_y_down",
}
EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_ISSUE = "pre_release_ellipse_descriptor"
EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_MESSAGE = (
    "this eye-geometry run was written with the pre-release eye-geometry "
    "descriptor, which described its moment-derived numbers as an ellipse's "
    "full axis lengths without saying they are weighted second moments and not "
    "a fit; it is refused and must be re-made with the current eye-geometry "
    "code (there is no compatibility reading of pre-release runs)"
)

# Reason codec: the subject-shape fixed-width codec.
REASON_BYTES_WIDTH = 64
REASON_ENCODING = "utf8-null-terminated"

_RUN_NAME_RE = re.compile(
    r"^eye_geometry_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}(?:_[0-9a-f]{8})?$"
)
_OWNER_RE = re.compile(r"^[0-9a-f]{32}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")

# ---------------------------------------------------------------------------
# Layout (the one owner of chunk/shard grid, dtype and fill values)
# ---------------------------------------------------------------------------

EYE_GEOMETRY_ROW_CHUNK = SUBJECT_MASK_METRIC_ROW_CHUNK  # 256 rows per inner chunk
EYE_GEOMETRY_ROWS_PER_SHARD = 64 * EYE_GEOMETRY_ROW_CHUNK  # 16384 rows per shard


@dataclass(frozen=True)
class EyeGeometryArraySpec:
    """One persisted array: path relative to the run, dtype, trailing shape, fill."""

    relative_path: str
    dtype: str
    trailing_shape: tuple[int, ...]
    fill_value: Any
    role: str

    def shape(self, row_count: int) -> tuple[int, ...]:
        return (int(row_count), *self.trailing_shape)


_ROW_ARRAYS = (
    EyeGeometryArraySpec("instance_key", "uint64", (), 0, "row_identity"),
    EyeGeometryArraySpec("source_crop_row_ids", "int64", (), -1, "source_row_identity"),
    EyeGeometryArraySpec(
        "source_acquisition_frame_index", "int64", (), -1, "source_row_time"
    ),
)
_COMPONENT_ARRAYS = (
    ("ellipse_params", "float32", (5,), math.nan, "coordinate_geometry"),
    ("ellipse_success", "bool", (), False, "validity"),
    ("failure_reason_bytes", "uint8", (REASON_BYTES_WIDTH,), 0, "reason_code"),
    ("reference_level", "float32", (), math.nan, "qc"),
    ("weight_sum", "float32", (), math.nan, "qc"),
    ("positive_weight_pixel_count", "int32", (), -1, "qc"),
    ("reference_pixel_count", "int32", (), -1, "qc"),
)
EYE_GEOMETRY_ARRAY_SPECS: tuple[EyeGeometryArraySpec, ...] = (
    *_ROW_ARRAYS,
    *(
        EyeGeometryArraySpec(f"components/{component}/{name}", dtype, trailing, fill, role)
        for component in EYE_GEOMETRY_COMPONENT_ORDER
        for name, dtype, trailing, fill, role in _COMPONENT_ARRAYS
    ),
)
EYE_GEOMETRY_ARRAY_PATHS = tuple(spec.relative_path for spec in EYE_GEOMETRY_ARRAY_SPECS)
EYE_GEOMETRY_GROUP_PATHS = (
    "components",
    *(f"components/{component}" for component in EYE_GEOMETRY_COMPONENT_ORDER),
)
_SPEC_BY_PATH = {spec.relative_path: spec for spec in EYE_GEOMETRY_ARRAY_SPECS}

# Arrays a consumer (eye angles v7) binds through the detached authority.
EYE_GEOMETRY_AUTHORITY_ARRAY_PATHS = (
    "components/eye_left/ellipse_params",
    "components/eye_left/ellipse_success",
    "components/eye_right/ellipse_params",
    "components/eye_right/ellipse_success",
    "instance_key",
)


def eye_geometry_array_layout(
    relative_path: str, row_count: int
) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    """Return ``(chunks, shards)`` for one array; ``shards`` is None for one chunk.

    Up to 256 rows: one chunk, unsharded.  Above: 256-row inner chunks in
    shards of at most 16384 rows.  Parallel writers own whole shards
    (:func:`eye_geometry_write_row_block`).
    """

    spec = _SPEC_BY_PATH[relative_path]
    rows = int(row_count)
    if rows < 1:
        raise ValueError("An eye-geometry run needs at least one row.")
    if rows <= EYE_GEOMETRY_ROW_CHUNK:
        return (rows, *spec.trailing_shape), None
    chunk = (EYE_GEOMETRY_ROW_CHUNK, *spec.trailing_shape)
    padded = -(-rows // EYE_GEOMETRY_ROW_CHUNK) * EYE_GEOMETRY_ROW_CHUNK
    return chunk, (min(EYE_GEOMETRY_ROWS_PER_SHARD, padded), *spec.trailing_shape)


def eye_geometry_write_row_block(row_count: int) -> int:
    """Rows per write unit: one whole shard (or the whole array when unsharded)."""

    chunks, shards = eye_geometry_array_layout("instance_key", row_count)
    return int((shards or chunks)[0])


# ---------------------------------------------------------------------------
# Issues
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EyeGeometryRunIssue:
    code: str
    path: str
    message: str

    def as_manifest(self) -> dict[str, str]:
        return {"code": self.code, "path": self.path, "message": self.message}


class EyeGeometryRunContractError(ValueError):
    def __init__(self, issues: Sequence[EyeGeometryRunIssue]) -> None:
        self.issues = tuple(issues)
        detail = "; ".join(f"{i.code} at {i.path}: {i.message}" for i in self.issues)
        super().__init__(
            f"Eye-geometry run contract failed with {len(self.issues)} issue(s): {detail}"
        )


def _issue(code: str, path: str, message: str) -> EyeGeometryRunIssue:
    return EyeGeometryRunIssue(code=code, path=path, message=message)


def _pre_release_descriptor_issue(path: str) -> EyeGeometryRunIssue:
    return _issue(
        EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_ISSUE,
        path,
        EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_MESSAGE[0].upper()
        + EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_MESSAGE[1:]
        + ".",
    )


def _no_pixel_provider_record_issue(path: str) -> EyeGeometryRunIssue:
    return _issue(
        EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_ISSUE,
        path,
        EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_MESSAGE[0].upper()
        + EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_MESSAGE[1:]
        + ".",
    )


_PRE_RELEASE_REFUSAL_ISSUES = frozenset(
    {EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_ISSUE, EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_ISSUE}
)


def pre_release_descriptor_refusal(issues: Sequence[Any]) -> str | None:
    """The plain refusal message when ``issues`` name a pre-release run, else None.

    Pre-release forms refused by name: the pre-release ellipse descriptor and
    a run (or an authority sealed from one) with no pixel provider record.
    """

    for issue in issues:
        if getattr(issue, "code", None) in _PRE_RELEASE_REFUSAL_ISSUES:
            return str(issue.message)
    return None


def build_pixel_provider_record(kind: str, factory: str | None = None) -> dict[str, Any]:
    """The ``pixel_provider`` record of the scientific identity (closed forms).

    ``kind`` is what the producer actually used: ``verified_pixel_reader``
    (it built the verified reader itself; ``factory`` must be None) or
    ``custom`` (it was handed a factory; ``factory`` is the ``module:factory``
    string it loaded, or :data:`PIXEL_PROVIDER_FACTORY_PYTHON_CALLABLE`).
    """

    record = {"kind": kind, "factory": factory}
    problem = _pixel_provider_record_problem(record)
    if problem is not None:
        raise ValueError(problem)
    return record


def _pixel_provider_record_problem(record: Any) -> str | None:
    if not isinstance(record, Mapping) or set(record) != _PIXEL_PROVIDER_KEYS:
        return f"The pixel provider record must have exactly the fields {sorted(_PIXEL_PROVIDER_KEYS)}."
    kind, factory = record.get("kind"), record.get("factory")
    if kind == PIXEL_PROVIDER_KIND_VERIFIED_READER:
        if factory is not None:
            return "A verified_pixel_reader provider record names no factory."
        return None
    if kind == PIXEL_PROVIDER_KIND_CUSTOM:
        if factory == PIXEL_PROVIDER_FACTORY_PYTHON_CALLABLE or (
            isinstance(factory, str) and _PIXEL_PROVIDER_FACTORY_SPEC_RE.fullmatch(factory)
        ):
            return None
        return (
            "A custom provider record names its factory as 'module:factory' or "
            f"{PIXEL_PROVIDER_FACTORY_PYTHON_CALLABLE!r}."
        )
    return f"Pixel provider kind must be one of {sorted(PIXEL_PROVIDER_KINDS)}, got {kind!r}."


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def eye_geometry_run_path(run_name: str) -> str:
    if not is_valid_eye_geometry_run_name(run_name):
        raise ValueError(f"Eye-geometry run name {run_name!r} is not canonical.")
    return f"{EYE_GEOMETRY_RUNS_PARENT}/{run_name}"


def is_valid_eye_geometry_run_name(run_name: object) -> bool:
    return isinstance(run_name, str) and _RUN_NAME_RE.fullmatch(run_name) is not None


def default_eye_geometry_run_name(stamp_utc: str, suffix: str | None = None) -> str:
    """``eye_geometry_YYYY-MM-DD_HH-MM-SS[_<8 hex>]`` (subject-shape naming style)."""

    name = f"eye_geometry_{stamp_utc}" + (f"_{suffix}" if suffix else "")
    if not is_valid_eye_geometry_run_name(name):
        raise ValueError(f"Eye-geometry run name {name!r} is not canonical.")
    return name


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _get(group: Any, path: str) -> Any:
    try:
        return group.get(path)
    except Exception:
        return None


def _is_group(node: Any) -> bool:
    return node is not None and hasattr(node, "group_keys")


def _is_array(node: Any) -> bool:
    return node is not None and hasattr(node, "dtype") and hasattr(node, "shape")


def _attrs(node: Any) -> dict[str, Any]:
    return dict(getattr(node, "attrs", {}) or {})


def _pre_release_descriptor_paths(run: Any) -> list[str]:
    """Where a run carries the pre-release ellipse descriptor (empty if nowhere)."""

    paths: list[str] = []
    identity = _attrs(run).get(EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR)
    coordinates = identity.get("coordinates") if isinstance(identity, Mapping) else None
    if (
        isinstance(coordinates, Mapping)
        and coordinates.get("ellipse_descriptor") == EYE_GEOMETRY_PRE_RELEASE_ELLIPSE_DESCRIPTOR
    ):
        paths.append(f"{EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR}.coordinates.ellipse_descriptor")
    for component in EYE_GEOMETRY_COMPONENT_ORDER:
        group = _get(run, f"components/{component}")
        if (
            _is_group(group)
            and _attrs(group).get("ellipse_descriptor") == EYE_GEOMETRY_PRE_RELEASE_ELLIPSE_DESCRIPTOR
        ):
            paths.append(f"components/{component}@ellipse_descriptor")
    return paths


def _stamp_record(node: Any, attr_name: str, record: Mapping[str, Any]) -> str:
    """Write one record and its canonical-JSON digest in a single attrs update."""

    digest = canonical_json_sha256(record)
    node.attrs.update({attr_name: dict(record), attr_name + _DIGEST_SUFFIX: digest})
    return digest


def encode_eye_geometry_reasons(reasons: Sequence[str | None]) -> np.ndarray:
    """Encode per-row reasons with the subject-shape 64-byte codec.

    Success rows pass ``None`` or ``""`` (all zero bytes).  A reason must fit in
    63 bytes; failure reasons outside the recipe's vocabulary are refused.
    """

    out = np.zeros((len(reasons), REASON_BYTES_WIDTH), dtype=np.uint8)
    for row, reason in enumerate(reasons):
        if not reason:
            continue
        if reason not in DARKNESS_WEIGHTED_FAILURE_REASONS:
            raise ValueError(f"Unregistered eye-geometry failure reason {reason!r}.")
        data = str(reason).encode("utf-8")
        if len(data) >= REASON_BYTES_WIDTH:
            raise ValueError(f"Failure reason {reason!r} exceeds the reason width.")
        out[row, : len(data)] = np.frombuffer(data, dtype=np.uint8)
    return out


def eye_geometry_numerical_environment() -> dict[str, str]:
    """OpenCV/NumPy identity of this process; the recipe blur is exact per build."""

    return {
        "opencv_version": str(cv2.__version__),
        "opencv_build_information_sha256": hashlib.sha256(
            cv2.getBuildInformation().encode("utf-8")
        ).hexdigest(),
        "numpy_version": str(np.__version__),
    }


def mask_run_recorded_pixels_sha256(mask_run_group: Any) -> str | None:
    """Return the decoded-pixel digest a raw subject-mask run recorded, or None.

    Reads ``subject_mask_scientific_identity.payload.pixels.decoded_pixels_sha256``
    and the attr ``source_roi_pixels_sha256``; refuses when both exist and differ.
    """

    attrs = _attrs(mask_run_group)
    identity = attrs.get(REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR)
    from_identity = None
    if isinstance(identity, Mapping):
        payload = identity.get("payload")
        pixels = payload.get("pixels") if isinstance(payload, Mapping) else None
        if isinstance(pixels, Mapping):
            from_identity = pixels.get("decoded_pixels_sha256")
    from_attr = attrs.get(MASK_RUN_SOURCE_ROI_PIXELS_SHA256_ATTR)
    values = {v for v in (from_identity, from_attr) if v is not None}
    if not values:
        return None
    if len(values) != 1 or not all(_is_sha256(v) for v in values):
        raise ValueError("Mask run records inconsistent or malformed pixel digests.")
    return values.pop()


# ---------------------------------------------------------------------------
# Pixel digest scopes: which recorded pixel digest covers which refined rows.
#
# One owner for the proof that a consumed pixel row is the row mask inference
# hashed.  The verified pixel reader (``fisheye.shared.eye_geometry_pixel_source``)
# serves pixels in these scopes and the validator re-derives them from the
# source archive, so a pixel binding can only name the scopes, mask runs and
# recorded digests this function finds; nothing is taken from the caller.
# ---------------------------------------------------------------------------

REFINED_RUNS_PARENT = "refined_subject_masks_runs"
RAW_SUBJECT_MASK_RUNS_PARENT = "subject_mask_runs"
GEOMETRY_CROP_REBASE_ATTR = "source_geometry_crop_rebase"

# How a digest scope was traced onto refined-run rows (first applicable wins).
TRACE_REFINED_IDENTITY = "refined_scientific_identity_source_input_binding_v1"
TRACE_REFINED_RAW_CORE_MEMBER = "refined_core_manifest_raw_core_member_v1"
TRACE_REFINED_RECEIPT_WORKERS = "refined_source_validation_receipt_worker_intervals_v1"
TRACE_RAW_RECEIPT_WORKERS = "raw_source_validation_receipt_worker_intervals_v1"
TRACE_SHARD_RUN_PATHS_ATTR = "refined_attr_source_subject_mask_shard_run_paths_v1"
TRACE_SOURCE_RUN_ATTR = "refined_attr_source_subject_mask_run_v1"

# Where a scope's recorded digest was read.
DIGEST_EVIDENCE_MASK_RUN = "mask_run_scientific_identity_or_attr"
DIGEST_EVIDENCE_RECEIPT_WORKER = "mask_run_source_receipt_worker_scientific_identity"
DIGEST_EVIDENCE_NONE = "none_recorded"


class EyeGeometryPixelTraceError(ValueError):
    """Refined rows cannot be mapped onto the mask runs that consumed their pixels."""


@dataclass(frozen=True)
class PixelDigestScope:
    """One recorded digest scope (one inference run) mapped onto refined rows.

    ``mask_run_path`` names the run whose rows ``[mask_row_start,
    mask_row_stop)`` are refined rows ``[row_start, row_stop)``.  It is the
    inference run itself, or an assembled raw run whose receipt worker for
    exactly that interval carries the inference run's digest
    (``digest_evidence``).  ``recorded_pixels_sha256`` is None when nothing
    was recorded or the trace is not proven (``traced`` False, reason in
    ``trace_detail``).
    """

    index: int
    row_start: int
    row_stop: int
    mask_run_path: str
    mask_row_start: int
    mask_row_stop: int
    recorded_pixels_sha256: str | None
    traced: bool
    trace: str
    trace_detail: str | None
    digest_evidence: str
    source_run_path: str
    pixel_crop_run: str
    geometry_crop_run: str

    @property
    def row_count(self) -> int:
        return self.row_stop - self.row_start

    def comparison_fields(self) -> tuple[int, int, str, str | None]:
        return (self.row_start, self.row_stop, self.mask_run_path, self.recorded_pixels_sha256)


@dataclass(frozen=True)
class PixelDigestTrace:
    """Every digest scope of a refined run plus the one pixel crop they read."""

    refined_run_name: str
    row_count: int
    scopes: tuple[PixelDigestScope, ...]
    pixel_crop_run: str
    pixel_contract_name: str
    pixel_crop_group: Any = field(repr=False, compare=False)
    pixel_rows: np.ndarray = field(repr=False, compare=False)

    @property
    def unverified_reason(self) -> str | None:
        if any(not scope.traced for scope in self.scopes):
            return UNVERIFIED_MASK_RUN_DIGEST_SCOPE_NOT_TRACED
        if any(scope.recorded_pixels_sha256 is None for scope in self.scopes):
            return UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST
        return None

    def crop_run_reference(self) -> dict[str, Any]:
        """Reference of the crop run whose pixels the scopes read."""

        return build_crop_run_reference(self.pixel_crop_group, run_id=self.pixel_crop_run)


@dataclass(frozen=True)
class _Candidate:
    row_start: int
    row_stop: int
    mask_run_path: str
    expected_identity_digest: str | None
    trace: str


def archive_path_of(root: Any) -> Path | None:
    """Filesystem root of a local Zarr root group, else None."""

    if str(getattr(root, "path", "") or "").strip("/"):
        return None
    store_root = getattr(getattr(root, "store", None), "root", None)
    return None if store_root is None else Path(str(store_root)).expanduser().resolve()


def _node(root: Any, path: str) -> Any:
    try:
        return root[path]
    except (KeyError, FileNotFoundError, ValueError):
        return None


def _identity_payload(value: Any, *, where: str) -> tuple[Mapping[str, Any], str]:
    if not isinstance(value, Mapping):
        raise EyeGeometryPixelTraceError(f"{where} lacks its scientific identity.")
    payload = value.get("payload")
    digest = value.get("digest")
    if not isinstance(payload, Mapping) or canonical_json_sha256(payload) != digest:
        raise EyeGeometryPixelTraceError(f"{where} scientific identity digest is invalid.")
    return payload, str(digest)


def _source_input_binding(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    pixels = payload.get("pixels")
    binding = pixels.get("source_input_binding") if isinstance(pixels, Mapping) else None
    if isinstance(binding, Mapping) and isinstance(binding.get("run_path"), str):
        return binding
    return None


def _identity_pixels_sha256(payload: Mapping[str, Any]) -> str | None:
    pixels = payload.get("pixels")
    value = pixels.get("decoded_pixels_sha256") if isinstance(pixels, Mapping) else None
    if value is not None and not _is_sha256(value):
        raise EyeGeometryPixelTraceError("A recorded decoded_pixels_sha256 is malformed.")
    return value


def _verified_core_manifest(group: Any, *, where: str) -> Mapping[str, Any] | None:
    manifest = _attrs(group).get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
    if not isinstance(manifest, Mapping):
        return None
    payload = manifest.get("payload")
    if not isinstance(payload, Mapping) or canonical_json_sha256(payload) != manifest.get("payload_digest"):
        raise EyeGeometryPixelTraceError(f"{where} core run_manifest digest is invalid.")
    return manifest


def _receipt_workers(archive: Path | None, group: Any, *, where: str) -> list[Mapping[str, Any]] | None:
    """Workers of the run's receipt-bound source-validation receipt, or None."""

    manifest = _verified_core_manifest(group, where=where)
    if manifest is None:
        return None
    source = manifest["payload"].get("source")
    if not isinstance(source, Mapping) or not isinstance(source.get("validation_receipt"), Mapping):
        return None
    if archive is None:
        raise EyeGeometryPixelTraceError(
            f"{where} binds a source-validation receipt, but the archive path is unknown."
        )
    try:
        receipt = read_persisted_subject_mask_core_source_receipt(archive, manifest)
    except (OSError, ValueError) as exc:
        raise EyeGeometryPixelTraceError(f"{where} source receipt is unusable: {exc}") from exc
    evidence = receipt["payload"].get("producer_evidence")
    workers = evidence.get("workers") if isinstance(evidence, Mapping) else None
    if not isinstance(workers, list) or not workers:
        return None
    return workers


def _worker_interval(worker: Mapping[str, Any]) -> tuple[int, int]:
    interval = worker.get("global_row_interval")
    if not isinstance(interval, Mapping):
        raise EyeGeometryPixelTraceError("Receipt worker lacks global_row_interval.")
    start, stop = interval.get("start_row"), interval.get("stop_row")
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop:
        raise EyeGeometryPixelTraceError("Receipt worker global_row_interval is malformed.")
    return start, stop


def _require_tiled(intervals: Sequence[tuple[int, int]], start: int, stop: int) -> None:
    cursor = start
    for lo, hi in intervals:
        if lo != cursor or hi <= lo:
            raise EyeGeometryPixelTraceError("Digest scopes do not tile the refined rows in order.")
        cursor = hi
    if cursor != stop:
        raise EyeGeometryPixelTraceError(f"Digest scopes end at row {cursor}, not {stop}.")


def _refined_raw_core_member(root: Any, refined: Any) -> str | None:
    """Raw core member a bundle-published refined core manifest binds, digest-checked."""

    manifest = _verified_core_manifest(refined, where="Refined run")
    if manifest is None:
        return None
    dependencies = manifest["payload"].get("coordinate_dependencies")
    document = dependencies.get("document") if isinstance(dependencies, Mapping) else None
    raw_core = document.get("raw_core") if isinstance(document, Mapping) else None
    if not isinstance(raw_core, Mapping):
        return None
    run_id = raw_core.get("run_id")
    digest = raw_core.get("manifest_payload_digest")
    if not isinstance(run_id, str) or not run_id or "/" in run_id or not _is_sha256(digest):
        raise EyeGeometryPixelTraceError("Refined core manifest binds a malformed raw_core member.")
    path = f"{RAW_SUBJECT_MASK_RUNS_PARENT}/{run_id}"
    raw = _node(root, path)
    if not _is_group(raw):
        raise EyeGeometryPixelTraceError(f"Raw core member {path!r} bound by the refined run is absent.")
    raw_manifest = _verified_core_manifest(raw, where=f"Raw core member {path!r}")
    if raw_manifest is None or raw_manifest.get("payload_digest") != digest:
        raise EyeGeometryPixelTraceError(
            f"Raw core member {path!r} differs from the one the refined core manifest binds."
        )
    return path


def _refined_worker_bindings(workers: Sequence[Mapping[str, Any]]) -> list[tuple[int, int, str, str | None]]:
    out = []
    for worker in workers:
        start, stop = _worker_interval(worker)
        payload, _digest = _identity_payload(worker.get("scientific_identity"), where="Refined receipt worker")
        binding = _source_input_binding(payload)
        if binding is None:
            raise EyeGeometryPixelTraceError("Refined receipt worker lacks source_input_binding.")
        expected = binding.get("scientific_identity_digest")
        out.append((start, stop, str(binding["run_path"]), None if expected is None else str(expected)))
    return out


def _legacy_mask_source_crop_run(attrs: Mapping[str, Any]) -> str:
    """Crop run of a mask run that predates its scientific identity (and pixel digest).

    Runs with an identity bind the crop run digest-verified in ``crop.run_id``;
    only identity-less historical runs fall back to this lineage attr.
    """

    return str(attrs.get("source_crop_run") or "")


def _candidates(root: Any, archive: Path | None, refined: Any, row_count: int) -> tuple[list[_Candidate], list | None]:
    """Refined-row intervals and the mask runs that produced them, in trace order."""

    identity = _attrs(refined).get(REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR)
    if identity is not None:
        payload, _digest = _identity_payload(identity, where="Refined run")
        binding = _source_input_binding(payload)
        if binding is not None:
            expected = binding.get("scientific_identity_digest")
            return [
                _Candidate(0, row_count, str(binding["run_path"]),
                           None if expected is None else str(expected), TRACE_REFINED_IDENTITY)
            ], None
    refined_workers = _receipt_workers(archive, refined, where="Refined run")
    raw_core = _refined_raw_core_member(root, refined)
    if raw_core is not None:
        return [_Candidate(0, row_count, raw_core, None, TRACE_REFINED_RAW_CORE_MEMBER)], refined_workers
    if refined_workers is not None:
        return [
            _Candidate(start, stop, path, expected, TRACE_REFINED_RECEIPT_WORKERS)
            for start, stop, path, expected in _refined_worker_bindings(refined_workers)
        ], None
    shard_paths = _attrs(refined).get("source_subject_mask_shard_run_paths")
    if isinstance(shard_paths, list) and shard_paths:
        return _shard_list_candidates(root, refined, [str(p) for p in shard_paths]), None
    source_run = _attrs(refined).get("source_subject_mask_run")
    if isinstance(source_run, str) and source_run:
        return [
            _Candidate(0, row_count, f"{RAW_SUBJECT_MASK_RUNS_PARENT}/{source_run}", None, TRACE_SOURCE_RUN_ATTR)
        ], None
    raise EyeGeometryPixelTraceError("Refined run records no traceable raw subject-mask source.")


def _shard_list_candidates(root: Any, refined: Any, shard_paths: Sequence[str]) -> list[_Candidate]:
    """Place each historical shard by locating its instance keys in refined order."""

    refined_keys = np.asarray(refined["instance_key"][:], dtype=np.uint64)
    order = np.argsort(refined_keys, kind="stable")
    sorted_keys = refined_keys[order]
    placed = []
    for path in shard_paths:
        shard = _node(root, path)
        if not _is_group(shard):
            raise EyeGeometryPixelTraceError(f"Shard run {path!r} is absent.")
        keys = np.asarray(shard["instance_key"][:], dtype=np.uint64)
        positions = np.searchsorted(sorted_keys, keys)
        if keys.size == 0 or np.any(positions >= sorted_keys.size) or not np.array_equal(sorted_keys[positions], keys):
            raise EyeGeometryPixelTraceError(f"Shard run {path!r} rows are not all in the refined run.")
        rows = order[positions]
        start = int(rows[0])
        if not np.array_equal(rows, np.arange(start, start + rows.size)):
            raise EyeGeometryPixelTraceError(f"Shard run {path!r} rows are not one contiguous refined interval.")
        placed.append(_Candidate(start, start + int(rows.size), path, None, TRACE_SHARD_RUN_PATHS_ATTR))
    return sorted(placed, key=lambda item: item.row_start)


@dataclass(frozen=True)
class _ScopeSource:
    """A candidate resolved to the group that carries its digest evidence."""

    row_start: int
    row_stop: int
    mask_run_path: str
    mask_row_start: int
    mask_row_stop: int
    recorded: str | None
    evidence: str
    payload: Mapping[str, Any]
    source_run_path: str
    source_identity_digest: str | None
    trace: str
    mask_run_rows: int


def _mask_run_digest(mask: Any, mask_path: str) -> str | None:
    try:
        return mask_run_recorded_pixels_sha256(mask)
    except ValueError as exc:
        raise EyeGeometryPixelTraceError(f"Mask run {mask_path!r}: {exc}") from exc


def _resolve_candidate(root: Any, archive: Path | None, candidate: _Candidate) -> list[_ScopeSource]:
    """Resolve one candidate to digest evidence; expand an assembled raw run by its workers."""

    path = candidate.mask_run_path
    mask = _node(root, path)
    if not _is_group(mask):
        raise EyeGeometryPixelTraceError(
            f"Mask run {path!r} that consumed rows [{candidate.row_start}, {candidate.row_stop}) is absent."
        )
    attrs = _attrs(mask)
    identity = attrs.get(REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR)
    payload: Mapping[str, Any] = {}
    digest = None
    if identity is not None:
        payload, digest = _identity_payload(identity, where=f"Mask run {path!r}")
        if candidate.expected_identity_digest is not None and digest != candidate.expected_identity_digest:
            raise EyeGeometryPixelTraceError(
                f"Mask run {path!r} identity {digest} is not the bound source {candidate.expected_identity_digest}."
            )
    elif candidate.expected_identity_digest is not None:
        raise EyeGeometryPixelTraceError(f"Mask run {path!r} lacks the bound scientific identity.")
    recorded = _mask_run_digest(mask, path)
    rows = candidate.row_stop - candidate.row_start
    direct = _ScopeSource(
        candidate.row_start, candidate.row_stop, path, 0, rows, recorded,
        DIGEST_EVIDENCE_MASK_RUN if recorded is not None else DIGEST_EVIDENCE_NONE,
        payload, path, digest, candidate.trace, rows,
    )
    if identity is not None or recorded is not None:
        return [direct]
    workers = _receipt_workers(archive, mask, where=f"Mask run {path!r}")
    if workers is None:
        return [direct]
    # An assembled raw run keeps the per-inference-run digests only in the
    # worker entries of its receipt-bound source-validation receipt, each with
    # the interval (in this run's rows) that inference run produced.
    parts: list[_ScopeSource] = []
    intervals = []
    for worker in workers:
        lo, hi = _worker_interval(worker)
        intervals.append((lo, hi))
        worker_payload, worker_digest = _identity_payload(
            worker.get("scientific_identity"), where=f"Receipt worker of {path!r}"
        )
        worker_recorded = _identity_pixels_sha256(worker_payload)
        worker_path = str(worker.get("run_path") or "")
        shard = _node(root, worker_path) if worker_path else None
        if _is_group(shard):
            # The inference run is in this archive: it is the evidence, and it
            # must be the run the receipt worker names.
            shard_identity = _attrs(shard).get(REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR)
            shard_payload, shard_digest = _identity_payload(shard_identity, where=f"Mask run {worker_path!r}")
            shard_recorded = _mask_run_digest(shard, worker_path)
            if shard_digest != worker_digest or shard_recorded != worker_recorded:
                raise EyeGeometryPixelTraceError(
                    f"Mask run {worker_path!r} differs from the receipt worker of {path!r} that names it."
                )
            parts.append(
                _ScopeSource(
                    candidate.row_start + lo, candidate.row_start + hi, worker_path, 0, hi - lo,
                    shard_recorded,
                    DIGEST_EVIDENCE_MASK_RUN if shard_recorded is not None else DIGEST_EVIDENCE_NONE,
                    shard_payload, worker_path, shard_digest, TRACE_RAW_RECEIPT_WORKERS, hi - lo,
                )
            )
        else:
            parts.append(
                _ScopeSource(
                    candidate.row_start + lo, candidate.row_start + hi, path, lo, hi,
                    worker_recorded,
                    DIGEST_EVIDENCE_RECEIPT_WORKER if worker_recorded is not None else DIGEST_EVIDENCE_NONE,
                    worker_payload, worker_path or path, worker_digest, TRACE_RAW_RECEIPT_WORKERS, rows,
                )
            )
    _require_tiled(intervals, 0, rows)
    return parts


def _cross_check_refined_workers(
    sources: Sequence[_ScopeSource], refined_workers: Sequence[Mapping[str, Any]]
) -> None:
    """Each refined receipt worker must name the inference run its scope came from."""

    by_interval = {(item.row_start, item.row_stop): item for item in sources}
    for start, stop, run_path, expected in _refined_worker_bindings(refined_workers):
        item = by_interval.get((start, stop))
        if (
            item is None
            or item.source_run_path != run_path
            or (expected is not None and item.source_identity_digest != expected)
        ):
            raise EyeGeometryPixelTraceError(
                f"Refined receipt worker rows [{start}, {stop}) bound to {run_path!r} do not match "
                "a digest scope of the raw core member."
            )


def _scope_crops(root: Any, source: _ScopeSource) -> tuple[str, str, Any]:
    """(pixel crop run, geometry crop run, mask group) of one scope."""

    mask = root[source.mask_run_path]
    attrs = _attrs(mask)
    crop = source.payload.get("crop") if isinstance(source.payload.get("crop"), Mapping) else {}
    geometry = str(crop.get("run_id") or "") if source.payload else _legacy_mask_source_crop_run(attrs)
    pixel = str(attrs.get("source_pixel_crop_run") or geometry)
    if not pixel:
        raise EyeGeometryPixelTraceError(f"Mask run {source.mask_run_path!r} records no source crop run.")
    return pixel, geometry, mask


def _trace_detail(
    mask: Any,
    source: _ScopeSource,
    refined_keys: np.ndarray,
    pixel_rows: np.ndarray,
    pixel_crop: str,
    geometry_crop: str,
) -> str | None:
    """None when the recorded digest provably covers these rows in this order."""

    if "instance_key" not in mask or "source_crop_row_ids" not in mask:
        return "mask run lacks instance_key/source_crop_row_ids"
    lo, hi = source.mask_row_start, source.mask_row_stop
    keys = mask["instance_key"]
    if int(keys.shape[0]) != source.mask_run_rows:
        return "mask run row count differs from the traced rows"
    mask_keys = np.asarray(keys[lo:hi], dtype=np.uint64)
    if not np.array_equal(mask_keys, refined_keys):
        return "mask run rows differ from the refined interval by instance_key"
    pixels = source.payload.get("pixels") if isinstance(source.payload.get("pixels"), Mapping) else {}
    decoded_shape = pixels.get("decoded_shape")
    if isinstance(decoded_shape, list) and decoded_shape and int(decoded_shape[0]) != refined_keys.size:
        return "recorded decoded_shape row count differs from the interval"
    mask_crop_rows = np.asarray(mask["source_crop_row_ids"][lo:hi], dtype=np.int64)
    if pixel_crop == geometry_crop:
        if not np.array_equal(mask_crop_rows, pixel_rows):
            return "mask source_crop_row_ids differ from the pixel crop rows"
        return None
    rebase = _attrs(mask).get(GEOMETRY_CROP_REBASE_ATTR)
    if lo != 0 or not isinstance(rebase, Mapping) or (
        rebase.get("pixel_source_crop_run") != pixel_crop
        or rebase.get("geometry_crop_run") != geometry_crop
        or rebase.get("row_count") != int(refined_keys.size)
    ):
        return "geometry rebase evidence is absent or binds other crops"
    mapping = np.ascontiguousarray(np.column_stack((pixel_rows, mask_crop_rows)).astype("<i8", copy=False))
    if hashlib.sha256(mapping.view(np.uint8)).hexdigest() != rebase.get("row_mapping_sha256"):
        return "geometry rebase row mapping differs from the instance-key mapping"
    return None


def trace_pixel_digest_scopes(
    root: Any, refined_run_name: str, *, archive_path: str | Path | None = None
) -> PixelDigestTrace:
    """Map every refined row onto the recorded pixel digest that covers it.

    Scopes are found in this order (the first that applies is used):

    1. the refined run's scientific identity ``pixels.source_input_binding``
       (one scope, the bound identity digest must match the mask run's);
    2. the raw core member the refined core ``run_manifest`` binds in
       ``coordinate_dependencies.document.raw_core`` (bundle publication;
       manifest payload digest checked).  When the refined run also has
       receipt workers, each must name the inference run of exactly one
       scope (interval, run path and identity digest);
    3. the refined run's receipt-bound source-validation receipt workers (one
       scope per ``global_row_interval``, mask run from each worker's
       ``source_input_binding``);
    4. the historical ``source_subject_mask_shard_run_paths`` attr, placed by
       instance key; 5. the ``source_subject_mask_run`` attr.

    A mask run that records neither an identity nor a digest but has receipt
    workers (an assembled raw run) is expanded into one scope per worker.  A
    worker's inference run that is present in the archive is named and is the
    evidence (it must match the worker); otherwise the assembled run is named
    with the worker's interval and the worker's identity digest is the
    evidence.  A scope is traced only when the named rows equal the refined
    interval by ``instance_key`` and their crop rows equal the pixel crop rows
    (or the recorded geometry rebase reproduces the mapping); otherwise its
    recorded digest is dropped and it is labelled not traced.  Every scope
    must read one pixel crop run under one admitted pixel contract.
    """

    if not isinstance(refined_run_name, str) or not refined_run_name or "/" in refined_run_name:
        raise EyeGeometryPixelTraceError("Refined run name must be one exact child name.")
    archive = Path(archive_path).expanduser().resolve() if archive_path is not None else archive_path_of(root)
    refined = _node(root, f"{REFINED_RUNS_PARENT}/{refined_run_name}")
    if not _is_group(refined):
        raise EyeGeometryPixelTraceError(f"Refined run {refined_run_name!r} does not exist.")
    refined_keys = np.asarray(refined["instance_key"][:], dtype=np.uint64).reshape(-1)
    row_count = int(refined_keys.size)
    candidates, refined_workers = _candidates(root, archive, refined, row_count)
    _require_tiled([(c.row_start, c.row_stop) for c in candidates], 0, row_count)
    sources = [part for candidate in candidates for part in _resolve_candidate(root, archive, candidate)]
    _require_tiled([(s.row_start, s.row_stop) for s in sources], 0, row_count)
    if refined_workers is not None:
        _cross_check_refined_workers(sources, refined_workers)

    crops: dict[str, tuple[Any, np.ndarray, np.ndarray]] = {}
    contract_names: set[str] = set()
    scopes: list[PixelDigestScope] = []
    pixel_rows: list[np.ndarray] = []
    for index, source in enumerate(sources):
        pixel_crop, geometry_crop, mask = _scope_crops(root, source)
        if pixel_crop not in crops:
            group = _node(root, f"crop_runs/{pixel_crop}")
            if not _is_group(group):
                raise EyeGeometryPixelTraceError(f"Pixel crop run {pixel_crop!r} is absent.")
            keys = np.asarray(group["instance_key"][:], dtype=np.uint64)
            order = np.argsort(keys, kind="stable")
            sorted_keys = keys[order]
            if sorted_keys.size and np.any(sorted_keys[1:] == sorted_keys[:-1]):
                raise EyeGeometryPixelTraceError(f"Pixel crop run {pixel_crop!r} instance keys are not unique.")
            crops[pixel_crop] = (group, sorted_keys, order)
        group, sorted_keys, order = crops[pixel_crop]
        try:
            required = authoritative_crop_roi_pixel_contract(group, run_id=pixel_crop)
        except ValueError as exc:
            raise EyeGeometryPixelTraceError(f"Pixel crop run {pixel_crop!r}: {exc}") from exc
        contract_name = None if required is None else required.get("name")
        pixels = source.payload.get("pixels") if isinstance(source.payload.get("pixels"), Mapping) else {}
        contract = pixels.get("pixel_contract")
        recorded_contract = (
            contract.get("name") if isinstance(contract, Mapping) and contract.get("name") is not None
            else _attrs(mask).get("source_roi_pixel_contract_name")
        )
        # A mask run that predates contract recording inherits its crop's
        # authority; a recorded contract must equal it.
        if contract_name not in ADMITTED_PIXEL_CONTRACT_NAMES or (
            recorded_contract is not None and recorded_contract != contract_name
        ):
            raise EyeGeometryPixelTraceError(
                f"Mask run {source.mask_run_path!r} pixel contract {recorded_contract!r} and crop "
                f"{pixel_crop!r} authority {contract_name!r} are not one admitted contract."
            )
        contract_names.add(str(contract_name))
        interval_keys = refined_keys[source.row_start : source.row_stop]
        positions = np.searchsorted(sorted_keys, interval_keys)
        if np.any(positions >= sorted_keys.size) or not np.array_equal(sorted_keys[positions], interval_keys):
            raise EyeGeometryPixelTraceError(
                f"Pixel crop {pixel_crop!r} lacks rows of refined interval [{source.row_start}, {source.row_stop})."
            )
        rows = np.asarray(order[positions], dtype=np.int64)
        detail = _trace_detail(mask, source, interval_keys, rows, pixel_crop, geometry_crop)
        scopes.append(
            PixelDigestScope(
                index=index,
                row_start=source.row_start,
                row_stop=source.row_stop,
                mask_run_path=source.mask_run_path,
                mask_row_start=source.mask_row_start,
                mask_row_stop=source.mask_row_stop,
                recorded_pixels_sha256=source.recorded if detail is None else None,
                traced=detail is None,
                trace=source.trace,
                trace_detail=detail,
                digest_evidence=source.evidence,
                source_run_path=source.source_run_path,
                pixel_crop_run=pixel_crop,
                geometry_crop_run=geometry_crop,
            )
        )
        pixel_rows.append(rows)
    if len(crops) != 1 or len(contract_names) != 1:
        raise EyeGeometryPixelTraceError(
            "Digest scopes read pixels from more than one crop run or pixel contract; "
            "the pixel binding carries exactly one of each."
        )
    pixel_crop = next(iter(crops))
    return PixelDigestTrace(
        refined_run_name=refined_run_name,
        row_count=row_count,
        scopes=tuple(scopes),
        pixel_crop_run=pixel_crop,
        pixel_contract_name=next(iter(contract_names)),
        pixel_crop_group=crops[pixel_crop][0],
        pixel_rows=np.concatenate(pixel_rows) if pixel_rows else np.zeros(0, np.int64),
    )


# ---------------------------------------------------------------------------
# Binding record builders (used by the producer, the fixture and the validator)
# ---------------------------------------------------------------------------


def _refined_manifest_reference(refined_group: Any) -> dict[str, Any]:
    manifest = _attrs(refined_group).get(SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE)
    if not isinstance(manifest, Mapping):
        raise ValueError("Refined run lacks its core run_manifest.")
    payload = manifest.get("payload")
    digest = manifest.get("payload_digest")
    if (
        manifest.get("schema_id") != SUBJECT_MASK_CORE_RUN_MANIFEST_SCHEMA_ID
        or not isinstance(payload, Mapping)
        or not _is_sha256(digest)
        or canonical_json_sha256(payload) != digest
    ):
        raise ValueError("Refined run core run_manifest digest is invalid.")
    return {
        "schema_id": manifest.get("schema_id"),
        "schema_version": manifest.get("schema_version"),
        "payload_digest": digest,
    }


def _refined_identity_digest(refined_group: Any) -> str | None:
    identity = _attrs(refined_group).get(REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR)
    if identity is None:
        return None
    if not isinstance(identity, Mapping) or not _is_sha256(identity.get("digest")):
        raise ValueError("Refined run scientific identity is malformed.")
    payload = identity.get("payload")
    if not isinstance(payload, Mapping) or canonical_json_sha256(payload) != identity["digest"]:
        raise ValueError("Refined run scientific identity digest is stale.")
    return str(identity["digest"])


def build_refined_source_binding(
    root: Any, refined_run_name: str, *, bundle_id: str | None = None
) -> dict[str, Any]:
    """Bind ``refined_subject_masks_runs/<name>`` by its persisted digests."""

    if not isinstance(refined_run_name, str) or not refined_run_name or "/" in refined_run_name:
        raise ValueError("Refined run name must be one exact child name.")
    run_path = f"refined_subject_masks_runs/{refined_run_name}"
    group = _get(root, run_path)
    if not _is_group(group):
        raise ValueError(f"Refined run {run_path!r} does not exist.")
    return {
        "schema_id": EYE_GEOMETRY_REFINED_SOURCE_SCHEMA_ID,
        "schema_version": EYE_GEOMETRY_RECORD_SCHEMA_VERSION,
        "run_name": refined_run_name,
        "run_path": run_path,
        "anchor": REFINED_ANCHOR_CORE_RUN_MANIFEST,
        "run_manifest": _refined_manifest_reference(group),
        "scientific_identity_digest": _refined_identity_digest(group),
        "source_subject_mask_bundle_id": bundle_id,
    }


def build_pixel_source_binding(
    *,
    pixel_contract_name: str,
    crop_run_reference: Mapping[str, Any],
    comparisons: Sequence[Mapping[str, Any]],
    unverified_reason: str | None = None,
    decode_backend: str | None = None,
) -> dict[str, Any]:
    """Bind the consumed pixels to the mask run(s)' recorded pixel digest(s).

    Each comparison is ``{row_start, row_stop, mask_run_path,
    mask_run_recorded_pixels_sha256 (or None), consumed_pixels_sha256}`` in
    eye-geometry row space; the comparisons are exactly the digest scopes of
    :func:`trace_pixel_digest_scopes`.  ``pixels_verified`` is derived: every
    recorded digest present and equal to the consumed digest.  A mismatch is
    refused.

    ``crop_run_reference`` is the reference (``build_crop_run_reference``) of
    the crop run whose PIXELS were read, which for a geometry-rebased or
    hybrid recording is the pixel crop run, not the refined run's geometry
    crop.  ``decode_backend`` is one of :data:`PIXEL_DECODE_BACKENDS`.
    """

    rows = [
        {
            "row_start": int(item["row_start"]),
            "row_stop": int(item["row_stop"]),
            "mask_run_path": str(item["mask_run_path"]),
            "mask_run_recorded_pixels_sha256": item.get("mask_run_recorded_pixels_sha256"),
            "consumed_pixels_sha256": item["consumed_pixels_sha256"],
        }
        for item in comparisons
    ]
    for item in rows:
        recorded = item["mask_run_recorded_pixels_sha256"]
        if recorded is not None and recorded != item["consumed_pixels_sha256"]:
            raise ValueError(
                "Consumed pixels differ from the mask run's recorded digest; refusing."
            )
    if decode_backend not in PIXEL_DECODE_BACKENDS:
        raise ValueError(
            f"decode_backend must be one of {sorted(PIXEL_DECODE_BACKENDS)}, got {decode_backend!r}."
        )
    verified = bool(rows) and all(
        item["mask_run_recorded_pixels_sha256"] is not None for item in rows
    )
    if verified and unverified_reason is not None:
        raise ValueError("A verified pixel binding carries no unverified_reason.")
    if not verified and unverified_reason not in PIXELS_UNVERIFIED_REASONS:
        raise ValueError(
            f"An unverified pixel binding needs a reason from {sorted(PIXELS_UNVERIFIED_REASONS)}."
        )
    return {
        "schema_id": EYE_GEOMETRY_PIXEL_SOURCE_SCHEMA_ID,
        "schema_version": EYE_GEOMETRY_RECORD_SCHEMA_VERSION,
        "pixel_contract_name": str(pixel_contract_name),
        "value_mapping": PIXEL_VALUE_MAPPING,
        "crop_run_reference": dict(crop_run_reference),
        "decode_backend": str(decode_backend),
        "digest_grammar": PIXEL_DIGEST_GRAMMAR,
        "comparisons": rows,
        "pixels_verified": verified,
        "unverified_reason": unverified_reason,
    }


def build_row_identity_binding(run: Any, root: Any, *, source_root: Any | None = None) -> dict[str, Any]:
    """Digest the carried row arrays and reference the refined frame offsets.

    The refined run is read from ``source_root`` (default ``root``).
    """

    refined_name = _attrs(run).get("source_refined_subject_masks_run")
    refined = _get(root if source_root is None else source_root, f"refined_subject_masks_runs/{refined_name}")
    offsets = _get(refined, "frame_row_offsets") if _is_group(refined) else None
    return {
        "schema_id": EYE_GEOMETRY_ROW_IDENTITY_SCHEMA_ID,
        "schema_version": EYE_GEOMETRY_RECORD_SCHEMA_VERSION,
        "row_count": int(run["instance_key"].shape[0]),
        "row_order": "refined_subject_mask_row_order",
        "row_identity_contract_sha256": _attrs(run).get(ROW_IDENTITY_CONTRACT_DIGEST_ATTR),
        "carried_arrays": {
            spec.relative_path: array_payload_sha256(run[spec.relative_path])
            for spec in _ROW_ARRAYS
        },
        "source_refined_frame_row_offsets_sha256": (
            array_payload_sha256(offsets) if _is_array(offsets) else None
        ),
    }


def build_coordinates_binding(source_camera_offsets_xy: Any) -> dict[str, Any]:
    """Bind the exact float64 ``[row, 2]`` ROI-to-camera offsets added to centres.

    Obtain them from the refined coordinate authority
    (``require_translation_only_refined_placement`` or the bundle source's
    ``translation_offsets()``) and apply them with
    ``project_subject_shape_ellipses``; this record only binds them.
    """

    offsets = np.ascontiguousarray(source_camera_offsets_xy, dtype=np.float64)
    if offsets.ndim != 2 or offsets.shape[1] != 2 or not np.isfinite(offsets).all():
        raise ValueError("Source-camera offsets must be finite float64 [row, 2].")
    return {
        "ellipse_descriptor": dict(EYE_GEOMETRY_ELLIPSE_DESCRIPTOR),
        "center_coordinate_space": ELLIPSE_CENTER_COORDINATE_SPACE,
        "transform_policy": ELLIPSE_TRANSFORM_POLICY,
        "ellipse_policy": ELLIPSE_CENTER_TRANSLATION_POLICY,
        "source_camera_offsets": {
            "dtype": offsets.dtype.str,
            "shape": [int(v) for v in offsets.shape],
            "content_sha256": array_values_sha256(offsets),
        },
    }


def build_eye_geometry_scientific_identity(
    *,
    recipe: DarknessWeightedEyeGeometryRecipe,
    refined_source: Mapping[str, Any],
    pixel_source: Mapping[str, Any],
    row_identity: Mapping[str, Any],
    coordinates: Mapping[str, Any],
    pixel_provider: Mapping[str, Any],
    numerical_environment: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Science-facing identity; excludes owner, commit, timings and layout.

    ``pixel_provider`` is :func:`build_pixel_provider_record` of the provider
    the producer actually used.
    """

    registered = registered_eye_geometry_recipe(recipe.recipe_id)
    if registered != recipe:
        raise ValueError("Recipe values differ from the registered recipe of that id.")
    problem = _pixel_provider_record_problem(pixel_provider)
    if problem is not None:
        raise ValueError(problem)
    return {
        "schema_id": EYE_GEOMETRY_SCIENTIFIC_IDENTITY_SCHEMA_ID,
        "schema_version": EYE_GEOMETRY_RECORD_SCHEMA_VERSION,
        "method": EYE_GEOMETRY_METHOD,
        "method_version": EYE_GEOMETRY_METHOD_VERSION,
        "component_order": list(EYE_GEOMETRY_COMPONENT_ORDER),
        "recipe": {
            "recipe_id": recipe.recipe_id,
            "recipe_sha256": recipe.digest,
            "record": recipe.record(),
        },
        "refined_source": dict(refined_source),
        "pixel_source": dict(pixel_source),
        "pixel_provider": dict(pixel_provider),
        "row_identity": dict(row_identity),
        "coordinates": dict(coordinates),
        "numerical_environment": dict(
            numerical_environment or eye_geometry_numerical_environment()
        ),
    }


def build_eye_geometry_execution_record(
    *, producing_commit: str, producing_commit_dirty: bool, fisheye_version: str | None
) -> dict[str, Any]:
    """Execution attestation (sealed by the manifest, not scientific identity)."""

    return {
        "schema_id": EYE_GEOMETRY_EXECUTION_SCHEMA_ID,
        "schema_version": EYE_GEOMETRY_RECORD_SCHEMA_VERSION,
        "producing_commit": producing_commit,
        "producing_commit_dirty": bool(producing_commit_dirty),
        "fisheye_version": fisheye_version,
    }


# ---------------------------------------------------------------------------
# Writer mechanics (layout owner): create, row identity, manifest, seal
# ---------------------------------------------------------------------------


def _component_attrs(component: str, recipe: DarknessWeightedEyeGeometryRecipe) -> dict[str, Any]:
    return {
        "component_name": component,
        "source_mask_component": component,
        "geometry_schema_id": EYE_GEOMETRY_COMPONENT_SCHEMA_ID,
        "geometry_method": EYE_GEOMETRY_METHOD,
        "ellipse_method": recipe.recipe_id,
        "ellipse_recipe_sha256": recipe.digest,
        "ellipse_descriptor": dict(EYE_GEOMETRY_ELLIPSE_DESCRIPTOR),
        "ellipse_center_coordinate_space": ELLIPSE_CENTER_COORDINATE_SPACE,
        "ellipse_center_translation_policy": ELLIPSE_CENTER_TRANSLATION_POLICY,
        "reason_encoding": REASON_ENCODING,
        "reason_bytes_width": REASON_BYTES_WIDTH,
        "reason_bytes_null_terminated": True,
    }


def require_eye_geometry_runs_parent(root: Any) -> Any:
    return require_runs_parent(root, EYE_GEOMETRY_RUNS_PARENT)


def create_eye_geometry_run_group(
    root: Any,
    run_name: str,
    *,
    row_count: int,
    owner_uuid: str,
    refined_run_name: str,
    recipe: DarknessWeightedEyeGeometryRecipe,
) -> Any:
    """Create a new running, selector-ineligible run with every array in final layout.

    Arrays start at their fill values; producers write whole shards
    (:func:`eye_geometry_write_row_block`).  Refuses an existing run name.
    """

    path = eye_geometry_run_path(run_name)
    if not isinstance(owner_uuid, str) or _OWNER_RE.fullmatch(owner_uuid) is None:
        raise ValueError("owner_uuid must be 32 lowercase hex characters (uuid4().hex).")
    registered_eye_geometry_recipe(recipe.recipe_id)
    parent = require_eye_geometry_runs_parent(root)
    if run_name in parent:
        raise ValueError(f"Eye-geometry run {path!r} already exists.")
    run = parent.create_group(run_name)
    mark_run_started(run, run_name=run_name, stage=EYE_GEOMETRY_STAGE_NAME)
    run.attrs.update(
        {
            "schema_id": EYE_GEOMETRY_RUN_SCHEMA_ID,
            "schema_version": EYE_GEOMETRY_RUN_SCHEMA_VERSION,
            "method": EYE_GEOMETRY_METHOD,
            "method_version": EYE_GEOMETRY_METHOD_VERSION,
            "component_names": list(EYE_GEOMETRY_COMPONENT_ORDER),
            "source_refined_subject_masks_run": refined_run_name,
            "stage_selector_eligible": False,
            EYE_GEOMETRY_OWNER_ATTR: owner_uuid,
        }
    )
    for component in EYE_GEOMETRY_COMPONENT_ORDER:
        group = run.require_group("components").require_group(component)
        group.attrs.update(_component_attrs(component, recipe))
    for spec in EYE_GEOMETRY_ARRAY_SPECS:
        chunks, shards = eye_geometry_array_layout(spec.relative_path, row_count)
        parent_path, _, name = spec.relative_path.rpartition("/")
        target = run[parent_path] if parent_path else run
        target.create_array(
            name,
            shape=spec.shape(row_count),
            dtype=spec.dtype,
            chunks=chunks,
            shards=shards,
            fill_value=spec.fill_value,
        )
    return run


def write_eye_geometry_row_identity(
    run: Any,
    *,
    instance_key: Any,
    source_crop_row_ids: Any,
    source_acquisition_frame_index: Any,
) -> str:
    """Write the carried row arrays and stamp the row-identity contract.

    The contract is ``observation_instance`` over ``instance_key``, so its digest
    equals subject shape's for the same refined rows.  Returns that digest.
    """

    keys = np.asarray(instance_key)
    if keys.dtype != np.dtype("uint64"):
        raise ValueError("instance_key must be uint64.")
    values = {
        "instance_key": keys,
        "source_crop_row_ids": np.asarray(source_crop_row_ids, dtype=np.int64),
        "source_acquisition_frame_index": np.asarray(
            source_acquisition_frame_index, dtype=np.int64
        ),
    }
    for name, value in values.items():
        if tuple(value.shape) != tuple(run[name].shape):
            raise ValueError(f"{name} shape {value.shape} differs from the run's rows.")
        run[name][...] = value
    bound = stamp_and_bind_row_identity_contract(
        run,
        run["instance_key"],
        contract=build_row_identity_contract(domain=OBSERVATION_INSTANCE_DOMAIN, values=keys),
    )
    return bound.record_sha256


def _array_entry(run: Any, relative_path: str) -> dict[str, Any]:
    node = run[relative_path]
    return {
        "array_ref": f"/{canonical_node_path(node)}",
        "relative_ref": relative_path,
        "dtype": np.dtype(node.dtype).str,
        "shape": [int(v) for v in node.shape],
        "content_sha256": array_payload_sha256(node),
        "canonicalization": ARRAY_PAYLOAD_CANONICALIZATION,
    }


def build_eye_geometry_run_manifest(run: Any) -> dict[str, Any]:
    """Publication seal: identity/execution digests and every array's content digest."""

    return _build_manifest(run, lambda path: _array_entry(run, path))


def _metadata_manifest(run: Any, stored: Mapping[str, Any]) -> dict[str, Any]:
    """The manifest rebuilt from metadata alone: each array entry's
    ``content_sha256`` is the stored one (not recomputed); every other field,
    including dtype and shape, comes from the persisted run."""

    stored_arrays = stored.get("arrays")
    stored_arrays = stored_arrays if isinstance(stored_arrays, Mapping) else {}

    def entry(path: str) -> dict[str, Any]:
        node = run[path]
        stored_entry = stored_arrays.get(path)
        return {
            "array_ref": f"/{canonical_node_path(node)}",
            "relative_ref": path,
            "dtype": np.dtype(node.dtype).str,
            "shape": [int(v) for v in node.shape],
            "content_sha256": (
                stored_entry.get("content_sha256") if isinstance(stored_entry, Mapping) else None
            ),
            "canonicalization": ARRAY_PAYLOAD_CANONICALIZATION,
        }

    return _build_manifest(run, entry)


def _build_manifest(run: Any, array_entry: Any) -> dict[str, Any]:
    attrs = _attrs(run)
    run_path = canonical_node_path(run)
    return {
        "schema_id": EYE_GEOMETRY_MANIFEST_SCHEMA_ID,
        "schema_version": EYE_GEOMETRY_RECORD_SCHEMA_VERSION,
        "run_ref": f"/{run_path}",
        "owner_uuid": attrs.get(EYE_GEOMETRY_OWNER_ATTR),
        "scientific_identity_sha256": attrs.get(
            EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR + _DIGEST_SUFFIX
        ),
        "execution_sha256": attrs.get(EYE_GEOMETRY_EXECUTION_ATTR + _DIGEST_SUFFIX),
        "row_identity": {
            "record_ref": f"/{run_path}@{ROW_IDENTITY_CONTRACT_ATTR}",
            "record_sha256": attrs.get(ROW_IDENTITY_CONTRACT_DIGEST_ATTR),
        },
        "arrays": {path: array_entry(path) for path in EYE_GEOMETRY_ARRAY_PATHS},
        "groups": list(EYE_GEOMETRY_GROUP_PATHS),
        "closed_array_inventory": True,
        "closed_group_inventory": True,
    }


def stamp_eye_geometry_run_manifest(run: Any) -> str:
    return _stamp_record(run, EYE_GEOMETRY_MANIFEST_ATTR, build_eye_geometry_run_manifest(run))


def seal_eye_geometry_run(
    root: Any,
    run_name: str,
    *,
    scientific_identity: Mapping[str, Any],
    execution: Mapping[str, Any],
    run_provenance: Mapping[str, Any],
    source_root: Any | None = None,
) -> str:
    """Stamp identity, execution and manifest, validate, then mark complete.

    The run stays selector-ineligible; no parent selector is touched.  Returns
    the manifest digest.  Raises :class:`EyeGeometryRunContractError` and
    leaves the run ``running`` when validation fails.  ``source_root``
    (default ``root``) is the recording archive the run's sources live in.
    """

    run = root[eye_geometry_run_path(run_name)]
    pixels_verified = bool(scientific_identity["pixel_source"]["pixels_verified"])
    run.attrs[EYE_GEOMETRY_CANDIDATE_STATUS_ATTR] = (
        EYE_GEOMETRY_PIXELS_VERIFIED_CANDIDATE
        if pixels_verified
        else EYE_GEOMETRY_PIXELS_UNVERIFIED_CANDIDATE
    )
    _stamp_record(run, EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR, scientific_identity)
    _stamp_record(run, EYE_GEOMETRY_EXECUTION_ATTR, execution)
    digest = stamp_eye_geometry_run_manifest(run)
    issues = validate_eye_geometry_run(root, run_name, require_complete=False, source_root=source_root)
    if issues:
        raise EyeGeometryRunContractError(issues)
    mark_run_complete(
        run,
        parent_group=root[EYE_GEOMETRY_RUNS_PARENT],
        run_name=run_name,
        run_provenance=run_provenance,
    )
    return digest


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------

_STATIC_RUN_ATTRS = frozenset(
    {
        "schema_id",
        "schema_version",
        "method",
        "method_version",
        "component_names",
        "source_refined_subject_masks_run",
        "stage_selector_eligible",
        EYE_GEOMETRY_OWNER_ATTR,
        EYE_GEOMETRY_CANDIDATE_STATUS_ATTR,
        EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR,
        EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR + _DIGEST_SUFFIX,
        EYE_GEOMETRY_EXECUTION_ATTR,
        EYE_GEOMETRY_EXECUTION_ATTR + _DIGEST_SUFFIX,
        EYE_GEOMETRY_MANIFEST_ATTR,
        EYE_GEOMETRY_MANIFEST_ATTR + _DIGEST_SUFFIX,
        ROW_IDENTITY_CONTRACT_ATTR,
        ROW_IDENTITY_CONTRACT_DIGEST_ATTR,
        RUN_COMPLETION_CONTRACT_ATTR,
        RUN_COMPLETION_STATUS_ATTR,
        RUN_STARTED_AT_ATTR,
        RUN_NAME_ATTR,
        RUN_STAGE_ATTR,
    }
)
EYE_GEOMETRY_COMPLETE_RUN_ATTRS = _STATIC_RUN_ATTRS | {RUN_COMPLETED_AT_ATTR, RUN_PROVENANCE_ATTR}
EYE_GEOMETRY_RUNNING_RUN_ATTRS = _STATIC_RUN_ATTRS
_INSTANCE_KEY_ATTRS = frozenset(
    {
        "row_identity_key",
        "row_identity_key_sha256",
        "row_identity_contract_ref",
        "row_identity_contract_sha256",
    }
)
_IDENTITY_KEYS = frozenset(
    {
        "schema_id",
        "schema_version",
        "method",
        "method_version",
        "component_order",
        "recipe",
        "refined_source",
        "pixel_source",
        "pixel_provider",
        "row_identity",
        "coordinates",
        "numerical_environment",
    }
)
_REFINED_KEYS = frozenset(
    {
        "schema_id",
        "schema_version",
        "run_name",
        "run_path",
        "anchor",
        "run_manifest",
        "scientific_identity_digest",
        "source_subject_mask_bundle_id",
    }
)
_PIXEL_KEYS = frozenset(
    {
        "schema_id",
        "schema_version",
        "pixel_contract_name",
        "value_mapping",
        "crop_run_reference",
        "decode_backend",
        "digest_grammar",
        "comparisons",
        "pixels_verified",
        "unverified_reason",
    }
)
_COMPARISON_KEYS = frozenset(
    {
        "row_start",
        "row_stop",
        "mask_run_path",
        "mask_run_recorded_pixels_sha256",
        "consumed_pixels_sha256",
    }
)
_EXECUTION_KEYS = frozenset(
    {"schema_id", "schema_version", "producing_commit", "producing_commit_dirty", "fisheye_version"}
)


def _check_record_digest(run: Any, attr: str, issues: list, code: str) -> Mapping[str, Any] | None:
    attrs = _attrs(run)
    record = attrs.get(attr)
    if not isinstance(record, Mapping):
        issues.append(_issue(code, attr, f"Run attr {attr!r} is missing or not a record."))
        return None
    try:
        digest = canonical_json_sha256(record)
    except (TypeError, ValueError) as exc:
        issues.append(_issue(code, attr, f"Record is not canonical JSON: {exc}."))
        return None
    if attrs.get(attr + _DIGEST_SUFFIX) != digest:
        issues.append(_issue(code, attr + _DIGEST_SUFFIX, "Stored digest does not reproduce."))
    return record


def _check_run_attrs(run: Any, run_name: str, root: Any, require_complete: bool, issues: list) -> None:
    attrs = _attrs(run)
    expected = (
        EYE_GEOMETRY_COMPLETE_RUN_ATTRS if require_complete else EYE_GEOMETRY_RUNNING_RUN_ATTRS
    )
    for name in sorted(expected - set(attrs)):
        issues.append(_issue("run_attr_missing", name, "Required run attr is missing."))
    allowed = EYE_GEOMETRY_COMPLETE_RUN_ATTRS
    for name in sorted(set(attrs) - allowed):
        issues.append(_issue("run_attr_unexpected", name, "Run attr is outside the closed inventory."))
    exact = {
        "schema_id": EYE_GEOMETRY_RUN_SCHEMA_ID,
        "schema_version": EYE_GEOMETRY_RUN_SCHEMA_VERSION,
        "method": EYE_GEOMETRY_METHOD,
        "method_version": EYE_GEOMETRY_METHOD_VERSION,
        "component_names": list(EYE_GEOMETRY_COMPONENT_ORDER),
        RUN_COMPLETION_CONTRACT_ATTR: RUN_COMPLETION_CONTRACT,
        RUN_NAME_ATTR: run_name,
        RUN_STAGE_ATTR: EYE_GEOMETRY_STAGE_NAME,
    }
    for name, value in exact.items():
        if name in attrs and (attrs[name] != value or type(attrs[name]) is not type(value)):
            issues.append(_issue("run_attr_value", name, f"Expected {value!r}."))
    status = attrs.get(RUN_COMPLETION_STATUS_ATTR)
    if require_complete and status != RUN_STATUS_COMPLETE:
        issues.append(_issue("run_incomplete", RUN_COMPLETION_STATUS_ATTR, f"Status is {status!r}."))
    if not require_complete and status not in {RUN_STATUS_RUNNING, RUN_STATUS_COMPLETE}:
        issues.append(_issue("run_incomplete", RUN_COMPLETION_STATUS_ATTR, f"Status is {status!r}."))
    if attrs.get("stage_selector_eligible") is not False:
        issues.append(
            _issue("selector_eligible_forbidden", "stage_selector_eligible", "v1 runs are candidates only.")
        )
    parent = _attrs(_get(root, EYE_GEOMETRY_RUNS_PARENT))
    for selector in ("latest", RUN_LATEST_COMPLETE_ATTR, AUTHORITATIVE_RUN_ATTR):
        if parent.get(selector) == run_name:
            issues.append(
                _issue("selector_points_at_candidate", selector, "A parent selector names this candidate.")
            )
    owner = attrs.get(EYE_GEOMETRY_OWNER_ATTR)
    if not isinstance(owner, str) or _OWNER_RE.fullmatch(owner) is None:
        issues.append(_issue("owner_uuid_invalid", EYE_GEOMETRY_OWNER_ATTR, "Owner token is not 32 hex."))


def _check_inventory(run: Any, row_count: int | None, issues: list) -> bool:
    ok = True
    observed_groups: set[str] = set()
    observed_arrays: set[str] = set()

    def walk(group: Any, prefix: str) -> None:
        for name in sorted(group.group_keys()):
            path = f"{prefix}{name}"
            observed_groups.add(path)
            walk(group[name], f"{path}/")
        for name in sorted(group.array_keys()):
            observed_arrays.add(f"{prefix}{name}")

    walk(run, "")
    for path in sorted(set(EYE_GEOMETRY_GROUP_PATHS) - observed_groups):
        issues.append(_issue("group_missing", path, "Required group is missing."))
        ok = False
    for path in sorted(observed_groups - set(EYE_GEOMETRY_GROUP_PATHS)):
        issues.append(_issue("group_unexpected", path, "Group is outside the closed inventory."))
        ok = False
    for path in sorted(set(EYE_GEOMETRY_ARRAY_PATHS) - observed_arrays):
        issues.append(_issue("array_missing", path, "Required array is missing."))
        ok = False
    for path in sorted(observed_arrays - set(EYE_GEOMETRY_ARRAY_PATHS)):
        issues.append(_issue("array_unexpected", path, "Array is outside the closed inventory."))
        ok = False
    if row_count is None:
        return False
    for spec in EYE_GEOMETRY_ARRAY_SPECS:
        if spec.relative_path not in observed_arrays:
            continue
        node = run[spec.relative_path]
        if np.dtype(node.dtype) != np.dtype(spec.dtype):
            issues.append(_issue("array_dtype", spec.relative_path, f"Expected {spec.dtype}, got {node.dtype}."))
            ok = False
        if tuple(node.shape) != spec.shape(row_count):
            issues.append(
                _issue("array_shape", spec.relative_path, f"Expected {spec.shape(row_count)}, got {tuple(node.shape)}.")
            )
            ok = False
            continue
        fill = node.fill_value
        expected_fill = spec.fill_value
        same_fill = (
            bool(np.isnan(fill))
            if isinstance(expected_fill, float) and math.isnan(expected_fill)
            else fill == expected_fill
        )
        if not same_fill:
            issues.append(_issue("array_fill_value", spec.relative_path, f"Fill value {fill!r}."))
        chunks, shards = eye_geometry_array_layout(spec.relative_path, row_count)
        if tuple(node.chunks) != chunks or (
            tuple(node.shards) if node.shards is not None else None
        ) != shards:
            issues.append(
                _issue(
                    "array_layout",
                    spec.relative_path,
                    f"Layout chunks={node.chunks} shards={node.shards}; owner says {chunks} {shards}.",
                )
            )
        allowed = _INSTANCE_KEY_ATTRS if spec.relative_path == "instance_key" else frozenset()
        extra = set(_attrs(node)) - allowed
        if extra:
            issues.append(_issue("array_attrs_unexpected", spec.relative_path, f"Attrs {sorted(extra)}."))
    return ok


def _check_component_attrs(run: Any, recipe: DarknessWeightedEyeGeometryRecipe | None, issues: list) -> None:
    for component in EYE_GEOMETRY_COMPONENT_ORDER:
        group = _get(run, f"components/{component}")
        if not _is_group(group):
            continue
        attrs = _attrs(group)
        path = f"components/{component}"
        if recipe is None:
            continue
        expected = _component_attrs(component, recipe)
        for name in sorted(set(expected) - set(attrs)):
            issues.append(_issue("component_attr_missing", f"{path}@{name}", "Missing."))
        for name in sorted(set(attrs) - set(expected)):
            issues.append(_issue("component_attr_unexpected", f"{path}@{name}", "Not in closed inventory."))
        for name, value in expected.items():
            if name in attrs and attrs[name] != value:
                issues.append(_issue("component_attr_value", f"{path}@{name}", f"Expected {value!r}."))


def _check_recipe(identity: Mapping[str, Any], issues: list) -> DarknessWeightedEyeGeometryRecipe | None:
    block = identity.get("recipe")
    if not isinstance(block, Mapping) or set(block) != {"recipe_id", "recipe_sha256", "record"}:
        issues.append(_issue("recipe_record_mismatch", "identity.recipe", "Recipe block fields are not exact."))
        return None
    try:
        recipe = registered_eye_geometry_recipe(block.get("recipe_id"))
    except ValueError as exc:
        issues.append(_issue("recipe_unregistered", "identity.recipe.recipe_id", str(exc)))
        return None
    record = block.get("record")
    if block.get("recipe_sha256") != recipe.digest or (
        isinstance(record, Mapping) and canonical_json_sha256(record) != block.get("recipe_sha256")
    ):
        issues.append(
            _issue("recipe_digest_mismatch", "identity.recipe.recipe_sha256", "Recipe digest does not reproduce.")
        )
    if record != recipe.record():
        issues.append(_issue("recipe_record_mismatch", "identity.recipe.record", "Recipe record differs."))
    return recipe


def _check_refined(root: Any, run: Any, binding: Any, issues: list) -> None:
    path = "identity.refined_source"
    if not isinstance(binding, Mapping) or set(binding) != _REFINED_KEYS:
        issues.append(_issue("refined_binding_invalid", path, "Refined binding fields are not exact."))
        return
    name = binding.get("run_name")
    if (
        binding.get("schema_id") != EYE_GEOMETRY_REFINED_SOURCE_SCHEMA_ID
        or binding.get("schema_version") != EYE_GEOMETRY_RECORD_SCHEMA_VERSION
        or binding.get("anchor") != REFINED_ANCHOR_CORE_RUN_MANIFEST
        or binding.get("run_path") != f"refined_subject_masks_runs/{name}"
        or not (binding.get("source_subject_mask_bundle_id") is None
                or isinstance(binding.get("source_subject_mask_bundle_id"), str))
    ):
        issues.append(_issue("refined_binding_invalid", path, "Refined binding header is invalid."))
        return
    if _attrs(run).get("source_refined_subject_masks_run") != name:
        issues.append(
            _issue("refined_binding_mismatch", path, "Run attr source_refined_subject_masks_run differs.")
        )
    try:
        expected = build_refined_source_binding(
            root, name, bundle_id=binding.get("source_subject_mask_bundle_id")
        )
    except ValueError as exc:
        code = "refined_run_missing" if "does not exist" in str(exc) else "refined_manifest_invalid"
        issues.append(_issue(code, binding.get("run_path", path), str(exc)))
        return
    if expected != dict(binding):
        issues.append(
            _issue("refined_binding_mismatch", path, "Binding differs from the persisted refined run digests.")
        )


def _check_pixels(
    root: Any,
    binding: Any,
    row_count: int | None,
    refined_binding: Any,
    issues: list,
    *,
    trace_scopes: bool = True,
) -> bool | None:
    """Check the pixel binding against the digest scopes re-traced from ``root``.

    ``trace_scopes=False`` keeps only the binding's own checks (header, row
    tiling, digest forms, verified/unverified consistency) and skips the
    trace, which reads the source runs' ``instance_key`` arrays.

    ``root`` is the source archive (refined run, mask runs, crop runs).  The
    comparisons must be exactly the scopes of :func:`trace_pixel_digest_scopes`
    (intervals, mask runs and the recorded digests the trace finds), the
    unverified reason must be the one the trace implies, and the crop run
    reference and pixel contract must be those of the pixel crop run.
    """

    path = "identity.pixel_source"
    if not isinstance(binding, Mapping) or set(binding) != _PIXEL_KEYS:
        issues.append(_issue("pixel_binding_invalid", path, "Pixel binding fields are not exact."))
        return None
    crop_ref = binding.get("crop_run_reference")
    if (
        binding.get("schema_id") != EYE_GEOMETRY_PIXEL_SOURCE_SCHEMA_ID
        or binding.get("schema_version") != EYE_GEOMETRY_RECORD_SCHEMA_VERSION
        or binding.get("pixel_contract_name") not in ADMITTED_PIXEL_CONTRACT_NAMES
        or binding.get("value_mapping") != PIXEL_VALUE_MAPPING
        or binding.get("digest_grammar") != PIXEL_DIGEST_GRAMMAR
        or binding.get("decode_backend") not in PIXEL_DECODE_BACKENDS
        or not isinstance(crop_ref, Mapping)
        or crop_ref.get("schema_id") != CROP_RUN_REFERENCE_SCHEMA_ID
        or not isinstance(crop_ref.get("run_id"), str)
        or type(binding.get("pixels_verified")) is not bool
    ):
        issues.append(_issue("pixel_binding_invalid", path, "Pixel binding header is invalid."))
        return None
    comparisons = binding.get("comparisons")
    if not isinstance(comparisons, list) or not comparisons or not all(
        isinstance(item, Mapping) and set(item) == _COMPARISON_KEYS for item in comparisons
    ):
        issues.append(_issue("pixel_binding_invalid", f"{path}.comparisons", "Comparisons are malformed."))
        return None
    cursor = 0
    for item in comparisons:
        if type(item["row_start"]) is not int or item["row_start"] != cursor or (
            type(item["row_stop"]) is not int or item["row_stop"] <= cursor
        ):
            issues.append(_issue("pixel_rows_not_tiled", f"{path}.comparisons", "Rows do not tile in order."))
            break
        cursor = item["row_stop"]
    else:
        if row_count is not None and cursor != row_count:
            issues.append(_issue("pixel_rows_not_tiled", f"{path}.comparisons", f"Rows end at {cursor}."))
    verified = binding["pixels_verified"]
    any_missing = False
    for index, item in enumerate(comparisons):
        where = f"{path}.comparisons[{index}]"
        consumed = item["consumed_pixels_sha256"]
        recorded = item["mask_run_recorded_pixels_sha256"]
        if not _is_sha256(consumed) or not (recorded is None or _is_sha256(recorded)):
            issues.append(_issue("pixel_binding_invalid", where, "Digests are malformed."))
            continue
        if recorded is None:
            any_missing = True
        elif recorded != consumed:
            issues.append(_issue("pixel_digest_mismatch", where, "Consumed pixels differ from the mask run's."))
    if verified and (any_missing or binding.get("unverified_reason") is not None):
        issues.append(
            _issue("pixels_verified_without_digests", path, "pixels_verified needs every recorded digest.")
        )
    if not verified:
        if binding.get("unverified_reason") not in PIXELS_UNVERIFIED_REASONS:
            issues.append(_issue("unverified_reason_invalid", path, "Unverified binding lacks a closed reason."))
        elif not any_missing:
            issues.append(
                _issue("unverified_reason_invalid", path, "All digests are present; the binding is verifiable.")
            )
    refined_name = refined_binding.get("run_name") if isinstance(refined_binding, Mapping) else None
    if not isinstance(refined_name, str) or not trace_scopes:
        return verified
    try:
        trace = trace_pixel_digest_scopes(root, refined_name)
    except EyeGeometryPixelTraceError as exc:
        code = "pixel_mask_run_missing" if "is absent" in str(exc) else "pixel_trace_invalid"
        issues.append(_issue(code, path, str(exc)))
        return verified
    expected = [scope.comparison_fields() for scope in trace.scopes]
    observed = [
        (item["row_start"], item["row_stop"], item["mask_run_path"], item["mask_run_recorded_pixels_sha256"])
        for item in comparisons
    ]
    if [item[:3] for item in observed] != [item[:3] for item in expected]:
        issues.append(
            _issue(
                "pixel_scope_mismatch",
                f"{path}.comparisons",
                "Comparisons are not the digest scopes traced from the refined run "
                f"({[item[:3] for item in expected]}).",
            )
        )
    else:
        for index, (seen, wanted) in enumerate(zip(observed, expected)):
            if seen[3] != wanted[3]:
                issues.append(
                    _issue(
                        "pixel_mask_digest_mismatch",
                        f"{path}.comparisons[{index}]",
                        "Recorded digest differs from the traced evidence "
                        f"({trace.scopes[index].digest_evidence}).",
                    )
                )
    if binding.get("unverified_reason") != trace.unverified_reason:
        issues.append(
            _issue(
                "unverified_reason_mismatch",
                f"{path}.unverified_reason",
                f"The traced scopes imply {trace.unverified_reason!r}.",
            )
        )
    if binding.get("pixel_contract_name") != trace.pixel_contract_name:
        issues.append(
            _issue("pixel_contract_mismatch", f"{path}.pixel_contract_name", f"Expected {trace.pixel_contract_name!r}.")
        )
    try:
        reference = trace.crop_run_reference()
    except ValueError as exc:
        issues.append(_issue("pixel_crop_reference_mismatch", f"{path}.crop_run_reference", str(exc)))
    else:
        if dict(crop_ref) != reference:
            issues.append(
                _issue(
                    "pixel_crop_reference_mismatch",
                    f"{path}.crop_run_reference",
                    f"Not the reference of the pixel crop run {trace.pixel_crop_run!r}.",
                )
            )
    return verified


def _check_identity(
    source_root: Any, run: Any, row_count: int | None, issues: list, *, verify_payload: bool = True
) -> tuple[Mapping[str, Any] | None, DarknessWeightedEyeGeometryRecipe | None]:
    identity = _check_record_digest(
        run, EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR, issues, "scientific_identity_digest_mismatch"
    )
    if identity is None:
        return None, None
    if set(identity) != _IDENTITY_KEYS or (
        identity.get("schema_id") != EYE_GEOMETRY_SCIENTIFIC_IDENTITY_SCHEMA_ID
        or identity.get("schema_version") != EYE_GEOMETRY_RECORD_SCHEMA_VERSION
        or identity.get("method") != EYE_GEOMETRY_METHOD
        or identity.get("method_version") != EYE_GEOMETRY_METHOD_VERSION
        or identity.get("component_order") != list(EYE_GEOMETRY_COMPONENT_ORDER)
    ):
        issues.append(_issue("scientific_identity_invalid", EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR, "Header or fields differ."))
        return None, None
    recipe = _check_recipe(identity, issues)
    provider_problem = _pixel_provider_record_problem(identity.get("pixel_provider"))
    if provider_problem is not None:
        issues.append(_issue("pixel_provider_invalid", "identity.pixel_provider", provider_problem))
    _check_refined(source_root, run, identity.get("refined_source"), issues)
    verified = _check_pixels(
        source_root,
        identity.get("pixel_source"),
        row_count,
        identity.get("refined_source"),
        issues,
        trace_scopes=verify_payload,
    )
    expected_status = (
        None
        if verified is None
        else EYE_GEOMETRY_PIXELS_VERIFIED_CANDIDATE if verified else EYE_GEOMETRY_PIXELS_UNVERIFIED_CANDIDATE
    )
    if expected_status is not None and _attrs(run).get(EYE_GEOMETRY_CANDIDATE_STATUS_ATTR) != expected_status:
        issues.append(
            _issue("candidate_status_mismatch", EYE_GEOMETRY_CANDIDATE_STATUS_ATTR, f"Expected {expected_status!r}.")
        )
    coordinates = identity.get("coordinates")
    offsets = coordinates.get("source_camera_offsets") if isinstance(coordinates, Mapping) else None
    if (
        not isinstance(coordinates, Mapping)
        or set(coordinates)
        != {"ellipse_descriptor", "center_coordinate_space", "transform_policy", "ellipse_policy", "source_camera_offsets"}
        or coordinates.get("ellipse_descriptor") != EYE_GEOMETRY_ELLIPSE_DESCRIPTOR
        or coordinates.get("center_coordinate_space") != ELLIPSE_CENTER_COORDINATE_SPACE
        or coordinates.get("transform_policy") != ELLIPSE_TRANSFORM_POLICY
        or coordinates.get("ellipse_policy") != ELLIPSE_CENTER_TRANSLATION_POLICY
        or not isinstance(offsets, Mapping)
        or offsets.get("dtype") != "<f8"
        or (row_count is not None and offsets.get("shape") != [row_count, 2])
        or not _is_sha256(offsets.get("content_sha256"))
    ):
        issues.append(_issue("coordinates_binding_invalid", "identity.coordinates", "Coordinates record is invalid."))
    environment = identity.get("numerical_environment")
    if not isinstance(environment, Mapping) or set(environment) != {
        "opencv_version",
        "opencv_build_information_sha256",
        "numpy_version",
    } or not _is_sha256(environment.get("opencv_build_information_sha256")):
        issues.append(
            _issue("numerical_environment_invalid", "identity.numerical_environment", "Environment record is invalid.")
        )
    return identity, recipe


def _check_row_identity(
    source_root: Any,
    run: Any,
    identity: Mapping[str, Any] | None,
    issues: list,
    *,
    verify_payload: bool = True,
) -> None:
    try:
        contract = (
            validate_stamped_row_identity(run, run["instance_key"], verify_values=True)
            if verify_payload
            else _row_identity_contract_from_metadata(run)
        )
    except (RowIdentityContractError, KeyError, ValueError) as exc:
        issues.append(_issue("row_identity_invalid", "instance_key", str(exc)))
        return
    if contract.domain != OBSERVATION_INSTANCE_DOMAIN:
        issues.append(_issue("row_identity_invalid", "instance_key", "Domain must be observation_instance."))
    if identity is None:
        return
    binding = identity.get("row_identity")
    if not verify_payload:
        # Metadata only: the bound contract digest; the carried row arrays'
        # content digests and the refined run's rows are not read.
        if not isinstance(binding, Mapping) or binding.get("row_identity_contract_sha256") != contract.digest():
            issues.append(
                _issue("row_identity_digest_mismatch", "identity.row_identity", "Contract digest differs.")
            )
        return
    try:
        expected = build_row_identity_binding(run, source_root)
    except Exception as exc:  # unreadable carried arrays are reported by inventory checks
        issues.append(_issue("row_identity_invalid", "identity.row_identity", str(exc)))
        return
    if not isinstance(binding, Mapping) or binding.get("row_identity_contract_sha256") != contract.digest():
        issues.append(
            _issue("row_identity_digest_mismatch", "identity.row_identity", "Contract digest differs.")
        )
    if binding != expected:
        issues.append(
            _issue("row_array_digest_mismatch", "identity.row_identity", "Carried row arrays or refined offsets differ.")
        )
    refined = _get(source_root, f"refined_subject_masks_runs/{_attrs(run).get('source_refined_subject_masks_run')}")
    if _is_group(refined):
        for spec in _ROW_ARRAYS:
            node = _get(refined, spec.relative_path)
            if _is_array(node) and array_payload_sha256(node) != expected["carried_arrays"][spec.relative_path]:
                issues.append(
                    _issue("refined_row_identity_mismatch", spec.relative_path, "Differs from the refined run's rows.")
                )


def _row_identity_contract_from_metadata(run: Any) -> Any:
    """The run's row-identity contract from attributes and key metadata only.

    The stored contract and key records parse canonically and reproduce
    their digests; the key array is the run's ``instance_key`` with the
    contract's dtype and shape.  The key values are not read.
    """

    contract = load_row_identity_contract_attrs(_attrs(run))
    key = run["instance_key"]
    load_row_identity_key_attrs(_attrs(key), contract=contract)
    if (
        contract.key_array.ref != "instance_key"
        or tuple(int(v) for v in key.shape) != tuple(contract.key_array.shape)
        or np.dtype(key.dtype).str != contract.key_array.dtype
    ):
        raise ValueError("Row-identity key array metadata differs from its contract.")
    return contract


def _check_execution(run: Any, issues: list) -> None:
    record = _check_record_digest(run, EYE_GEOMETRY_EXECUTION_ATTR, issues, "execution_record_invalid")
    if record is None:
        return
    if (
        set(record) != _EXECUTION_KEYS
        or record.get("schema_id") != EYE_GEOMETRY_EXECUTION_SCHEMA_ID
        or record.get("schema_version") != EYE_GEOMETRY_RECORD_SCHEMA_VERSION
        or not isinstance(record.get("producing_commit"), str)
        or _COMMIT_RE.fullmatch(record["producing_commit"]) is None
        or type(record.get("producing_commit_dirty")) is not bool
        or not (record.get("fisheye_version") is None or isinstance(record.get("fisheye_version"), str))
    ):
        issues.append(_issue("execution_record_invalid", EYE_GEOMETRY_EXECUTION_ATTR, "Execution record is invalid."))


def _check_manifest(run: Any, issues: list, *, verify_payload: bool = True) -> None:
    stored = _check_record_digest(run, EYE_GEOMETRY_MANIFEST_ATTR, issues, "manifest_digest_mismatch")
    if stored is None:
        return
    rebuilt = build_eye_geometry_run_manifest(run) if verify_payload else _metadata_manifest(run, stored)
    if dict(stored) != rebuilt:
        issues.append(
            _issue("manifest_stale", EYE_GEOMETRY_MANIFEST_ATTR, "Manifest does not match the persisted run.")
        )


def _check_values(run: Any, recipe: DarknessWeightedEyeGeometryRecipe | None, row_count: int, issues: list) -> None:
    block = eye_geometry_write_row_block(row_count)
    registered = set(DARKNESS_WEIGHTED_FAILURE_REASONS)
    for component in EYE_GEOMETRY_COMPONENT_ORDER:
        base = f"components/{component}"
        counts: dict[str, int] = {}

        def flag(code: str, rows: np.ndarray) -> None:
            n = int(np.count_nonzero(rows))
            if n:
                counts[code] = counts.get(code, 0) + n

        for start in range(0, row_count, block):
            stop = min(row_count, start + block)
            params = np.asarray(run[f"{base}/ellipse_params"][start:stop])
            success = np.asarray(run[f"{base}/ellipse_success"][start:stop], dtype=bool)
            reasons = np.asarray(run[f"{base}/failure_reason_bytes"][start:stop], dtype=np.uint8)
            ref = np.asarray(run[f"{base}/reference_level"][start:stop])
            wsum = np.asarray(run[f"{base}/weight_sum"][start:stop])
            positive = np.asarray(run[f"{base}/positive_weight_pixel_count"][start:stop])
            ref_count = np.asarray(run[f"{base}/reference_pixel_count"][start:stop])
            finite = np.isfinite(params).all(axis=1)
            all_nan = np.isnan(params).all(axis=1)
            flag("success_with_nonfinite_params", success & ~finite)
            flag("failure_with_finite_params", ~success & ~all_nan)
            # Canonical codec: a NUL terminator inside the width and zeros after it.
            nul = reasons == 0
            first_nul = np.where(nul.any(axis=1), nul.argmax(axis=1), REASON_BYTES_WIDTH)
            after = np.arange(REASON_BYTES_WIDTH)[None, :] >= first_nul[:, None]
            flag("reason_bytes_noncanonical", (first_nul >= REASON_BYTES_WIDTH) | (after & ~nul).any(axis=1))
            labels = decode_reason_bytes(reasons)
            has_reason = first_nul > 0
            flag("success_with_reason", success & has_reason)
            flag("failure_reason_missing", ~success & ~has_reason)
            unregistered = np.asarray([label not in registered for label in labels], dtype=bool)
            flag("failure_reason_unregistered", ~success & has_reason & unregistered)
            flag("qc_count_invalid", (positive < -1) | (ref_count < -1))
            if recipe is not None:
                with np.errstate(invalid="ignore"):
                    domain_ok = (
                        (params[:, 3] >= recipe.min_axis_length_px)
                        & (params[:, 2] >= params[:, 3])
                        & (params[:, 4] >= 0.0)
                        & (params[:, 4] < 180.0)
                    )
                    qc_ok = (
                        np.isfinite(ref)
                        & np.isfinite(wsum)
                        & (wsum > 0)
                        & (positive >= recipe.min_positive_weight_pixels)
                        & (ref_count >= recipe.min_reference_pixels)
                    )
                flag("success_params_out_of_domain", success & finite & ~domain_ok)
                flag("success_qc_invalid", success & ~qc_ok)
        for code, n in sorted(counts.items()):
            issues.append(_issue(code, base, f"{n} row(s)."))


def validate_eye_geometry_run(
    root: Any,
    run_name: str,
    *,
    require_complete: bool = True,
    source_root: Any | None = None,
    verify_payload: bool = True,
) -> tuple[EyeGeometryRunIssue, ...]:
    """Validate one persisted run; returns issues (empty when the run is valid).

    ``root`` holds ``analysis/eye_geometry_runs/<run_name>``.  ``source_root``
    (default ``root``) is the recording archive holding the refined run, the
    mask runs, the crop runs and their receipts; a run written to a standalone
    output store validates with ``root=output, source_root=recording``.

    Checks: completion and selector ineligibility; closed group, array and attr
    inventories; dtypes, shapes, fill values and the owner layout; record
    digests (scientific identity, execution, manifest) reproduce; the recipe is
    registered and its digest/record match; the refined binding matches the
    persisted refined run; the pixel binding names exactly the digest scopes
    traced from the refined run (:func:`trace_pixel_digest_scopes`), the pixel
    crop run's reference and contract; the pixel provider record is one of
    the closed forms (a run with none is refused by name as pre-release); the
    row identity contract and carried arrays; reasons decode; params are NaN
    exactly where success is False.
    Reads are row blocks of one shard, except whole-array content digests.

    ``verify_payload=False`` reads attributes and array metadata only (no
    array contents, here or in the source runs).  It keeps every check above
    except: the manifest's per-array content digests are taken as stored,
    not recomputed (every other manifest field is rebuilt and compared); the
    row-identity key values and the carried row arrays' digests (against the
    run and the refined run) are not checked, only the bound contract digest;
    the pixel digest scopes are not re-traced from the source runs (the
    binding's own checks remain); and the per-row value checks are skipped.
    It shows the run is the same sealed run, not that its bytes still match.
    """

    if type(verify_payload) is not bool:
        raise ValueError("verify_payload must be an exact bool.")
    source = root if source_root is None else source_root
    issues: list[EyeGeometryRunIssue] = []
    if not is_valid_eye_geometry_run_name(run_name):
        return (_issue("run_name_invalid", str(run_name), "Run name is not canonical."),)
    run = _get(root, eye_geometry_run_path(run_name))
    if not _is_group(run):
        return (_issue("run_missing", eye_geometry_run_path(run_name), "Run group is absent."),)
    pre_release = _pre_release_descriptor_paths(run)
    if pre_release:
        # Refused outright, with the cause named; no further check can admit it.
        return (_pre_release_descriptor_issue(pre_release[0]),)
    stored_identity = _attrs(run).get(EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR)
    if isinstance(stored_identity, Mapping) and set(stored_identity) == _IDENTITY_KEYS - {"pixel_provider"}:
        # Written before the provider record existed: refused by name.
        return (_no_pixel_provider_record_issue(f"{EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR}.pixel_provider"),)
    _check_run_attrs(run, run_name, root, require_complete, issues)
    key = _get(run, "instance_key")
    row_count = int(key.shape[0]) if _is_array(key) and len(key.shape) == 1 else None
    if row_count is None or row_count < 1:
        issues.append(_issue("row_count_invalid", "instance_key", "instance_key must be a nonempty 1-D array."))
        row_count = None
    inventory_ok = _check_inventory(run, row_count, issues)
    identity, recipe = _check_identity(source, run, row_count, issues, verify_payload=verify_payload)
    _check_component_attrs(run, recipe, issues)
    _check_execution(run, issues)
    if inventory_ok and row_count is not None:
        _check_row_identity(source, run, identity, issues, verify_payload=verify_payload)
        _check_manifest(run, issues, verify_payload=verify_payload)
        if verify_payload:
            _check_values(run, recipe, row_count, issues)
    return tuple(issues)


def require_valid_eye_geometry_run(
    root: Any, run_name: str, *, source_root: Any | None = None, verify_payload: bool = True
) -> None:
    issues = validate_eye_geometry_run(
        root, run_name, source_root=source_root, verify_payload=verify_payload
    )
    if issues:
        raise EyeGeometryRunContractError(issues)


# ---------------------------------------------------------------------------
# Detached authority for consumers (eye angles v7)
# ---------------------------------------------------------------------------

_AUTHORITY_KEYS = frozenset(
    {
        "schema_id",
        "schema_version",
        "authority_scope",
        "source_eye_geometry_run",
        "source_eye_geometry_run_ref",
        "row_count",
        "run_manifest",
        "scientific_identity",
        "row_identity",
        "recipe",
        "refined_source",
        "pixels_verified",
        "pixel_provider",
        "candidate_status",
        "ellipse_descriptor",
        "source_contract_attrs",
        "component_attrs",
        "allowed_arrays",
        "closed_array_inventory",
        "normal_reader_authority",
        "record_sha256",
    }
)
_AUTHORITY_SOURCE_CONTRACT_ATTRS = (
    "schema_id",
    "schema_version",
    "method",
    "method_version",
    RUN_COMPLETION_STATUS_ATTR,
    "stage_selector_eligible",
    "component_names",
    "source_refined_subject_masks_run",
    EYE_GEOMETRY_OWNER_ATTR,
    EYE_GEOMETRY_CANDIDATE_STATUS_ATTR,
    EYE_GEOMETRY_MANIFEST_ATTR + _DIGEST_SUFFIX,
    # The producing commit and its dirty flag (sealed by the manifest), so a
    # consumer can record them and refuse a dirty producer (eye angles v7).
    EYE_GEOMETRY_EXECUTION_ATTR,
)
_AUTHORITY_ARRAY_ENTRY_KEYS = frozenset(
    {"array_ref", "relative_ref", "dtype", "shape", "content_sha256", "canonicalization"}
)


def build_eye_geometry_run_authority(
    root: Any, run_name: str, *, source_root: Any | None = None, verify_payload: bool = True
) -> dict[str, Any]:
    """Return the self-digested record a consumer seals; refuses an invalid run.

    The record seals the run manifest and scientific identity digests, the
    consumer-facing run attrs, every per-eye component group attr
    (``component_attrs``) and the content digests of the arrays a consumer
    reads (``allowed_arrays``).  ``source_root`` as for
    :func:`validate_eye_geometry_run`; ``verify_payload=False`` validates the
    run from metadata only (see there).  The record is built from attributes
    either way.
    """

    require_valid_eye_geometry_run(
        root, run_name, source_root=source_root, verify_payload=verify_payload
    )
    run_path = eye_geometry_run_path(run_name)
    run = root[run_path]
    attrs = _attrs(run)
    manifest = attrs[EYE_GEOMETRY_MANIFEST_ATTR]
    identity = attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR]
    refined = identity["refined_source"]
    record = {
        "schema_id": EYE_GEOMETRY_RUN_AUTHORITY_SCHEMA_ID,
        "schema_version": EYE_GEOMETRY_RUN_AUTHORITY_SCHEMA_VERSION,
        "authority_scope": EYE_GEOMETRY_RUN_AUTHORITY_SCOPE,
        "source_eye_geometry_run": run_name,
        "source_eye_geometry_run_ref": f"/{run_path}",
        "row_count": int(run["instance_key"].shape[0]),
        "run_manifest": {
            "record_ref": f"/{run_path}@{EYE_GEOMETRY_MANIFEST_ATTR}",
            "record_sha256": attrs[EYE_GEOMETRY_MANIFEST_ATTR + _DIGEST_SUFFIX],
        },
        "scientific_identity": {
            "record_ref": f"/{run_path}@{EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR}",
            "record_sha256": attrs[EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR + _DIGEST_SUFFIX],
        },
        "row_identity": dict(manifest["row_identity"]),
        "recipe": {
            "recipe_id": identity["recipe"]["recipe_id"],
            "recipe_sha256": identity["recipe"]["recipe_sha256"],
        },
        "refined_source": {
            "run_path": refined["run_path"],
            "run_manifest_payload_digest": refined["run_manifest"]["payload_digest"],
            "scientific_identity_digest": refined["scientific_identity_digest"],
            "source_subject_mask_bundle_id": refined["source_subject_mask_bundle_id"],
        },
        "pixels_verified": bool(identity["pixel_source"]["pixels_verified"]),
        # Which provider produced the pixels (verified reader or custom), as
        # the producer recorded it in the sealed scientific identity.
        "pixel_provider": dict(identity["pixel_provider"]),
        "candidate_status": attrs[EYE_GEOMETRY_CANDIDATE_STATUS_ATTR],
        "ellipse_descriptor": dict(EYE_GEOMETRY_ELLIPSE_DESCRIPTOR),
        "source_contract_attrs": {name: attrs[name] for name in _AUTHORITY_SOURCE_CONTRACT_ATTRS},
        "component_attrs": {
            component: _attrs(run[f"components/{component}"])
            for component in EYE_GEOMETRY_COMPONENT_ORDER
        },
        "allowed_arrays": {
            path: dict(manifest["arrays"][path]) for path in EYE_GEOMETRY_AUTHORITY_ARRAY_PATHS
        },
        "closed_array_inventory": True,
        "normal_reader_authority": False,
    }
    return {**record, "record_sha256": canonical_json_sha256(record)}


def validate_eye_geometry_run_authority(
    record: Any,
    *,
    root: Any | None = None,
    source_root: Any | None = None,
    verify_payload: bool = True,
) -> tuple[EyeGeometryRunIssue, ...]:
    """Validate an authority record; with ``root``, also require it is current.

    The current check rebuilds the record, which runs the full validator
    (every array is read once and the pixel digest scopes are re-traced from
    ``source_root``, default ``root``).  With ``verify_payload=False`` the
    rebuild validates from metadata only (:func:`validate_eye_geometry_run`):
    the run is the same sealed run, its bytes are not re-read.
    """

    issues: list[EyeGeometryRunIssue] = []
    if isinstance(record, Mapping) and set(record) == _AUTHORITY_KEYS - {"pixel_provider"}:
        # Sealed from a run written before the provider record existed.
        return (_no_pixel_provider_record_issue("pixel_provider"),)
    if not isinstance(record, Mapping) or set(record) != _AUTHORITY_KEYS:
        return (_issue("authority_invalid", "$", "Authority fields are not exact."),)
    sealed_components = record.get("component_attrs")
    if record.get("ellipse_descriptor") == EYE_GEOMETRY_PRE_RELEASE_ELLIPSE_DESCRIPTOR or (
        isinstance(sealed_components, Mapping)
        and any(
            isinstance(attrs, Mapping)
            and attrs.get("ellipse_descriptor") == EYE_GEOMETRY_PRE_RELEASE_ELLIPSE_DESCRIPTOR
            for attrs in sealed_components.values()
        )
    ):
        # Sealed from a pre-release run: refused outright, with the cause named.
        return (_pre_release_descriptor_issue("ellipse_descriptor"),)
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    if record.get("record_sha256") != canonical_json_sha256(body):
        issues.append(_issue("authority_digest_mismatch", "record_sha256", "Self-digest does not reproduce."))
    if (
        record.get("schema_id") != EYE_GEOMETRY_RUN_AUTHORITY_SCHEMA_ID
        or record.get("schema_version") != EYE_GEOMETRY_RUN_AUTHORITY_SCHEMA_VERSION
        or record.get("authority_scope") != EYE_GEOMETRY_RUN_AUTHORITY_SCOPE
        or record.get("closed_array_inventory") is not True
        or record.get("normal_reader_authority") is not False
        or not isinstance(record.get("allowed_arrays"), Mapping)
        or set(record["allowed_arrays"]) != set(EYE_GEOMETRY_AUTHORITY_ARRAY_PATHS)
    ):
        issues.append(_issue("authority_invalid", "$", "Authority header or array set differs."))
    if record.get("ellipse_descriptor") != EYE_GEOMETRY_ELLIPSE_DESCRIPTOR:
        issues.append(
            _issue("authority_invalid", "ellipse_descriptor", "Not the eye-geometry ellipse descriptor.")
        )
    provider_problem = _pixel_provider_record_problem(record.get("pixel_provider"))
    if provider_problem is not None:
        issues.append(_issue("authority_invalid", "pixel_provider", provider_problem))
    if not issues:
        recipe_block = record.get("recipe")
        try:
            recipe = registered_eye_geometry_recipe(
                recipe_block.get("recipe_id") if isinstance(recipe_block, Mapping) else None
            )
        except ValueError:
            recipe = None
        components = record.get("component_attrs")
        if (
            recipe is None
            or recipe_block.get("recipe_sha256") != recipe.digest
            or not isinstance(components, Mapping)
            or set(components) != set(EYE_GEOMETRY_COMPONENT_ORDER)
            or any(
                dict(components[name]) != _component_attrs(name, recipe)
                if isinstance(components[name], Mapping)
                else True
                for name in EYE_GEOMETRY_COMPONENT_ORDER
            )
        ):
            issues.append(
                _issue("authority_invalid", "component_attrs", "Component attrs are not the recipe's.")
            )
    if root is not None and not issues:
        try:
            current = build_eye_geometry_run_authority(
                root,
                record["source_eye_geometry_run"],
                source_root=source_root,
                verify_payload=verify_payload,
            )
        except (EyeGeometryRunContractError, KeyError, ValueError) as exc:
            issues.append(_issue("authority_source_invalid", "source_eye_geometry_run", str(exc)))
        else:
            if current != dict(record):
                issues.append(_issue("authority_stale", "$", "The persisted run no longer matches."))
    return tuple(issues)


def _subset_descendant_array_paths(group: Any, prefix: str = "") -> list[str]:
    paths = [f"{prefix}{name}" for name in sorted(group.array_keys())]
    for name in sorted(group.group_keys()):
        paths.extend(_subset_descendant_array_paths(group[name], f"{prefix}{name}/"))
    return paths


def validate_eye_geometry_run_authority_against_subset(
    record: Any, run_group: Any, *, run_name: str, verify_payload: bool
) -> tuple[EyeGeometryRunIssue, ...]:
    """Validate a sealed authority against a staged subset of the run.

    A consumer that stages only the authority's ``allowed_arrays`` (plus the
    ancestor group metadata) checks, in order, and stops at the first failing
    step: the record itself (:func:`validate_eye_geometry_run_authority`
    without ``root``); that it names ``run_name``; the run attrs it seals
    (complete, selector-ineligible) and every component group's attrs; the
    closed array inventory; each array's ``array_ref``, dtype, shape and
    canonicalization; and, with ``verify_payload``, each array's content
    digest.  It reads no refined, mask or pixel source: that is the full
    validator's job when the record was sealed.
    """

    if type(verify_payload) is not bool:
        raise ValueError("verify_payload must be an exact bool.")
    issues = validate_eye_geometry_run_authority(record)
    if issues:
        return issues
    run_path = eye_geometry_run_path(run_name)
    if (
        record.get("source_eye_geometry_run") != run_name
        or record.get("source_eye_geometry_run_ref") != f"/{run_path}"
    ):
        return (_issue("subset_run_mismatch", "$", "Staged eye-geometry run authority names a different run."),)
    sealed = record["source_contract_attrs"]
    group_attrs = _attrs(run_group)
    if (
        not isinstance(sealed, Mapping)
        or sealed.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE
        or sealed.get("stage_selector_eligible") is not False
        or {name: group_attrs.get(name) for name in sealed} != dict(sealed)
    ):
        return (
            _issue(
                "subset_attrs_mismatch",
                "source_contract_attrs",
                "Staged eye-geometry run attrs differ from its authority, or the run is "
                "not a complete selector-ineligible candidate.",
            ),
        )
    for component in EYE_GEOMETRY_COMPONENT_ORDER:
        node = _get(run_group, f"components/{component}")
        if not _is_group(node) or _attrs(node) != dict(record["component_attrs"][component]):
            return (
                _issue(
                    "subset_attrs_mismatch",
                    f"components/{component}",
                    "Staged eye-geometry run attrs differ from its authority "
                    f"(component {component!r}).",
                ),
            )
    allowed = record["allowed_arrays"]
    observed = set(_subset_descendant_array_paths(run_group))
    if observed != set(allowed):
        return (
            _issue(
                "subset_inventory_mismatch",
                "allowed_arrays",
                "Staged eye-geometry subset has a noncanonical array inventory: "
                f"missing={sorted(set(allowed) - observed)!r}, "
                f"extra={sorted(observed - set(allowed))!r}.",
            ),
        )
    row_count = record.get("row_count")
    for relative_ref in EYE_GEOMETRY_AUTHORITY_ARRAY_PATHS:
        declared = allowed[relative_ref]
        node = _get(run_group, relative_ref)
        shape = declared.get("shape") if isinstance(declared, Mapping) else None
        if (
            not _is_array(node)
            or not isinstance(declared, Mapping)
            or set(declared) != _AUTHORITY_ARRAY_ENTRY_KEYS
            or declared.get("array_ref") != f"/{run_path}/{relative_ref}"
            or declared.get("relative_ref") != relative_ref
            or declared.get("canonicalization") != ARRAY_PAYLOAD_CANONICALIZATION
            or not isinstance(shape, list)
            or not shape
            or shape[0] != row_count
            or declared.get("dtype") != np.dtype(node.dtype).str
            or shape != [int(value) for value in node.shape]
            or not _is_sha256(declared.get("content_sha256"))
        ):
            return (
                _issue(
                    "subset_array_metadata_mismatch",
                    relative_ref,
                    f"Staged eye-geometry metadata for {relative_ref!r} differs from its authority.",
                ),
            )
        if verify_payload and array_payload_sha256(node) != declared["content_sha256"]:
            return (
                _issue(
                    "subset_array_payload_mismatch",
                    relative_ref,
                    f"Staged eye-geometry array {relative_ref!r} differs from its "
                    "authority's allowed_arrays content digest.",
                ),
            )
    return ()
