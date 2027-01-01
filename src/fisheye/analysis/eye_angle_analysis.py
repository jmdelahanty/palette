#!/usr/bin/env python3
"""
Frame-wise eye angle computation for Palette archives.

This module derives head-relative eye angles, per-eye kinematics, and quality
flags from canonical subject-mask eye geometry and its source keypoint headings.
The results are stored under
``analysis/eye_angle_runs/<run>`` with full provenance metadata so downstream
tools can consume clean, frame-aligned measurements.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import dask
from dask import delayed
import numpy as np
import zarr
from rich.console import Console

try:
    from dask.distributed import Client, LocalCluster

    HAVE_DISTRIBUTED = True
except ImportError:  # pragma: no cover - depends on optional dependency
    Client = None  # type: ignore
    LocalCluster = None  # type: ignore
    HAVE_DISTRIBUTED = False

from fisheye.shared.provenance_attrs import (
    build_source_keypoints_attrs,
    resolve_source_keypoints_run,
)
from fisheye.shared.coordinate_frame_record import (
    ARRAY_PAYLOAD_CANONICALIZATION,
    array_values_sha256,
)
from fisheye.shared.coordinate_identity import (
    INSTANCE_KEY_ARRAY_REF,
    INSTANCE_KEY_MODE,
    OBSERVATION_INSTANCE_DOMAIN,
)
from fisheye.shared.coordinate_record import bind_persisted_coordinate_record
from fisheye.registry.derived_analysis_status import (
    emit_eye_angle_stage_completion,
)
from fisheye.shared.run_lineage_fingerprint import write_best_effort_run_lineage_attrs
from fisheye.shared.run_provenance import (
    PRODUCING_CODE_GIT_TIMEOUT_SECONDS,
    build_writer_run_provenance,
)
from fisheye.shared.zarr_run_completion import mark_run_complete, mark_run_started, require_runs_parent
from fisheye.shared.detect_reason_codec import REASON_BYTES_ENCODING, REASON_BYTES_MIN_WIDTH
from fisheye.refinement.subject_eye_assignment import (
    EYES_UNION_COMPONENT_ASSIGNMENT_METHOD,
)
from fisheye.shared.eye_geometry_source import (
    EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_BODY_FRAME_AUTHORITY_SCHEMA_VERSION,
    EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_BODY_FRAME_CANDIDATE_AUTHORITY_SCHEMA_VERSION,
    REFINED_EYE_ASSIGNMENT_EVIDENCE_PUBLISHED_RECEIPT_SCHEMA_VERSION,
    build_refined_eye_assignment_evidence,
    EYE_GEOMETRY_STAGE_REFINED_SUBJECT,
    EYE_GEOMETRY_STAGE_SUBJECT_SHAPE,
    EYE_GEOMETRY_SUBJECT_SHAPE_CANDIDATE_AUTHORITY_MODE,
    EYE_GEOMETRY_STAGE_EYE_GEOMETRY_RUN,
    resolve_eye_geometry_run_ellipse_source,
    resolve_eye_geometry_source,
    resolve_subject_shape_assignment_keypoint_authority_pointer,
)
from fisheye.shared.mask_geometry import (
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID,
)
from fisheye.shared.eye_geometry_run_contract import (
    EYE_GEOMETRY_ELLIPSE_DESCRIPTOR,
    EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_MESSAGE,
    EYE_GEOMETRY_PRE_RELEASE_ELLIPSE_DESCRIPTOR,
    EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_MESSAGE,
    EYE_GEOMETRY_SUBJECT_SHAPE_SHARED_ELLIPSE_LAYOUT,
    PIXEL_PROVIDER_KIND_VERIFIED_READER,
    build_pixel_provider_record,
    pre_release_descriptor_refusal,
    validate_eye_geometry_run_authority,
)
from fisheye.shared.subject_shape_coordinate_publication import (
    SUBJECT_SHAPE_SOURCE_BINDING_ATTR,
    SUBJECT_SHAPE_SOURCE_BINDING_DIGEST_ATTR,
)
from fisheye.shared.keypoint_coordinate_publication import (
    KEYPOINT_LABEL_AUTHORITY_ATTR,
    KEYPOINT_LABEL_AUTHORITY_SCHEMA_ID,
    KEYPOINT_LABEL_AUTHORITY_SCHEMA_VERSION,
    load_persisted_keypoint_coordinate_surfaces,
)
from fisheye.shared.zarr.assignment_keypoint_rebinding import (
    ASSIGNMENT_KEYPOINT_SOURCE_DIRECT_PROFILE,
    ASSIGNMENT_KEYPOINT_SOURCE_REBINDING_PROFILE,
    load_assignment_keypoint_source,
)
from fisheye.pose.body_frame import (
    BODY_FRAME_ANGLE_CONVENTION,
    BODY_FRAME_COORDINATE_SPACE_ROI,
    BODY_FRAME_ESTIMATOR_KEYPOINT_HEAD_AXIS,
    BODY_FRAME_SCHEMA_ID,
    BODY_FRAME_SCHEMA_VERSION,
    build_keypoint_body_frame_contract_attrs,
)
# Names that moved to eye_angle_kernel stay importable from this module.
from fisheye.analysis.eye_angle_kernel import (
    ANGLE_SMOOTHING_WINDOW,
    ELLIPSE_CIRCULARITY_THRESHOLD,
    MAJOR_AXIS_MARGINAL_DOT_THRESHOLD,
    REASON_CODE_MAP,
    REASON_DETECTION_FAILURE,
    REASON_HEADING_INVALID,
    REASON_LEFT_ELLIPSE_INVALID,
    REASON_MULTI_DETECTION,
    REASON_NO_DETECTION,
    REASON_NONE,
    REASON_RIGHT_ELLIPSE_INVALID,
    EyeAngleResults,
    _compute_delta,
    _process_chunk,
    _project_detection_arrays_to_frames,
    _project_detection_bool_to_frames,
    _resolve_smoothing_window,
    _rotate_body_frame_90,
    _signed_angle_from_body_axes,
    _smooth_signal,
    _to_half_turn,
    _undirected_axis_separation_deg,
    _wrap_signed_degrees,
)
# eye_angle_analysis.v6 arithmetic, moved with _process_chunk (same re-export rule).
from fisheye.analysis.eye_angle_kernel import (
    EYE_ANGLE_BODY_FRAME_SOURCE_KEYPOINT_FALLBACK,
    EYE_ANGLE_BODY_FRAME_SOURCE_NONE,
    EYE_ANGLE_BODY_FRAME_SOURCE_SUPPLIED,
    REASON_BODY_FRAME_KEYPOINT_FALLBACK,
    REASON_CODE_MAP_V6,
    REASON_CODE_MAP_V6_MASK_QUALITY_GATED,
    REASON_LEFT_EYE_MASK_QUALITY_UNUSABLE,
    REASON_RIGHT_EYE_MASK_QUALITY_UNUSABLE,
    _mask_quality_body_frame_row_counts,
    _merge_supplied_body_frame,
    _process_chunk_v6,
    _process_chunk_with_body_frame,
    _process_chunk_with_supplied_body_frame,
    _supplied_body_frame_usable,
)
from fisheye.pose.schema import (
    resolve_keypoint_labels_from_attrs,
    resolve_required_keypoint_indices_from_attrs,
)
from fisheye.shared.metadata import get_fps
from fisheye.shared.zarr.subject_mask_quality_verdicts import (
    SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY,
    SUBJECT_MASK_QUALITY_EYE_VERDICT_COMPONENTS,
    QUALITY_STORE_RECORDING_ARCHIVE,
    exact_subject_mask_quality_run_name,
    resolve_subject_mask_quality_store_path,
    resolve_subject_mask_quality_eye_verdicts,
    validate_subject_mask_quality_eye_verdict_record,
)
from fisheye.shared.system_metadata import get_git_info
from fisheye.shared.zarr_io import open_zarr_root
from fisheye.shared.eye_angle_schema import (
    CANONICAL_FRAME_ANGLE_CHANNELS,
    CANONICAL_ROI_ANGLE_CHANNELS,
    FRAME_QA_CHANNELS,
    ROI_QA_CHANNELS,
    ROI_VECTOR_CHANNELS,
    EYE_ANGLE_ARRAY_SCHEMA_ATTR,
    EYE_ANGLE_COLUMN_ORDER_PROFILE,
    EYE_ANGLE_COLUMN_ORDER_SCHEMA_ID,
    EYE_ANGLE_LAYOUT_CHOICES,
    EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2,
    EYE_ANGLE_LAYOUT_DEFAULT,
    EYE_ANGLE_LAYOUT_HIERARCHICAL_V1 as _EYE_ANGLE_LAYOUT_HIERARCHICAL_V1,
    EYE_ANGLE_LEGACY_RUN_SCHEMA_VERSION,
    EYE_ANGLE_RUN_SCHEMA_ID,
    EYE_ANGLE_RUN_SCHEMA_VERSION,
    EyeAngleDimensions,
    MEDIAN_ANGLE_CHANNELS,
    MEDIAN_FRAME_SOURCE_CHANNELS,
    MEDIAN_ROI_SOURCE_CHANNELS,
    MEDIAN_SOURCE_ANGLE_CHANNELS,
    collect_eye_angle_arrays,
    collect_eye_angle_channel_index_attrs,
    eye_angle_array_schema_manifest,
    eye_angle_channel_index_attrs,
    eye_angle_channel_metadata,
    eye_qa_channel_metadata,
    eye_vector_channel_metadata,
    is_median_filtered_method_version,
    is_moment_equivalent_ellipse_method_version,
    _formula_for_angle_channel as _schema_formula_for_angle_channel,
    semantic_angle_channel_order as _schema_semantic_angle_channel_order,
    validate_eye_angle_compact_arrays,
    validate_eye_angle_value_aliases,
    canonical_exact_json_bytes,
)
from fisheye.analysis.eye_angle_schema import validate_eye_angle_compact_run
from fisheye.analysis.eye_angle_median_filter import (
    EYE_ANGLE_MEDIAN_WINDOW_MS,
    EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCE_CLI,
    EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCE_DEFAULT,
    median_filter_contract,
    median_filter_detection_rows,
    median_filter_frame_rows,
)
from fisheye.analysis.eye_angle_storage import (
    EYE_ANGLE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
    EYE_ANGLE_LEGACY_EXPLICIT_STORAGE,
    EYE_ANGLE_STORAGE_CANDIDATE_ATTR,
    EYE_ANGLE_STORAGE_PLAN_ATTR,
    EYE_ANGLE_STORAGE_PROFILE_CHOICES,
    build_eye_angle_candidate_storage_plan,
    create_eye_angle_array_from_entry,
    eye_angle_storage_entries_by_path,
    is_eye_angle_storage_candidate,
)
from fisheye.shared.zarr.analysis_storage_planning import (
    AnalysisArrayStoragePlanReceipt,
    AnalysisStoragePlanReceipt,
)

# Preserve the long-standing module import surface while the implementation
# and exact declarations live in ``eye_angle_schema``.
EYE_ANGLE_LAYOUT_HIERARCHICAL_V1 = _EYE_ANGLE_LAYOUT_HIERARCHICAL_V1
_formula_for_angle_channel = _schema_formula_for_angle_channel

DERIVATIVE_MAX_DT = 0.25  # seconds; ignore large gaps when computing discrete derivatives
_HEAD_KEYPOINT_LABELS = ("swim_bladder", "eye_left", "eye_right")
SUPPORTED_SCHEDULERS = ("single-threaded", "threads", "processes", "distributed")
EXECUTION_BACKENDS = ("serial_driver", "dask_worker_chunks")
SERIAL_EXECUTION_BACKEND = "serial_driver"
DASK_WORKER_EXECUTION_BACKEND = "dask_worker_chunks"
EYE_ANGLE_OUTPUT_SCHEMA_ID = "analysis.eye_angle_output_schema"
EYE_ANGLE_OUTPUT_SCHEMA_VERSION = 9
# eye_angle_analysis.v6 outputs (adds the stored median-filtered arrays).
EYE_ANGLE_OUTPUT_SCHEMA_VERSION_V6 = 10
EYE_ANGLE_VARIANT_SCHEMA_ID = "analysis.eye_angle_variant_schema"
EYE_ANGLE_VARIANT_SCHEMA_VERSION = 1
EYE_ANGLE_ALGORITHM_CONTRACT_SCHEMA_ID = "analysis.eye_angle_algorithm_contract"
EYE_ANGLE_ALGORITHM_CONTRACT_SCHEMA_VERSION = 1
EYE_ANGLE_METHOD = "ellipse_and_centroid_eye_angles"
EYE_ANGLE_METHOD_VERSION_V5 = "eye_angle_analysis.v5"
# v6: eye angles against the subject-shape (mask-centroid) body frame, with
# the keypoint body frame as a flagged per-row fallback.  Explicitly selected;
# v5 stays the default and the value of EYE_ANGLE_METHOD_VERSION.
EYE_ANGLE_METHOD_VERSION_V6 = "eye_angle_analysis.v6"
# v7: exactly v6 (subject-shape body frame with keypoint fallback, stored
# median arrays), except that the per-eye ellipse inputs are read from an
# explicitly named analysis/eye_geometry_runs/<run>: moment-equivalent
# ellipses (darkness-weighted second-order image moments of the refined eye
# mask's pixels), not ellipses fitted to the mask outline as v5/v6 read.  Same
# numeric layout, so the v6 kernel reads them unchanged.  Always a selector-ineligible
# candidate: the eye-geometry family is candidate-only.
EYE_ANGLE_METHOD_VERSION_V7 = "eye_angle_analysis.v7"
EYE_ANGLE_METHOD_VERSION = EYE_ANGLE_METHOD_VERSION_V5
EYE_ANGLE_METHOD_VERSIONS = (
    EYE_ANGLE_METHOD_VERSION_V5,
    EYE_ANGLE_METHOD_VERSION_V6,
    EYE_ANGLE_METHOD_VERSION_V7,
)
# Method versions that read the subject-shape body frame (v6 grammar).
EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS = frozenset(
    {EYE_ANGLE_METHOD_VERSION_V6, EYE_ANGLE_METHOD_VERSION_V7}
)
# Closed set of eye-geometry recipes whose ellipses v7 admits.  A recipe
# parameter change is a new recipe digest (a new eye-geometry run identity and
# therefore a new eye-angle source contract), never a new method version.
# v2 differs from v1 only in the ruler of the stored ellipse centre (+0.5 px);
# v7 reads only the axes, angle and success of an ellipse (eye_angle_kernel
# ``_process_chunk_with_body_frame``), never its centre, so both are admitted
# and give identical angles.
EYE_ANGLE_V7_ADMITTED_EYE_GEOMETRY_RECIPE_IDS = frozenset(
    {DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID, DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID}
)
# v7 refuses an eye-geometry run whose crop pixels were not verified against
# the digest mask inference recorded (``pixels_unverified_candidate``) unless
# this explicit opt-in is given; the opt-in and the observed status are
# recorded in eye_angle_source_contracts.ellipse_source.admission and in the
# algorithm contract's ellipse_input.eye_geometry_pixels.
EYE_ANGLE_V7_ALLOW_UNVERIFIED_PIXELS_FLAG = "--allow-unverified-eye-geometry-pixels"
# v7 refuses an eye-geometry run whose pixels came from a custom pixel provider
# (sealed ``pixel_provider.kind`` other than ``verified_pixel_reader``) unless
# this explicit opt-in is given: the digest comparison covers a custom
# provider's pixels only, never its in-frame map.  Independent of the
# unverified-pixels opt-in; recorded beside it in ellipse_source.admission and
# in ellipse_input.eye_geometry_pixels.
EYE_ANGLE_V7_ALLOW_CUSTOM_PIXEL_PROVIDER_FLAG = "--allow-custom-eye-geometry-pixel-provider"
EYE_ANGLE_V7_ELLIPSE_SOURCE_SCHEMA_ID = "palette.eye_angle_ellipse_source"
EYE_ANGLE_V7_ELLIPSE_SOURCE_SCHEMA_VERSION = 1
# Flat ``source_geometry_kind`` of a v7 run: its ellipses come from an
# ``analysis/eye_geometry_runs/<run>``.  Same grammar as the v5/v6 kinds
# (``<source family>_eye_geometry``).
EYE_ANGLE_V7_SOURCE_GEOMETRY_KIND = "eye_geometry_run_eye_geometry"
EYE_ANGLE_V6_BODY_FRAME_RECIPE = "subject_shape_body_frame_with_keypoint_fallback_v1"
EYE_ANGLE_V6_BODY_FRAME_ESTIMATOR = (
    "subject_shape_mask_centroid_axis_with_keypoint_head_axis_fallback"
)
EYE_ANGLE_V6_REQUIRED_EYE_ASSIGNMENT_METHOD = EYES_UNION_COMPONENT_ASSIGNMENT_METHOD
EYE_ANGLE_ROW_AXIS = "keypoint_detection_rows"
EYE_ANGLE_DENSE_CHUNK_ROWS = 4_096
EYE_ANGLE_DENSE_CHUNK_COLUMNS = 16
EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_ID = (
    "palette.eye_angle_staged_input_integrity_receipt"
)
EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION = 1
EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCOPE = (
    "materializer_private_exact_worker_input_snapshot_v1"
)
EYE_ANGLE_STAGED_INPUT_CHUNK_SCHEMA_ID = (
    "palette.eye_angle_staged_input_chunk_integrity_receipt"
)
EYE_ANGLE_STAGED_INPUT_CHUNK_SCHEMA_VERSION = 1
EYE_ANGLE_INPUT_PAYLOAD_CANONICALIZATION = (
    "numpy_dtype_shape_c_order_bytes_v1"
)
_EYE_ANGLE_WORKER_LOGICAL_INPUTS = (
    "ellipse_params",
    "ellipse_success",
    "keypoints_roi",
    "detection_success",
    "instance_key",
    "source_acquisition_frame_index",
)
# v6 worker inputs: the v5 closure plus the subject-shape body-frame axes and
# validity.  The supplied origin is never read (see _process_chunk_v6).
_EYE_ANGLE_V6_BODY_FRAME_LOGICAL_INPUTS = (
    "body_frame_forward_axis_xy",
    "body_frame_left_axis_xy",
    "body_frame_axis_valid",
)
_EYE_ANGLE_WORKER_LOGICAL_INPUTS_V6 = (
    _EYE_ANGLE_WORKER_LOGICAL_INPUTS + _EYE_ANGLE_V6_BODY_FRAME_LOGICAL_INPUTS
)
# Staged-input receipt/chunk schema version -> closed logical input inventory.
EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V6 = 2
# Version 3 (eye_angle_analysis.v7) has the v6 logical inventory; its
# ellipse_params/ellipse_success are read from the eye-geometry run, and the
# receipt additionally seals that run's detached authority.  The version is
# therefore bound to the method, never inferred from the inventory.
EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V7 = 3
# Opt-in eye-mask quality gate (v6/v7 only): one more worker input, the
# admitted quality run's eye verdicts.  Versions 4 (v6) and 5 (v7) are used
# only by gated runs; ungated v6/v7 keep versions 2/3 byte-identical.  Like
# 2/3, the version is bound to the method, never inferred from the inventory.
_EYE_ANGLE_MASK_QUALITY_LOGICAL_INPUT = "eye_mask_quality_usable"
_EYE_ANGLE_WORKER_LOGICAL_INPUTS_MASK_QUALITY_GATED = (
    _EYE_ANGLE_WORKER_LOGICAL_INPUTS_V6 + (_EYE_ANGLE_MASK_QUALITY_LOGICAL_INPUT,)
)
EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V6_MASK_QUALITY_GATED = 4
EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V7_MASK_QUALITY_GATED = 5
_EYE_ANGLE_LOGICAL_INPUTS_BY_RECEIPT_VERSION = {
    1: _EYE_ANGLE_WORKER_LOGICAL_INPUTS,
    2: _EYE_ANGLE_WORKER_LOGICAL_INPUTS_V6,
    3: _EYE_ANGLE_WORKER_LOGICAL_INPUTS_V6,
    4: _EYE_ANGLE_WORKER_LOGICAL_INPUTS_MASK_QUALITY_GATED,
    5: _EYE_ANGLE_WORKER_LOGICAL_INPUTS_MASK_QUALITY_GATED,
}
_EYE_ANGLE_RECEIPT_VERSION_METHOD = {
    EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V6: EYE_ANGLE_METHOD_VERSION_V6,
    EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V7: EYE_ANGLE_METHOD_VERSION_V7,
    EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V6_MASK_QUALITY_GATED: (
        EYE_ANGLE_METHOD_VERSION_V6
    ),
    EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V7_MASK_QUALITY_GATED: (
        EYE_ANGLE_METHOD_VERSION_V7
    ),
}
_EYE_ANGLE_MASK_QUALITY_GATED_RECEIPT_VERSIONS = frozenset(
    {
        EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V6_MASK_QUALITY_GATED,
        EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V7_MASK_QUALITY_GATED,
    }
)
# Quality recipes whose per-eye verdicts may gate eye angles, by
# (profile_id, profile_version, policy_digest): the reviewed recipe AND its
# reviewed thresholds (the registered default policy).  A run of the same
# recipe with other thresholds is refused.  Admitting another recipe is one
# entry here; nothing else depends on which recipe it is.  The default recipe
# subject_v1_lr_observation_local is deliberately absent.
EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES = frozenset(
    {
        (
            "subject_v1_lr_raw_agreement_observation_local",
            1,
            "55fac4469ee194b4e5a74ae93e6c795637f9306e81fac4887eb07465be4d6384",
        ),
        (
            "subject_v1_lr_eye_pair_connectivity_observation_local",
            1,
            "00f38496bb11f31ec84eb2df45781c260ef0a698459332abf12f279c5bffc345",
        ),
        # Wraps the connectivity recipe; its eye verdicts are that recipe's
        # (its added rule changes only subject_body), so one quality run can
        # serve this gate and a subject_body gate.
        (
            "subject_v1_lr_eye_pair_connectivity_body_containment_observation_local",
            1,
            "03a71a15048b83168422feaeb6372e8d970ea2b661060ddb6931c4f7f139d155",
        ),
        # Version 2 of the body-containment recipe changes only how
        # subject_body is proposed (two present organs must agree) and
        # appends a judged-count metric; its eye verdicts are still the
        # connectivity recipe's.
        (
            "subject_v1_lr_eye_pair_connectivity_body_containment_observation_local",
            2,
            "d707b645c54e3cc28788c95ca3adf0c5e95b36f3298f74fe120a995eab68b1c6",
        ),
    }
)
# Sealed refined-member digests the gate compares the quality run's binding
# with (never a value re-derived from the live recording).
EYE_ANGLE_MASK_QUALITY_SEALED_BY_SUBJECT_SHAPE = (
    "subject_shape.subject_shape_source_binding.authorities"
)
EYE_ANGLE_MASK_QUALITY_SEALED_BY_EYE_GEOMETRY = (
    "eye_angle_source_contracts.ellipse_source.source_authority.refined_source"
)
EYE_ANGLE_MASK_QUALITY_ROW_IDENTITY_RULE = (
    "quality instance_key and source_acquisition_frame_index equal the eye-angle "
    "rows' arrays row for row, and source_mask_row_ids equal arange(row_count)"
)
EYE_ANGLE_MASK_QUALITY_SOURCE_SCHEMA_ID = "palette.eye_angle_mask_quality_source"
# One refusal for a quality store named without a quality run (direct writer,
# resolver and materializer alike).
EYE_ANGLE_MASK_QUALITY_STORE_WITHOUT_RUN_MESSAGE = (
    "--mask-quality-store was given without --mask-quality-run: a quality store "
    "only says where a quality run lives, so name the quality run with "
    "--mask-quality-run (or drop --mask-quality-store for an ungated run)."
)
EYE_ANGLE_MASK_QUALITY_SOURCE_SCHEMA_VERSION = 1
EYE_ANGLE_MASK_QUALITY_GATE_ID = "per_eye_proposed_component_usable_gate_v1"
EYE_ANGLE_WORKER_INPUT_ATTESTATION_SCHEMA_ID = (
    "palette.eye_angle_worker_input_attestation"
)
EYE_ANGLE_WORKER_INPUT_ATTESTATION_SCHEMA_VERSION = 1
EYE_ANGLE_WORKER_INPUT_ATTESTATION_PROFILE = (
    "complete_receipt_chunk_set_verified_in_worker_memory_v1"
)
EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL = "canonical_subject_shape_assignment"
EYE_ANGLE_KEYPOINT_SOURCE_REFINED_DIAGNOSTIC = (
    "legacy_unverified_refined_keypoint_diagnostic"
)
EYE_ANGLE_REFINED_DIAGNOSTIC_COORDINATE_CONTRACT = (
    "palette.eye_angles.legacy_refined_keypoint_diagnostic_nonselector.v1"
)
EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCHEMA_ID = (
    "palette.eye_angle_staged_canonical_keypoint_authority"
)
EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCHEMA_VERSION = 2
_EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_LEGACY_VERSIONS = frozenset({1})
EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCOPE = (
    "materializer_private_subject_shape_assignment_keypoints_subset_v1"
)

_BASE_ROI_RESULT_FIELDS: tuple[tuple[str, str], ...] = (
    ("left_deg", "left_deg"),
    ("right_deg", "right_deg"),
    ("left_signed_deg", "left_signed_deg"),
    ("right_signed_deg", "right_signed_deg"),
    ("left_major_signed_deg", "left_major_signed_deg"),
    ("right_major_signed_deg", "right_major_signed_deg"),
    ("left_eye_angle_deg", "left_eye_angle_deg"),
    ("right_eye_angle_deg", "right_eye_angle_deg"),
    ("vergence_eye_angle_deg", "vergence_eye_angle_deg"),
    ("vergence_deg", "vergence_deg"),
    ("vergence_signed_deg", "vergence_signed_deg"),
    ("vergence_major_signed_deg", "vergence_major_signed_deg"),
    ("version_deg", "version_deg"),
    ("version_major_deg", "version_major_deg"),
    ("left_minor_signed_deg", "left_minor_signed_deg"),
    ("right_minor_signed_deg", "right_minor_signed_deg"),
    ("vergence_minor_signed_deg", "vergence_minor_signed_deg"),
    ("version_minor_deg", "version_minor_deg"),
    ("left_gaze_deg", "left_gaze_deg"),
    ("right_gaze_deg", "right_gaze_deg"),
    ("left_gaze_signed_deg", "left_gaze_signed_deg"),
    ("right_gaze_signed_deg", "right_gaze_signed_deg"),
    ("vergence_gaze_deg", "vergence_gaze_deg"),
    ("vergence_gaze_signed_deg", "vergence_gaze_signed_deg"),
    ("left_nasal_gaze_deg", "left_nasal_gaze_deg"),
    ("right_nasal_gaze_deg", "right_nasal_gaze_deg"),
    ("mean_eye_vergence_gaze_deg", "mean_eye_vergence_gaze_deg"),
    ("version_gaze_deg", "version_gaze_deg"),
    ("heading_deg", "heading_deg"),
    ("left_centroid_deg", "left_centroid_deg"),
    ("right_centroid_deg", "right_centroid_deg"),
    ("vergence_centroid_deg", "vergence_centroid_deg"),
)

_BASE_QA_RESULT_FIELDS: tuple[tuple[str, str], ...] = (
    ("valid_left", "valid_left"),
    ("valid_right", "valid_right"),
    ("valid_frame", "valid_frame"),
    ("reason_codes", "reason_codes"),
    ("left_major_axis_marginal", "left_major_axis_marginal"),
    ("right_major_axis_marginal", "right_major_axis_marginal"),
    ("major_axis_marginal", "major_axis_marginal"),
)

_BASE_SUPPORT_RESULT_FIELDS: tuple[tuple[str, str], ...] = (
    ("ellipse_major", "ellipse_major"),
    ("ellipse_minor", "ellipse_minor"),
    ("ellipse_ratio", "ellipse_ratio"),
)


def _eye_angle_definition_attrs() -> Dict[str, object]:
    """Return stable metadata definitions for eye-angle output arrays."""
    return {
        "signed_angles": True,
        "signed_angle_convention": "per-eye signed angles are body-frame anatomical-left-positive",
        "canonical_eye_orientation_axis": "ellipse_major",
        "canonical_eye_orientation_arrays": ["left_major_signed_deg", "right_major_signed_deg"],
        "angle_zero": "major axis aligned with body forward axis (0 deg = AP-aligned at rest)",
        "angle_sign_convention": "positive = rotation toward anatomical left",
        "axis_ambiguity_resolution": (
            "ellipse major axis is resolved into the body-frame forward half-plane; "
            "gaze/minor direction is derived by eye-specific 90 degree rotation from that resolved major axis"
        ),
        "major_axis_marginal_definition": (
            f"abs(dot(resolved_major_axis_xy, forward_axis_xy)) < {MAJOR_AXIS_MARGINAL_DOT_THRESHOLD}"
        ),
        "vergence_definition": "undirected_axis_separation(left_signed_deg, right_signed_deg)",
        "vergence_signed_definition": "same as vergence_deg for directionless ellipse axes",
        "version_definition": "0.5*(left_signed_deg + right_signed_deg)",
        "major_signed_angles": True,
        "major_signed_angle_convention": "major-axis signed angles are body-frame anatomical-left-positive",
        "major_vergence_definition": "undirected_axis_separation(left_major_signed_deg, right_major_signed_deg)",
        "major_vergence_signed_definition": "same as vergence_major_signed_deg for directionless ellipse axes",
        "major_version_definition": "0.5*(left_major_signed_deg + right_major_signed_deg)",
        "eye_frame_angles": True,
        "eye_frame_angle_convention": (
            "left/right_eye_angle_deg are eye-frame nasal-positive angles "
            "(Bianco/Engert-lab convention); left_eye_angle_deg = -left_major_signed_deg, "
            "right_eye_angle_deg = +right_major_signed_deg"
        ),
        "vergence_eye_angle_definition": (
            "vergence_eye_angle_deg = left_eye_angle_deg + right_eye_angle_deg "
            "(signed sum of per-eye nasal rotations); positive = converged, "
            "negative = diverged, zero = at rest"
        ),
        "minor_signed_angles": True,
        "minor_signed_angle_convention": (
            "per-eye minor/gaze signed angles are body-frame anatomical-left-positive "
            "and derived from resolved major axes"
        ),
        "minor_vergence_definition": "undirected_axis_separation(left_minor_signed_deg, right_minor_signed_deg)",
        "minor_vergence_signed_definition": "same as vergence_minor_deg for directionless ellipse axes",
        "minor_version_definition": "0.5*(left_minor_signed_deg + right_minor_signed_deg)",
        "preferred_eye_axis": "ellipse_major",
        "preferred_angle_family": "gaze",
        "gaze_angle_source": "ellipse_minor_derived_from_resolved_major_axis",
        "gaze_angle_definition": (
            "left/right_gaze_signed_deg are signed gaze/minor-axis angles derived from the "
            "forward-half-plane resolved major axis; left eye = major + 90 deg, right eye = major - 90 deg"
        ),
        "gaze_vector_definition": (
            "left/right_gaze_xy are ROI/image-space unit vectors for the same derived gaze directions"
        ),
        "gaze_vergence_definition": "undirected_axis_separation(left_gaze_signed_deg, right_gaze_signed_deg)",
        "gaze_vergence_signed_definition": "same as vergence_gaze_deg for directionless ellipse axes",
        "gaze_total_vergence_definition": (
            "vergence_gaze_deg retains the v3-compatible undirected axis separation; "
            "under expected outward anatomical eye-axis polarity it equals "
            "left_nasal_gaze_deg + right_nasal_gaze_deg"
        ),
        "mean_eye_vergence_gaze_definition": "0.5 * (left_nasal_gaze_deg + right_nasal_gaze_deg)",
        "nasal_gaze_definition": "90 - abs(outward_from_midline_gaze_axis_angle_deg)",
        "beast_comparable_eye_vergence": "mean_eye_vergence_gaze_deg",
        "gaze_version_definition": "0.5*(left_gaze_signed_deg + right_gaze_signed_deg)",
        "body_frame_schema_id": BODY_FRAME_SCHEMA_ID,
        "body_frame_schema_version": BODY_FRAME_SCHEMA_VERSION,
        "body_frame_estimator": "keypoint_head_axis",
    }


def _source_geometry_kind(stage_group: str) -> str:
    return {
        EYE_GEOMETRY_STAGE_SUBJECT_SHAPE: "subject_shape_eye_geometry",
        EYE_GEOMETRY_STAGE_REFINED_SUBJECT: "refined_subject_eye_geometry",
        EYE_GEOMETRY_STAGE_EYE_GEOMETRY_RUN: EYE_ANGLE_V7_SOURCE_GEOMETRY_KIND,
    }.get(str(stage_group), "unknown_eye_geometry")


def _flat_eye_geometry_source_attrs(context: "EyeAngleInputContext") -> Dict[str, object]:
    """The flat ``source_eye_geometry_*`` run attrs: the source of the ellipses.

    v5/v6 read the ellipses from the subject-shape (or refined-subject) source,
    which is also ``context.eye_geometry``; their attrs are unchanged.  v7
    reads them from the admitted eye-geometry run, so its flat attrs name that
    run (the subject-shape run stays in ``source_subject_shape_run``).
    """

    if context.method_version == EYE_ANGLE_METHOD_VERSION_V7:
        contract = context.ellipse_source_contract
        if not isinstance(contract, Mapping) or context.ellipse_source is None:
            raise ValueError(
                f"{EYE_ANGLE_METHOD_VERSION_V7} context lacks its admitted "
                "eye-geometry ellipse source."
            )
        if (
            contract.get("stage_group") != EYE_GEOMETRY_STAGE_EYE_GEOMETRY_RUN
            or contract.get("run_name") != context.ellipse_source.run_name
        ):
            raise ValueError(
                f"{EYE_ANGLE_METHOD_VERSION_V7} admitted ellipse source does not "
                "name the resolved eye-geometry run."
            )
        stage_group = EYE_GEOMETRY_STAGE_EYE_GEOMETRY_RUN
        run_name = context.ellipse_source.run_name
    else:
        stage_group = context.eye_geometry.stage_group
        run_name = context.eye_geometry.run_name
    return {
        "source_eye_geometry_stage": stage_group,
        "source_eye_geometry_run": run_name,
        "source_geometry_kind": _source_geometry_kind(stage_group),
    }


_V7_PRE_RELEASE_ATTR_FORM_MESSAGE = (
    "it was written with the pre-release eye_angle_analysis.v7 attribute form "
    "(flat source_eye_geometry_stage/source_eye_geometry_run naming the "
    "subject-shape run instead of the eye-geometry run that supplied the "
    "ellipses) and must be re-made with the current writer"
)


def v7_ellipse_eye_geometry_run_from_attrs(attrs: Mapping[str, Any]) -> str:
    """Return the eye-geometry run a v7 eye-angle run's flat attrs name.

    Requires the flat ``source_eye_geometry_stage``/``source_eye_geometry_run``/
    ``source_geometry_kind`` to name the eye-geometry run sealed in
    ``eye_angle_source_contracts.ellipse_source``.  A run written with the
    pre-release form (flat attrs naming the subject-shape run) is refused with
    a message that says so; there is no compatibility reading of that form.
    A run whose sealed ellipse source carries the pre-release eye-geometry
    ellipse descriptor is refused the same way.
    """

    if attrs.get("method_version") != EYE_ANGLE_METHOD_VERSION_V7:
        raise ValueError(
            f"Only {EYE_ANGLE_METHOD_VERSION_V7} runs read ellipses from an "
            f"eye-geometry run; got {attrs.get('method_version')!r}."
        )
    stage = attrs.get("source_eye_geometry_stage")
    run = attrs.get("source_eye_geometry_run")
    if stage == EYE_GEOMETRY_STAGE_SUBJECT_SHAPE:
        raise ValueError(
            f"Eye-angle run refused: {_V7_PRE_RELEASE_ATTR_FORM_MESSAGE}."
        )
    source_contracts = attrs.get("eye_angle_source_contracts")
    ellipse_source = (
        source_contracts.get("ellipse_source")
        if isinstance(source_contracts, Mapping)
        else None
    )
    sealed_run = (
        ellipse_source.get("run_name") if isinstance(ellipse_source, Mapping) else None
    )
    if (
        not isinstance(sealed_run, str)
        or not sealed_run
        or not isinstance(ellipse_source, Mapping)
        or ellipse_source.get("stage_group") != EYE_GEOMETRY_STAGE_EYE_GEOMETRY_RUN
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} eye-angle run lacks its sealed "
            "eye_angle_source_contracts.ellipse_source eye-geometry run."
        )
    if (
        stage != EYE_GEOMETRY_STAGE_EYE_GEOMETRY_RUN
        or run != sealed_run
        or attrs.get("source_geometry_kind") != EYE_ANGLE_V7_SOURCE_GEOMETRY_KIND
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} eye-angle run flat source attrs "
            f"({stage!r}, {run!r}, {attrs.get('source_geometry_kind')!r}) do not "
            f"name its sealed eye-geometry run {EYE_GEOMETRY_STAGE_EYE_GEOMETRY_RUN}/"
            f"{sealed_run}."
        )
    if ellipse_source.get("ellipse_descriptor") == EYE_GEOMETRY_PRE_RELEASE_ELLIPSE_DESCRIPTOR:
        raise ValueError(
            f"Eye-angle run refused: its ellipses come from {EYE_GEOMETRY_STAGE_EYE_GEOMETRY_RUN}/"
            f"{sealed_run}, and {EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_MESSAGE}; re-make "
            "that run, then this eye-angle run."
        )
    return sealed_run


# Component group attrs copied from the eye-geometry authority into each v7
# ellipse_source component's ellipse_source_contract (when present).
_V7_COMPONENT_ELLIPSE_SOURCE_CONTRACT_KEYS = (
    "ellipse_method",
    "ellipse_recipe_sha256",
    "geometry_schema_id",
    "geometry_method",
    "source_mask_component",
    "ellipse_descriptor",
)


def v7_ellipse_source_authority_from_attrs(attrs: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the eye-geometry authority sealed in a v7 run's ellipse_source.

    Requires every ``ellipse_source`` field that :func:`_admit_v7_ellipse_source`
    copies from that authority to equal it: run name and path, recipe,
    pixel-verification status, candidate status, pixel provider, ellipse
    descriptor, producer, per-component source contracts, and the admission's
    rows, row identity and refined source; and the recorded admission
    requirements (verified pixels, standard provider) to hold for it.  Reads
    attributes only; whether the authority is current against the archive is
    :func:`validate_live_eye_geometry_run_authority`'s check.
    """

    run_name = v7_ellipse_eye_geometry_run_from_attrs(attrs)
    ellipse_source = attrs["eye_angle_source_contracts"]["ellipse_source"]
    authority = ellipse_source.get("source_authority")
    if not isinstance(authority, Mapping):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse_source for {run_name!r} lacks its "
            "sealed eye-geometry run authority."
        )
    recipe = authority.get("recipe") if isinstance(authority.get("recipe"), Mapping) else {}
    refined = (
        authority.get("refined_source")
        if isinstance(authority.get("refined_source"), Mapping)
        else {}
    )
    row_identity = (
        authority.get("row_identity")
        if isinstance(authority.get("row_identity"), Mapping)
        else {}
    )
    source_attrs = authority.get("source_contract_attrs")
    execution = (
        source_attrs.get("eye_geometry_execution")
        if isinstance(source_attrs, Mapping)
        else None
    )
    execution = execution if isinstance(execution, Mapping) else {}
    component_attrs = authority.get("component_attrs")
    component_attrs = component_attrs if isinstance(component_attrs, Mapping) else {}
    provider = authority.get("pixel_provider")
    expected = {
        "run_name": authority.get("source_eye_geometry_run"),
        "path": str(authority.get("source_eye_geometry_run_ref") or "").removeprefix("/"),
        "recipe_id": recipe.get("recipe_id"),
        "recipe_sha256": recipe.get("recipe_sha256"),
        "pixels_verified": authority.get("pixels_verified"),
        "candidate_status": authority.get("candidate_status"),
        "pixel_provider": dict(provider) if isinstance(provider, Mapping) else provider,
        "ellipse_descriptor": authority.get("ellipse_descriptor"),
        "producer": {
            "producing_commit": execution.get("producing_commit"),
            "producing_commit_dirty": execution.get("producing_commit_dirty"),
            "fisheye_version": execution.get("fisheye_version"),
        },
    }
    differing = [
        field
        for field, value in expected.items()
        if _canonical_json_copy(ellipse_source.get(field)) != _canonical_json_copy(value)
    ]
    components = ellipse_source.get("components")
    expected_components = [
        {
            key: component_attrs[component][key]
            for key in _V7_COMPONENT_ELLIPSE_SOURCE_CONTRACT_KEYS
            if isinstance(component_attrs.get(component), Mapping)
            and key in component_attrs[component]
        }
        for component in ("eye_left", "eye_right")
    ]
    if (
        not isinstance(components, list)
        or [
            item.get("component") if isinstance(item, Mapping) else None
            for item in components
        ]
        != ["eye_left", "eye_right"]
        or [
            _canonical_json_copy(item.get("ellipse_source_contract")) for item in components
        ]
        != _canonical_json_copy(expected_components)
    ):
        differing.append("components")
    admission = ellipse_source.get("admission")
    admission = admission if isinstance(admission, Mapping) else {}
    expected_admission = {
        "row_count": authority.get("row_count"),
        "row_identity_sha256": row_identity.get("record_sha256"),
        "refined_run_path": refined.get("run_path"),
        "refined_run_manifest_payload_digest": refined.get("run_manifest_payload_digest"),
    }
    differing.extend(
        f"admission.{field}"
        for field, value in expected_admission.items()
        if admission.get(field) != value
    )
    if differing:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse_source for {run_name!r} differs from "
            f"its sealed eye-geometry run authority in {sorted(differing)}."
        )
    if admission.get("pixels_verified_required") is not False and (
        authority.get("pixels_verified") is not True
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse_source for {run_name!r} records that "
            "verified pixels were required, but its sealed eye-geometry authority is "
            f"{authority.get('candidate_status')!r}."
        )
    if admission.get("pixel_provider_standard_required") is not False and (
        not isinstance(provider, Mapping)
        or provider.get("kind") != PIXEL_PROVIDER_KIND_VERIFIED_READER
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse_source for {run_name!r} records that "
            "the standard pixel provider was required, but its sealed eye-geometry "
            f"authority records {provider!r}."
        )
    return dict(authority)


def _eye_angle_variant_schema() -> Dict[str, object]:
    """Return a UI-friendly registry of eye-angle representations.

    This is intentionally descriptive rather than executable. UIs can use the
    representation metadata to group selectable traces without hardcoding every
    field-name convention.
    """

    representations: Dict[str, Dict[str, object]] = {
        "major": {
            "display_name": "Canonical major-axis orientation",
            "role": "canonical_geometry",
            "axis": "ellipse_major",
            "coordinate_frame": "fish_body_frame",
            "units": "deg",
            "sign_convention": "positive_anatomical_left",
            "derived_from": "resolved_ellipse_major_axis",
            "preferred_for": ["geometry", "provenance", "derived_conventions"],
            "primary_roi_fields": ["left_major_signed_deg", "right_major_signed_deg"],
            "aggregate_roi_fields": ["vergence_major_signed_deg", "version_major_deg"],
            "default_plot_fields": ["left_major_signed_deg", "right_major_signed_deg"],
            "frame_fields": ["vergence_major_signed_deg", "version_major_deg"],
        },
        "eye_frame": {
            "display_name": "Bianco/Engert eye-frame angles",
            "role": "biological_presentation",
            "axis": "ellipse_major",
            "coordinate_frame": "per_eye_nasal_positive",
            "units": "deg",
            "sign_convention": "positive_nasal_for_each_eye",
            "derived_from": "major",
            "left_transform": "-left_major_signed_deg",
            "right_transform": "right_major_signed_deg",
            "preferred_for": ["paper_style_per_eye_angles", "signed_convergence"],
            "primary_roi_fields": ["left_eye_angle_deg", "right_eye_angle_deg"],
            "aggregate_roi_fields": ["vergence_eye_angle_deg"],
            "default_plot_fields": [
                "left_eye_angle_deg_smoothed",
                "right_eye_angle_deg_smoothed",
                "vergence_eye_angle_deg_smoothed",
            ],
            "frame_fields": ["left_eye_angle_deg", "right_eye_angle_deg", "vergence_eye_angle_deg"],
        },
        "gaze": {
            "display_name": "Gaze direction",
            "role": "gaze_direction",
            "axis": "ellipse_minor_derived_from_resolved_major_axis",
            "coordinate_frame": "fish_body_frame",
            "units": "deg",
            "sign_convention": "positive_anatomical_left",
            "derived_from": "major",
            "left_transform": "wrap(left_major_signed_deg + 90 deg)",
            "right_transform": "wrap(right_major_signed_deg - 90 deg)",
            "preferred_for": ["ray_drawing", "body_frame_gaze_direction", "gaze_qc"],
            "primary_roi_fields": ["left_gaze_signed_deg", "right_gaze_signed_deg"],
            "unsigned_roi_fields": ["left_gaze_deg", "right_gaze_deg"],
            "vector_roi_fields": ["left_gaze_xy", "right_gaze_xy"],
            "aggregate_roi_fields": ["vergence_gaze_deg", "version_gaze_deg"],
            "default_plot_fields": ["left_gaze_signed_deg_smoothed", "right_gaze_signed_deg_smoothed"],
            "frame_fields": ["left_gaze_signed_deg", "right_gaze_signed_deg", "vergence_gaze_deg"],
        },
        "nasal_gaze": {
            "display_name": "BEAST/Johnson nasal-gaze convergence",
            "role": "compatibility_analysis",
            "axis": "gaze_nasal_transform",
            "coordinate_frame": "per_eye_nasal_positive",
            "units": "deg",
            "sign_convention": "larger_is_more_nasal",
            "derived_from": "gaze",
            "left_transform": "90 - abs(left_gaze_signed_deg)",
            "right_transform": "90 - abs(right_gaze_signed_deg)",
            "preferred_for": ["beast_johnson_mean_eye_vergence_plots"],
            "primary_roi_fields": ["left_nasal_gaze_deg", "right_nasal_gaze_deg"],
            "aggregate_roi_fields": ["mean_eye_vergence_gaze_deg"],
            "default_plot_fields": [
                "left_nasal_gaze_deg_smoothed",
                "right_nasal_gaze_deg_smoothed",
                "mean_eye_vergence_gaze_deg_smoothed",
            ],
            "frame_fields": ["left_nasal_gaze_deg", "right_nasal_gaze_deg", "mean_eye_vergence_gaze_deg"],
        },
        "centroid": {
            "display_name": "Centroid-position diagnostics",
            "role": "diagnostic_pose_context",
            "axis": "eye_centroid_position",
            "coordinate_frame": "fish_body_frame",
            "units": "deg",
            "sign_convention": "positive_anatomical_left",
            "derived_from": "eye_centroid_positions",
            "preferred_for": ["pose_diagnostics", "covariates"],
            "primary_roi_fields": ["left_centroid_deg", "right_centroid_deg"],
            "aggregate_roi_fields": ["vergence_centroid_deg"],
            "default_plot_fields": ["left_centroid_deg_smoothed", "right_centroid_deg_smoothed"],
            "frame_fields": ["left_centroid_deg", "right_centroid_deg", "vergence_centroid_deg"],
        },
        "legacy": {
            "display_name": "Legacy compatibility aliases",
            "role": "compatibility_alias",
            "axis": "mixed_legacy",
            "coordinate_frame": "fish_body_frame",
            "units": "deg",
            "sign_convention": "see_alias_target",
            "derived_from": "major_or_gaze",
            "preferred_for": ["old_readers_only"],
            "primary_roi_fields": [
                "left_deg",
                "right_deg",
                "left_signed_deg",
                "right_signed_deg",
                "left_minor_signed_deg",
                "right_minor_signed_deg",
            ],
            "aggregate_roi_fields": [
                "vergence_deg",
                "vergence_signed_deg",
                "version_deg",
                "vergence_minor_signed_deg",
                "version_minor_deg",
            ],
            "alias_targets": {
                "left_signed_deg": "left_major_signed_deg",
                "right_signed_deg": "right_major_signed_deg",
                "left_minor_signed_deg": "left_gaze_signed_deg",
                "right_minor_signed_deg": "right_gaze_signed_deg",
                "vergence_minor_signed_deg": "vergence_gaze_deg",
                "version_minor_deg": "version_gaze_deg",
            },
        },
    }

    fields: Dict[str, Dict[str, object]] = {}
    for key, representation in representations.items():
        for group_name in (
            "primary_roi_fields",
            "aggregate_roi_fields",
            "unsigned_roi_fields",
            "vector_roi_fields",
        ):
            for field in representation.get(group_name, []):
                fields[str(field)] = {
                    "representation": key,
                    "field_role": group_name.removesuffix("_fields"),
                    "display_name": representation["display_name"],
                    "units": representation.get("units"),
                }
        for field in representation.get("default_plot_fields", []):
            fields.setdefault(str(field), {
                "representation": key,
                "field_role": "default_plot",
                "display_name": representation["display_name"],
                "units": representation.get("units"),
            })
            fields[str(field)]["default_plot"] = True

    return {
        "schema_id": EYE_ANGLE_VARIANT_SCHEMA_ID,
        "schema_version": EYE_ANGLE_VARIANT_SCHEMA_VERSION,
        "purpose": "classify eye-angle arrays into UI-selectable representations",
        "default_representation": "eye_frame",
        "representation_order": ["eye_frame", "gaze", "nasal_gaze", "major", "centroid", "legacy"],
        "representations": representations,
        "fields": fields,
    }


def _eye_angle_output_schema() -> Dict[str, object]:
    """Return a machine-readable schema for eye-angle output arrays."""

    roi_angle_outputs = [
        "left_deg",
        "right_deg",
        "left_signed_deg",
        "right_signed_deg",
        "left_major_signed_deg",
        "right_major_signed_deg",
        "left_eye_angle_deg",
        "right_eye_angle_deg",
        "vergence_eye_angle_deg",
        "vergence_deg",
        "vergence_signed_deg",
        "vergence_major_signed_deg",
        "version_deg",
        "version_major_deg",
        "left_minor_signed_deg",
        "right_minor_signed_deg",
        "vergence_minor_signed_deg",
        "version_minor_deg",
        "left_gaze_deg",
        "right_gaze_deg",
        "left_gaze_signed_deg",
        "right_gaze_signed_deg",
        "vergence_gaze_deg",
        "vergence_gaze_signed_deg",
        "left_nasal_gaze_deg",
        "right_nasal_gaze_deg",
        "mean_eye_vergence_gaze_deg",
        "version_gaze_deg",
        "heading_deg",
        "left_centroid_deg",
        "right_centroid_deg",
        "vergence_centroid_deg",
    ]
    derivative_outputs = [
        "left_speed_deg_s",
        "right_speed_deg_s",
        "vergence_speed_deg_s",
        "vergence_signed_speed_deg_s",
        "version_speed_deg_s",
        "left_gaze_speed_deg_s",
        "right_gaze_speed_deg_s",
        "vergence_gaze_speed_deg_s",
        "vergence_gaze_signed_speed_deg_s",
        "version_gaze_speed_deg_s",
        "mean_eye_vergence_gaze_speed_deg_s",
        "left_accel_deg_s2",
        "right_accel_deg_s2",
        "vergence_accel_deg_s2",
        "vergence_signed_accel_deg_s2",
        "version_accel_deg_s2",
        "left_gaze_accel_deg_s2",
        "right_gaze_accel_deg_s2",
        "vergence_gaze_accel_deg_s2",
        "vergence_gaze_signed_accel_deg_s2",
        "version_gaze_accel_deg_s2",
        "mean_eye_vergence_gaze_accel_deg_s2",
    ]
    support_outputs = [
        {"name": "instance_key", "row_axis": "roi", "value_kind": "observation_instance_key"},
        {
            "name": "source_acquisition_frame_index",
            "row_axis": "roi",
            "value_kind": "source_acquisition_frame_index",
        },
        {
            "name": "frame_indices",
            "row_axis": "roi",
            "value_kind": "source_acquisition_frame_index",
            "compatibility_alias_of": "support/source_acquisition_frame_index",
            "values_must_equal_canonical": True,
        },
        {"name": "time_seconds", "row_axis": "roi", "units": "s"},
        {"name": "ellipse_major", "row_axis": "roi", "units": "px"},
        {"name": "ellipse_minor", "row_axis": "roi", "units": "px"},
        {"name": "ellipse_ratio", "row_axis": "roi", "value_kind": "ratio"},
        {"name": "body_frame/origin_xy", "row_axis": "roi", "units": "px"},
        {"name": "body_frame/forward_axis_xy", "row_axis": "roi", "value_kind": "unit_vector_xy"},
        {"name": "body_frame/left_axis_xy", "row_axis": "roi", "value_kind": "unit_vector_xy"},
        {"name": "body_frame/heading_deg", "row_axis": "roi", "units": "deg"},
        {"name": "body_frame/valid", "row_axis": "roi", "value_kind": "bool"},
        {"name": "body_frame/failure_reason_bytes", "row_axis": "roi", "value_kind": "reason_tag"},
        {"name": "frame_time_seconds", "row_axis": "frame", "units": "s", "optional": False},
    ]
    qa_outputs = [
        "valid_left",
        "valid_right",
        "valid_frame",
        "reason_codes",
        "left_major_axis_marginal",
        "right_major_axis_marginal",
        "major_axis_marginal",
    ]
    frame_outputs = [
        "left_deg",
        "right_deg",
        "vergence_deg",
        "vergence_signed_deg",
        "vergence_major_signed_deg",
        "left_eye_angle_deg",
        "right_eye_angle_deg",
        "vergence_eye_angle_deg",
        "version_deg",
        "version_major_deg",
        "vergence_minor_signed_deg",
        "version_minor_deg",
        "left_gaze_deg",
        "right_gaze_deg",
        "left_gaze_signed_deg",
        "right_gaze_signed_deg",
        "vergence_gaze_deg",
        "vergence_gaze_signed_deg",
        "left_nasal_gaze_deg",
        "right_nasal_gaze_deg",
        "mean_eye_vergence_gaze_deg",
        "version_gaze_deg",
        "left_centroid_deg",
        "right_centroid_deg",
        "vergence_centroid_deg",
    ]
    return {
        "schema_id": EYE_ANGLE_OUTPUT_SCHEMA_ID,
        "schema_version": EYE_ANGLE_OUTPUT_SCHEMA_VERSION,
        "algorithm_contract": {
            "schema_id": EYE_ANGLE_ALGORITHM_CONTRACT_SCHEMA_ID,
            "schema_version": EYE_ANGLE_ALGORITHM_CONTRACT_SCHEMA_VERSION,
            "run_attr": "eye_angle_algorithm_contract",
        },
        "variant_schema": _eye_angle_variant_schema(),
        "row_axes": {
            "roi": EYE_ANGLE_ROW_AXIS,
            "frame": "video_frame_rows",
        },
        "groups": {
            "angles/roi": {
                "row_axis": "roi",
                "units": "deg",
                "base_outputs": roi_angle_outputs,
                "vector_outputs": [
                    {"name": "left_gaze_xy", "shape": ["N", 2], "value_kind": "unit_vector_xy_roi"},
                    {"name": "right_gaze_xy", "shape": ["N", 2], "value_kind": "unit_vector_xy_roi"},
                ],
                "smoothed_suffix": "_smoothed",
                "delta_suffix": "_delta_deg",
                "delta_smoothed_suffix": "_delta_deg_smoothed",
                "derivative_outputs": derivative_outputs,
            },
            "angles/frame": {
                "row_axis": "frame",
                "units": "deg",
                "base_outputs": frame_outputs,
                "smoothed_suffix": "_smoothed",
                "delta_suffix": "_delta_deg",
                "delta_smoothed_suffix": "_delta_deg_smoothed",
            },
            "qa/roi": {
                "row_axis": "roi",
                "outputs": qa_outputs,
            },
            "qa/frame": {
                "row_axis": "frame",
                "outputs": ["valid_frame", "reason_codes", "major_axis_marginal"],
            },
            "support": {
                "row_axis": "mixed",
                "outputs": support_outputs,
            },
        },
        "angle_units": "degrees",
        "time_units": "seconds",
        "temporal_operators": {
            "smoothing": "nan_aware_centered_boxcar_finite_count_normalized",
            "delta": "absolute_adjacent_finite_difference",
            "derivative": "backward_difference_to_previous_valid_sample",
        },
        "signed_angle_convention": "per-eye signed angles are body-frame anatomical-left-positive",
        "canonical_eye_orientation_axis": "ellipse_major",
        "canonical_eye_orientation_arrays": ["left_major_signed_deg", "right_major_signed_deg"],
        "angle_zero": "major axis aligned with body forward axis (0 deg = AP-aligned at rest)",
        "angle_sign_convention": "positive = rotation toward anatomical left",
        "axis_ambiguity_resolution": (
            "ellipse major axis is resolved into the body-frame forward half-plane; "
            "gaze/minor direction is derived by eye-specific 90 degree rotation from that resolved major axis"
        ),
        "vergence_signed_definition": "same as vergence_deg for directionless ellipse axes",
        "version_definition": "0.5*(left_signed_deg + right_signed_deg)",
        "major_vergence_definition": "undirected_axis_separation(left_major_signed_deg, right_major_signed_deg)",
        "major_version_definition": "0.5*(left_major_signed_deg + right_major_signed_deg)",
        "eye_frame_angles": True,
        "eye_frame_angle_convention": (
            "left/right_eye_angle_deg are eye-frame nasal-positive angles "
            "(Bianco/Engert-lab convention); left_eye_angle_deg = -left_major_signed_deg, "
            "right_eye_angle_deg = +right_major_signed_deg"
        ),
        "vergence_eye_angle_definition": (
            "vergence_eye_angle_deg = left_eye_angle_deg + right_eye_angle_deg "
            "(signed sum of per-eye nasal rotations); positive = converged, "
            "negative = diverged, zero = at rest"
        ),
        "preferred_angle_family": "gaze",
        "preferred_eye_axis": "ellipse_major",
        "gaze_angle_source": "ellipse_minor_derived_from_resolved_major_axis",
        "gaze_angle_definition": (
            "left/right_gaze_signed_deg are signed gaze/minor-axis angles derived from the "
            "forward-half-plane resolved major axis; left eye = major + 90 deg, right eye = major - 90 deg"
        ),
        "gaze_vector_definition": "left/right_gaze_xy are ROI/image-space unit vectors",
        "gaze_vergence_signed_definition": "same as vergence_gaze_deg for directionless ellipse axes",
        "gaze_vergence_definition": "undirected_axis_separation(left_gaze_signed_deg, right_gaze_signed_deg)",
        "gaze_total_vergence_definition": (
            "vergence_gaze_deg retains the v3-compatible undirected axis separation; "
            "under expected outward anatomical eye-axis polarity it equals "
            "left_nasal_gaze_deg + right_nasal_gaze_deg"
        ),
        "mean_eye_vergence_gaze_definition": "0.5 * (left_nasal_gaze_deg + right_nasal_gaze_deg)",
        "nasal_gaze_definition": "90 - abs(outward_from_midline_gaze_axis_angle_deg)",
        "beast_comparable_eye_vergence": "mean_eye_vergence_gaze_deg",
        "gaze_version_definition": "0.5*(left_gaze_signed_deg + right_gaze_signed_deg)",
        "centroid_angle_definition": "atan2(rotated_eye_vector_y, rotated_eye_vector_x) in fish frame",
        "centroid_vergence_definition": "abs(left_centroid_deg) + abs(right_centroid_deg)",
        "body_frame_schema_id": BODY_FRAME_SCHEMA_ID,
        "body_frame_schema_version": BODY_FRAME_SCHEMA_VERSION,
        "body_frame_estimator": "keypoint_head_axis",
        "body_frame_group": "support/body_frame",
        "compatibility_aliases": {
            "angles/roi/heading_deg": {
                "canonical_path": "support/body_frame/heading_deg",
                "values_must_equal_canonical": True,
                "authority": "compatibility_alias_only",
            }
        },
        "qa_reason_codes_attr": "reason_code_map",
    }


@dataclass
class EyeAngleInputContext:
    """Resolved zarr inputs for one eye-angle run."""

    eye_geometry: Any
    kp_group: zarr.Group
    kp_group_path: str
    source_kp_group: Optional[zarr.Group]
    source_kp_run_name: Optional[str]
    source_kp_group_path: Optional[str]
    detection_success_source: zarr.Group
    detection_success_key: str
    detection_success_path: str
    frame_indices_source: zarr.Group
    frame_indices_key: str
    frame_indices_path: str
    instance_key_source: Optional[zarr.Group]
    instance_key_key: Optional[str]
    instance_key_path: Optional[str]
    keypoint_run_name: str
    keypoint_indices: Dict[str, int]
    keypoint_labels: tuple[str, ...]
    keypoint_source_mode: str
    source_total_frames: Optional[int]
    canonical_keypoint_surfaces: Any = None
    canonical_keypoint_authority: Optional[Mapping[str, Any]] = None
    method_version: str = EYE_ANGLE_METHOD_VERSION_V5
    # v6 only: verified description of the subject-shape body-frame supplier.
    body_frame_supplier: Optional[Mapping[str, Any]] = None
    # v7 only: the eye-geometry run supplying the per-eye ellipses and the
    # admitted source-contract block describing it.
    ellipse_source: Any = None
    ellipse_source_contract: Optional[Mapping[str, Any]] = None
    # Opt-in eye-mask quality gate (v6/v7 only): the admitted quality run's
    # eye-verdict reader and the source-contract block describing it.  Both
    # are None on every ungated run.
    mask_quality: Any = None
    mask_quality_contract: Optional[Mapping[str, Any]] = None


@dataclass(frozen=True)
class _EyeAngleChunkInputSnapshot:
    """Owned worker inputs that are verified before any scientific computation."""

    ellipse_params: np.ndarray
    ellipse_success: np.ndarray
    keypoints_roi: np.ndarray
    detection_success: np.ndarray
    instance_key: np.ndarray
    source_acquisition_frame_index: np.ndarray
    body_frame_forward_axis_xy: Optional[np.ndarray] = None
    body_frame_left_axis_xy: Optional[np.ndarray] = None
    body_frame_axis_valid: Optional[np.ndarray] = None
    eye_mask_quality_usable: Optional[np.ndarray] = None


_SOURCE_CONTRACT_ATTRS = (
    "schema_id",
    "schema_version",
    "method",
    "method_version",
    "palette_run_completion_status",
    "source_fingerprint",
    "source_lineage_hash",
    "lineage_hash",
    "fingerprint_status",
    "git_commit",
    "git_dirty",
    "created_at_utc",
    "completed_at_utc",
)


def _require_eye_angle_method_version(value: Any) -> str:
    if type(value) is not str or value not in EYE_ANGLE_METHOD_VERSIONS:
        raise ValueError(
            f"Eye-angle method version must be one of {EYE_ANGLE_METHOD_VERSIONS}; "
            f"got {value!r}."
        )
    return value


def _replace_keypoint_body_frame_estimator(value: Any, estimator: str) -> Any:
    """Return ``value`` with every ``body_frame_estimator`` entry replaced."""

    if isinstance(value, Mapping):
        return {
            key: (
                estimator
                if key == "body_frame_estimator"
                else _replace_keypoint_body_frame_estimator(item, estimator)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_replace_keypoint_body_frame_estimator(item, estimator) for item in value]
    return value


def _eye_angle_definition_attrs_for(method_version: str) -> Dict[str, object]:
    """Definition attrs for one method version; v5 is byte-identical to before."""

    attrs = _eye_angle_definition_attrs()
    if _require_eye_angle_method_version(method_version) == EYE_ANGLE_METHOD_VERSION_V5:
        return attrs
    return _replace_keypoint_body_frame_estimator(attrs, EYE_ANGLE_V6_BODY_FRAME_ESTIMATOR)


def _eye_angle_output_schema_for(method_version: str) -> Dict[str, object]:
    """Output schema for one method version.

    v5 is byte-identical to before (schema version 9).  v6 names its body-frame
    estimator and declares the stored median-filtered arrays, a persisted-grammar
    addition, so its output schema is version 10.
    """

    schema = _eye_angle_output_schema()
    if _require_eye_angle_method_version(method_version) == EYE_ANGLE_METHOD_VERSION_V5:
        return schema
    schema = _replace_keypoint_body_frame_estimator(schema, EYE_ANGLE_V6_BODY_FRAME_ESTIMATOR)
    schema["schema_version"] = EYE_ANGLE_OUTPUT_SCHEMA_VERSION_V6
    groups = dict(schema["groups"])
    for group_name, array_name, sources in (
        ("angles/roi", "roi_angles_median", MEDIAN_ROI_SOURCE_CHANNELS),
        ("angles/frame", "frame_angles_median", MEDIAN_FRAME_SOURCE_CHANNELS),
    ):
        groups[group_name] = {
            **dict(groups[group_name]),
            "median_suffix": "_median",
            "median_outputs": [
                name for name in MEDIAN_SOURCE_ANGLE_CHANNELS if name in sources
            ],
            "median_array": array_name,
            "median_channel_index": "median_channel_index",
        }
    schema["groups"] = groups
    schema["temporal_operators"] = {
        **dict(schema["temporal_operators"]),
        "median": "nan_aware_centered_median_frame_index_windowed",
    }
    schema["median_filter_contract"] = {
        "algorithm_contract_key": "median_filter",
        "run_attr": "eye_angle_median_filter",
    }
    return schema


def eye_angle_reason_code_map(
    method_version: str, *, mask_quality_gated: bool = False
) -> Dict[int, str]:
    """Reason-code map persisted by runs of ``method_version``.

    ``mask_quality_gated`` selects the explicitly named gated map (the v6 map
    plus the two eye-mask-quality bits); it applies only to v6/v7.
    """

    method_version = _require_eye_angle_method_version(method_version)
    if mask_quality_gated:
        if method_version not in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS:
            raise ValueError(
                f"The eye-mask quality gate applies only to {EYE_ANGLE_METHOD_VERSION_V6} "
                f"and {EYE_ANGLE_METHOD_VERSION_V7}; got {method_version}."
            )
        return dict(REASON_CODE_MAP_V6_MASK_QUALITY_GATED)
    if method_version == EYE_ANGLE_METHOD_VERSION_V5:
        return dict(REASON_CODE_MAP)
    return dict(REASON_CODE_MAP_V6)


def _eye_angle_body_frame_contract_attrs(
    context: "EyeAngleInputContext",
    *,
    source_keypoints_run: Optional[str],
    source_refined_keypoints_run: Optional[str],
) -> Dict[str, object]:
    """Body-frame contract attrs describing what this run's method did."""

    attrs = build_keypoint_body_frame_contract_attrs(
        source_keypoints_run=source_keypoints_run,
        source_refined_keypoints_run=source_refined_keypoints_run,
        coordinate_space=BODY_FRAME_COORDINATE_SPACE_ROI,
    )
    if context.method_version == EYE_ANGLE_METHOD_VERSION_V5:
        return attrs
    supplier = dict(context.body_frame_supplier or {})
    attrs.update(
        {
            "body_frame_estimator": EYE_ANGLE_V6_BODY_FRAME_ESTIMATOR,
            "body_frame_estimator_version": 1,
            "body_frame_recipe": EYE_ANGLE_V6_BODY_FRAME_RECIPE,
            "body_frame_fallback_estimator": BODY_FRAME_ESTIMATOR_KEYPOINT_HEAD_AXIS,
            "body_frame_fallback_reason_bit": int(REASON_BODY_FRAME_KEYPOINT_FALLBACK),
            "body_frame_origin_definition": (
                "0.5 * (eye_left_keypoint_xy + eye_right_keypoint_xy) in ROI pixels "
                "for every valid row; reported only, never used in an angle"
            ),
            "body_frame_source_refs": {
                **dict(attrs.get("body_frame_source_refs") or {}),
                "subject_shape_body_frame_path": supplier.get("body_frame_group_path"),
                "subject_shape_forward_axis_path": supplier.get("forward_axis_path"),
                "subject_shape_left_axis_path": supplier.get("left_axis_path"),
                "subject_shape_axis_validity_path": supplier.get("axis_validity_path"),
            },
        }
    )
    return attrs


def _source_group_contract(group: Optional[zarr.Group], *, path: Optional[str]) -> Dict[str, object]:
    """Capture stable identity, implementation, and lineage fields for one input run."""

    if group is None or not path:
        return {"path": path, "available": False}
    attrs = group.attrs
    contract: Dict[str, object] = {
        "path": str(path),
        "available": True,
    }
    for name in _SOURCE_CONTRACT_ATTRS:
        if name in attrs:
            contract[name] = attrs[name]
    provenance = attrs.get("provenance")
    if isinstance(provenance, str):
        try:
            provenance = json.loads(provenance)
        except json.JSONDecodeError:
            provenance = None
    if isinstance(provenance, Mapping):
        git = provenance.get("git")
        if isinstance(git, Mapping):
            contract["provenance_git"] = dict(git)
        for name in ("script", "stage", "command"):
            if name in provenance:
                contract[f"provenance_{name}"] = provenance[name]
    return contract


def _eye_geometry_component_contracts(context: EyeAngleInputContext) -> list[Dict[str, object]]:
    """Describe the exact arrays and upstream ellipse estimator for each eye."""

    geometry = context.eye_geometry
    components: list[Dict[str, object]] = []
    for component in ("eye_left", "eye_right"):
        if geometry.stage_group == EYE_GEOMETRY_STAGE_SUBJECT_SHAPE:
            relative_group = f"components/{component}"
        else:
            relative_group = f"components/{component}/geometry"
        component_group = geometry.group.get(relative_group)
        attrs = dict(component_group.attrs) if isinstance(component_group, zarr.Group) else {}
        components.append(
            {
                "component": component,
                "group_path": f"{geometry.group_path}/{relative_group}",
                "ellipse_params_path": (
                    f"{geometry.group_path}/{relative_group}/ellipse_params"
                ),
                "ellipse_success_path": (
                    f"{geometry.group_path}/{relative_group}/ellipse_success"
                ),
                "ellipse_source_contract": {
                    key: attrs[key]
                    for key in (
                        "ellipse_method",
                        "geometry_schema_id",
                        "geometry_method",
                        "source_mask_component",
                    )
                    if key in attrs
                },
            }
        )
    return components


def _eye_angle_source_contracts(context: EyeAngleInputContext) -> Dict[str, object]:
    """Return the complete resolved source identity used by one eye-angle run."""

    geometry = context.eye_geometry
    source_authority = getattr(geometry, "source_authority", None)
    contracts = {
        "eye_geometry": {
            **_source_group_contract(geometry.group, path=geometry.group_path),
            "stage_group": geometry.stage_group,
            "run_name": geometry.run_name,
            "geometry_kind": _source_geometry_kind(geometry.stage_group),
            "source_subject_shape_run": geometry.source_subject_shape_run,
            "source_refined_subject_masks_run": geometry.source_refined_subject_run,
            "source_refined_eye_run": geometry.source_refined_eye_run,
            # This location-independent, self-digested receipt is identical for
            # the authoritative publication and its explicitly staged subset.
            # Keep execution authority mode out of the scientific source
            # contract so planning and staged-compute hashes remain identical.
            **(
                {"source_authority": _canonical_json_copy(source_authority)}
                if isinstance(source_authority, Mapping)
                else {}
            ),
            "components": _eye_geometry_component_contracts(context),
        },
        "keypoints": {
            **_source_group_contract(
                context.kp_group,
                path=context.kp_group_path,
            ),
            "run_name": context.keypoint_run_name,
            "source_mode": context.keypoint_source_mode,
            **(
                {
                    "canonical_keypoint_authority": _canonical_json_copy(
                        context.canonical_keypoint_authority
                    )
                }
                if isinstance(context.canonical_keypoint_authority, Mapping)
                else {}
            ),
        },
        "diagnostic_base_keypoints": {
            **_source_group_contract(
                context.source_kp_group,
                path=context.source_kp_group_path,
            ),
            "run_name": context.source_kp_run_name,
        },
        "resolved_arrays": {
            "keypoints_roi": f"{context.kp_group_path}/keypoints_roi",
            "detection_success": context.detection_success_path,
            "instance_key": context.instance_key_path,
            "source_acquisition_frame_index": context.frame_indices_path,
        },
    }
    # v6 only; v5 source contracts keep their exact historical key set.
    if context.method_version != EYE_ANGLE_METHOD_VERSION_V5:
        contracts["body_frame"] = _canonical_json_copy(
            dict(context.body_frame_supplier or {})
        )
    # v7 only; v5/v6 source contracts keep their exact historical key sets.
    if context.method_version == EYE_ANGLE_METHOD_VERSION_V7:
        if not isinstance(context.ellipse_source_contract, Mapping):
            raise ValueError(
                f"{EYE_ANGLE_METHOD_VERSION_V7} context lacks its admitted "
                "eye-geometry ellipse source."
            )
        contracts["ellipse_source"] = _canonical_json_copy(
            dict(context.ellipse_source_contract)
        )
    # Gated runs only; ungated v5/v6/v7 source contracts keep their exact key sets.
    if context.mask_quality_contract is not None:
        if context.method_version not in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS:
            raise ValueError(
                f"The eye-mask quality gate applies only to {EYE_ANGLE_METHOD_VERSION_V6} "
                f"and {EYE_ANGLE_METHOD_VERSION_V7}."
            )
        contracts["mask_quality"] = _canonical_json_copy(
            dict(context.mask_quality_contract)
        )
    return contracts


def _ellipse_component_sources(context: EyeAngleInputContext) -> list[Dict[str, object]]:
    """The per-eye arrays the kernel's ellipse inputs are read from."""

    if context.method_version == EYE_ANGLE_METHOD_VERSION_V7:
        if not isinstance(context.ellipse_source_contract, Mapping):
            raise ValueError(
                f"{EYE_ANGLE_METHOD_VERSION_V7} context lacks its admitted "
                "eye-geometry ellipse source."
            )
        return _canonical_json_copy(list(context.ellipse_source_contract["components"]))
    return _eye_geometry_component_contracts(context)


def _build_eye_angle_algorithm_contract(
    *,
    component_sources: Sequence[Mapping[str, object]],
    keypoint_indices: Mapping[str, int],
    fps: Optional[float],
    fps_source: str,
    smoothing_window_requested: int,
    smoothing_window_source: str,
    detection_smoothing_window: int,
    frame_smoothing_window: int,
    method_version: str = EYE_ANGLE_METHOD_VERSION_V5,
    median_window_ms: float = EYE_ANGLE_MEDIAN_WINDOW_MS,
    median_window_ms_source: str = EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCE_DEFAULT,
    ellipse_source_contract: Optional[Mapping[str, Any]] = None,
    mask_quality: Optional[Mapping[str, Any]] = None,
    mask_quality_body_frame_row_counts: Optional[Mapping[str, Any]] = None,
) -> Dict[str, object]:
    """Describe the exact scientific transformations used for eye-angle outputs.

    The median parameters apply only to eye_angle_analysis.v6; the v5 contract
    is byte-identical to before.  ``ellipse_source_contract`` (v7 only) states
    the eye-geometry pixel admission in ``ellipse_input.eye_geometry_pixels``.
    ``mask_quality`` (the gated run's ``eye_angle_source_contracts.mask_quality``
    block) adds the ``mask_quality_gate`` block, with the run's
    ``mask_quality_body_frame_row_counts`` (required with it, refused
    without it), and states the gate's body-frame rule in the
    ``body_frame.fallback`` block; ungated contracts are unchanged.
    """

    if (mask_quality is None) != (mask_quality_body_frame_row_counts is None):
        raise ValueError(
            "The eye-mask quality gate contract needs its body-frame row counts, "
            "and the counts need the gate."
        )

    contract = _build_eye_angle_algorithm_contract_v5_body(
        component_sources=component_sources,
        keypoint_indices=keypoint_indices,
        fps=fps,
        fps_source=fps_source,
        smoothing_window_requested=smoothing_window_requested,
        smoothing_window_source=smoothing_window_source,
        detection_smoothing_window=detection_smoothing_window,
        frame_smoothing_window=frame_smoothing_window,
    )
    if _require_eye_angle_method_version(method_version) == EYE_ANGLE_METHOD_VERSION_V5:
        if mask_quality is not None:
            raise ValueError(
                f"The eye-mask quality gate applies only to {EYE_ANGLE_METHOD_VERSION_V6} "
                f"and {EYE_ANGLE_METHOD_VERSION_V7}."
            )
        return contract
    keypoint_frame = dict(contract["body_frame"])
    fallback = {
        key: value
        for key, value in keypoint_frame.items()
        if key not in {"schema_id", "schema_version", "signed_angle_formula", "signed_angle_convention"}
    }
    contract["method_version"] = method_version
    contract["body_frame"] = {
        "schema_id": BODY_FRAME_SCHEMA_ID,
        "schema_version": BODY_FRAME_SCHEMA_VERSION,
        "estimator": EYE_ANGLE_V6_BODY_FRAME_ESTIMATOR,
        "recipe": EYE_ANGLE_V6_BODY_FRAME_RECIPE,
        "coordinate_space": BODY_FRAME_COORDINATE_SPACE_ROI,
        "supplied_axes": {
            "source": "eye_angle_source_contracts.body_frame (subject-shape body_frame group)",
            "forward_axis_formula": (
                "unit(midpoint(eye_left_mask_centroid, eye_right_mask_centroid) "
                "- swim_bladder_mask_centroid), as persisted by subject shape"
            ),
            "left_axis_resolution": "as persisted by subject shape for the same row",
            "arrays_read": ["forward_axis_xy", "left_axis_xy", "axis validity"],
            "origin_read": False,
            "usable_row_rule": (
                "axis validity true, both axes finite, keypoint eye midpoint finite, "
                "and detection_success true"
            ),
            "required_refined_eye_assignment_method": (
                EYE_ANGLE_V6_REQUIRED_EYE_ASSIGNMENT_METHOD
            ),
            "orientation_requirement": (
                "y-down pixels in ROI or translation-only source-camera space; "
                "directions are identical to the ellipse ROI orientation"
            ),
        },
        "fallback": {
            **fallback,
            "applies_when": "supplied axes are not usable for the row",
            "reason_bit": int(REASON_BODY_FRAME_KEYPOINT_FALLBACK),
            "reason_label": REASON_CODE_MAP_V6[int(REASON_BODY_FRAME_KEYPOINT_FALLBACK)],
            "reason_bit_set_when": "supplied axes are not usable, whatever the fallback validity",
        },
        "origin_formula": (
            "0.5 * (eye_left_keypoint_xy + eye_right_keypoint_xy) in ROI pixels; "
            "reported only, never used in an angle"
        ),
        "signed_angle_formula": keypoint_frame["signed_angle_formula"],
        "signed_angle_convention": keypoint_frame["signed_angle_convention"],
    }
    contract["smoothing"] = {
        **dict(contract["smoothing"]),
        "missing_value_and_adjacency_statement": (
            "the boxcar fills a NaN sample with the mean of the finite samples in "
            "its window wherever any sample in the window is finite (a NaN stays "
            "NaN only when the whole window is NaN), and it treats consecutive "
            "array rows as adjacent: detection rows are not windowed by "
            "acquisition-frame index, so it averages across frame gaps and across "
            "rows that share a frame"
        ),
    }
    if fps is None:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V6} needs the run's fps to convert the median "
            "window from milliseconds to frames; no fps authority is available."
        )
    contract["median_filter"] = median_filter_contract(
        window_ms=median_window_ms,
        window_ms_source=median_window_ms_source,
        fps=float(fps),
        fps_source=fps_source,
    )
    if method_version == EYE_ANGLE_METHOD_VERSION_V7:
        contract["ellipse_input"] = _v7_ellipse_input_contract(contract["ellipse_input"])
        contract["ellipse_input"]["eye_geometry_pixels"] = _v7_eye_geometry_pixels_record(
            ellipse_source_contract
        )
    elif ellipse_source_contract is not None:
        raise ValueError(f"An ellipse source contract applies only to {EYE_ANGLE_METHOD_VERSION_V7}.")
    if mask_quality is not None:
        gate = _mask_quality_gate_contract(
            mask_quality,
            body_frame_row_counts=mask_quality_body_frame_row_counts,
        )
        contract["body_frame"]["fallback"] = {
            **dict(contract["body_frame"]["fallback"]),
            "applies_when": (
                "supplied axes are not usable for the row, or either eye of the row "
                "is gated by the eye-mask quality gate (mask_quality_gate.body_frame)"
            ),
            "reason_bit_set_when": (
                "supplied axes are not usable or either eye of the row is gated, "
                "whatever the fallback validity"
            ),
        }
        contract["mask_quality_gate"] = gate
    return contract


# Mask-derived base channels the gate makes NaN.  Per eye: every angle of that
# eye.  Two-eye: every quantity computed from both eyes of the row.
_MASK_QUALITY_GATED_EYE_CHANNELS = {
    "eye_left": (
        "left_deg",
        "left_signed_deg",
        "left_major_signed_deg",
        "left_eye_angle_deg",
        "left_minor_signed_deg",
        "left_gaze_deg",
        "left_gaze_signed_deg",
        "left_nasal_gaze_deg",
        "left_gaze_xy",
    ),
    "eye_right": (
        "right_deg",
        "right_signed_deg",
        "right_major_signed_deg",
        "right_eye_angle_deg",
        "right_minor_signed_deg",
        "right_gaze_deg",
        "right_gaze_signed_deg",
        "right_nasal_gaze_deg",
        "right_gaze_xy",
    ),
}
_MASK_QUALITY_GATED_TWO_EYE_CHANNELS = (
    "vergence_deg",
    "vergence_signed_deg",
    "vergence_major_signed_deg",
    "vergence_minor_signed_deg",
    "vergence_eye_angle_deg",
    "vergence_gaze_deg",
    "vergence_gaze_signed_deg",
    "version_deg",
    "version_major_deg",
    "version_minor_deg",
    "version_gaze_deg",
    "mean_eye_vergence_gaze_deg",
)
_MASK_QUALITY_UNGATED_KEYPOINT_CHANNELS = (
    "left_centroid_deg",
    "right_centroid_deg",
    "vergence_centroid_deg",
)
_MASK_QUALITY_SOURCE_FIELDS = frozenset(
    {
        "schema_id",
        "schema_version",
        "quality_run",
        "verdict_array",
        "verdict_components",
        "observation_verdict_used",
        "admitted_recipe",
        "refined_binding",
        "row_identity_check",
    }
)


def _sealed_refined_comparisons(method_version: str) -> tuple[str, ...]:
    return (
        (EYE_ANGLE_MASK_QUALITY_SEALED_BY_SUBJECT_SHAPE, EYE_ANGLE_MASK_QUALITY_SEALED_BY_EYE_GEOMETRY)
        if method_version == EYE_ANGLE_METHOD_VERSION_V7
        else (EYE_ANGLE_MASK_QUALITY_SEALED_BY_SUBJECT_SHAPE,)
    )


def validate_eye_angle_mask_quality_source_contract(
    value: Any,
    *,
    method_version: str,
    row_count: Any,
    refined_run_name: Any,
    source_contracts: Mapping[str, Any],
) -> Dict[str, Any]:
    """Validate one ``eye_angle_source_contracts.mask_quality`` block strictly.

    Checked against code constants (the admitted recipe and policy digest,
    the sealed comparisons the method requires) and against the run's own
    facts (its row count, its refined run, its resolved row arrays, its v7
    eye-geometry authority), never only against itself.
    """

    def fail(message: str) -> None:
        raise ValueError(f"eye_angle_source_contracts.mask_quality {message}")

    if method_version not in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS:
        fail(
            f"may be present only for {EYE_ANGLE_METHOD_VERSION_V6} and "
            f"{EYE_ANGLE_METHOD_VERSION_V7}."
        )
    if type(value) is not dict or set(value) != _MASK_QUALITY_SOURCE_FIELDS:
        fail("fields are not exact.")
    if (
        value.get("schema_id") != EYE_ANGLE_MASK_QUALITY_SOURCE_SCHEMA_ID
        or value.get("schema_version") != EYE_ANGLE_MASK_QUALITY_SOURCE_SCHEMA_VERSION
        or value.get("verdict_array") != SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY
        or value.get("verdict_components")
        != list(SUBJECT_MASK_QUALITY_EYE_VERDICT_COMPONENTS)
        or value.get("observation_verdict_used") is not False
    ):
        fail("identity is unsupported.")
    record = validate_subject_mask_quality_eye_verdict_record(value.get("quality_run"))
    recipe = [record["profile_id"], record["profile_version"], record["policy_digest"]]
    if value.get("admitted_recipe") != recipe or tuple(recipe) not in (
        EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES
    ):
        fail(
            f"records recipe {recipe!r}, which is not on the eye-mask quality gate's "
            "admitted (profile_id, profile_version, policy_digest) list."
        )
    if type(row_count) is not int or record["row_count"] != row_count:
        fail(f"row count {record['row_count']} differs from the run's {row_count!r}.")
    refined_path = f"{EYE_GEOMETRY_STAGE_REFINED_SUBJECT}/{refined_run_name}"
    refined = record["refined_source"]
    if type(refined_run_name) is not str or refined["run_path"] != refined_path:
        fail(
            f"binds refined run {refined['run_path']!r}, not the run's "
            f"source_refined_subject_masks_run {refined_run_name!r}."
        )
    binding = value.get("refined_binding")
    if type(binding) is not dict or set(binding) != {
        "refined_run_path",
        "refined_manifest_payload_digest",
        "subject_shape_run_path",
        "compared_with",
    }:
        fail("refined_binding fields are not exact.")
    eye_geometry = source_contracts.get("eye_geometry")
    if (
        binding["refined_run_path"] != refined_path
        or binding["refined_manifest_payload_digest"] != refined["manifest_payload_digest"]
        or not isinstance(eye_geometry, Mapping)
        or binding["subject_shape_run_path"] != eye_geometry.get("path")
    ):
        fail("refined_binding differs from the quality record or the subject-shape run.")
    compared = binding["compared_with"]
    expected_sealed = _sealed_refined_comparisons(method_version)
    if (
        type(compared) is not list
        or [item.get("sealed_by") if isinstance(item, Mapping) else None for item in compared]
        != list(expected_sealed)
        or any(
            set(item) != {"sealed_by", "refined_run_path", "refined_manifest_payload_digest"}
            or item["refined_run_path"] != refined_path
            or item["refined_manifest_payload_digest"] != refined["manifest_payload_digest"]
            for item in compared
        )
    ):
        fail(
            f"refined_binding.compared_with must be exactly the sealed comparisons "
            f"{list(expected_sealed)!r}, each equal to the quality run's refined binding."
        )
    if method_version == EYE_ANGLE_METHOD_VERSION_V7:
        ellipse = source_contracts.get("ellipse_source")
        authority = ellipse.get("source_authority") if isinstance(ellipse, Mapping) else None
        sealed = authority.get("refined_source") if isinstance(authority, Mapping) else None
        if not isinstance(sealed, Mapping) or (
            str(sealed.get("run_path")).lstrip("/"),
            sealed.get("run_manifest_payload_digest"),
        ) != (refined_path, refined["manifest_payload_digest"]):
            fail(
                "refined binding differs from the refined member sealed by the v7 "
                "eye-geometry authority."
            )
    identity = value.get("row_identity_check")
    resolved = source_contracts.get("resolved_arrays")
    if (
        type(identity) is not dict
        or set(identity) != {"row_count", "rule", "compared_with_arrays"}
        or identity["row_count"] != row_count
        or identity["rule"] != EYE_ANGLE_MASK_QUALITY_ROW_IDENTITY_RULE
        or not isinstance(resolved, Mapping)
        or identity["compared_with_arrays"]
        != [resolved.get("instance_key"), resolved.get("source_acquisition_frame_index")]
    ):
        fail("row_identity_check is not exact or does not name the run's rows.")
    return value


_MASK_QUALITY_BODY_FRAME_ROW_COUNT_KEYS = (
    "switched_from_supplied_frame",
    "supplied_frame_already_unusable",
)


def validate_eye_angle_mask_quality_body_frame_row_counts(
    value: Any, *, gated_row_count: Any
) -> Dict[str, int]:
    """The gate block's body-frame row counts, checked against the run's facts.

    Every gated row (either eye gated) is exactly one of: a row whose supplied
    axes were usable under the reason-bit-64 rule (counted as switched, whether
    or not it ends with a body frame), or a row whose supplied axes were
    unusable anyway.  The two counts must therefore be exact
    non-negative integers summing to the sealed quality record's
    ``either_eye`` count.
    """

    if (
        type(value) is not dict
        or set(value) != set(_MASK_QUALITY_BODY_FRAME_ROW_COUNT_KEYS)
        or any(type(count) is not int or count < 0 for count in value.values())
    ):
        raise ValueError(
            "mask_quality_gate.body_frame_row_counts must be exactly "
            f"{list(_MASK_QUALITY_BODY_FRAME_ROW_COUNT_KEYS)!r} as non-negative integers."
        )
    if type(gated_row_count) is not int or sum(value.values()) != gated_row_count:
        raise ValueError(
            "mask_quality_gate.body_frame_row_counts must sum to the sealed quality "
            f"record's either_eye count {gated_row_count!r}; got {dict(value)!r}."
        )
    return {key: int(value[key]) for key in _MASK_QUALITY_BODY_FRAME_ROW_COUNT_KEYS}


def _mask_quality_gate_contract(
    mask_quality: Mapping[str, Any],
    *,
    body_frame_row_counts: Mapping[str, Any],
) -> Dict[str, object]:
    """The ``mask_quality_gate`` algorithm block, rebuilt from the source block
    and the run's body-frame row counts."""

    source = _canonical_json_copy(dict(mask_quality))
    record = validate_subject_mask_quality_eye_verdict_record(source["quality_run"])
    frame_counts = validate_eye_angle_mask_quality_body_frame_row_counts(
        body_frame_row_counts,
        gated_row_count=record["eye_unusable_row_counts"]["either_eye"],
    )
    left_bit = int(REASON_LEFT_EYE_MASK_QUALITY_UNUSABLE)
    right_bit = int(REASON_RIGHT_EYE_MASK_QUALITY_UNUSABLE)
    return {
        "gate_id": EYE_ANGLE_MASK_QUALITY_GATE_ID,
        "source": "eye_angle_source_contracts.mask_quality",
        "quality_run": record["run_path"],
        "recipe": {
            "profile_id": record["profile_id"],
            "profile_version": record["profile_version"],
            "policy_digest": record["policy_digest"],
        },
        "rule": (
            "for each row and each eye, the eye is invalid on that row when the "
            "admitted quality run's proposed_component_usable is false for that "
            "eye's component; quality rows equal eye-angle rows one to one"
        ),
        "verdict_array": SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY,
        "verdict_components": list(SUBJECT_MASK_QUALITY_EYE_VERDICT_COMPONENTS),
        "observation_verdict_used": False,
        "observation_verdict_statement": (
            "proposed_observation_usable is not read: it also folds body and "
            "swim-bladder findings that do not invalidate an eye angle"
        ),
        "reason_bits": {"eye_left": left_bit, "eye_right": right_bit},
        "reason_labels": {
            "eye_left": REASON_CODE_MAP_V6_MASK_QUALITY_GATED[left_bit],
            "eye_right": REASON_CODE_MAP_V6_MASK_QUALITY_GATED[right_bit],
        },
        "reason_code_map": (
            "the v6 reason-code map plus the two eye-mask-quality bits "
            "(reason_code_map_v6_mask_quality_gated)"
        ),
        "row_effect": {
            "gated_eye": (
                "that eye's validity channel (valid_left/valid_right) is false, every "
                "angle of that eye is NaN and its major_axis_marginal is false"
            ),
            "two_eye_quantities": "NaN when either eye of the row is gated",
            "valid_frame": "false when either eye of the row is gated",
            "reason_codes": (
                "the gated eye's mask-quality bit is set; its ellipse-invalid bit is "
                "set only when the ellipse itself is invalid"
            ),
            "support_ellipse_columns": (
                "support/ellipse_major, ellipse_minor and ellipse_ratio hold the last "
                "valid eye of the row (eye_right, else eye_left), so a gated eye's "
                "ellipse never appears there"
            ),
            "body_frame": (
                "a row where either eye is gated takes the keypoint body frame "
                "(mask_quality_gate.body_frame)"
            ),
        },
        "body_frame": {
            "rule": (
                "a row where either eye is gated does not use the supplied "
                "subject-shape body frame: the row goes through the supplied-versus-"
                "keypoint merge as a row whose supplied axes are unusable, so it takes "
                "the keypoint body frame and carries reason bit "
                f"{int(REASON_BODY_FRAME_KEYPOINT_FALLBACK)} "
                f"({REASON_CODE_MAP_V6[int(REASON_BODY_FRAME_KEYPOINT_FALLBACK)]})"
            ),
            "reason": (
                "the supplied forward axis is unit(midpoint(eye_left_mask_centroid, "
                "eye_right_mask_centroid) - swim_bladder_mask_centroid), so it depends "
                "on the gated eye's mask"
            ),
            "no_keypoint_frame": (
                "when the keypoint body frame is invalid on a gated row, the row has no "
                "body frame: heading_deg and the body-frame axes and origin are NaN, "
                "body_frame/valid is false and the supplied frame is never used; every "
                "base angle of the row (both eyes, the two-eye quantities and the "
                "head-centroid angles) is NaN; the filtered variants of the gated "
                "eye's channels and of the two-eye channels are re-masked to NaN "
                "(gated_variants); the filtered variants of the other channels (the "
                "head-centroid angles and, on a one-eye-gated row, the surviving eye) "
                "are not re-masked and follow the unchanged temporal operators exactly "
                "as on an ungated row without a body frame: the boxcar _smoothed value "
                "and the _delta_smoothed value computed from it may be filled from "
                "finite neighbours, while the _delta, _median, speed and acceleration "
                "values stay NaN"
            ),
            "surviving_eye": (
                "on a row where one eye is gated, the other eye's angles are measured "
                "on the keypoint body frame"
            ),
            "consumers": (
                "heading_deg, the body_frame group and every angle are written per "
                "row with that frame before any temporal operator, so smoothed, "
                "delta, derivative and median variants and video-frame rows all use it"
            ),
        },
        "gated_eye_channels": {
            eye: list(channels)
            for eye, channels in _MASK_QUALITY_GATED_EYE_CHANNELS.items()
        },
        "gated_two_eye_channels": list(_MASK_QUALITY_GATED_TWO_EYE_CHANNELS),
        "gated_variants": (
            "every stored variant of a gated channel (the _smoothed, _delta, "
            "_delta_smoothed, _speed_deg_s, _accel_deg_s2 and _median variants) at "
            "detection rows and at video frames"
        ),
        "ungated_channels": {
            "keypoint_centroid_channels": list(_MASK_QUALITY_UNGATED_KEYPOINT_CHANNELS),
            "keypoint_centroid_statement": (
                "head-centroid angles use keypoint positions and are not gated: none "
                "of their variants is re-masked; on a row where either eye is gated "
                "they are projected on the keypoint body frame "
                "(mask_quality_gate.body_frame); when that row has no body frame the "
                "base angle is NaN and the filtered variants follow the unchanged "
                "temporal operators, so the _smoothed and _delta_smoothed values may "
                "be filled from finite neighbours "
                "(mask_quality_gate.body_frame.no_keypoint_frame)"
            ),
            "body_frame_statement": (
                "the body frame and heading_deg are not made NaN by the gate itself; a "
                "row where either eye is gated takes the keypoint body frame instead "
                "of the supplied subject-shape frame (mask_quality_gate.body_frame)"
            ),
        },
        "filtered_channels": {
            "missing_before_filtering": (
                "gated samples are NaN in the base channels before any temporal "
                "operator runs, so they never contribute as neighbours"
            ),
            "boxcar_smoothed": (
                "the NaN-aware boxcar fills a NaN sample from finite neighbours; after "
                "smoothing, each gated channel's _smoothed values are set back to NaN "
                "on gated detection rows (and on video frames whose reason code carries "
                "the gate bit), before the _delta_smoothed channels are computed"
            ),
            "median_filtered": (
                "median_filter_signal runs with keep_invalid_nan=True: a non-finite "
                "input sample stays NaN and is not counted as finite, so gated samples "
                "are NaN in the _median variants with no re-mask"
            ),
            "delta": "NaN unless both adjacent samples are finite (unchanged operator)",
            "derivative": (
                "speed and acceleration use the eye or frame validity, so gated samples "
                "are NaN and are never the previous valid sample (unchanged operator)"
            ),
            "frame_rows": (
                "a video frame with exactly one detection row takes that row's values "
                "and reason bits; frames with zero or several rows stay NaN"
            ),
        },
        "gated_row_counts": dict(record["eye_unusable_row_counts"]),
        "body_frame_row_counts": frame_counts,
        "body_frame_row_counts_rule": (
            "every row counted in gated_row_counts.either_eye is counted once here, "
            "by whether its supplied axes were usable under the reason-bit-"
            f"{int(REASON_BODY_FRAME_KEYPOINT_FALLBACK)} rule (axis validity true, "
            "both axes finite and keypoint eye midpoint finite; detection success is "
            "not part of this rule): switched_from_supplied_frame when they were "
            "usable, so the row carries the bit only because of the gate, whether or "
            "not it ends with a body frame (a gated row whose detection failed or "
            "whose keypoint body frame is invalid has none); "
            "supplied_frame_already_unusable when they were unusable anyway (an "
            "ordinary keypoint-fallback row)"
        ),
        "selector_eligibility": (
            "a gated run is never selector eligible: it is published complete as a "
            "named candidate, stage_selector_eligible stays false, latest and "
            "latest_complete are not moved and no registry activation is emitted; "
            "read it by its exact run name"
        ),
    }


def _v7_eye_geometry_pixels_record(ellipse_source_contract: Any) -> Dict[str, object]:
    """Whether the v7 run's eye-geometry pixels were verified, and under
    which admission (default: verified required; or the explicit opt-in)."""

    admission = (
        ellipse_source_contract.get("admission")
        if isinstance(ellipse_source_contract, Mapping)
        else None
    )
    if not isinstance(admission, Mapping) or (
        "pixels_verified_required" not in admission
        and "allow_unverified_eye_geometry_pixels" not in admission
    ):
        # A v7 run made before the pixel-admission record existed.
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse source records no eye-geometry "
            "pixel admission: the run was written before v7 recorded its "
            "eye-geometry pixel admission and must be re-made with the current code."
        )
    if (
        type(ellipse_source_contract.get("pixels_verified")) is not bool
        or type(admission.get("pixels_verified_required")) is not bool
        or type(admission.get("allow_unverified_eye_geometry_pixels")) is not bool
        or admission["pixels_verified_required"]
        == admission["allow_unverified_eye_geometry_pixels"]
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse source records an invalid "
            "eye-geometry pixel admission."
        )
    provider = ellipse_source_contract.get("pixel_provider")
    if not isinstance(provider, Mapping) or (
        "pixel_provider_standard_required" not in admission
        and "allow_custom_eye_geometry_pixel_provider" not in admission
    ):
        # A v7 run made before the pixel-provider admission existed.
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse source records no eye-geometry "
            "pixel provider admission: the run was written before v7 recorded which "
            "pixel provider made its eye-geometry run and must be re-made with the "
            "current code."
        )
    try:
        provider = build_pixel_provider_record(provider.get("kind"), provider.get("factory"))
    except ValueError as exc:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse source records an invalid pixel "
            f"provider: {exc}"
        ) from exc
    if (
        dict(ellipse_source_contract["pixel_provider"]) != provider
        or type(admission.get("pixel_provider_standard_required")) is not bool
        or type(admission.get("allow_custom_eye_geometry_pixel_provider")) is not bool
        or admission["pixel_provider_standard_required"]
        == admission["allow_custom_eye_geometry_pixel_provider"]
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse source records an invalid "
            "eye-geometry pixel provider admission."
        )
    return {
        "pixels_verified": ellipse_source_contract["pixels_verified"],
        "candidate_status": ellipse_source_contract.get("candidate_status"),
        "pixels_verified_required": admission["pixels_verified_required"],
        "allow_unverified_eye_geometry_pixels": admission[
            "allow_unverified_eye_geometry_pixels"
        ],
        "rule": (
            "an eye-geometry run whose crop pixels were not verified against the "
            "digest mask inference recorded is refused unless "
            f"{EYE_ANGLE_V7_ALLOW_UNVERIFIED_PIXELS_FLAG} is given"
        ),
        "pixel_provider": provider,
        "pixel_provider_standard_required": admission["pixel_provider_standard_required"],
        "allow_custom_eye_geometry_pixel_provider": admission[
            "allow_custom_eye_geometry_pixel_provider"
        ],
        "pixel_provider_rule": (
            "an eye-geometry run whose pixels came from a custom pixel provider (not "
            "the verified pixel reader the producer builds itself) is refused unless "
            f"{EYE_ANGLE_V7_ALLOW_CUSTOM_PIXEL_PROVIDER_FLAG} is given"
        ),
    }


def _v7_ellipse_input_contract(v6_ellipse_input: Mapping[str, Any]) -> Dict[str, object]:
    """eye_angle_analysis.v7 ellipse inputs: the v6 block, with its estimator
    restated for the eye-geometry run's moment-equivalent (not fitted) ellipses.

    The circularity gate is deliberately unchanged (recorded, not retuned).
    """

    ellipse_input = dict(v6_ellipse_input)
    ellipse_input.update(
        {
            "source": (
                "eye_angle_source_contracts.ellipse_source "
                f"({EYE_GEOMETRY_STAGE_EYE_GEOMETRY_RUN}/<run>, a selector-ineligible "
                "candidate bound by its detached authority record)"
            ),
            "estimator": (
                "moment-equivalent ellipse (the ellipse with the same darkness-weighted "
                "second-order image moments as the pixels inside the refined eye mask), "
                "with the eye-geometry run's registered recipe "
                "(eye_angle_source_contracts.ellipse_source.recipe_id and "
                "recipe_sha256); not fitted to the mask outline, not cv2.fitEllipse"
            ),
            "ellipse_kind": "moment_equivalent_not_fitted",
            "parameter_normalization": (
                "moment-equivalent ellipse: centre is the weighted centroid; axis "
                "lengths are 4 * sqrt(eigenvalue) of the weighted pixel-centre "
                "covariance, major then minor; angle is the principal (major) axis "
                "normalized to [0, 180) degrees, y-down"
            ),
            "axis_length_definition": (
                "4 * sqrt(eigenvalue) of the weighted position covariance: the spread "
                "of the weighted pixels, not the eye's extent (equal to the full axis "
                "lengths only for a uniformly filled ellipse)"
            ),
            "failed_row_rule": (
                "ellipse_success false (NaN params) rows are ellipse-invalid with the "
                "same reason bits as v6; there is no contour-fit fallback"
            ),
            "circularity_gate_statement": (
                f"ellipse_ratio > {ELLIPSE_CIRCULARITY_THRESHOLD} is rejected exactly as "
                "in v6; the threshold was set for cv2.fitEllipse contour axes and is "
                "applied unchanged (not retuned) to the moment-equivalent axes"
            ),
            "recipe_change_rule": (
                "a recipe parameter change is a new eye-geometry recipe digest and run "
                "identity, so it changes eye_angle_source_contracts.ellipse_source, "
                "not the eye-angle method version"
            ),
            "unread_subject_shape_ellipses": (
                "eye_angle_source_contracts.eye_geometry.components stay bound by the "
                "subject-shape authority (body frame and row source) but are not read"
            ),
        }
    )
    return ellipse_input


def _build_eye_angle_algorithm_contract_v5_body(
    *,
    component_sources: Sequence[Mapping[str, object]],
    keypoint_indices: Mapping[str, int],
    fps: Optional[float],
    fps_source: str,
    smoothing_window_requested: int,
    smoothing_window_source: str,
    detection_smoothing_window: int,
    frame_smoothing_window: int,
) -> Dict[str, object]:
    """The unchanged eye_angle_analysis.v5 algorithm contract."""

    return {
        "schema_id": EYE_ANGLE_ALGORITHM_CONTRACT_SCHEMA_ID,
        "schema_version": EYE_ANGLE_ALGORITHM_CONTRACT_SCHEMA_VERSION,
        "method": EYE_ANGLE_METHOD,
        "method_version": EYE_ANGLE_METHOD_VERSION_V5,
        "source_contracts_attr": "eye_angle_source_contracts",
        "ellipse_input": {
            "parameter_order": [
                "center_x_px",
                "center_y_px",
                "major_axis_length_px",
                "minor_axis_length_px",
                "major_axis_angle_deg",
            ],
            "parameter_normalization": (
                "cv2.fitEllipse axes reordered so major >= minor and major-axis angle "
                "normalized to [0, 180) degrees"
            ),
            "validity_array": "ellipse_success",
            "finite_positive_axis_requirement": True,
            "circularity_ratio_formula": "minor_axis_length_px / major_axis_length_px",
            "circularity_reject_condition": (
                f"ellipse_ratio > {ELLIPSE_CIRCULARITY_THRESHOLD}"
            ),
            "circularity_threshold": float(ELLIPSE_CIRCULARITY_THRESHOLD),
            "component_sources": _canonical_json_copy(list(component_sources)),
        },
        "body_frame": {
            "schema_id": BODY_FRAME_SCHEMA_ID,
            "schema_version": BODY_FRAME_SCHEMA_VERSION,
            "estimator": "keypoint_head_axis",
            "coordinate_space": BODY_FRAME_COORDINATE_SPACE_ROI,
            "required_keypoint_labels": list(_HEAD_KEYPOINT_LABELS),
            "resolved_keypoint_indices": {
                key: int(value) for key, value in keypoint_indices.items()
            },
            "origin_formula": "0.5 * (eye_left_xy + eye_right_xy)",
            "forward_axis_formula": (
                "unit(origin_xy - swim_bladder_xy)"
            ),
            "left_axis_resolution": (
                "choose the forward-axis perpendicular whose dot product with "
                "unit(eye_left_xy - eye_right_xy) is nonnegative"
            ),
            "signed_angle_formula": (
                "degrees(atan2(dot(vector_xy, left_axis_xy), "
                "dot(vector_xy, forward_axis_xy)))"
            ),
            "signed_angle_convention": "positive_anatomical_left",
        },
        "major_axis_resolution": {
            "input_axis_is_directionless": True,
            "half_turn_normalization": "major_axis_angle_rad modulo pi",
            "forward_half_plane_rule": (
                "multiply ellipse major unit vector by -1 when its dot product "
                "with body forward_axis_xy is negative"
            ),
            "marginal_condition": (
                f"abs(dot(resolved_major_axis_xy, forward_axis_xy)) < "
                f"{MAJOR_AXIS_MARGINAL_DOT_THRESHOLD}"
            ),
            "marginal_dot_threshold": float(MAJOR_AXIS_MARGINAL_DOT_THRESHOLD),
        },
        "angle_families": {
            "canonical_major": (
                "left/right_major_signed_deg = body-frame signed angle of the "
                "forward-half-plane resolved ellipse major axis"
            ),
            "eye_frame": {
                "left_eye_angle_deg": "wrap_signed(-left_major_signed_deg)",
                "right_eye_angle_deg": "wrap_signed(right_major_signed_deg)",
                "vergence_eye_angle_deg": (
                    "left_eye_angle_deg + right_eye_angle_deg"
                ),
                "convention": "per-eye nasal-positive Bianco/Engert",
            },
            "gaze": {
                "left_gaze_axis": "resolved_left_major_axis rotated +90 deg in body frame",
                "right_gaze_axis": "resolved_right_major_axis rotated -90 deg in body frame",
                "signed_angle_wrap_range_deg": "[-180, 180)",
                "directional_assumption": (
                    "gaze direction inherits the forward-half-plane major-axis "
                    "resolution and eye-specific 90-degree rotation"
                ),
            },
            "undirected_vergence": (
                "minimum separation of the two directionless axes after wrapping "
                "the absolute signed-angle difference through 360 and 180 degrees"
            ),
            "nasal_gaze": "90 - abs(gaze_signed_deg) per eye",
            "mean_eye_vergence_gaze_deg": (
                "0.5 * (left_nasal_gaze_deg + right_nasal_gaze_deg)"
            ),
            "version": "0.5 * (left_signed_deg + right_signed_deg)",
        },
        "temporal_sampling": {
            "fps": float(fps) if fps else None,
            "fps_source": fps_source,
            "time_seconds_formula": (
                "source_acquisition_frame_index / fps when fps is available"
            ),
        },
        "smoothing": {
            "method": "nan_aware_centered_boxcar_finite_count_normalized",
            "implementation": "numpy.convolve(mode='same')",
            "edge_policy": "partial centered window normalized by finite sample count",
            "missing_value_policy": "ignore NaN; output NaN only when finite count is zero",
            "requested_window": int(smoothing_window_requested),
            "requested_window_source": smoothing_window_source,
            "window_resolution": (
                "cap at axis length, decrement even windows to odd, disable below 3"
            ),
            "effective_detection_row_window": (
                int(detection_smoothing_window) if detection_smoothing_window else None
            ),
            "effective_frame_window": (
                int(frame_smoothing_window) if frame_smoothing_window else None
            ),
        },
        "delta": {
            "method": "absolute_adjacent_finite_difference",
            "formula": "abs(value[row] - value[row - 1])",
            "first_row": "NaN",
            "missing_value_policy": "NaN unless both adjacent values are finite",
            "time_normalized": False,
        },
        "derivative": {
            "method": "backward_difference_to_previous_valid_sample",
            "formula": "(value[current] - value[previous_valid]) / dt",
            "maximum_dt_seconds": float(DERIVATIVE_MAX_DT),
            "gap_policy": "NaN when dt <= 0 or dt exceeds maximum_dt_seconds",
            "acceleration": "apply the same derivative operator to angular speed",
        },
        "frame_projection": {
            "source_axis": EYE_ANGLE_ROW_AXIS,
            "target_axis": "video_frame_rows",
            "unique_detection_rule": (
                "copy a detection row only when exactly one row maps to the frame"
            ),
            "zero_detection_rule": "leave values NaN and set no_detection QA bit",
            "multiple_detection_rule": (
                "leave values NaN and set multiple_detections QA bit"
            ),
        },
    }


def _eye_angle_algorithm_contract(
    context: EyeAngleInputContext,
    *,
    fps: Optional[float],
    fps_source: str,
    smoothing_window_requested: int,
    smoothing_window_source: str,
    detection_smoothing_window: int,
    frame_smoothing_window: int,
    median_window_ms: float = EYE_ANGLE_MEDIAN_WINDOW_MS,
    median_window_ms_source: str = EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCE_DEFAULT,
    mask_quality_body_frame_row_counts: Optional[Mapping[str, Any]] = None,
) -> Dict[str, object]:
    """Describe the exact scientific transformations used for eye-angle outputs.

    ``mask_quality_body_frame_row_counts`` is required on a gated context (the
    counts the run's chunks reported) and refused on an ungated one.
    """

    return _build_eye_angle_algorithm_contract(
        component_sources=_ellipse_component_sources(context),
        keypoint_indices=context.keypoint_indices,
        fps=fps,
        fps_source=fps_source,
        smoothing_window_requested=smoothing_window_requested,
        smoothing_window_source=smoothing_window_source,
        detection_smoothing_window=detection_smoothing_window,
        frame_smoothing_window=frame_smoothing_window,
        method_version=context.method_version,
        median_window_ms=median_window_ms,
        median_window_ms_source=median_window_ms_source,
        ellipse_source_contract=(
            context.ellipse_source_contract
            if context.method_version == EYE_ANGLE_METHOD_VERSION_V7
            else None
        ),
        **(
            {"mask_quality": context.mask_quality_contract}
            if context.mask_quality_contract is not None
            else {}
        ),
        **(
            {"mask_quality_body_frame_row_counts": mask_quality_body_frame_row_counts}
            if mask_quality_body_frame_row_counts is not None
            else {}
        ),
    )


def expected_eye_angle_algorithm_contract_from_run_attrs(
    attrs: Mapping[str, Any],
) -> Dict[str, object]:
    """Reconstruct the only valid algorithm contract for one compact-v7 run."""

    method_version = _require_eye_angle_method_version(attrs.get("method_version"))
    source_contracts = attrs.get("eye_angle_source_contracts")
    if type(source_contracts) is not dict:
        raise ValueError("eye_angle_source_contracts must be one exact JSON object.")
    has_body_frame_supplier = "body_frame" in source_contracts
    if has_body_frame_supplier != (
        method_version in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS
    ):
        raise ValueError(
            "eye_angle_source_contracts.body_frame must be present exactly for "
            + (
                f"{EYE_ANGLE_METHOD_VERSION_V6}."
                if method_version != EYE_ANGLE_METHOD_VERSION_V7
                else f"{EYE_ANGLE_METHOD_VERSION_V6} and {EYE_ANGLE_METHOD_VERSION_V7}."
            )
        )
    has_ellipse_source = "ellipse_source" in source_contracts
    if has_ellipse_source != (method_version == EYE_ANGLE_METHOD_VERSION_V7):
        raise ValueError(
            "eye_angle_source_contracts.ellipse_source must be present exactly for "
            f"{EYE_ANGLE_METHOD_VERSION_V7}."
        )
    mask_quality = source_contracts.get("mask_quality")
    if "mask_quality" in source_contracts:
        if method_version not in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS:
            raise ValueError(
                "eye_angle_source_contracts.mask_quality may be present only for "
                f"{EYE_ANGLE_METHOD_VERSION_V6} and {EYE_ANGLE_METHOD_VERSION_V7}."
            )
        validate_eye_angle_mask_quality_source_contract(
            mask_quality,
            method_version=method_version,
            row_count=attrs.get("num_detections"),
            refined_run_name=attrs.get("source_refined_subject_masks_run"),
            source_contracts=source_contracts,
        )
    eye_geometry = source_contracts.get("eye_geometry")
    if type(eye_geometry) is not dict:
        raise ValueError("eye_angle_source_contracts.eye_geometry must be an object.")
    if has_ellipse_source:
        ellipse_source = source_contracts.get("ellipse_source")
        if type(ellipse_source) is not dict:
            raise ValueError(
                "eye_angle_source_contracts.ellipse_source must be an object."
            )
        component_sources = ellipse_source.get("components")
    else:
        component_sources = eye_geometry.get("components")
    if type(component_sources) is not list or any(
        type(component) is not dict for component in component_sources
    ):
        raise ValueError(
            "eye_angle_source_contracts.eye_geometry.components must be a JSON object list."
        )
    keypoint_indices = attrs.get("resolved_head_keypoint_indices")
    if (
        type(keypoint_indices) is not dict
        or set(keypoint_indices) != set(_HEAD_KEYPOINT_LABELS)
        or any(type(value) is not int or value < 0 for value in keypoint_indices.values())
    ):
        raise ValueError(
            "resolved_head_keypoint_indices must exactly map the three semantic labels "
            "to nonnegative integers."
        )
    fps = attrs.get("fps")
    if type(fps) is not float or not np.isfinite(fps) or fps <= 0.0:
        raise ValueError("fps must be one exact positive finite JSON float.")
    fps_source = attrs.get("fps_source")
    smoothing_source = attrs.get("angle_smoothing_window_source")
    if type(fps_source) is not str or not fps_source:
        raise ValueError("fps_source must be one exact nonempty string.")
    if type(smoothing_source) is not str or not smoothing_source:
        raise ValueError(
            "angle_smoothing_window_source must be one exact nonempty string."
        )

    def exact_window(name: str, *, required: bool) -> int:
        value = attrs.get(name)
        if not required and value is None:
            return 0
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be one exact integer in its valid range.")
        return value

    return _build_eye_angle_algorithm_contract(
        component_sources=component_sources,
        keypoint_indices=keypoint_indices,
        fps=fps,
        fps_source=fps_source,
        smoothing_window_requested=exact_window(
            "angle_smoothing_window_requested",
            required=True,
        ),
        smoothing_window_source=smoothing_source,
        detection_smoothing_window=exact_window(
            "angle_smoothing_window_detections",
            required=False,
        ),
        frame_smoothing_window=exact_window(
            "angle_smoothing_window_frames",
            required=False,
        ),
        method_version=method_version,
        **_median_contract_arguments_from_attrs(attrs, method_version),
        ellipse_source_contract=(
            source_contracts.get("ellipse_source") if has_ellipse_source else None
        ),
        **(
            {
                "mask_quality": mask_quality,
                "mask_quality_body_frame_row_counts": (
                    _persisted_mask_quality_body_frame_row_counts(attrs)
                ),
            }
            if "mask_quality" in source_contracts
            else {}
        ),
    )


def _persisted_mask_quality_body_frame_row_counts(attrs: Mapping[str, Any]) -> Any:
    """The one run-measured value of a gated contract: its body-frame row
    counts, validated (against the sealed record) when the gate block is rebuilt."""

    algorithm = attrs.get("eye_angle_algorithm_contract")
    gate = algorithm.get("mask_quality_gate") if isinstance(algorithm, Mapping) else None
    if not isinstance(gate, Mapping) or "body_frame_row_counts" not in gate:
        raise ValueError(
            "a gated run's eye_angle_algorithm_contract.mask_quality_gate must carry "
            "body_frame_row_counts."
        )
    return gate["body_frame_row_counts"]


def _median_contract_arguments_from_attrs(
    attrs: Mapping[str, Any], method_version: str
) -> Dict[str, Any]:
    if not is_median_filtered_method_version(method_version):
        return {}
    window_ms = attrs.get("angle_median_window_ms")
    source = attrs.get("angle_median_window_ms_source")
    if type(window_ms) is not float or not np.isfinite(window_ms) or window_ms <= 0.0:
        raise ValueError("angle_median_window_ms must be one exact positive finite float.")
    if type(source) is not str or not source:
        raise ValueError("angle_median_window_ms_source must be one exact nonempty string.")
    return {"median_window_ms": window_ms, "median_window_ms_source": source}


def validate_eye_angle_persisted_contract_manifests(
    attrs: Mapping[str, Any],
) -> tuple[str, ...]:
    """Deeply validate static and reconstructed compact-v7 contract manifests."""

    errors: list[str] = []
    observed_method_version = attrs.get("method_version")
    method_version = (
        observed_method_version
        if type(observed_method_version) is str
        and observed_method_version in EYE_ANGLE_METHOD_VERSIONS
        else EYE_ANGLE_METHOD_VERSION_V5
    )
    expected_static = {
        "eye_angle_output_schema": _eye_angle_output_schema_for(method_version),
        "eye_angle_variant_schema": _eye_angle_variant_schema(),
    }
    for attr_name, expected in expected_static.items():
        try:
            matches = canonical_exact_json_bytes(
                attrs.get(attr_name),
                path=f"$.{attr_name}",
            ) == canonical_exact_json_bytes(expected)
        except (TypeError, ValueError):
            matches = False
        if not matches:
            errors.append(f"{attr_name} must exactly equal its executable contract")
    try:
        expected_algorithm = expected_eye_angle_algorithm_contract_from_run_attrs(attrs)
        algorithm_matches = canonical_exact_json_bytes(
            attrs.get("eye_angle_algorithm_contract"),
            path="$.eye_angle_algorithm_contract",
        ) == canonical_exact_json_bytes(expected_algorithm)
    except (TypeError, ValueError) as exc:
        errors.append(f"cannot reconstruct eye_angle_algorithm_contract: {exc}")
    else:
        if not algorithm_matches:
            errors.append(
                "eye_angle_algorithm_contract must exactly equal the reconstructed executable contract"
            )
    if observed_method_version not in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS and (
        "source_mask_quality_run" in attrs
    ):
        errors.append("an ungated run must not carry source_mask_quality_run")
    exact_scalars = {
        "method": EYE_ANGLE_METHOD,
        "row_axis": EYE_ANGLE_ROW_AXIS,
    }
    for attr_name, expected in exact_scalars.items():
        observed = attrs.get(attr_name)
        if type(observed) is not str or observed != expected:
            errors.append(f"{attr_name} must be exact string {expected!r}")
    if (
        type(observed_method_version) is not str
        or observed_method_version not in EYE_ANGLE_METHOD_VERSIONS
    ):
        # Same message as before v6 existed (v5 is the default method).
        errors.append(f"method_version must be exact string {EYE_ANGLE_METHOD_VERSION!r}")
    elif observed_method_version in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS:
        algorithm = attrs.get("eye_angle_algorithm_contract")
        expected_median = (
            algorithm.get("median_filter") if isinstance(algorithm, Mapping) else None
        )
        try:
            median_matches = expected_median is not None and canonical_exact_json_bytes(
                attrs.get("eye_angle_median_filter"),
                path="$.eye_angle_median_filter",
            ) == canonical_exact_json_bytes(expected_median)
        except (TypeError, ValueError):
            median_matches = False
        if not median_matches:
            errors.append(
                "eye_angle_median_filter must exactly equal the algorithm contract's "
                "median_filter block"
            )
        elif any(
            type(attrs.get(attr_name)) is not int
            or attrs.get(attr_name) != expected_median[key]
            for attr_name, key in (
                ("angle_median_window_frames", "window_frames"),
                ("angle_median_min_finite", "min_finite"),
            )
        ):
            errors.append(
                "angle_median_window_frames/angle_median_min_finite must equal the "
                "values derived from the recorded window_ms and fps"
            )
        source_contracts_attr = attrs.get("eye_angle_source_contracts")
        gated_source = isinstance(source_contracts_attr, Mapping) and (
            "mask_quality" in source_contracts_attr
        )
        if gated_source:
            record = source_contracts_attr["mask_quality"].get("quality_run")
            expected_flat = record.get("run_name") if isinstance(record, Mapping) else None
            if attrs.get("source_mask_quality_run") != expected_flat or expected_flat is None:
                errors.append(
                    "source_mask_quality_run must equal the sealed quality run name on a "
                    "gated run"
                )
        elif "source_mask_quality_run" in attrs:
            errors.append("an ungated run must not carry source_mask_quality_run")
        # The gated map goes with the gate contract and only with it.
        mask_quality_gated = isinstance(algorithm, Mapping) and (
            "mask_quality_gate" in algorithm
        )
        expected_map = json.loads(
            json.dumps(
                REASON_CODE_MAP_V6_MASK_QUALITY_GATED
                if mask_quality_gated
                else REASON_CODE_MAP_V6
            )
        )
        observed_map = attrs.get("reason_code_map")
        if not isinstance(observed_map, Mapping) or {
            str(key): value for key, value in observed_map.items()
        } != expected_map:
            errors.append(
                "reason_code_map must exactly equal the mask-quality-gated v6 "
                "reason-code map (the run carries the mask_quality_gate contract)"
                if mask_quality_gated
                else "reason_code_map must exactly equal the v6 reason-code map"
            )
    return tuple(errors)


def _normalize_scheduler(value: str) -> str:
    scheduler = str(value).strip().lower().replace("_", "-")
    aliases = {
        "single": "single-threaded",
        "single_threaded": "single-threaded",
        "thread": "threads",
        "process": "processes",
        "local-cluster": "distributed",
        "local_cluster": "distributed",
    }
    scheduler = aliases.get(scheduler, scheduler)
    if scheduler not in SUPPORTED_SCHEDULERS:
        raise argparse.ArgumentTypeError(
            f"scheduler must be one of {', '.join(SUPPORTED_SCHEDULERS)}; got {value!r}."
        )
    return scheduler


def _normalize_execution_backend(value: str) -> str:
    backend = str(value).strip().lower().replace("-", "_")
    aliases = {
        "serial": SERIAL_EXECUTION_BACKEND,
        "driver": SERIAL_EXECUTION_BACKEND,
        "dask": DASK_WORKER_EXECUTION_BACKEND,
        "dask_chunks": DASK_WORKER_EXECUTION_BACKEND,
    }
    backend = aliases.get(backend, backend)
    if backend not in EXECUTION_BACKENDS:
        raise argparse.ArgumentTypeError(f"execution_backend must be one of {EXECUTION_BACKENDS}; got {value!r}.")
    return backend


def _row_chunks(total_rows: int, chunk_size: int) -> list[tuple[int, int]]:
    total = max(0, int(total_rows))
    chunk = max(1, int(chunk_size))
    return [(start, min(total, start + chunk)) for start in range(0, total, chunk)]


def _compute_derivative(
    values: np.ndarray,
    time_seconds: np.ndarray,
    valid_mask: np.ndarray,
    max_dt: Optional[float] = None,
) -> np.ndarray:
    """Backward difference using the previous valid sample."""
    derivative = np.full(values.shape, np.nan, dtype=np.float32)
    valid_indices = np.where(valid_mask & np.isfinite(values) & np.isfinite(time_seconds))[0]
    if valid_indices.size < 2:
        return derivative

    prev_idx = valid_indices[0]
    for idx in valid_indices[1:]:
        dt = time_seconds[idx] - time_seconds[prev_idx]
        if dt > 0 and (max_dt is None or dt <= max_dt):
            derivative[idx] = (values[idx] - values[prev_idx]) / dt
        prev_idx = idx
    return derivative


def _to_serializable(value):
    """Convert numpy/python types to plain JSON-serialisable values."""
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (datetime,)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_serializable(v) for v in value]
    return value


def _canonical_json_copy(value: Any) -> Any:
    """Return a deterministic, process-safe copy of one JSON value."""

    return json.loads(
        json.dumps(
            value,
            default=_to_serializable,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    )


def _canonical_json_sha256(value: Any) -> str:
    canonical = _canonical_json_copy(value)
    payload = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _count_reason_bits(
    reason_codes: np.ndarray,
    code_map: Optional[Mapping[int, str]] = None,
) -> Dict[str, int]:
    """Aggregate counts for each reason bit."""
    counts: Dict[str, int] = {}
    for code, name in (REASON_CODE_MAP if code_map is None else code_map).items():
        mask = (reason_codes & code) > 0
        counts[name] = int(mask.sum())
    return counts


def _prepare_output_arrays(
    group: zarr.Group,
    dataset_specs: List[Tuple[str, Tuple[int, ...], Tuple[int, ...], str]],
    fill_value: Optional[float] = None,
    *,
    storage_entries: Mapping[str, AnalysisArrayStoragePlanReceipt] | None = None,
    path_prefix: str = "",
) -> None:
    """Create (or overwrite) output arrays according to specs."""
    for name, shape, chunks, dtype in dataset_specs:
        path = f"{path_prefix}/{name}" if path_prefix else name
        entry = (storage_entries or {}).get(path)
        if name in group:
            existing = group[name]
            if tuple(existing.shape) == tuple(shape) and np.dtype(existing.dtype) == np.dtype(dtype):
                continue
            del group[name]
        if entry is not None:
            if entry.plan.logical_shape != tuple(shape) or np.dtype(
                entry.plan.logical_dtype
            ) != np.dtype(dtype):
                raise ValueError(
                    f"{path}: resolved storage plan differs from writer array spec."
                )
            create_eye_angle_array_from_entry(
                group,
                name=name,
                entry=entry,
            )
            continue
        kwargs = {"dtype": dtype, "chunks": chunks, "overwrite": True}
        if fill_value is not None:
            kwargs["fill_value"] = fill_value
        group.create_array(name, shape=shape, **kwargs)


def _fixed_width_text_array(values: Sequence[object], *, width: int = 256) -> np.ndarray:
    """Encode text metadata as uint8 fixed-width rows for Zarr-v3 stability."""

    out = np.zeros((len(values), width), dtype=np.uint8)
    for idx, value in enumerate(values):
        encoded = str(value or "").encode("utf-8")[: max(0, width - 1)]
        out[idx, : len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
    return out


def _write_text_index_array(
    group: zarr.Group,
    name: str,
    values: Sequence[object],
    *,
    width: int = 256,
    storage_entries: Mapping[str, AnalysisArrayStoragePlanReceipt] | None = None,
    path_prefix: str = "",
) -> None:
    data = _fixed_width_text_array(values, width=width)
    if name in group:
        del group[name]
    path = f"{path_prefix}/{name}" if path_prefix else name
    entry = (storage_entries or {}).get(path)
    if entry is not None:
        create_eye_angle_array_from_entry(
            group,
            name=name,
            entry=entry,
            data=data,
        )
        return
    group.create_array(name, data=data, chunks=(max(1, int(data.shape[0])), int(data.shape[1])), overwrite=True)


def _write_bool_index_array(
    group: zarr.Group,
    name: str,
    values: Sequence[bool],
    *,
    storage_entries: Mapping[str, AnalysisArrayStoragePlanReceipt] | None = None,
    path_prefix: str = "",
) -> None:
    data = np.asarray(values, dtype=bool)
    if name in group:
        del group[name]
    path = f"{path_prefix}/{name}" if path_prefix else name
    entry = (storage_entries or {}).get(path)
    if entry is not None:
        create_eye_angle_array_from_entry(
            group,
            name=name,
            entry=entry,
            data=data,
        )
        return
    group.create_array(name, data=data, chunks=(max(1, int(data.shape[0])),), overwrite=True)


def _delete_child(group: zarr.Group, name: str) -> None:
    if name in group:
        del group[name]


def _array_keys(group: zarr.Group) -> list[str]:
    try:
        return sorted(str(key) for key in group.keys())
    except Exception:
        return []


def _scalar_channel_names(group: zarr.Group, *, dtype_kinds: str) -> list[str]:
    names: list[str] = []
    for name in _array_keys(group):
        try:
            array = group[name]
            if len(array.shape) == 1 and np.dtype(array.dtype).kind in dtype_kinds:
                names.append(name)
        except Exception:
            continue
    return names


def _vector_channel_names(group: zarr.Group) -> list[str]:
    names: list[str] = []
    for name in _array_keys(group):
        try:
            array = group[name]
            if len(array.shape) == 2 and int(array.shape[1]) == 2 and np.dtype(array.dtype).kind == "f":
                names.append(name)
        except Exception:
            continue
    return names


def _ordered_union(*name_lists: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for names in name_lists:
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            ordered.append(str(name))
    return ordered


_SEMANTIC_ANGLE_BASE_BUNDLES: tuple[tuple[str, ...], ...] = (
    ("left_eye_angle_deg", "right_eye_angle_deg", "vergence_eye_angle_deg"),
    ("left_gaze_signed_deg", "right_gaze_signed_deg", "vergence_gaze_deg"),
    (
        "left_nasal_gaze_deg",
        "right_nasal_gaze_deg",
        "mean_eye_vergence_gaze_deg",
    ),
    ("left_major_signed_deg", "right_major_signed_deg", "vergence_major_signed_deg"),
    ("left_centroid_deg", "right_centroid_deg", "vergence_centroid_deg"),
    ("left_deg", "right_deg", "vergence_deg"),
    ("left_signed_deg", "right_signed_deg", "vergence_signed_deg"),
    (
        "left_minor_signed_deg",
        "right_minor_signed_deg",
        "vergence_minor_signed_deg",
    ),
    ("left_gaze_deg", "right_gaze_deg", "vergence_gaze_signed_deg"),
)

EYE_ANGLE_PRIMARY_INTERACTIVE_CHANNELS: tuple[str, ...] = (
    "left_eye_angle_deg",
    "right_eye_angle_deg",
    "vergence_eye_angle_deg",
    "left_eye_angle_deg_smoothed",
    "right_eye_angle_deg_smoothed",
    "vergence_eye_angle_deg_smoothed",
    "left_gaze_signed_deg",
    "right_gaze_signed_deg",
    "vergence_gaze_deg",
    "left_gaze_signed_deg_smoothed",
    "right_gaze_signed_deg_smoothed",
    "vergence_gaze_deg_smoothed",
    "left_nasal_gaze_deg",
    "right_nasal_gaze_deg",
    "mean_eye_vergence_gaze_deg",
    "mean_eye_vergence_gaze_deg_smoothed",
)

_SEMANTIC_ANGLE_KINEMATIC_BUNDLES: tuple[tuple[str, ...], ...] = (
    ("left_speed_deg_s", "right_speed_deg_s", "vergence_speed_deg_s"),
    (
        "left_gaze_speed_deg_s",
        "right_gaze_speed_deg_s",
        "vergence_gaze_speed_deg_s",
    ),
    ("left_accel_deg_s2", "right_accel_deg_s2", "vergence_accel_deg_s2"),
    (
        "left_gaze_accel_deg_s2",
        "right_gaze_accel_deg_s2",
        "vergence_gaze_accel_deg_s2",
    ),
)


def _angle_variant_name(base_name: str, variant: str) -> str:
    if variant == "raw":
        return base_name
    if variant == "smoothed":
        return f"{base_name}_smoothed"
    stem = base_name[: -len("_deg")] if base_name.endswith("_deg") else base_name
    if variant == "delta":
        return f"{stem}_delta_deg"
    if variant == "delta_smoothed":
        return f"{stem}_delta_deg_smoothed"
    raise ValueError(f"Unknown eye-angle channel variant: {variant!r}")


def semantic_angle_channel_order(
    channel_names: Sequence[str],
    *,
    block_width: int = EYE_ANGLE_DENSE_CHUNK_COLUMNS,
) -> list[str]:
    """Place commonly selected left/right/binocular channels together.

    Channel names remain the sole logical contract.  This ordering is a
    physical locality hint that keeps each available semantic bundle inside a
    column chunk when enough non-bundle channels are available as padding.
    """

    return list(
        _schema_semantic_angle_channel_order(
            channel_names,
            block_width=block_width,
        )
    )


def _stack_scalar_channels(
    group: zarr.Group,
    channel_names: Sequence[str],
    *,
    row_count: int,
    dtype: np.dtype | str,
    fill_value: float | int,
) -> np.ndarray:
    data = np.full((int(row_count), len(channel_names)), fill_value, dtype=dtype)
    for channel_idx, name in enumerate(channel_names):
        if name not in group:
            continue
        values = np.asarray(group[name][:])
        if values.ndim != 1:
            raise ValueError(f"Expected scalar eye-angle channel '{name}' to be 1D, got shape {values.shape}.")
        if int(values.shape[0]) != int(row_count):
            raise ValueError(
                f"Expected scalar eye-angle channel '{name}' length {row_count}, got {values.shape[0]}."
            )
        data[:, channel_idx] = values.astype(dtype, copy=False)
    return data


def _stack_vector_channels(
    group: zarr.Group,
    channel_names: Sequence[str],
    *,
    row_count: int,
    fill_value: float = np.nan,
) -> np.ndarray:
    data = np.full((int(row_count), len(channel_names), 2), fill_value, dtype=np.float32)
    for channel_idx, name in enumerate(channel_names):
        if name not in group:
            continue
        values = np.asarray(group[name][:], dtype=np.float32)
        if values.ndim != 2 or int(values.shape[1]) != 2:
            raise ValueError(f"Expected vector eye-angle channel '{name}' to have shape (N, 2), got {values.shape}.")
        if int(values.shape[0]) != int(row_count):
            raise ValueError(
                f"Expected vector eye-angle channel '{name}' length {row_count}, got {values.shape[0]}."
            )
        data[:, channel_idx, :] = values
    return data


def _replace_array(
    group: zarr.Group,
    name: str,
    data: np.ndarray,
    *,
    chunks: tuple[int, ...],
    storage_entries: Mapping[str, AnalysisArrayStoragePlanReceipt] | None = None,
    path: str | None = None,
) -> None:
    if name in group:
        del group[name]
    entry = (storage_entries or {}).get(path or name)
    if entry is not None:
        create_eye_angle_array_from_entry(
            group,
            name=name,
            entry=entry,
            data=data,
        )
        return
    group.create_array(name, data=data, chunks=chunks, overwrite=True)


def _write_angle_channel_index(
    run_group: zarr.Group,
    channel_names: Sequence[str],
    *,
    roi_available: Sequence[bool],
    frame_available: Sequence[bool],
    storage_entries: Mapping[str, AnalysisArrayStoragePlanReceipt] | None = None,
) -> None:
    group = run_group.require_group("angle_channel_index")
    prefix = "angle_channel_index"
    for name in _array_keys(group):
        del group[name]
    metadata = eye_angle_channel_metadata(channel_names)
    _write_text_index_array(group, "name", metadata["name"], storage_entries=storage_entries, path_prefix=prefix)
    _write_bool_index_array(group, "roi_available", roi_available, storage_entries=storage_entries, path_prefix=prefix)
    _write_bool_index_array(group, "frame_available", frame_available, storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "representation", metadata["representation"], storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "eye", metadata["eye"], width=64, storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "value_kind", metadata["value_kind"], width=64, storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "units", metadata["units"], width=64, storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "source_channel", metadata["source_channel"], storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "formula", metadata["formula"], width=512, storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(
        group,
        "compatibility_alias_of",
        metadata["compatibility_alias_of"],
        storage_entries=storage_entries,
        path_prefix=prefix,
    )
    group.attrs.update(
        eye_angle_channel_index_attrs(
            "angle_channel_index",
            channel_count=len(channel_names),
        )
    )


def _write_vector_channel_index(
    run_group: zarr.Group,
    channel_names: Sequence[str],
    *,
    roi_available: Sequence[bool],
    frame_available: Sequence[bool],
    storage_entries: Mapping[str, AnalysisArrayStoragePlanReceipt] | None = None,
) -> None:
    group = run_group.require_group("vector_channel_index")
    prefix = "vector_channel_index"
    for name in _array_keys(group):
        del group[name]
    metadata = eye_vector_channel_metadata(channel_names)
    _write_text_index_array(group, "name", metadata["name"], storage_entries=storage_entries, path_prefix=prefix)
    _write_bool_index_array(group, "roi_available", roi_available, storage_entries=storage_entries, path_prefix=prefix)
    _write_bool_index_array(group, "frame_available", frame_available, storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "representation", metadata["representation"], storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "eye", metadata["eye"], width=64, storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "value_kind", metadata["value_kind"], width=64, storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "units", metadata["units"], width=64, storage_entries=storage_entries, path_prefix=prefix)
    group.attrs.update(
        eye_angle_channel_index_attrs(
            "vector_channel_index",
            channel_count=len(channel_names),
        )
    )


def _write_qa_channel_index(
    run_group: zarr.Group,
    channel_names: Sequence[str],
    dtype_by_name: Mapping[str, str],
    *,
    roi_available: Sequence[bool],
    frame_available: Sequence[bool],
    storage_entries: Mapping[str, AnalysisArrayStoragePlanReceipt] | None = None,
) -> None:
    group = run_group.require_group("qa_channel_index")
    prefix = "qa_channel_index"
    for name in _array_keys(group):
        del group[name]
    metadata = eye_qa_channel_metadata(
        channel_names,
        dtype_by_name=dtype_by_name,
    )
    _write_text_index_array(group, "name", metadata["name"], storage_entries=storage_entries, path_prefix=prefix)
    _write_bool_index_array(group, "roi_available", roi_available, storage_entries=storage_entries, path_prefix=prefix)
    _write_bool_index_array(group, "frame_available", frame_available, storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "value_kind", metadata["value_kind"], storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(group, "dtype", metadata["dtype"], width=64, storage_entries=storage_entries, path_prefix=prefix)
    group.attrs.update(
        eye_angle_channel_index_attrs(
            "qa_channel_index",
            channel_count=len(channel_names),
        )
    )


def _write_median_filtered_arrays(
    run_group: zarr.Group,
    roi_group: zarr.Group,
    frame_group: zarr.Group,
    *,
    total_detections: int,
    num_frames: int,
    dense_chunk_rows: int,
    storage_entries: Mapping[str, AnalysisArrayStoragePlanReceipt],
    window: int,
    min_finite: int,
) -> None:
    """Store the median-filtered variant of the unsmoothed angle channels."""

    frame_indices = np.asarray(
        run_group["support"]["source_acquisition_frame_index"][:], dtype=np.int64
    )
    roi_sources = {
        name: np.asarray(roi_group[name][:])
        for name in MEDIAN_SOURCE_ANGLE_CHANNELS
        if name in MEDIAN_ROI_SOURCE_CHANNELS
    }
    frame_sources = {
        name: np.asarray(frame_group[name][:])
        for name in MEDIAN_SOURCE_ANGLE_CHANNELS
        if name in MEDIAN_FRAME_SOURCE_CHANNELS
    }
    roi_filtered = median_filter_detection_rows(
        roi_sources, frame_indices, window=window, min_finite=min_finite
    )
    frame_filtered = median_filter_frame_rows(
        frame_sources, window=window, min_finite=min_finite
    )
    channel_count = len(MEDIAN_SOURCE_ANGLE_CHANNELS)
    roi_data = np.full((int(total_detections), channel_count), np.nan, dtype=np.float32)
    frame_data = np.full((int(num_frames), channel_count), np.nan, dtype=np.float32)
    for column, name in enumerate(MEDIAN_SOURCE_ANGLE_CHANNELS):
        if name in roi_filtered:
            roi_data[:, column] = roi_filtered[name]
        if name in frame_filtered:
            frame_data[:, column] = frame_filtered[name]
    index = run_group.require_group("median_channel_index")
    prefix = "median_channel_index"
    for name in _array_keys(index):
        del index[name]
    _write_text_index_array(index, "name", MEDIAN_ANGLE_CHANNELS, storage_entries=storage_entries, path_prefix=prefix)
    _write_text_index_array(
        index,
        "source_channel",
        MEDIAN_SOURCE_ANGLE_CHANNELS,
        storage_entries=storage_entries,
        path_prefix=prefix,
    )
    _write_bool_index_array(
        index,
        "roi_available",
        [name in MEDIAN_ROI_SOURCE_CHANNELS for name in MEDIAN_SOURCE_ANGLE_CHANNELS],
        storage_entries=storage_entries,
        path_prefix=prefix,
    )
    _write_bool_index_array(
        index,
        "frame_available",
        [name in MEDIAN_FRAME_SOURCE_CHANNELS for name in MEDIAN_SOURCE_ANGLE_CHANNELS],
        storage_entries=storage_entries,
        path_prefix=prefix,
    )
    index.attrs.update(
        eye_angle_channel_index_attrs("median_channel_index", channel_count=channel_count)
    )
    for path, data, rows in (
        ("roi_angles_median", roi_data, total_detections),
        ("frame_angles_median", frame_data, num_frames),
    ):
        _replace_array(
            run_group,
            path,
            data,
            chunks=(
                max(1, min(int(dense_chunk_rows), max(1, int(rows)))),
                channel_count,
            ),
            storage_entries=storage_entries,
            path=path,
        )


def _write_compact_dense_layout(
    run_group: zarr.Group,
    *,
    total_detections: int,
    num_frames: int,
    chunk_len: int,
    frame_chunk: int,
    dense_chunk_rows: int = EYE_ANGLE_DENSE_CHUNK_ROWS,
    dense_chunk_columns: int = EYE_ANGLE_DENSE_CHUNK_COLUMNS,
    enforce_current_schema: bool = False,
    storage_plan: AnalysisStoragePlanReceipt | None = None,
    median_filtered: bool = False,
    median_window_frames: int = 0,
    median_min_finite: int = 0,
    moment_equivalent_ellipses: bool = False,
) -> None:
    """Pack completed hierarchical eye-angle outputs into compact dense arrays.

    ``median_filtered`` (eye_angle_analysis.v6) also stores the median-filtered
    variant of the unsmoothed channels as ``roi_angles_median`` /
    ``frame_angles_median`` (array schema version 2); the packed angle block
    is unchanged.  ``moment_equivalent_ellipses`` (eye_angle_analysis.v7)
    selects the array-schema text for moment-equivalent ellipse support arrays.
    """

    if int(dense_chunk_rows) <= 0:
        raise ValueError("Compact eye-angle chunk rows must be positive.")
    if int(dense_chunk_columns) < 3:
        raise ValueError(
            "Compact eye-angle chunks require at least three columns so a "
            "left/right/binocular semantic bundle remains indivisible."
        )

    angles_group = run_group["angles"]
    roi_group = angles_group["roi"]
    frame_group = angles_group["frame"]
    qa_group = run_group["qa"]
    qa_roi = qa_group["roi"]
    qa_frame = qa_group["frame"]
    storage_entries = eye_angle_storage_entries_by_path(storage_plan)

    roi_angle_names = _scalar_channel_names(roi_group, dtype_kinds="f")
    frame_angle_names = _scalar_channel_names(frame_group, dtype_kinds="f")
    if enforce_current_schema:
        if tuple(roi_angle_names) != tuple(sorted(CANONICAL_ROI_ANGLE_CHANNELS)):
            raise ValueError(
                "ROI angle channels differ from compact eye-angle v7: "
                f"missing={sorted(set(CANONICAL_ROI_ANGLE_CHANNELS) - set(roi_angle_names))!r}, "
                f"unexpected={sorted(set(roi_angle_names) - set(CANONICAL_ROI_ANGLE_CHANNELS))!r}."
            )
        if tuple(frame_angle_names) != tuple(sorted(CANONICAL_FRAME_ANGLE_CHANNELS)):
            raise ValueError("Frame angle channels differ from compact eye-angle v7.")
    angle_names = semantic_angle_channel_order(
        _ordered_union(roi_angle_names, frame_angle_names),
        block_width=dense_chunk_columns,
    )
    roi_angle_name_set = set(roi_angle_names)
    frame_angle_name_set = set(frame_angle_names)
    _write_angle_channel_index(
        run_group,
        angle_names,
        roi_available=[name in roi_angle_name_set for name in angle_names],
        frame_available=[name in frame_angle_name_set for name in angle_names],
        storage_entries=storage_entries,
    )
    _replace_array(
        run_group,
        "roi_angles",
        _stack_scalar_channels(
            roi_group,
            angle_names,
            row_count=total_detections,
            dtype=np.float32,
            fill_value=np.nan,
        ),
        chunks=(
            max(1, min(int(dense_chunk_rows), max(1, int(total_detections)))),
            max(1, min(int(dense_chunk_columns), max(1, len(angle_names)))),
        ),
        storage_entries=storage_entries,
        path="roi_angles",
    )
    _replace_array(
        run_group,
        "frame_angles",
        _stack_scalar_channels(
            frame_group,
            angle_names,
            row_count=num_frames,
            dtype=np.float32,
            fill_value=np.nan,
        ),
        chunks=(
            max(1, min(int(dense_chunk_rows), max(1, int(num_frames)))),
            max(1, min(int(dense_chunk_columns), max(1, len(angle_names)))),
        ),
        storage_entries=storage_entries,
        path="frame_angles",
    )

    roi_vector_names = _vector_channel_names(roi_group)
    frame_vector_names = _vector_channel_names(frame_group)
    if enforce_current_schema and (
        tuple(roi_vector_names) != ROI_VECTOR_CHANNELS or frame_vector_names
    ):
        raise ValueError("Vector channels differ from compact eye-angle v7.")
    vector_names = _ordered_union(roi_vector_names, frame_vector_names)
    if vector_names:
        roi_vector_name_set = set(roi_vector_names)
        frame_vector_name_set = set(frame_vector_names)
        _write_vector_channel_index(
            run_group,
            vector_names,
            roi_available=[name in roi_vector_name_set for name in vector_names],
            frame_available=[name in frame_vector_name_set for name in vector_names],
            storage_entries=storage_entries,
        )
        _replace_array(
            run_group,
            "roi_vectors",
            _stack_vector_channels(roi_group, vector_names, row_count=total_detections),
            chunks=(max(1, min(int(chunk_len), max(1, int(total_detections)))), max(1, len(vector_names)), 2),
            storage_entries=storage_entries,
            path="roi_vectors",
        )
        if frame_vector_names:
            _replace_array(
                run_group,
                "frame_vectors",
                _stack_vector_channels(frame_group, vector_names, row_count=num_frames),
                chunks=(max(1, min(int(frame_chunk), max(1, int(num_frames)))), max(1, len(vector_names)), 2),
                storage_entries=storage_entries,
                path="frame_vectors",
            )

    roi_qa_names = _scalar_channel_names(qa_roi, dtype_kinds="bui")
    frame_qa_names = _scalar_channel_names(qa_frame, dtype_kinds="bui")
    if enforce_current_schema and (
        tuple(roi_qa_names) != ROI_QA_CHANNELS
        or tuple(frame_qa_names) != FRAME_QA_CHANNELS
    ):
        raise ValueError("QA channels differ from compact eye-angle v7.")
    qa_names = _ordered_union(roi_qa_names, frame_qa_names)
    dtype_by_name: dict[str, str] = {}
    for source_group in (qa_roi, qa_frame):
        for name in qa_names:
            if name in dtype_by_name or name not in source_group:
                continue
            dtype_by_name[name] = str(np.dtype(source_group[name].dtype))
    roi_qa_name_set = set(roi_qa_names)
    frame_qa_name_set = set(frame_qa_names)
    _write_qa_channel_index(
        run_group,
        qa_names,
        dtype_by_name,
        roi_available=[name in roi_qa_name_set for name in qa_names],
        frame_available=[name in frame_qa_name_set for name in qa_names],
        storage_entries=storage_entries,
    )
    _replace_array(
        run_group,
        "roi_qa",
        _stack_scalar_channels(
            qa_roi,
            qa_names,
            row_count=total_detections,
            dtype=np.uint16,
            fill_value=0,
        ),
        chunks=(max(1, min(int(chunk_len), max(1, int(total_detections)))), max(1, len(qa_names))),
        storage_entries=storage_entries,
        path="roi_qa",
    )
    _replace_array(
        run_group,
        "frame_qa",
        _stack_scalar_channels(
            qa_frame,
            qa_names,
            row_count=num_frames,
            dtype=np.uint16,
            fill_value=0,
        ),
        chunks=(max(1, min(int(frame_chunk), max(1, int(num_frames)))), max(1, len(qa_names))),
        storage_entries=storage_entries,
        path="frame_qa",
    )

    if median_filtered:
        _write_median_filtered_arrays(
            run_group,
            roi_group,
            frame_group,
            total_detections=total_detections,
            num_frames=num_frames,
            dense_chunk_rows=dense_chunk_rows,
            storage_entries=storage_entries,
            window=median_window_frames,
            min_finite=median_min_finite,
        )

    _delete_child(run_group, "angles")
    _delete_child(run_group, "qa")
    run_group.attrs.update(
        {
            "layout": EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2,
            "storage_layout": EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2,
            "compact_dense_v2": True,
            "compact_dense_v2_angle_channel_count": int(len(angle_names)),
            "compact_dense_v2_vector_channel_count": int(len(vector_names)),
            "compact_dense_v2_qa_channel_count": int(len(qa_names)),
            "angle_column_order_contract": {
                "schema_id": EYE_ANGLE_COLUMN_ORDER_SCHEMA_ID,
                "profile": EYE_ANGLE_COLUMN_ORDER_PROFILE,
                "logical_lookup": "angle_channel_index/name",
                "physical_index_semantics": False,
                "semantic_bundle_width": int(dense_chunk_columns),
                "requested_dense_inner_chunks": [
                    int(dense_chunk_rows),
                    int(dense_chunk_columns),
                ],
                "effective_roi_chunks": [
                    int(value) for value in run_group["roi_angles"].chunks
                ],
                "effective_frame_chunks": [
                    int(value) for value in run_group["frame_angles"].chunks
                ],
                "first_angle_chunk_channels": angle_names[
                    : int(dense_chunk_columns)
                ],
            },
            "compact_dense_v2_note": (
                "Eye-angle scalar channels are stored in roi_angles/frame_angles and resolved "
                "by angle_channel_index names; physical column indexes are not semantic. Logical "
                "hierarchical paths remain available through eye_angle_io."
            ),
        }
    )
    if enforce_current_schema:
        dimensions = EyeAngleDimensions(
            n_roi_rows=int(total_detections),
            n_frames=int(num_frames),
            angle_block_width=int(dense_chunk_columns),
            median_filtered=bool(median_filtered),
            moment_equivalent_ellipses=bool(moment_equivalent_ellipses),
        )
        byte_planner_adopted = storage_plan is not None
        manifest = eye_angle_array_schema_manifest(
            dimensions,
            byte_planner_adopted=byte_planner_adopted,
        )
        run_group.attrs[EYE_ANGLE_ARRAY_SCHEMA_ATTR] = manifest
        if storage_plan is not None:
            run_group.attrs[EYE_ANGLE_STORAGE_PLAN_ATTR] = storage_plan.as_manifest()
        issues = validate_eye_angle_compact_arrays(
            collect_eye_angle_arrays(run_group),
            dimensions=dimensions,
            persisted_manifest=manifest,
            channel_index_attrs=collect_eye_angle_channel_index_attrs(run_group),
        )
        if issues:
            raise ValueError(
                "Compact eye-angle v7 array validation failed: "
                + "; ".join(f"{item.code}:{item.path}" for item in issues)
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute head-relative eye angles and QA flags from subject-shape or "
            "refined-subject eye geometry."
        )
    )
    parser.add_argument("zarr_path", type=Path, help="Path to the Palette Zarr archive.")
    parser.add_argument(
        "--subject-shape-run",
        type=str,
        help=(
            "analysis/subject_shape_runs/<run> providing preferred eye geometry "
            "(default: latest subject-shape run with LR eye geometry when available)."
        ),
    )
    parser.add_argument(
        "--refined-subject-run",
        type=str,
        help="Canonical refined_subject_masks_runs/<run> providing eye geometry (default: latest with LR eyes).",
    )
    parser.add_argument(
        "--keypoint-run",
        type=str,
        help=(
            "Optional exact base keypoints_runs child name. This is an assertion "
            "against the canonical keypoint dependency sealed by subject shape; "
            "there is no latest or refined-keypoint fallback."
        ),
    )
    parser.add_argument(
        "--diagnostic-refined-keypoint-run",
        type=str,
        help=(
            "Explicit historical refined_keypoints_runs child for a permanently "
            "nonselector diagnostic eye-angle output. Not accepted by materialized "
            "future-normal publication."
        ),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        help="Optional name for the output run (default: timestamp-based).",
    )
    parser.add_argument(
        "--eye-angle-method-version",
        choices=EYE_ANGLE_METHOD_VERSIONS,
        default=EYE_ANGLE_METHOD_VERSION_V5,
        help=(
            f"Scientific method version (default: {EYE_ANGLE_METHOD_VERSION_V5}, "
            "keypoint body frame). "
            f"{EYE_ANGLE_METHOD_VERSION_V6} uses the subject-shape body frame "
            f"({EYE_ANGLE_V6_BODY_FRAME_RECIPE}) and requires refined eye masks "
            f"made with {EYE_ANGLE_V6_REQUIRED_EYE_ASSIGNMENT_METHOD}; its runs "
            "are selector-eligible under the same rules as v5. "
            f"{EYE_ANGLE_METHOD_VERSION_V7} is v6 with the per-eye ellipses read "
            "from --eye-geometry-run (moment-equivalent ellipses from weighted "
            "second moments, not fitted); its runs are always selector-ineligible "
            "candidates."
        ),
    )
    parser.add_argument(
        "--eye-geometry-run",
        default=None,
        help=(
            f"{EYE_ANGLE_METHOD_VERSION_V7} only (required there, refused otherwise): "
            "the exact analysis/eye_geometry_runs/<run> whose moment-equivalent "
            "ellipses (weighted second moments, not fitted) are read. "
            "It must derive from the subject-shape run's refined mask run and rows."
        ),
    )
    parser.add_argument(
        "--allow-dirty-eye-geometry-producer",
        action="store_true",
        help=(
            f"{EYE_ANGLE_METHOD_VERSION_V7} only: admit an eye-geometry run produced "
            "from a dirty tree (tests and development only). Refused by default; the "
            "producing commit and dirty flag are always recorded in ellipse_source."
        ),
    )
    parser.add_argument(
        EYE_ANGLE_V7_ALLOW_UNVERIFIED_PIXELS_FLAG,
        dest="allow_unverified_eye_geometry_pixels",
        action="store_true",
        help=(
            f"{EYE_ANGLE_METHOD_VERSION_V7} only: admit an eye-geometry run whose crop "
            "pixels were not verified against the digest mask inference recorded "
            "(pixels_unverified_candidate). Refused by default; the opt-in and the "
            "observed pixels_verified are recorded in ellipse_source.admission and "
            "the algorithm contract."
        ),
    )
    parser.add_argument(
        "--mask-quality-run",
        default=None,
        help=(
            f"Opt-in eye-mask quality gate ({EYE_ANGLE_METHOD_VERSION_V6} and "
            f"{EYE_ANGLE_METHOD_VERSION_V7} only): the exact "
            "subject_mask_quality_runs/<run> (never a selector) whose per-eye "
            "proposed_component_usable verdicts make an unusable eye's angles NaN. "
            "It must bind the refined mask run and rows of this run's sources and "
            "use an admitted recipe. A gated run is never selector eligible: it is "
            "written as a named candidate and latest is not moved. Absent: no gate "
            "and no gate record."
        ),
    )
    parser.add_argument(
        "--mask-quality-store",
        default=None,
        help=(
            "With --mask-quality-run only: the separate Zarr store (for example a "
            "standalone selector-ineligible quality publication) holding that run, "
            "opened read-only. Absent: the run is read from the recording archive."
        ),
    )
    parser.add_argument(
        EYE_ANGLE_V7_ALLOW_CUSTOM_PIXEL_PROVIDER_FLAG,
        dest="allow_custom_eye_geometry_pixel_provider",
        action="store_true",
        help=(
            f"{EYE_ANGLE_METHOD_VERSION_V7} only: admit an eye-geometry run whose pixels "
            "came from a custom pixel provider (--pixel-provider), not the verified "
            "pixel reader. Refused by default; the opt-in and the run's recorded "
            "provider are recorded in ellipse_source.admission and the algorithm "
            "contract. Independent of --allow-unverified-eye-geometry-pixels."
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=8192,
        help="Number of detections to process per chunk (default: 8192).",
    )
    parser.add_argument(
        "--execution-backend",
        type=_normalize_execution_backend,
        choices=EXECUTION_BACKENDS,
        default=SERIAL_EXECUTION_BACKEND,
        help="Use dask_worker_chunks to process and write independent ROI chunks from workers.",
    )
    parser.add_argument(
        "--scheduler",
        type=_normalize_scheduler,
        choices=SUPPORTED_SCHEDULERS,
        default="single-threaded",
        help="Dask scheduler used when --execution-backend=dask_worker_chunks.",
    )
    parser.add_argument("--num-workers", type=int, help="Dask worker count for --execution-backend=dask_worker_chunks.")
    parser.add_argument(
        "--include-chunk-timings",
        action="store_true",
        help="Store per-chunk timing metadata and include detailed timings in run attributes.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        help="Override frames-per-second when computing derivatives (default: infer from archive).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=None,
        help=f"Override the moving-average window for angle smoothing (default: {ANGLE_SMOOTHING_WINDOW}).",
    )
    parser.add_argument(
        "--median-window-ms",
        type=float,
        default=None,
        help=(
            "eye_angle_analysis.v6 only: median-filter window as a duration in "
            f"milliseconds (default: {EYE_ANGLE_MEDIAN_WINDOW_MS:g}); frames are the "
            "nearest odd integer to window_ms * fps / 1000 (ties up, at least 3)."
        ),
    )
    parser.add_argument(
        "--layout",
        choices=EYE_ANGLE_LAYOUT_CHOICES,
        default=EYE_ANGLE_LAYOUT_DEFAULT,
        help=(
            f"Output storage layout (default: {EYE_ANGLE_LAYOUT_DEFAULT}). "
            "compact_dense_v2 packs completed angle/QA outputs into dense channel tables; "
            "hierarchical_v1 writes one array per logical field for compatibility/debug runs."
        ),
    )
    parser.add_argument(
        "--storage-profile",
        choices=EYE_ANGLE_STORAGE_PROFILE_CHOICES,
        default=EYE_ANGLE_LEGACY_EXPLICIT_STORAGE,
        help=(
            "Physical storage policy. The default preserves established explicit "
            "chunks and normal activation. "
            f"{EYE_ANGLE_ACCESS_AWARE_CANDIDATE_PROFILE_ID} is an opt-in, "
            "selector-ineligible byte-planned benchmark candidate."
        ),
    )
    parser.add_argument(
        "--dense-chunk-rows",
        type=int,
        default=EYE_ANGLE_DENSE_CHUNK_ROWS,
        help=(
            "Row dimension of compact roi_angles/frame_angles chunks "
            f"(default: {EYE_ANGLE_DENSE_CHUNK_ROWS})."
        ),
    )
    parser.add_argument(
        "--dense-chunk-columns",
        type=int,
        default=EYE_ANGLE_DENSE_CHUNK_COLUMNS,
        help=(
            "Column dimension of compact roi_angles/frame_angles chunks "
            f"(default: {EYE_ANGLE_DENSE_CHUNK_COLUMNS})."
        ),
    )
    return parser


def _exact_child_run_name(value: Optional[str], *, label: str) -> Optional[str]:
    if value is None:
        return None
    name = str(value).strip()
    if not name or "/" in name or name in {".", "..", "latest"}:
        raise ValueError(f"{label} must be one exact child run name, not a selector or path.")
    return name


def _open_archive_for_eye_angle(zarr_path: Path) -> zarr.Group:
    """Open mutable Palette zarrs with the repository's non-consolidated fallback policy."""
    return open_zarr_root(zarr_path, mode="a")


def _resolve_head_keypoint_indices(
    kp_group: zarr.Group,
    *,
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    keypoint_count = int(kp_group["keypoints_roi"].shape[1])
    attrs: Mapping[str, Any] = (
        {"keypoint_labels": [str(value) for value in labels]}
        if labels is not None
        else kp_group.attrs
    )
    try:
        return resolve_required_keypoint_indices_from_attrs(
            attrs,
            _HEAD_KEYPOINT_LABELS,
            keypoint_count=keypoint_count,
        )
    except ValueError as exc:
        raise ValueError(
            "Keypoint run is missing canonical head labels required for eye-angle analysis "
            f"({_HEAD_KEYPOINT_LABELS}): {exc}"
        ) from exc


def _row_identity_evidence(identity: Any) -> dict[str, Any]:
    contract = identity.contract
    key = contract.key_array
    return {
        "record_ref": str(identity.record_ref),
        "record_sha256": str(identity.record_sha256),
        "domain": str(contract.domain),
        "mode": str(contract.mode),
        "components": [str(value) for value in key.components],
        "dtype": str(key.dtype),
        "shape": [int(value) for value in key.shape],
        "leading_dimension": int(contract.leading_dimension),
        "content_sha256": str(key.content_sha256),
    }


def _temporal_authority_evidence(authority: Any) -> dict[str, Any]:
    record = authority.record
    frame = record.source_acquisition_frame_index
    return {
        "record_ref": str(authority.record_ref),
        "record_sha256": str(authority.record_sha256),
        "recording_id": str(record.recording_id),
        "camera_id": str(record.camera_id),
        "source_total_frames": int(record.source_total_frames),
        "source_identity_domain": str(record.source_identity_domain),
        "source_identity_mode": str(record.source_identity_mode),
        "source_leading_dimension": int(record.source_leading_dimension),
        "frame_index_dtype": str(frame.dtype),
        "frame_index_shape": [int(value) for value in frame.shape],
        "frame_index_content_sha256": str(frame.content_sha256),
    }


def _require_ordered_eye_row_alignment(
    subject_identity: Any,
    keypoint_identity: Any,
    subject_temporal: Any,
    keypoint_temporal: Any,
) -> dict[str, Any]:
    subject = _row_identity_evidence(subject_identity)
    keypoint = _row_identity_evidence(keypoint_identity)
    expected_identity_vocabulary = {
        "domain": OBSERVATION_INSTANCE_DOMAIN,
        "mode": INSTANCE_KEY_MODE,
        "components": [INSTANCE_KEY_ARRAY_REF],
    }
    if any(
        subject[name] != value or keypoint[name] != value
        for name, value in expected_identity_vocabulary.items()
    ):
        raise ValueError(
            "Canonical eye inputs must use the observation_instance / "
            "instance_key row-identity vocabulary."
        )
    comparable_identity_fields = (
        "domain",
        "mode",
        "components",
        "dtype",
        "shape",
        "leading_dimension",
        "content_sha256",
    )
    if any(subject[name] != keypoint[name] for name in comparable_identity_fields):
        raise ValueError(
            "Canonical eye keypoints do not have the exact ordered instance_key "
            "identity of the selected subject-shape rows."
        )
    subject_time = _temporal_authority_evidence(subject_temporal)
    keypoint_time = _temporal_authority_evidence(keypoint_temporal)
    comparable_time_fields = (
        "recording_id",
        "camera_id",
        "source_total_frames",
        "source_identity_domain",
        "source_identity_mode",
        "source_leading_dimension",
        "frame_index_dtype",
        "frame_index_shape",
        "frame_index_content_sha256",
    )
    if any(subject_time[name] != keypoint_time[name] for name in comparable_time_fields):
        raise ValueError(
            "Canonical eye keypoints do not have the exact acquisition-frame "
            "mapping of the selected subject-shape rows."
        )
    return {
        "policy": "same_ordered_observation_instance_and_acquisition_time_v1",
        "subject_shape_row_identity": subject,
        "keypoint_row_identity": keypoint,
        "shared_instance_key_content_sha256": subject["content_sha256"],
        "subject_shape_temporal_authority": subject_time,
        "keypoint_temporal_authority": keypoint_time,
        "shared_frame_index_content_sha256": subject_time[
            "frame_index_content_sha256"
        ],
    }


def _array_authority_entry(node: Any, *, array_ref: str) -> dict[str, Any]:
    return {
        "array_ref": str(array_ref),
        "dtype": np.dtype(node.dtype).str,
        "shape": [int(value) for value in node.shape],
        "content_sha256": array_values_sha256(node),
        "canonicalization": EYE_ANGLE_INPUT_PAYLOAD_CANONICALIZATION,
    }


def _build_staged_canonical_keypoint_authority(
    *,
    eye_geometry: Any,
    surfaces: Any,
    assignment_authority: Any,
    alignment: Mapping[str, Any],
    success_dataset: str = "detection_success",
) -> dict[str, Any]:
    context = surfaces.context
    run_path = str(context.run_path)
    run_name = run_path.split("/", 1)[1]
    group = context._run_group
    arrays: dict[str, dict[str, Any]] = {}
    for name in (
        "keypoints_roi",
        "detection_success",
        "instance_key",
        "source_acquisition_frame_index",
    ):
        source_dataset = success_dataset if name == "detection_success" else name
        entry = _array_authority_entry(
            group[source_dataset],
            array_ref=f"/{run_path}/{source_dataset}",
        )
        entry["source_dataset"] = source_dataset
        arrays[name] = entry
    if isinstance(assignment_authority, Mapping):
        assignment_pointer = {
            "record_ref": assignment_authority.get("record_ref"),
            "record_sha256": assignment_authority.get("record_sha256"),
        }
    else:
        assignment_pointer = {
            "record_ref": assignment_authority.record_ref,
            "record_sha256": assignment_authority.record_sha256,
        }
    body = {
        "schema_id": EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCHEMA_ID,
        "schema_version": EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCHEMA_VERSION,
        "authority_scope": EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCOPE,
        "keypoint_run_name": run_name,
        "keypoint_run_path": run_path,
        "publication": {
            "coordinate_context_ref": context.context_record.record_ref,
            "coordinate_context_sha256": context.context_record.record_sha256,
            "coordinate_derivation_ref": surfaces.derivation.record_ref,
            "coordinate_derivation_sha256": surfaces.derivation.record_sha256,
            "keypoints_roi_descriptor_sha256": (
                surfaces.keypoints_roi.descriptor.digest()
            ),
            "row_identity_ref": context.row_identity.record_ref,
            "row_identity_sha256": context.row_identity.record_sha256,
            "temporal_authority_ref": context.temporal_authority.record_ref,
            "temporal_authority_sha256": context.temporal_authority.record_sha256,
            "keypoint_label_authority_ref": (
                context.keypoint_label_authority.record_ref
            ),
            "keypoint_label_authority_sha256": (
                context.keypoint_label_authority.record_sha256
            ),
        },
        "assignment_authority": assignment_pointer,
        "subject_shape_run_path": str(
            eye_geometry.subject_shape_coordinate_publication.run_path
        ),
        "ordered_row_alignment": _canonical_json_copy(alignment),
        "keypoint_labels": [str(value) for value in context.keypoint_labels],
        "source_total_frames": int(context.temporal_authority.record.source_total_frames),
        "arrays": arrays,
        "closed_array_inventory": True,
        "normal_reader_authority": False,
    }
    return {**body, "record_sha256": _canonical_json_sha256(body)}


def _canonical_staged_keypoint_authority(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Staged canonical keypoint authority must be a mapping.")
    canonical = _canonical_json_copy(value)
    digest = canonical.pop("record_sha256", None)
    expected = {
        "schema_id",
        "schema_version",
        "authority_scope",
        "keypoint_run_name",
        "keypoint_run_path",
        "publication",
        "assignment_authority",
        "subject_shape_run_path",
        "ordered_row_alignment",
        "keypoint_labels",
        "source_total_frames",
        "arrays",
        "closed_array_inventory",
        "normal_reader_authority",
    }
    if set(canonical) != expected:
        raise ValueError("Staged canonical keypoint authority fields are not exact.")
    schema_version = canonical.get("schema_version")
    if (
        canonical.get("schema_id") != EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCHEMA_ID
        or schema_version
        not in {
            EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCHEMA_VERSION,
            *_EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_LEGACY_VERSIONS,
        }
        or canonical.get("authority_scope")
        != EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCOPE
        or canonical.get("closed_array_inventory") is not True
        or canonical.get("normal_reader_authority") is not False
        or not _is_sha256(digest)
        or digest != _canonical_json_sha256(canonical)
    ):
        raise ValueError("Staged canonical keypoint authority is unsupported or stale.")
    name = _exact_child_run_name(
        canonical.get("keypoint_run_name"),
        label="Staged canonical keypoint run",
    )
    if canonical.get("keypoint_run_path") != f"keypoints_runs/{name}":
        raise ValueError("Staged canonical keypoint authority names an invalid run path.")
    run_path = str(canonical["keypoint_run_path"])
    publication = canonical.get("publication")
    publication_fields = {
        "coordinate_context_ref",
        "coordinate_context_sha256",
        "coordinate_derivation_ref",
        "coordinate_derivation_sha256",
        "keypoints_roi_descriptor_sha256",
        "row_identity_ref",
        "row_identity_sha256",
        "temporal_authority_ref",
        "temporal_authority_sha256",
        "keypoint_label_authority_ref",
        "keypoint_label_authority_sha256",
    }
    if not isinstance(publication, Mapping) or set(publication) != publication_fields:
        raise ValueError("Staged canonical keypoint publication proof is incomplete.")
    for field in publication_fields:
        value = publication.get(field)
        if field.endswith("sha256"):
            if not _is_sha256(value):
                raise ValueError("Staged canonical keypoint publication digest is invalid.")
        elif not isinstance(value, str) or not value.startswith(f"/{run_path}"):
            raise ValueError("Staged canonical keypoint publication reference escaped its run.")
    assignment = canonical.get("assignment_authority")
    if (
        not isinstance(assignment, Mapping)
        or set(assignment) != {"record_ref", "record_sha256"}
        or not isinstance(assignment.get("record_ref"), str)
        or not assignment["record_ref"].startswith("/")
        or not _is_sha256(assignment.get("record_sha256"))
    ):
        raise ValueError("Staged canonical assignment authority pointer is invalid.")
    subject_shape_path = canonical.get("subject_shape_run_path")
    if (
        not isinstance(subject_shape_path, str)
        or not subject_shape_path.startswith("analysis/subject_shape_runs/")
        or subject_shape_path.count("/") != 2
    ):
        raise ValueError("Staged canonical keypoints name an invalid subject-shape path.")
    labels = canonical.get("keypoint_labels")
    total_frames = canonical.get("source_total_frames")
    if (
        not isinstance(labels, list)
        or not labels
        or any(not isinstance(label, str) or not label for label in labels)
        or type(total_frames) is not int
        or total_frames <= 0
    ):
        raise ValueError("Staged canonical keypoint labels or frame extent are invalid.")
    arrays = canonical.get("arrays")
    required_arrays = {
        "keypoints_roi",
        "detection_success",
        "instance_key",
        "source_acquisition_frame_index",
    }
    if not isinstance(arrays, Mapping) or set(arrays) != required_arrays:
        raise ValueError("Staged canonical keypoint array inventory is not closed.")
    for array_name, entry in arrays.items():
        expected_fields = {
            "array_ref",
            "dtype",
            "shape",
            "content_sha256",
            "canonicalization",
        }
        if schema_version == EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCHEMA_VERSION:
            expected_fields.add("source_dataset")
        source_dataset = (
            entry.get("source_dataset")
            if isinstance(entry, Mapping)
            else None
        )
        expected_dataset = (
            source_dataset
            if schema_version == EYE_ANGLE_STAGED_KEYPOINT_AUTHORITY_SCHEMA_VERSION
            else array_name
        )
        if (
            not isinstance(entry, Mapping)
            or set(entry) != expected_fields
            or not isinstance(expected_dataset, str)
            or not expected_dataset
            or "/" in expected_dataset
            or entry.get("array_ref")
            != f"/{canonical['keypoint_run_path']}/{expected_dataset}"
            or not isinstance(entry.get("shape"), list)
            or not entry["shape"]
            or any(type(item) is not int or item < 0 for item in entry["shape"])
            or np.dtype(entry.get("dtype")).str != entry.get("dtype")
            or not _is_sha256(entry.get("content_sha256"))
            or entry.get("canonicalization")
            != EYE_ANGLE_INPUT_PAYLOAD_CANONICALIZATION
        ):
            raise ValueError(
                f"Staged canonical keypoint array authority for {array_name!r} is invalid."
            )
    alignment = canonical.get("ordered_row_alignment")
    alignment_fields = {
        "policy",
        "subject_shape_row_identity",
        "keypoint_row_identity",
        "shared_instance_key_content_sha256",
        "subject_shape_temporal_authority",
        "keypoint_temporal_authority",
        "shared_frame_index_content_sha256",
    }
    if (
        not isinstance(alignment, Mapping)
        or set(alignment) != alignment_fields
        or alignment.get("policy")
        != "same_ordered_observation_instance_and_acquisition_time_v1"
        or arrays["instance_key"]["content_sha256"]
        != alignment.get("shared_instance_key_content_sha256")
        or arrays["source_acquisition_frame_index"]["content_sha256"]
        != alignment.get("shared_frame_index_content_sha256")
    ):
        raise ValueError(
            "Staged canonical keypoint identity arrays disagree with their ordered alignment proof."
        )

    keypoint_shape = arrays["keypoints_roi"]["shape"]
    instance_shape = arrays["instance_key"]["shape"]
    if (
        len(keypoint_shape) != 3
        or keypoint_shape[2] != 2
        or len(instance_shape) != 1
        or arrays["detection_success"]["shape"] != instance_shape
        or arrays["source_acquisition_frame_index"]["shape"] != instance_shape
        or keypoint_shape[0] != instance_shape[0]
        or len(labels) != keypoint_shape[1]
        or len(set(labels)) != len(labels)
        or arrays["detection_success"]["dtype"] != np.dtype(bool).str
        or arrays["instance_key"]["dtype"] != np.dtype("<u8").str
        or arrays["source_acquisition_frame_index"]["dtype"]
        != np.dtype("<i8").str
    ):
        raise ValueError(
            "Staged canonical keypoint arrays do not form one exact row-aligned axis."
        )
    row_count = int(instance_shape[0])

    identity_fields = {
        "record_ref",
        "record_sha256",
        "domain",
        "mode",
        "components",
        "dtype",
        "shape",
        "leading_dimension",
        "content_sha256",
    }
    subject_identity = alignment.get("subject_shape_row_identity")
    keypoint_identity = alignment.get("keypoint_row_identity")
    for evidence in (subject_identity, keypoint_identity):
        if (
            not isinstance(evidence, Mapping)
            or set(evidence) != identity_fields
            or not isinstance(evidence.get("record_ref"), str)
            or not evidence["record_ref"].startswith("/")
            or not _is_sha256(evidence.get("record_sha256"))
            or not _is_sha256(evidence.get("content_sha256"))
            or evidence.get("domain") != OBSERVATION_INSTANCE_DOMAIN
            or evidence.get("mode") != INSTANCE_KEY_MODE
            or evidence.get("components") != [INSTANCE_KEY_ARRAY_REF]
            or evidence.get("dtype") != np.dtype("<u8").str
            or evidence.get("shape") != [row_count]
            or evidence.get("leading_dimension") != row_count
        ):
            raise ValueError("Staged canonical row-identity evidence is invalid.")
    identity_semantic_fields = identity_fields - {"record_ref", "record_sha256"}
    if (
        any(
            subject_identity[field] != keypoint_identity[field]
            for field in identity_semantic_fields
        )
        or keypoint_identity["content_sha256"]
        != arrays["instance_key"]["content_sha256"]
        or publication["row_identity_ref"] != keypoint_identity["record_ref"]
        or publication["row_identity_sha256"]
        != keypoint_identity["record_sha256"]
    ):
        raise ValueError(
            "Staged canonical keypoint row identity is not closed over its publication and array."
        )

    temporal_fields = {
        "record_ref",
        "record_sha256",
        "recording_id",
        "camera_id",
        "source_total_frames",
        "source_identity_domain",
        "source_identity_mode",
        "source_leading_dimension",
        "frame_index_dtype",
        "frame_index_shape",
        "frame_index_content_sha256",
    }
    subject_temporal = alignment.get("subject_shape_temporal_authority")
    keypoint_temporal = alignment.get("keypoint_temporal_authority")
    for temporal, identity in (
        (subject_temporal, subject_identity),
        (keypoint_temporal, keypoint_identity),
    ):
        if (
            not isinstance(temporal, Mapping)
            or set(temporal) != temporal_fields
            or not isinstance(temporal.get("record_ref"), str)
            or not temporal["record_ref"].startswith("/")
            or not _is_sha256(temporal.get("record_sha256"))
            or not isinstance(temporal.get("recording_id"), str)
            or not temporal["recording_id"]
            or not isinstance(temporal.get("camera_id"), str)
            or not temporal["camera_id"]
            or type(temporal.get("source_total_frames")) is not int
            or temporal["source_total_frames"] <= 0
            or temporal.get("source_identity_domain") != identity["domain"]
            or temporal.get("source_identity_mode") != identity["mode"]
            or temporal.get("source_leading_dimension") != row_count
            or temporal.get("frame_index_dtype") != np.dtype("<i8").str
            or temporal.get("frame_index_shape") != [row_count]
            or not _is_sha256(temporal.get("frame_index_content_sha256"))
        ):
            raise ValueError("Staged canonical temporal-authority evidence is invalid.")
    temporal_semantic_fields = temporal_fields - {"record_ref", "record_sha256"}
    if (
        any(
            subject_temporal[field] != keypoint_temporal[field]
            for field in temporal_semantic_fields
        )
        or total_frames != keypoint_temporal["source_total_frames"]
        or keypoint_temporal["frame_index_content_sha256"]
        != arrays["source_acquisition_frame_index"]["content_sha256"]
        or publication["temporal_authority_ref"] != keypoint_temporal["record_ref"]
        or publication["temporal_authority_sha256"]
        != keypoint_temporal["record_sha256"]
    ):
        raise ValueError(
            "Staged canonical temporal authority is not closed over its publication, frame extent, and array."
        )
    return {**canonical, "record_sha256": str(digest)}


def _validate_staged_canonical_keypoint_source(
    root: zarr.Group,
    *,
    authority: Mapping[str, Any],
    subject_shape_authority: Mapping[str, Any],
    expected_keypoint_run: Optional[str],
    verify_payload: bool,
) -> tuple[zarr.Group, str, tuple[str, ...], dict[str, Any]]:
    canonical = _canonical_staged_keypoint_authority(authority)
    run_name = str(canonical["keypoint_run_name"])
    if expected_keypoint_run is not None and expected_keypoint_run != run_name:
        raise ValueError(
            "--keypoint-run differs from the exact base keypoint run sealed by "
            "the selected subject-shape publication."
        )
    subject_publication = subject_shape_authority.get("canonical_publication")
    subject_assignment = (
        subject_publication.get("assignment_keypoint_authority")
        if isinstance(subject_publication, Mapping)
        else None
    )
    alignment = canonical.get("ordered_row_alignment")
    subject_identity = (
        alignment.get("subject_shape_row_identity")
        if isinstance(alignment, Mapping)
        else None
    )
    if (
        not isinstance(subject_publication, Mapping)
        or not isinstance(subject_identity, Mapping)
        or subject_shape_authority.get("source_subject_shape_run_ref")
        != f"/{canonical['subject_shape_run_path']}"
        or subject_identity.get("record_ref")
        != subject_publication.get("row_identity_ref")
        or subject_identity.get("record_sha256")
        != subject_publication.get("row_identity_sha256")
        or subject_assignment != canonical.get("assignment_authority")
    ):
        raise ValueError(
            "Staged canonical keypoint authority is not bound to this subject-shape dependency."
        )
    path = str(canonical["keypoint_run_path"])
    group = root.get(path)
    if group is None:
        raise ValueError(f"Staged canonical keypoint source {path!r} is missing.")
    keypoint_entry = canonical["arrays"]["keypoints_roi"]
    keypoint_count = int(keypoint_entry["shape"][1])
    sealed_labels = tuple(canonical["keypoint_labels"])
    raw_live_labels = group.attrs.get("keypoint_labels")
    if type(raw_live_labels) is not list or raw_live_labels != list(sealed_labels):
        raise ValueError(
            "Staged canonical keypoint labels differ from the exact source-group "
            "label order."
        )
    # Confirm that the exact live labels remain resolvable for anatomical
    # selection without using alias normalization as the equality authority.
    resolved_live_labels = resolve_keypoint_labels_from_attrs(
        group.attrs,
        keypoint_count=keypoint_count,
    )
    if not resolved_live_labels:
        raise ValueError(
            "Staged canonical keypoint labels cannot resolve an anatomical axis."
        )
    try:
        label_authority = bind_persisted_coordinate_record(
            group,
            attr_name=KEYPOINT_LABEL_AUTHORITY_ATTR,
        )
    except ValueError as exc:
        raise ValueError(
            "Staged canonical keypoint source lacks its exact persisted label authority."
        ) from exc
    label_record = label_authority.record
    label_row_axis = label_record.get("axis0")
    label_axis = label_record.get("axis1")
    label_coordinate_axis = label_record.get("coordinate_component_axis")
    label_arrays = label_record.get("arrays")
    label_keypoints = (
        label_arrays.get("keypoints_roi")
        if isinstance(label_arrays, Mapping)
        else None
    )
    alignment = canonical["ordered_row_alignment"]
    keypoint_identity = alignment["keypoint_row_identity"]
    publication = canonical["publication"]
    if (
        label_authority.record_ref
        != publication["keypoint_label_authority_ref"]
        or label_authority.record_sha256
        != publication["keypoint_label_authority_sha256"]
        or label_record.get("schema_id") != KEYPOINT_LABEL_AUTHORITY_SCHEMA_ID
        or type(label_record.get("schema_version")) is not int
        or label_record.get("schema_version")
        != KEYPOINT_LABEL_AUTHORITY_SCHEMA_VERSION
        or not isinstance(label_row_axis, Mapping)
        or label_row_axis.get("role") != OBSERVATION_INSTANCE_DOMAIN
        or label_row_axis.get("row_identity_ref")
        != keypoint_identity["record_ref"]
        or label_row_axis.get("row_identity_sha256")
        != keypoint_identity["record_sha256"]
        or not isinstance(label_axis, Mapping)
        or label_axis.get("role") != "keypoint"
        or type(label_axis.get("cardinality")) is not int
        or label_axis.get("cardinality") != keypoint_count
        or label_axis.get("labels") != list(sealed_labels)
        or not isinstance(label_coordinate_axis, Mapping)
        or set(label_coordinate_axis) != {"axis", "components"}
        or type(label_coordinate_axis.get("axis")) is not int
        or label_coordinate_axis.get("axis") != 2
        or label_coordinate_axis.get("components") != ["x", "y"]
        or not isinstance(label_keypoints, Mapping)
        or set(label_keypoints)
        != {"array_ref", "shape", "dtype", "keypoint_axis"}
        or label_keypoints.get("array_ref")
        != f"/{canonical['keypoint_run_path']}/keypoints_roi"
        or label_keypoints.get("shape") != keypoint_entry["shape"]
        or label_keypoints.get("dtype") != keypoint_entry["dtype"]
        or type(label_keypoints.get("keypoint_axis")) is not int
        or label_keypoints.get("keypoint_axis") != 1
    ):
        raise ValueError(
            "Staged canonical keypoint label authority differs from its sealed "
            "publication or ordered labels."
        )
    for name, entry in canonical["arrays"].items():
        source_dataset = str(entry.get("source_dataset", name))
        node = group.get(source_dataset)
        if (
            node is None
            or np.dtype(node.dtype).str != entry["dtype"]
            or [int(value) for value in node.shape] != entry["shape"]
            or (
                verify_payload
                and array_values_sha256(node) != entry["content_sha256"]
            )
        ):
            raise ValueError(
                f"Staged canonical keypoint array {path}/{name} differs from its authority."
            )
    return group, run_name, tuple(canonical["keypoint_labels"]), canonical


def _resolve_canonical_eye_keypoints(
    root: zarr.Group,
    *,
    eye_geometry: Any,
    expected_keypoint_run: Optional[str],
    staged_keypoint_authority: Optional[Mapping[str, Any]],
    staged_subject_shape_authority: Optional[Mapping[str, Any]],
    verify_staged_payload: bool,
) -> tuple[Any, ...]:
    if staged_keypoint_authority is not None:
        if not isinstance(staged_subject_shape_authority, Mapping):
            raise ValueError(
                "Staged canonical keypoints require the matching subject-shape authority."
            )
        group, run_name, labels, authority = _validate_staged_canonical_keypoint_source(
            root,
            authority=staged_keypoint_authority,
            subject_shape_authority=staged_subject_shape_authority,
            expected_keypoint_run=expected_keypoint_run,
            verify_payload=verify_staged_payload,
        )
        path = f"keypoints_runs/{run_name}"
        return (
            group,
            path,
            run_name,
            labels,
            None,
            authority,
            int(authority["source_total_frames"]),
        )

    publication = getattr(
        eye_geometry,
        "subject_shape_coordinate_publication",
        None,
    )
    if publication is None:
        raise ValueError(
            "Future-normal eye analysis requires a canonical subject-shape publication. "
            "Refined-subject geometry is available only with an explicit refined-keypoint "
            "diagnostic source."
        )
    publication_source = publication.source
    bundle_authority = getattr(publication_source, "authority", None)
    rebinding = getattr(
        publication_source,
        "assignment_keypoint_rebinding_manifest",
        None,
    )
    rebinding_run_id = getattr(
        publication_source,
        "assignment_keypoint_rebinding_run_id",
        None,
    )
    if bundle_authority is not None:
        if isinstance(rebinding, Mapping) != isinstance(rebinding_run_id, str):
            raise ValueError(
                "Subject-shape assignment rebinding ID and manifest must be present "
                "or absent together."
            )
        assignment_source = load_assignment_keypoint_source(
            publication_source.archive_path,
            subject_mask_authority=bundle_authority,
            rebinding_run_id=(
                rebinding_run_id if isinstance(rebinding_run_id, str) else None
            ),
            expected_rebinding_manifest=(
                rebinding if isinstance(rebinding, Mapping) else None
            ),
        )
        path = assignment_source.keypoint_run_path
        run_name = assignment_source.keypoint_run_id
        if expected_keypoint_run is not None and expected_keypoint_run != run_name:
            raise ValueError(
                "--keypoint-run differs from the exact assignment authority sealed by "
                "the selected subject-shape publication."
            )
        resolved = assignment_source.coordinate_source
        surfaces = resolved.surfaces
        group = resolved.run_group
        if (
            assignment_source.keypoints_dataset != "keypoints_roi"
            or assignment_source.success_dataset != "pose_success"
            or tuple(surfaces.context.keypoint_labels)
            != tuple(assignment_source.keypoint_labels)
        ):
            raise ValueError(
                "Resolved assignment keypoint interface is not the canonical eye profile."
            )
        success = group.get(assignment_source.success_dataset)
        if success is None:
            raise ValueError("Canonical assignment keypoint success array is absent.")
        if assignment_source.evidence_profile == (
            ASSIGNMENT_KEYPOINT_SOURCE_REBINDING_PROFILE
        ):
            resolved_rebinding = assignment_source.rebinding_manifest
            resolved_rebinding_id = assignment_source.rebinding_run_id
            if not isinstance(resolved_rebinding, Mapping) or not isinstance(
                resolved_rebinding_id,
                str,
            ):
                raise ValueError("Resolved assignment rebinding evidence is incomplete.")
            if (
                resolved_rebinding_id != rebinding_run_id
                or resolved_rebinding != rebinding
            ):
                raise ValueError(
                    "Resolved assignment rebinding differs from the subject-shape "
                    "publication."
                )
        elif assignment_source.evidence_profile != (
            ASSIGNMENT_KEYPOINT_SOURCE_DIRECT_PROFILE
        ):
            raise ValueError("Resolved assignment-keypoint profile is unsupported.")
        assignment_pointer = (
            resolve_subject_shape_assignment_keypoint_authority_pointer(
                publication,
                evidence_profile=assignment_source.evidence_profile,
            )
        )
        if assignment_pointer is None:
            raise ValueError(
                "Resolved assignment-keypoint profile lacks one authority pointer."
            )
        alignment = _require_ordered_eye_row_alignment(
            publication.row_identity,
            surfaces.context.row_identity,
            publication.temporal_authority,
            surfaces.context.temporal_authority,
        )
        authority = _build_staged_canonical_keypoint_authority(
            eye_geometry=eye_geometry,
            surfaces=surfaces,
            assignment_authority=assignment_pointer,
            alignment=alignment,
            success_dataset=assignment_source.success_dataset,
        )
        authority_arrays = authority["arrays"]
        if (
            authority_arrays["keypoints_roi"]["content_sha256"]
            != array_values_sha256(group["keypoints_roi"])
            or authority_arrays["detection_success"]["content_sha256"]
            != array_values_sha256(success)
            or authority_arrays["instance_key"]["content_sha256"]
            != alignment["shared_instance_key_content_sha256"]
            or authority_arrays["source_acquisition_frame_index"]["content_sha256"]
            != alignment["shared_frame_index_content_sha256"]
        ):
            raise ValueError(
                "Canonical assignment payload changed while its detached authority "
                "was being sealed."
            )
        return (
            group,
            path,
            run_name,
            tuple(surfaces.context.keypoint_labels),
            surfaces,
            authority,
            int(surfaces.context.temporal_authority.record.source_total_frames),
        )

    refined_context = getattr(publication_source, "context", None)
    if refined_context is None:
        raise ValueError(
            "The selected subject-shape publication does not seal a supported "
            "assignment-keypoint authority. Publish or select an admitted "
            "assignment rebinding before planning eye-angle analysis."
        )
    nested = refined_context.assignment_keypoint_surfaces
    assignment_authority = refined_context.assignment_keypoint_authority
    if (
        nested is None
        or assignment_authority.record.get("status") != "used"
    ):
        raise ValueError(
            "The selected subject-shape publication does not seal canonical assignment "
            "keypoints; future-normal eye analysis must fail closed."
        )
    path = str(nested.context.run_path)
    if not path.startswith("keypoints_runs/") or path.count("/") != 1:
        raise ValueError("Subject-shape assignment names a noncanonical keypoint path.")
    run_name = path.split("/", 1)[1]
    if expected_keypoint_run is not None and expected_keypoint_run != run_name:
        raise ValueError(
            "--keypoint-run differs from the exact base keypoint run sealed by "
            "the selected subject-shape publication."
        )
    surfaces = load_persisted_keypoint_coordinate_surfaces(root, path)
    if (
        surfaces.context.run_path != path
        or surfaces.derivation.record_sha256 != nested.derivation.record_sha256
        or surfaces.context.row_identity.record_sha256
        != nested.context.row_identity.record_sha256
        or surfaces.keypoints_roi.descriptor.digest()
        != nested.keypoints_roi.descriptor.digest()
    ):
        raise ValueError(
            "Fresh canonical keypoint proof differs from the subject-shape assignment proof."
        )
    group = root.get(path)
    if group is None or "detection_success" not in group:
        raise ValueError("Canonical assignment keypoint run lacks detection_success.")
    success = group["detection_success"]
    expected_success = assignment_authority.record.get("success", {}).get("payload")
    expected_keypoints = assignment_authority.record.get("keypoints_roi", {}).get(
        "payload"
    )
    if (
        not isinstance(expected_success, Mapping)
        or not isinstance(expected_keypoints, Mapping)
        or array_values_sha256(success)
        != expected_success.get("array_values_sha256")
        or array_values_sha256(group["keypoints_roi"])
        != expected_keypoints.get("array_values_sha256")
    ):
        raise ValueError(
            "Canonical eye keypoint values differ from the subject-shape assignment authority."
        )
    alignment = _require_ordered_eye_row_alignment(
        publication.row_identity,
        surfaces.context.row_identity,
        publication.temporal_authority,
        surfaces.context.temporal_authority,
    )
    authority = _build_staged_canonical_keypoint_authority(
        eye_geometry=eye_geometry,
        surfaces=surfaces,
        assignment_authority=assignment_authority,
        alignment=alignment,
    )
    authority_arrays = authority["arrays"]
    if (
        authority_arrays["keypoints_roi"]["content_sha256"]
        != expected_keypoints.get("array_values_sha256")
        or authority_arrays["detection_success"]["content_sha256"]
        != expected_success.get("array_values_sha256")
        or authority_arrays["instance_key"]["content_sha256"]
        != alignment["shared_instance_key_content_sha256"]
        or authority_arrays["source_acquisition_frame_index"]["content_sha256"]
        != alignment["shared_frame_index_content_sha256"]
    ):
        raise ValueError(
            "Canonical eye keypoint payload changed while its detached authority "
            "was being sealed."
        )
    return (
        group,
        path,
        run_name,
        tuple(surfaces.context.keypoint_labels),
        surfaces,
        authority,
        int(surfaces.context.temporal_authority.record.source_total_frames),
    )


def _resolve_refined_keypoint_diagnostic(
    root: zarr.Group,
    *,
    run_name: str,
) -> tuple[zarr.Group, str, tuple[str, ...], Optional[zarr.Group], Optional[str]]:
    parent = root.get("refined_keypoints_runs")
    if parent is None or run_name not in parent:
        raise ValueError(f"Explicit refined-keypoint diagnostic run {run_name!r} is missing.")
    group = parent[run_name]
    if (
        group.attrs.get("palette_run_completion_status") != "complete"
        or group.attrs.get("stage_selector_eligible") is not False
        or group.attrs.get("coordinate_contract")
        != "palette.refined_keypoints.legacy_unverified_nonselector.v1"
        or group.attrs.get("legacy_unverified_diagnostic_output") is not True
        or group.attrs.get("publication_scope") != "historical_diagnostic_only"
    ):
        raise ValueError(
            "Refined keypoints may enter eye analysis only as an explicitly declared, "
            "permanently nonselector legacy diagnostic."
        )
    for name in (
        "keypoints_roi",
        "refined_success",
        "instance_key",
        "frame_indices",
    ):
        if name not in group:
            raise ValueError(
                f"Refined-keypoint diagnostic {run_name!r} lacks exact local {name!r}."
            )
    keypoint_count = int(group["keypoints_roi"].shape[1])
    labels = resolve_keypoint_labels_from_attrs(
        group.attrs,
        keypoint_count=keypoint_count,
    )
    if not labels:
        raise ValueError("Refined-keypoint diagnostic lacks exact keypoint labels.")
    source_name = resolve_source_keypoints_run(group.attrs)
    source_group = None
    source_path = None
    if isinstance(source_name, str) and source_name:
        source_group = root.get(f"keypoints_runs/{source_name}")
        source_path = f"keypoints_runs/{source_name}" if source_group is not None else None
    return group, f"refined_keypoints_runs/{run_name}", tuple(labels), source_group, source_path


_V6_SUPPLIED_AXIS_COORDINATE_SPACES = frozenset({"roi_pixels", "source_camera_image_px"})


def require_component_eye_assignment_evidence(
    evidence: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail closed unless the refined eye masks used the component method.

    The subject-shape body frame is built from refined eye-mask centroids, so a
    keypoint-distance eye split would put keypoint jitter back into the
    body-frame heading that eye_angle_analysis.v6 and later read.
    ``evidence`` is the digest-bound record from
    ``build_refined_eye_assignment_evidence``: built from the live refined run,
    or sealed in a version-3/4 staged subject-shape authority (which is
    recomputed from the live run at plan and apply time).

    Reads only ``eyes_union_assignment_method``,
    ``refined_subject_masks_run_ref`` (named in refusals),
    ``schema_version`` (selects the wording of refusals),
    ``scientific_identity_present`` and
    ``scientific_identity_eye_assignment_methods``.  It does not recompute or
    verify the record's digest or any other field.

    Raises ``ValueError`` when:

    * ``eyes_union_assignment_method`` is absent or None;
    * ``eyes_union_assignment_method`` is not
      ``EYE_ANGLE_V6_REQUIRED_EYE_ASSIGNMENT_METHOD``
      (``EYES_UNION_COMPONENT_ASSIGNMENT_METHOD``);
    * ``scientific_identity_present`` is True and
      ``scientific_identity_eye_assignment_methods`` is not a mapping, or its
      ``eye_left`` or ``eye_right`` entry is not the required method.

    Refusal messages begin ``"eye_angle_analysis.v6 refuses <run path>: "``.

    Returns a canonical-JSON round-tripped copy of ``dict(evidence)`` (values
    serialized as JSON, keys sorted); a value that cannot be serialized as
    finite JSON raises from the serializer.
    """

    run_path = str(evidence.get("refined_subject_masks_run_ref") or "").lstrip("/")
    method = evidence.get("eyes_union_assignment_method")
    published = (
        evidence.get("schema_version")
        == REFINED_EYE_ASSIGNMENT_EVIDENCE_PUBLISHED_RECEIPT_SCHEMA_VERSION
    )
    where = (
        "its published source-validation receipt (common scientific authority, "
        "eye_left/eye_right assignment_method)"
        if published
        else "eyes_union_assignment_summary.assignment_method"
    )
    if method is None:
        raise ValueError(
            f"eye_angle_analysis.v6 refuses {run_path}: it records no eyes_union "
            f"assignment method ({where})."
        )
    if method != EYE_ANGLE_V6_REQUIRED_EYE_ASSIGNMENT_METHOD:
        raise ValueError(
            f"eye_angle_analysis.v6 refuses {run_path}: its eye masks were assigned with "
            f"{method!r}, not {EYE_ANGLE_V6_REQUIRED_EYE_ASSIGNMENT_METHOD!r}; "
            "the subject-shape body frame would inherit keypoint-placed eye cuts."
            + (f" (method read from {where}.)" if published else "")
        )
    if evidence.get("scientific_identity_present") is True:
        identity_methods = evidence.get("scientific_identity_eye_assignment_methods")
        if not isinstance(identity_methods, Mapping) or any(
            identity_methods.get(component) != EYE_ANGLE_V6_REQUIRED_EYE_ASSIGNMENT_METHOD
            for component in ("eye_left", "eye_right")
        ):
            raise ValueError(
                f"eye_angle_analysis.v6 refuses {run_path}: its scientific identity "
                f"names eye assignment methods {identity_methods!r}."
            )
    return _canonical_json_copy(dict(evidence))


def _resolve_v6_body_frame_supplier(
    root: zarr.Group,
    eye_geometry: Any,
    *,
    row_count: int,
) -> dict[str, Any]:
    """Bind the subject-shape body frame that eye_angle_analysis.v6 reads."""

    if eye_geometry.stage_group != EYE_GEOMETRY_STAGE_SUBJECT_SHAPE:
        raise ValueError(
            "eye_angle_analysis.v6 requires subject-shape eye geometry; the resolved "
            f"source is {eye_geometry.stage_group!r}."
        )
    group = eye_geometry.group
    body_frame = group.get("body_frame")
    group_path = f"{eye_geometry.group_path}/body_frame"
    if not isinstance(body_frame, zarr.Group):
        raise ValueError(f"eye_angle_analysis.v6 requires {group_path}; it is absent.")
    attrs = dict(body_frame.attrs)
    if attrs.get("body_frame_schema_id") != BODY_FRAME_SCHEMA_ID:
        raise ValueError(
            f"{group_path} is not a {BODY_FRAME_SCHEMA_ID!r} body frame."
        )
    if attrs.get("body_frame_angle_convention") != BODY_FRAME_ANGLE_CONVENTION:
        raise ValueError(
            f"{group_path} does not declare the {BODY_FRAME_ANGLE_CONVENTION!r} "
            "angle convention used by eye angles."
        )
    coordinate_space = attrs.get("body_frame_coordinate_space")
    if coordinate_space not in _V6_SUPPLIED_AXIS_COORDINATE_SPACES:
        raise ValueError(
            f"{group_path} declares unsupported coordinate space {coordinate_space!r}; "
            "v6 needs y-down ROI or translation-only source-camera pixels."
        )
    authority = getattr(eye_geometry, "source_authority", None)
    if isinstance(authority, Mapping):
        # Canonical, candidate or staged sources carry a detached authority;
        # v6 requires the body-frame version and takes the validity array and
        # the eye-assignment evidence from it.
        if authority.get("schema_version") not in (
            EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_BODY_FRAME_AUTHORITY_SCHEMA_VERSION,
            EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_BODY_FRAME_CANDIDATE_AUTHORITY_SCHEMA_VERSION,
        ):
            raise ValueError(
                "eye_angle_analysis.v6 requires a body-frame staged subject-shape "
                f"authority; got version {authority.get('schema_version')!r}."
            )
        validity_name = str(authority["body_frame_validity_array"]).rsplit("/", 1)[-1]
        evidence = authority["refined_eye_assignment_evidence"]
    else:
        validity_name = "axis_valid" if "axis_valid" in body_frame else "valid"
        evidence = build_refined_eye_assignment_evidence(
            root, eye_geometry.source_refined_subject_run
        )
    expected = {
        "forward_axis_xy": ((row_count, 2), "f"),
        "left_axis_xy": ((row_count, 2), "f"),
        validity_name: ((row_count,), "b"),
    }
    for name, (shape, kind) in expected.items():
        node = body_frame.get(name)
        if (
            node is None
            or not hasattr(node, "shape")
            or tuple(int(value) for value in node.shape) != shape
            or np.dtype(node.dtype).kind != kind
        ):
            raise ValueError(
                f"eye_angle_analysis.v6 requires {group_path}/{name} with shape "
                f"{shape} and dtype kind {kind!r} aligned to the eye rows."
            )
    assignment = require_component_eye_assignment_evidence(evidence)
    return {
        "recipe": EYE_ANGLE_V6_BODY_FRAME_RECIPE,
        "estimator": EYE_ANGLE_V6_BODY_FRAME_ESTIMATOR,
        "body_frame_group_path": group_path,
        "forward_axis_path": f"{group_path}/forward_axis_xy",
        "left_axis_path": f"{group_path}/left_axis_xy",
        "axis_validity_path": f"{group_path}/{validity_name}",
        "source_body_frame_attrs": {
            key: _canonical_json_copy(attrs[key])
            for key in (
                "body_frame_schema_id",
                "body_frame_schema_version",
                "body_frame_estimator",
                "body_frame_coordinate_space",
                "body_frame_angle_convention",
                "forward_axis_definition",
                "left_axis_definition",
            )
            if key in attrs
        },
        "source_eye_assignment": assignment,
    }


def _subject_shape_row_identity_sha256(eye_geometry: Any) -> Optional[str]:
    """Row-identity contract digest the subject-shape side binds, if any."""

    authority = getattr(eye_geometry, "source_authority", None)
    if isinstance(authority, Mapping):
        publication = authority.get("canonical_publication")
        if isinstance(publication, Mapping):
            value = publication.get("row_identity_sha256")
            return str(value) if _is_sha256(value) else None
        return None
    publication = getattr(eye_geometry, "subject_shape_coordinate_publication", None)
    row_identity = getattr(publication, "row_identity", None)
    value = getattr(row_identity, "record_sha256", None)
    return str(value) if _is_sha256(value) else None


def subject_shape_refined_binding(group: Any) -> Optional[dict[str, Any]]:
    """Refined run path and run-manifest payload digest sealed by a
    bundle-sourced subject-shape run at derivation time (None otherwise).

    ``group`` is any object with a mapping-like ``attrs`` (the subject-shape
    run group).  Reads ``attrs[SUBJECT_SHAPE_SOURCE_BINDING_ATTR]`` and
    ``attrs[SUBJECT_SHAPE_SOURCE_BINDING_DIGEST_ATTR]``.

    Returns None when the binding attribute is absent or None (the run is not
    bundle-sourced).  Otherwise returns
    ``{"refined_run_path": ..., "refined_manifest_payload_digest": ...}``
    copied from the record's ``authorities`` mapping as stored; either value
    may be None, and the run path is not normalised (it may carry a leading
    ``/``).  Neither value is type-checked or compared with anything here.

    Raises ``ValueError`` when the record is not a mapping, when the digest
    attribute is not the canonical-JSON SHA-256 of the record, or when the
    record's ``authorities`` is not a mapping.
    """

    record = group.attrs.get(SUBJECT_SHAPE_SOURCE_BINDING_ATTR)
    if record is None:
        return None
    if (
        not isinstance(record, Mapping)
        or group.attrs.get(SUBJECT_SHAPE_SOURCE_BINDING_DIGEST_ATTR)
        != _canonical_json_sha256(record)
    ):
        raise ValueError(
            "Eye angles refuse the subject-shape run: its "
            f"{SUBJECT_SHAPE_SOURCE_BINDING_ATTR} record does not reproduce its digest."
        )
    authorities = record.get("authorities")
    if not isinstance(authorities, Mapping):
        raise ValueError(
            "Eye angles refuse the subject-shape run: its source binding names no "
            "refined-run authority."
        )
    return {
        "refined_run_path": authorities.get("refined_run_path"),
        "refined_manifest_payload_digest": authorities.get(
            "refined_manifest_payload_digest"
        ),
    }


def _admit_v7_ellipse_source(
    *,
    eye_geometry: Any,
    body_frame_supplier: Mapping[str, Any],
    ellipse_source: Any,
    row_count: int,
    allow_unverified_eye_geometry_pixels: bool = False,
    allow_custom_eye_geometry_pixel_provider: bool = False,
) -> dict[str, Any]:
    """Admit one eye-geometry run as the v7 ellipse source, or refuse.

    A run whose pixels were not verified (``pixels_unverified_candidate``) is
    refused unless ``allow_unverified_eye_geometry_pixels``; a run whose
    sealed pixel provider is not the verified pixel reader is refused unless
    ``allow_custom_eye_geometry_pixel_provider`` (independent opt-ins).  The
    observed status, provider and admission are recorded in the returned
    contract.

    The subject-shape side (body frame and row source) and the eye-geometry
    run must derive from the same refined subject-mask run and the same rows:
    equal refined run path, equal refined core run-manifest payload digest
    (compared with the digest the subject-shape side's refined eye-assignment
    evidence reads from that run's core run_manifest and, for a bundle-sourced
    subject shape, with the digest it sealed at derivation), equal
    row-identity contract digest and equal row count.  The recipe must be in
    the closed admitted set.  ``pixels_verified`` false is admitted and
    recorded (unverified candidates are allowed, labelled).
    """

    authority = getattr(ellipse_source, "source_authority", None)
    if not isinstance(authority, Mapping):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} requires a detached eye-geometry run authority."
        )
    run_ref = str(authority.get("source_eye_geometry_run_ref"))
    recipe = authority["recipe"]
    if recipe.get("recipe_id") not in EYE_ANGLE_V7_ADMITTED_EYE_GEOMETRY_RECIPE_IDS:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} does not admit eye-geometry recipe "
            f"{recipe.get('recipe_id')!r} ({run_ref}); admitted recipes: "
            f"{sorted(EYE_ANGLE_V7_ADMITTED_EYE_GEOMETRY_RECIPE_IDS)}."
        )

    # The numbers' description: exactly the eye-geometry descriptor (moment
    # equivalent, not fitted), and the fields that make it one numeric layout
    # with subject shape's ellipse arrays, which the v6 kernel reads.
    descriptor = authority.get("ellipse_descriptor")
    if descriptor == EYE_GEOMETRY_PRE_RELEASE_ELLIPSE_DESCRIPTOR:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {run_ref}: "
            f"{EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_MESSAGE}."
        )
    if descriptor != EYE_GEOMETRY_ELLIPSE_DESCRIPTOR or any(
        descriptor.get(key) != value
        for key, value in EYE_GEOMETRY_SUBJECT_SHAPE_SHARED_ELLIPSE_LAYOUT.items()
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {run_ref}: its ellipse descriptor "
            "is not the eye-geometry moment-equivalent descriptor sharing subject "
            "shape's ellipse layout "
            f"({sorted(EYE_GEOMETRY_SUBJECT_SHAPE_SHARED_ELLIPSE_LAYOUT)})."
        )

    # Verified pixels are required unless the explicit opt-in is given.
    if type(allow_unverified_eye_geometry_pixels) is not bool:
        raise ValueError("allow_unverified_eye_geometry_pixels must be an exact bool.")
    if type(authority.get("pixels_verified")) is not bool:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {run_ref}: its authority records "
            "no pixels_verified flag."
        )
    if not authority["pixels_verified"] and not allow_unverified_eye_geometry_pixels:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {run_ref}: it is a "
            f"{authority.get('candidate_status')!r} eye-geometry run (its crop pixels "
            "were not verified against the digest mask inference recorded). Re-make it "
            "from verified pixels, or pass "
            f"{EYE_ANGLE_V7_ALLOW_UNVERIFIED_PIXELS_FLAG} (recorded in the run's "
            "ellipse_source and algorithm contracts)."
        )

    # The standard (verified-reader) provider is required unless the explicit
    # opt-in is given; independent of the pixel-verification opt-in.
    if type(allow_custom_eye_geometry_pixel_provider) is not bool:
        raise ValueError("allow_custom_eye_geometry_pixel_provider must be an exact bool.")
    sealed_provider = authority.get("pixel_provider")
    if not isinstance(sealed_provider, Mapping):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {run_ref}: "
            f"{EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_MESSAGE}."
        )
    try:
        pixel_provider = build_pixel_provider_record(
            sealed_provider.get("kind"), sealed_provider.get("factory")
        )
    except ValueError as exc:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {run_ref}: its pixel provider "
            f"record is invalid: {exc}"
        ) from exc
    if (
        pixel_provider["kind"] != PIXEL_PROVIDER_KIND_VERIFIED_READER
        and not allow_custom_eye_geometry_pixel_provider
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {run_ref}: its pixels came from a "
            f"custom pixel provider ({pixel_provider['factory']!r}), not the verified "
            "pixel reader; the digest check covers such a provider's pixels but not "
            "its in-frame map. Re-make it with the verified pixel reader, or pass "
            f"{EYE_ANGLE_V7_ALLOW_CUSTOM_PIXEL_PROVIDER_FLAG} (recorded in the run's "
            "ellipse_source and algorithm contracts)."
        )

    # Same rows: count and row-identity contract digest.
    geometry_rows = int(authority.get("row_count", -1))
    if (
        geometry_rows != int(row_count)
        or int(ellipse_source.ellipse_params.shape[0]) != int(row_count)
        or int(ellipse_source.ellipse_success.shape[0]) != int(row_count)
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {run_ref}: it has {geometry_rows} "
            f"rows but the subject-shape run {eye_geometry.group_path} has {row_count}."
        )
    subject_row_identity = _subject_shape_row_identity_sha256(eye_geometry)
    geometry_row_identity = authority["row_identity"].get("record_sha256")
    if subject_row_identity is None:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {eye_geometry.group_path}: it binds "
            "no row-identity contract digest to compare with the eye-geometry run."
        )
    if subject_row_identity != geometry_row_identity:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {run_ref}: its row-identity digest "
            f"{geometry_row_identity} differs from the subject-shape run's "
            f"{subject_row_identity} ({eye_geometry.group_path}); they do not "
            "describe the same rows."
        )

    # Same refined subject-mask run, compared like with like.
    refined = authority["refined_source"]
    geometry_refined_path = str(refined.get("run_path"))
    geometry_refined_digest = refined.get("run_manifest_payload_digest")
    subject_refined_name = getattr(eye_geometry, "source_refined_subject_run", None)
    subject_refined_path = (
        f"{EYE_GEOMETRY_STAGE_REFINED_SUBJECT}/{subject_refined_name}"
        if subject_refined_name
        else None
    )
    evidence = body_frame_supplier.get("source_eye_assignment")
    evidence = evidence if isinstance(evidence, Mapping) else {}
    evidence_path = str(evidence.get("refined_subject_masks_run_ref") or "").lstrip("/")
    evidence_digest = evidence.get("run_manifest_payload_digest")
    bundle_binding = subject_shape_refined_binding(eye_geometry.group)
    mismatches: list[str] = []
    if geometry_refined_path != subject_refined_path or evidence_path != subject_refined_path:
        mismatches.append(
            f"refined run {geometry_refined_path!r} (eye geometry) vs "
            f"{subject_refined_path!r} (subject shape)"
        )
    if (
        evidence.get("schema_version")
        != REFINED_EYE_ASSIGNMENT_EVIDENCE_PUBLISHED_RECEIPT_SCHEMA_VERSION
        or not _is_sha256(evidence_digest)
    ):
        mismatches.append(
            "the subject-shape side's refined eye-assignment evidence records no "
            "refined core run-manifest payload digest"
        )
    elif evidence_digest != geometry_refined_digest:
        mismatches.append(
            f"refined run-manifest payload digest {geometry_refined_digest} (eye "
            f"geometry) vs {evidence_digest} (subject-shape refined evidence)"
        )
    if bundle_binding is not None and (
        str(bundle_binding["refined_run_path"]).lstrip("/") != geometry_refined_path
        or bundle_binding["refined_manifest_payload_digest"] != geometry_refined_digest
    ):
        mismatches.append(
            "refined run or run-manifest payload digest sealed by the bundle-sourced "
            f"subject-shape run ({bundle_binding}) differs from the eye-geometry run's"
        )
    if mismatches:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {run_ref}: it and the subject-shape "
            f"run {eye_geometry.group_path} do not derive from the same refined mask "
            "run: " + "; ".join(mismatches) + "."
        )

    # The producing commit and its dirty flag, as sealed by the run manifest
    # and carried in the authority.  Recorded here; a dirty producer is
    # refused at the admission entry points (require_clean_eye_geometry_producer)
    # unless an explicit, recorded override is given.
    execution = authority["source_contract_attrs"].get("eye_geometry_execution")
    if (
        not isinstance(execution, Mapping)
        or not isinstance(execution.get("producing_commit"), str)
        or type(execution.get("producing_commit_dirty")) is not bool
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses {run_ref}: its authority carries no "
            "producing commit and dirty flag."
        )
    producer = {
        "producing_commit": str(execution["producing_commit"]),
        "producing_commit_dirty": bool(execution["producing_commit_dirty"]),
        "fisheye_version": execution.get("fisheye_version"),
    }

    components: list[Dict[str, object]] = []
    for component in ("eye_left", "eye_right"):
        group_path = f"{ellipse_source.group_path}/components/{component}"
        # Sealed in the eye-geometry authority (component_attrs); the live or
        # staged group attrs were checked against it when it was resolved.
        attrs = dict(authority["component_attrs"][component])
        components.append(
            {
                "component": component,
                "group_path": group_path,
                "ellipse_params_path": f"{group_path}/ellipse_params",
                "ellipse_success_path": f"{group_path}/ellipse_success",
                "ellipse_source_contract": {
                    key: _canonical_json_copy(attrs[key])
                    for key in _V7_COMPONENT_ELLIPSE_SOURCE_CONTRACT_KEYS
                    if key in attrs
                },
            }
        )
    return _canonical_json_copy(
        {
            "schema_id": EYE_ANGLE_V7_ELLIPSE_SOURCE_SCHEMA_ID,
            "schema_version": EYE_ANGLE_V7_ELLIPSE_SOURCE_SCHEMA_VERSION,
            "stage_group": EYE_GEOMETRY_STAGE_EYE_GEOMETRY_RUN,
            "run_name": ellipse_source.run_name,
            "path": ellipse_source.group_path,
            "recipe_id": recipe["recipe_id"],
            "recipe_sha256": recipe["recipe_sha256"],
            "pixels_verified": bool(authority["pixels_verified"]),
            "candidate_status": authority["candidate_status"],
            "pixel_provider": pixel_provider,
            "selector_eligible": False,
            "producer": producer,
            "ellipse_descriptor": authority["ellipse_descriptor"],
            "ellipse_axis_definition": (
                "moment-equivalent ellipse, not fitted: centre = weighted centroid; "
                "axis length = 4 * sqrt(eigenvalue) of the darkness-weighted position "
                "covariance inside the refined eye mask (a spread of the weighted "
                "pixels, not the eye's extent); angle = principal axis"
            ),
            "subject_shape_shared_layout_fields": sorted(
                EYE_GEOMETRY_SUBJECT_SHAPE_SHARED_ELLIPSE_LAYOUT
            ),
            "circularity_gate": {
                "threshold": float(ELLIPSE_CIRCULARITY_THRESHOLD),
                "reject_condition": "minor / major > threshold",
                "status": "unchanged_from_v6_not_retuned_for_weighted_axes",
            },
            "source_authority": authority,
            "admission": {
                "admitted_recipe_ids": sorted(EYE_ANGLE_V7_ADMITTED_EYE_GEOMETRY_RECIPE_IDS),
                "subject_shape_run_path": eye_geometry.group_path,
                "refined_run_path": geometry_refined_path,
                "refined_run_manifest_payload_digest": geometry_refined_digest,
                "refined_digest_compared_with": [
                    "subject_shape.refined_eye_assignment_evidence.run_manifest_payload_digest",
                    *(
                        ["subject_shape.subject_shape_source_binding.authorities"]
                        if bundle_binding is not None
                        else []
                    ),
                ],
                "row_identity_sha256": geometry_row_identity,
                "row_count": int(row_count),
                "pixels_verified_required": not allow_unverified_eye_geometry_pixels,
                "allow_unverified_eye_geometry_pixels": allow_unverified_eye_geometry_pixels,
                "pixel_provider_standard_required": not allow_custom_eye_geometry_pixel_provider,
                "allow_custom_eye_geometry_pixel_provider": (
                    allow_custom_eye_geometry_pixel_provider
                ),
            },
            "components": components,
        }
    )


def _admit_eye_angle_mask_quality(
    root: zarr.Group,
    *,
    method_version: str,
    eye_geometry: Any,
    body_frame_supplier: Mapping[str, Any],
    row_count: int,
    instance_key_node: Any,
    instance_key_path: str,
    frame_indices_node: Any,
    frame_indices_path: str,
    mask_quality_run: str,
    staged_record: Optional[Mapping[str, Any]],
    quality_store: Any = None,
    validated_record: Optional[Mapping[str, Any]] = None,
    ellipse_source_contract: Optional[Mapping[str, Any]] = None,
) -> tuple[Any, dict[str, Any]]:
    """Admit one named quality run's eye verdicts for the gate, or refuse.

    Live (no ``staged_record``): the run is admitted with the existing
    publication validator (``build_subject_mask_quality_eye_verdict_record``),
    its recipe must be in ``EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES``,
    the refined member it binds must be the refined run this eye-angle run's
    subject-shape side sealed (same path and the same core run-manifest
    payload digest, compared with the refined eye-assignment evidence and,
    for a bundle-sourced subject shape, with its sealed source binding), and
    its rows must be the eye-angle rows (count, instance_key,
    source_acquisition_frame_index, source_mask_row_ids == arange).
    Staged (``staged_record`` from a sealed receipt): the record is re-opened
    without archive validation; the staged verdict payload is bound by the
    receipt's chunk digests and the receipt seals this same record.
    ``validated_record`` (a direct-writer dask worker): the driver admitted
    the run live and hands over its record plus each chunk's verdict digest;
    the worker re-opens the run from the same store without re-validating it
    and refuses a chunk whose verdicts differ from the driver's digest.
    """

    if method_version not in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS:
        raise ValueError(
            f"The eye-mask quality gate applies only to {EYE_ANGLE_METHOD_VERSION_V6} "
            f"and {EYE_ANGLE_METHOD_VERSION_V7}; {method_version} is refused."
        )
    name = exact_subject_mask_quality_run_name(mask_quality_run)
    if staged_record is not None and quality_store is not None:
        raise ValueError(
            "A staged (receipt-bound) eye-mask quality gate reads its quality run "
            "from the staged archive; a separate quality store is not supported there."
        )
    if staged_record is not None and validated_record is not None:
        raise ValueError("A staged and a driver-validated quality record are exclusive.")
    sealed = staged_record if staged_record is not None else validated_record
    verdicts = resolve_subject_mask_quality_eye_verdicts(
        root,
        name,
        sealed_record=sealed,
        validate_live=sealed is None,
        quality_store=quality_store,
    )
    record = verdicts.record
    run_path = record["run_path"]
    recipe = (record["profile_id"], record["profile_version"], record["policy_digest"])
    if recipe not in EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES:
        same_recipe = sorted(
            entry
            for entry in EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES
            if entry[:2] == recipe[:2]
        )
        if same_recipe:
            raise ValueError(
                f"The eye-mask quality gate refuses {run_path}: recipe {recipe[0]!r} "
                f"version {recipe[1]} was run with policy digest {recipe[2]}, but the "
                f"gate admits only policy digest {same_recipe[0][2]} (the reviewed "
                "default thresholds)."
            )
        admitted = sorted(entry[:2] for entry in EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES)
        raise ValueError(
            f"The eye-mask quality gate does not admit {run_path}: its recipe "
            f"{recipe[0]!r} version {recipe[1]} is not in the admitted list "
            f"{admitted!r}"
            + (
                " (the default recipe cannot tell a fused eye pair from two eyes)."
                if recipe[0] == "subject_v1_lr_observation_local"
                else "."
            )
        )
    if int(record["row_count"]) != int(row_count):
        raise ValueError(
            f"The eye-mask quality gate refuses {run_path}: it has "
            f"{record['row_count']} rows but the eye-angle rows number {row_count}."
        )

    # The refined member: compared only with digests SEALED when this run's
    # sources were made, never with a value re-derived from the live
    # recording (the refined eye-assignment evidence reads the live manifest).
    subject_refined_name = getattr(eye_geometry, "source_refined_subject_run", None)
    subject_refined_path = (
        f"{EYE_GEOMETRY_STAGE_REFINED_SUBJECT}/{subject_refined_name}"
        if subject_refined_name
        else None
    )
    quality_refined_path = str(record["refined_source"]["run_path"])
    quality_refined_digest = record["refined_source"]["manifest_payload_digest"]
    bundle_binding = subject_shape_refined_binding(eye_geometry.group)
    if bundle_binding is None:
        raise ValueError(
            f"The eye-mask quality gate refuses {run_path}: the subject-shape run "
            f"{eye_geometry.group_path} seals no refined member (it carries no "
            f"{SUBJECT_SHAPE_SOURCE_BINDING_ATTR}), so the quality run's refined "
            "binding cannot be compared with a digest sealed when the eye-angle "
            "sources were made. The gate needs a bundle-sourced subject-shape run."
        )
    sealed_comparisons = [
        (
            EYE_ANGLE_MASK_QUALITY_SEALED_BY_SUBJECT_SHAPE,
            str(bundle_binding["refined_run_path"]).lstrip("/"),
            bundle_binding["refined_manifest_payload_digest"],
        )
    ]
    if method_version == EYE_ANGLE_METHOD_VERSION_V7:
        authority = (
            ellipse_source_contract.get("source_authority")
            if isinstance(ellipse_source_contract, Mapping)
            else None
        )
        geometry_refined = (
            authority.get("refined_source") if isinstance(authority, Mapping) else None
        )
        if not isinstance(geometry_refined, Mapping):
            raise ValueError(
                f"The eye-mask quality gate refuses {run_path}: the v7 eye-geometry "
                "authority seals no refined member."
            )
        sealed_comparisons.append(
            (
                EYE_ANGLE_MASK_QUALITY_SEALED_BY_EYE_GEOMETRY,
                str(geometry_refined.get("run_path")).lstrip("/"),
                geometry_refined.get("run_manifest_payload_digest"),
            )
        )
    mismatches = [
        f"{label}: refined run {path!r} digest {digest} vs the quality run's "
        f"{quality_refined_path!r} digest {quality_refined_digest}"
        for label, path, digest in sealed_comparisons
        if path != quality_refined_path or digest != quality_refined_digest
    ]
    if quality_refined_path != subject_refined_path:
        mismatches.append(
            f"refined run {quality_refined_path!r} (quality run) vs "
            f"{subject_refined_path!r} (subject shape)"
        )
    if mismatches:
        raise ValueError(
            f"The eye-mask quality gate refuses {run_path}: it and this run's sealed "
            "sources do not bind the same refined mask run: "
            + "; ".join(mismatches)
            + "."
        )
    if staged_record is None and validated_record is None:
        verdicts.require_row_identity(
            instance_key=instance_key_node,
            source_acquisition_frame_index=frame_indices_node,
        )
    contract = _canonical_json_copy(
        {
            "schema_id": EYE_ANGLE_MASK_QUALITY_SOURCE_SCHEMA_ID,
            "schema_version": EYE_ANGLE_MASK_QUALITY_SOURCE_SCHEMA_VERSION,
            "quality_run": dict(record),
            "verdict_array": SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY,
            "verdict_components": list(SUBJECT_MASK_QUALITY_EYE_VERDICT_COMPONENTS),
            "observation_verdict_used": False,
            "admitted_recipe": list(recipe),
            "refined_binding": {
                "refined_run_path": quality_refined_path,
                "refined_manifest_payload_digest": quality_refined_digest,
                "subject_shape_run_path": eye_geometry.group_path,
                "compared_with": [
                    {
                        "sealed_by": label,
                        "refined_run_path": path,
                        "refined_manifest_payload_digest": digest,
                    }
                    for label, path, digest in sealed_comparisons
                ],
            },
            "row_identity_check": {
                "row_count": int(row_count),
                "rule": EYE_ANGLE_MASK_QUALITY_ROW_IDENTITY_RULE,
                "compared_with_arrays": [str(instance_key_path), str(frame_indices_path)],
            },
        }
    )
    return verdicts, contract


def require_clean_eye_geometry_producer(
    ellipse_source_contract: Any,
    *,
    allow_dirty_eye_geometry_producer: bool = False,
) -> None:
    """Refuse a v7 ellipse source produced from a dirty tree, unless overridden.

    The admitted ``ellipse_source`` block records the eye-geometry run's
    producing commit and dirty flag.  A run produced from uncommitted code is
    refused by default; ``allow_dirty_eye_geometry_producer`` (tests and
    development only) admits it, and the caller records that override.
    """

    if type(allow_dirty_eye_geometry_producer) is not bool:
        raise ValueError("allow_dirty_eye_geometry_producer must be an exact bool.")
    producer = (
        ellipse_source_contract.get("producer")
        if isinstance(ellipse_source_contract, Mapping)
        else None
    )
    if not isinstance(producer, Mapping) or type(producer.get("producing_commit_dirty")) is not bool:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse source records no producing commit "
            "dirty flag."
        )
    if producer["producing_commit_dirty"] and not allow_dirty_eye_geometry_producer:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses eye-geometry run "
            f"{ellipse_source_contract.get('run_name')!r}: it was produced from a dirty "
            f"tree at commit {producer.get('producing_commit')!r}. Re-run the producer "
            "from a clean commit, or pass --allow-dirty-eye-geometry-producer "
            "(tests and development only; recorded in the plan)."
        )


def require_eye_geometry_pixels_admission(
    ellipse_source_contract: Any,
    *,
    allow_unverified_eye_geometry_pixels: bool = False,
    allow_custom_eye_geometry_pixel_provider: bool = False,
) -> None:
    """Require a sealed v7 ellipse source to record exactly this pixel admission.

    The contract records the observed ``pixels_verified`` and pixel provider
    and the admission (``pixels_verified_required`` /
    ``allow_unverified_eye_geometry_pixels``, ``pixel_provider_standard_required``
    / ``allow_custom_eye_geometry_pixel_provider``) it was admitted under.  A
    caller replaying it (plan reuse) must name the same opt-ins, and an
    unverified or custom-provider run is never accepted without its opt-in.
    """

    if type(allow_unverified_eye_geometry_pixels) is not bool:
        raise ValueError("allow_unverified_eye_geometry_pixels must be an exact bool.")
    if type(allow_custom_eye_geometry_pixel_provider) is not bool:
        raise ValueError("allow_custom_eye_geometry_pixel_provider must be an exact bool.")
    record = _v7_eye_geometry_pixels_record(ellipse_source_contract)
    if record["allow_custom_eye_geometry_pixel_provider"] != allow_custom_eye_geometry_pixel_provider:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse source was admitted "
            + (
                f"with {EYE_ANGLE_V7_ALLOW_CUSTOM_PIXEL_PROVIDER_FLAG}"
                if record["allow_custom_eye_geometry_pixel_provider"]
                else f"without {EYE_ANGLE_V7_ALLOW_CUSTOM_PIXEL_PROVIDER_FLAG}"
            )
            + "; the request differs."
        )
    if (
        record["pixel_provider"]["kind"] != PIXEL_PROVIDER_KIND_VERIFIED_READER
        and not allow_custom_eye_geometry_pixel_provider
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses a custom-pixel-provider eye-geometry "
            f"run without {EYE_ANGLE_V7_ALLOW_CUSTOM_PIXEL_PROVIDER_FLAG}."
        )
    if record["allow_unverified_eye_geometry_pixels"] != allow_unverified_eye_geometry_pixels:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} ellipse source was admitted "
            + (
                f"with {EYE_ANGLE_V7_ALLOW_UNVERIFIED_PIXELS_FLAG}"
                if record["allow_unverified_eye_geometry_pixels"]
                else f"without {EYE_ANGLE_V7_ALLOW_UNVERIFIED_PIXELS_FLAG}"
            )
            + "; the request differs."
        )
    if not record["pixels_verified"] and not allow_unverified_eye_geometry_pixels:
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V7} refuses an unverified-pixel eye-geometry "
            f"run without {EYE_ANGLE_V7_ALLOW_UNVERIFIED_PIXELS_FLAG}."
        )


def _resolve_eye_angle_inputs(
    root: zarr.Group,
    *,
    subject_shape_run: Optional[str],
    refined_subject_run: Optional[str],
    keypoint_run: Optional[str],
    diagnostic_refined_keypoint_run: Optional[str] = None,
    _staged_subject_shape_authority: Optional[Mapping[str, Any]] = None,
    _staged_keypoint_authority: Optional[Mapping[str, Any]] = None,
    _completed_ineligible_subject_shape_candidate: Optional[
        Mapping[str, Any]
    ] = None,
    _verify_staged_payload: bool = True,
    method_version: str = EYE_ANGLE_METHOD_VERSION_V5,
    eye_geometry_run: Optional[str] = None,
    _staged_eye_geometry_run_authority: Optional[Mapping[str, Any]] = None,
    allow_unverified_eye_geometry_pixels: bool = False,
    mask_quality_run: Optional[str] = None,
    _staged_mask_quality_record: Optional[Mapping[str, Any]] = None,
    mask_quality_store: Optional[Any] = None,
    _validated_mask_quality_record: Optional[Mapping[str, Any]] = None,
    allow_custom_eye_geometry_pixel_provider: bool = False,
) -> EyeAngleInputContext:
    method_version = _require_eye_angle_method_version(method_version)
    if type(allow_unverified_eye_geometry_pixels) is not bool:
        raise ValueError("allow_unverified_eye_geometry_pixels must be an exact bool.")
    if allow_unverified_eye_geometry_pixels and method_version != EYE_ANGLE_METHOD_VERSION_V7:
        raise ValueError(
            f"{EYE_ANGLE_V7_ALLOW_UNVERIFIED_PIXELS_FLAG} applies only to "
            f"{EYE_ANGLE_METHOD_VERSION_V7}."
        )
    if mask_quality_run is None:
        if mask_quality_store is not None:
            raise ValueError(EYE_ANGLE_MASK_QUALITY_STORE_WITHOUT_RUN_MESSAGE)
        if _staged_mask_quality_record is not None:
            raise ValueError(
                "A staged eye-mask quality record needs its named quality run."
            )
    elif method_version not in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS:
        raise ValueError(
            f"The eye-mask quality gate (--mask-quality-run) applies only to "
            f"{EYE_ANGLE_METHOD_VERSION_V6} and {EYE_ANGLE_METHOD_VERSION_V7}; "
            f"{method_version} is refused."
        )
    elif (_staged_mask_quality_record is None) != (
        _staged_subject_shape_authority is None
    ):
        raise ValueError(
            "Staged eye-angle resolution of a gated run needs both the staged "
            "subject-shape authority and the sealed eye-mask quality record."
        )
    if type(allow_custom_eye_geometry_pixel_provider) is not bool:
        raise ValueError("allow_custom_eye_geometry_pixel_provider must be an exact bool.")
    if allow_custom_eye_geometry_pixel_provider and method_version != EYE_ANGLE_METHOD_VERSION_V7:
        raise ValueError(
            f"{EYE_ANGLE_V7_ALLOW_CUSTOM_PIXEL_PROVIDER_FLAG} applies only to "
            f"{EYE_ANGLE_METHOD_VERSION_V7}."
        )
    if method_version == EYE_ANGLE_METHOD_VERSION_V7:
        if eye_geometry_run is None:
            raise ValueError(
                f"{EYE_ANGLE_METHOD_VERSION_V7} requires an explicit eye-geometry run "
                "(--eye-geometry-run analysis/eye_geometry_runs/<run>)."
            )
        if (_staged_subject_shape_authority is None) != (
            _staged_eye_geometry_run_authority is None
        ):
            raise ValueError(
                f"Staged {EYE_ANGLE_METHOD_VERSION_V7} resolution needs both the staged "
                "subject-shape and the staged eye-geometry run authorities."
            )
    elif eye_geometry_run is not None or _staged_eye_geometry_run_authority is not None:
        raise ValueError(
            f"An eye-geometry run applies only to {EYE_ANGLE_METHOD_VERSION_V7}; "
            f"{method_version} reads subject-shape ellipses."
        )
    if method_version != EYE_ANGLE_METHOD_VERSION_V5 and (
        diagnostic_refined_keypoint_run is not None
    ):
        raise ValueError(
            f"{method_version} cannot use refined-keypoint diagnostics."
        )
    expected_keypoint_run = _exact_child_run_name(
        keypoint_run,
        label="Canonical base keypoint run",
    )
    diagnostic_run = _exact_child_run_name(
        diagnostic_refined_keypoint_run,
        label="Diagnostic refined-keypoint run",
    )
    if expected_keypoint_run is not None and diagnostic_run is not None:
        raise ValueError(
            "Canonical --keypoint-run and --diagnostic-refined-keypoint-run are mutually exclusive."
        )
    if diagnostic_run is not None and (
        _staged_subject_shape_authority is not None
        or _staged_keypoint_authority is not None
        or _completed_ineligible_subject_shape_candidate is not None
    ):
        raise ValueError(
            "Staged/materialized eye analysis cannot use refined diagnostics."
        )
    eye_geometry = resolve_eye_geometry_source(
        root,
        subject_shape_run=subject_shape_run,
        refined_subject_run=refined_subject_run,
        prefer_subject_shape=True,
        prefer_subject=True,
        _staged_subject_shape_authority=_staged_subject_shape_authority,
        _completed_ineligible_subject_shape_candidate=(
            _completed_ineligible_subject_shape_candidate
        ),
        _verify_staged_payload=_verify_staged_payload,
        _include_body_frame_authority=(
            method_version in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS
        ),
    )
    if diagnostic_run is None:
        (
            kp_group,
            kp_group_path,
            keypoint_run_name,
            keypoint_labels,
            canonical_surfaces,
            canonical_authority,
            source_total_frames,
        ) = _resolve_canonical_eye_keypoints(
            root,
            eye_geometry=eye_geometry,
            expected_keypoint_run=expected_keypoint_run,
            staged_keypoint_authority=_staged_keypoint_authority,
            staged_subject_shape_authority=_staged_subject_shape_authority,
            verify_staged_payload=_verify_staged_payload,
        )
        source_kp_group = None
        source_kp_run_name = None
        source_kp_group_path = None
        detection_success_key = (
            "detection_success"
            if "detection_success" in kp_group
            else "pose_success"
        )
        frame_indices_key = "source_acquisition_frame_index"
        instance_key_source: Optional[zarr.Group] = kp_group
        instance_key_key: Optional[str] = "instance_key"
        instance_key_path: Optional[str] = f"{kp_group_path}/instance_key"
        keypoint_source_mode = EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
    else:
        (
            kp_group,
            kp_group_path,
            keypoint_labels,
            source_kp_group,
            source_kp_group_path,
        ) = _resolve_refined_keypoint_diagnostic(root, run_name=diagnostic_run)
        keypoint_run_name = diagnostic_run
        source_kp_run_name = resolve_source_keypoints_run(kp_group.attrs)
        detection_success_key = "refined_success"
        frame_indices_key = "frame_indices"
        instance_key_source = kp_group if "instance_key" in kp_group else None
        instance_key_key = "instance_key" if instance_key_source is not None else None
        instance_key_path = (
            f"{kp_group_path}/instance_key" if instance_key_source is not None else None
        )
        canonical_surfaces = None
        canonical_authority = None
        source_total_frames = None
        keypoint_source_mode = EYE_ANGLE_KEYPOINT_SOURCE_REFINED_DIAGNOSTIC

    detection_success_source = kp_group
    detection_success_path = f"{kp_group_path}/{detection_success_key}"
    frame_indices_source = kp_group
    frame_indices_path = f"{kp_group_path}/{frame_indices_key}"

    total_detections = eye_geometry.ellipse_params.shape[0]
    if kp_group["keypoints_roi"].shape[0] != total_detections:
        raise ValueError("Mismatch between eye geometry source and keypoint detections.")
    row_count = int(total_detections)
    if (
        tuple(int(value) for value in kp_group[detection_success_key].shape)
        != (row_count,)
        or np.dtype(kp_group[detection_success_key].dtype) != np.dtype(bool)
        or tuple(int(value) for value in kp_group[frame_indices_key].shape)
        != (row_count,)
    ):
        raise ValueError("Eye keypoint success or acquisition-frame axis is not row aligned.")
    if (
        instance_key_source is None
        or tuple(int(value) for value in instance_key_source["instance_key"].shape)
        != (row_count,)
        or np.dtype(instance_key_source["instance_key"].dtype) != np.dtype("<u8")
    ):
        raise ValueError("Eye keypoint inputs require exact uint64 instance_key rows.")

    body_frame_supplier = (
        _resolve_v6_body_frame_supplier(root, eye_geometry, row_count=row_count)
        if method_version in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS
        else None
    )
    ellipse_source = None
    ellipse_source_contract = None
    if method_version == EYE_ANGLE_METHOD_VERSION_V7:
        if eye_geometry.stage_group != EYE_GEOMETRY_STAGE_SUBJECT_SHAPE:
            raise ValueError(
                f"{EYE_ANGLE_METHOD_VERSION_V7} requires a subject-shape body frame and "
                f"row source; the resolved source is {eye_geometry.stage_group!r}."
            )
        ellipse_source = resolve_eye_geometry_run_ellipse_source(
            root,
            eye_geometry_run=eye_geometry_run,
            _staged_eye_geometry_run_authority=_staged_eye_geometry_run_authority,
            _verify_staged_payload=(
                _verify_staged_payload
                if _staged_eye_geometry_run_authority is not None
                else True
            ),
        )
        assert body_frame_supplier is not None
        ellipse_source_contract = _admit_v7_ellipse_source(
            eye_geometry=eye_geometry,
            body_frame_supplier=body_frame_supplier,
            ellipse_source=ellipse_source,
            row_count=row_count,
            allow_unverified_eye_geometry_pixels=allow_unverified_eye_geometry_pixels,
            allow_custom_eye_geometry_pixel_provider=allow_custom_eye_geometry_pixel_provider,
        )
    mask_quality = None
    mask_quality_contract = None
    if mask_quality_run is not None:
        assert body_frame_supplier is not None and instance_key_source is not None
        mask_quality, mask_quality_contract = _admit_eye_angle_mask_quality(
            root,
            method_version=method_version,
            eye_geometry=eye_geometry,
            body_frame_supplier=body_frame_supplier,
            row_count=row_count,
            instance_key_node=instance_key_source["instance_key"],
            instance_key_path=str(instance_key_path),
            frame_indices_node=kp_group[frame_indices_key],
            frame_indices_path=frame_indices_path,
            mask_quality_run=mask_quality_run,
            staged_record=_staged_mask_quality_record,
            quality_store=mask_quality_store,
            validated_record=_validated_mask_quality_record,
            ellipse_source_contract=ellipse_source_contract,
        )
    return EyeAngleInputContext(
        eye_geometry=eye_geometry,
        kp_group=kp_group,
        kp_group_path=kp_group_path,
        source_kp_group=source_kp_group,
        source_kp_run_name=source_kp_run_name,
        source_kp_group_path=source_kp_group_path,
        detection_success_source=detection_success_source,
        detection_success_key=detection_success_key,
        detection_success_path=detection_success_path,
        frame_indices_source=frame_indices_source,
        frame_indices_key=frame_indices_key,
        frame_indices_path=frame_indices_path,
        instance_key_source=instance_key_source,
        instance_key_key=instance_key_key,
        instance_key_path=instance_key_path,
        keypoint_run_name=keypoint_run_name,
        keypoint_indices=_resolve_head_keypoint_indices(
            kp_group,
            labels=keypoint_labels,
        ),
        keypoint_labels=tuple(keypoint_labels),
        keypoint_source_mode=keypoint_source_mode,
        source_total_frames=source_total_frames,
        canonical_keypoint_surfaces=canonical_surfaces,
        canonical_keypoint_authority=canonical_authority,
        method_version=method_version,
        body_frame_supplier=body_frame_supplier,
        ellipse_source=ellipse_source,
        ellipse_source_contract=ellipse_source_contract,
        mask_quality=mask_quality,
        mask_quality_contract=mask_quality_contract,
    )


def _resolved_eye_angle_input_identity(
    context: EyeAngleInputContext,
) -> Dict[str, object]:
    """Capture exact run/path selection plus its stable scientific contract."""

    geometry = context.eye_geometry
    return _canonical_json_copy(
        {
            "eye_geometry_stage": geometry.stage_group,
            "eye_geometry_run": geometry.run_name,
            "eye_geometry_path": geometry.group_path,
            "source_authority_mode": getattr(
                geometry,
                "source_authority_mode",
                "canonical_publication",
            )
            or "canonical_publication",
            "keypoint_source_mode": context.keypoint_source_mode,
            "keypoints_run": context.keypoint_run_name,
            "keypoints_path": context.kp_group_path,
            "diagnostic_base_keypoints_run": context.source_kp_run_name,
            "diagnostic_base_keypoints_path": context.source_kp_group_path,
            "detection_success_path": context.detection_success_path,
            "instance_key_path": context.instance_key_path,
            "source_acquisition_frame_index_path": context.frame_indices_path,
            "resolved_head_keypoint_indices": {
                key: int(value) for key, value in context.keypoint_indices.items()
            },
            "source_contracts": _eye_angle_source_contracts(context),
        }
    )


def _staged_input_source_identity(context: EyeAngleInputContext) -> dict[str, Any]:
    geometry = context.eye_geometry
    return {
        "eye_geometry_stage": str(geometry.stage_group),
        "eye_geometry_run": str(geometry.run_name),
        "eye_geometry_path": str(geometry.group_path),
        "keypoint_source_mode": str(context.keypoint_source_mode),
        "keypoints_run": str(context.keypoint_run_name),
        "keypoints_path": str(context.kp_group_path),
        "diagnostic_base_keypoints_run": context.source_kp_run_name,
        "diagnostic_base_keypoints_path": context.source_kp_group_path,
        "detection_success_path": str(context.detection_success_path),
        "instance_key_path": context.instance_key_path,
        "source_acquisition_frame_index_path": str(context.frame_indices_path),
    }


def _context_worker_logical_inputs(context: EyeAngleInputContext) -> tuple[str, ...]:
    if context.mask_quality is not None:
        return _EYE_ANGLE_WORKER_LOGICAL_INPUTS_MASK_QUALITY_GATED
    return (
        _EYE_ANGLE_WORKER_LOGICAL_INPUTS
        if context.method_version == EYE_ANGLE_METHOD_VERSION_V5
        else _EYE_ANGLE_WORKER_LOGICAL_INPUTS_V6
    )


def _context_receipt_schema_version(context: EyeAngleInputContext) -> int:
    if context.method_version == EYE_ANGLE_METHOD_VERSION_V5:
        return EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION
    if context.method_version == EYE_ANGLE_METHOD_VERSION_V7:
        return (
            EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V7_MASK_QUALITY_GATED
            if context.mask_quality is not None
            else EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V7
        )
    return (
        EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V6_MASK_QUALITY_GATED
        if context.mask_quality is not None
        else EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V6
    )


def _mask_quality_assembly(context: EyeAngleInputContext) -> str:
    left, right = context.mask_quality.eye_columns
    return f"select_axis_1_columns_{left}_{right}_eye_left_then_eye_right_astype_bool"


def _ellipse_geometry(context: EyeAngleInputContext) -> Any:
    """The source whose ``components/<eye>/ellipse_*`` arrays the kernel reads.

    The subject-shape run for v5/v6; the admitted eye-geometry run for v7.
    Both expose ``group``, ``group_path``, ``ellipse_params``,
    ``ellipse_success`` and ``source_authority`` with the same relative paths.
    """

    if context.method_version == EYE_ANGLE_METHOD_VERSION_V7:
        if context.ellipse_source is None:
            raise ValueError(
                f"{EYE_ANGLE_METHOD_VERSION_V7} context lacks its eye-geometry ellipse source."
            )
        return context.ellipse_source
    return context.eye_geometry


def _v6_body_frame_authority_entries(
    context: EyeAngleInputContext,
) -> dict[str, Mapping[str, Any]]:
    """Map each v6 body-frame logical input to its staged-authority entry."""

    authority = getattr(context.eye_geometry, "source_authority", None)
    allowed = authority.get("allowed_arrays") if isinstance(authority, Mapping) else None
    if (
        not isinstance(allowed, Mapping)
        or authority.get("schema_version")
        not in (
            EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_BODY_FRAME_AUTHORITY_SCHEMA_VERSION,
            EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_BODY_FRAME_CANDIDATE_AUTHORITY_SCHEMA_VERSION,
        )
    ):
        raise ValueError(
            "eye_angle_analysis.v6 staged integrity requires a body-frame "
            "subject-shape authority binding the body-frame arrays."
        )
    prefix = f"{context.eye_geometry.group_path}/"
    entries: dict[str, Mapping[str, Any]] = {}
    for name, (node, path, dtype, _assembly) in _v6_body_frame_sources(context).items():
        relative = path[len(prefix):]
        declared = allowed.get(relative)
        if not isinstance(declared, Mapping):
            raise ValueError(
                f"Body-frame authority does not bind {relative!r} for {name!r}."
            )
        if np.dtype(node.dtype) != np.dtype(dtype):
            raise ValueError(
                f"Body-frame source {relative!r} has dtype {np.dtype(node.dtype)!s}; "
                f"v6 staged integrity requires {np.dtype(dtype)!s} so its receipt "
                "digest equals the authority digest."
            )
        entries[name] = declared
    return entries


def _v6_body_frame_sources(
    context: EyeAngleInputContext,
) -> dict[str, tuple[Any, str, Any, str]]:
    """Return ``name -> (node, path, snapshot dtype, assembly)`` for v6 inputs."""

    supplier = context.body_frame_supplier
    if not isinstance(supplier, Mapping):
        raise ValueError("eye_angle_analysis.v6 context lacks its body-frame supplier.")
    group = context.eye_geometry.group
    prefix = f"{context.eye_geometry.group_path}/"
    sources: dict[str, tuple[Any, str, Any, str]] = {}
    for name, path_key, dtype, assembly in (
        ("body_frame_forward_axis_xy", "forward_axis_path", np.float32, "owned_c_order_astype_float32"),
        ("body_frame_left_axis_xy", "left_axis_path", np.float32, "owned_c_order_astype_float32"),
        ("body_frame_axis_valid", "axis_validity_path", bool, "owned_c_order_astype_bool"),
    ):
        path = str(supplier[path_key])
        if not path.startswith(prefix):
            raise ValueError(
                "eye_angle_analysis.v6 body-frame arrays must live in the bound "
                "subject-shape eye-geometry run."
            )
        sources[name] = (group[path[len(prefix):]], path, dtype, assembly)
    return sources


def _logical_input_source_specs(
    context: EyeAngleInputContext,
) -> dict[str, dict[str, Any]]:
    geometry = _ellipse_geometry(context)
    geometry_path = str(geometry.group_path)
    ellipse_param_nodes = (
        geometry.group["components/eye_left/ellipse_params"],
        geometry.group["components/eye_right/ellipse_params"],
    )
    ellipse_success_nodes = (
        geometry.group["components/eye_left/ellipse_success"],
        geometry.group["components/eye_right/ellipse_success"],
    )
    direct_nodes = {
        "keypoints_roi": context.kp_group["keypoints_roi"],
        "detection_success": context.detection_success_source[
            context.detection_success_key
        ],
        "instance_key": context.instance_key_source[context.instance_key_key],
        "source_acquisition_frame_index": context.frame_indices_source[
            context.frame_indices_key
        ],
    }

    def source_metadata(nodes: Sequence[Any]) -> tuple[list[str], list[list[int]]]:
        return (
            [np.dtype(node.dtype).str for node in nodes],
            [[int(value) for value in node.shape] for node in nodes],
        )

    param_dtypes, param_shapes = source_metadata(ellipse_param_nodes)
    success_dtypes, success_shapes = source_metadata(ellipse_success_nodes)
    specs: dict[str, dict[str, Any]] = {
        "ellipse_params": {
            "source_array_refs": [
                f"{geometry_path}/components/eye_left/ellipse_params",
                f"{geometry_path}/components/eye_right/ellipse_params",
            ],
            "source_dtypes": param_dtypes,
            "source_shapes": param_shapes,
            "assembly": "stack_axis_1_eye_left_then_eye_right",
            "snapshot_dtype": np.dtype(geometry.ellipse_params.dtype).str,
            "snapshot_shape": [int(value) for value in geometry.ellipse_params.shape],
            "canonicalization": EYE_ANGLE_INPUT_PAYLOAD_CANONICALIZATION,
        },
        "ellipse_success": {
            "source_array_refs": [
                f"{geometry_path}/components/eye_left/ellipse_success",
                f"{geometry_path}/components/eye_right/ellipse_success",
            ],
            "source_dtypes": success_dtypes,
            "source_shapes": success_shapes,
            "assembly": "stack_axis_1_eye_left_then_eye_right",
            "snapshot_dtype": np.dtype(geometry.ellipse_success.dtype).str,
            "snapshot_shape": [int(value) for value in geometry.ellipse_success.shape],
            "canonicalization": EYE_ANGLE_INPUT_PAYLOAD_CANONICALIZATION,
        },
    }
    direct_paths = {
        "keypoints_roi": f"{context.kp_group_path}/keypoints_roi",
        "detection_success": context.detection_success_path,
        "instance_key": context.instance_key_path,
        "source_acquisition_frame_index": context.frame_indices_path,
    }
    normalized_dtypes = {
        "detection_success": np.dtype(bool).str,
        "instance_key": np.dtype("<u8").str,
        "source_acquisition_frame_index": np.dtype(np.int64).str,
    }
    normalized_assemblies = {
        "detection_success": "owned_c_order_astype_bool",
        "instance_key": "owned_c_order_astype_uint64",
        "source_acquisition_frame_index": "owned_c_order_astype_int64",
    }
    if context.method_version != EYE_ANGLE_METHOD_VERSION_V5:
        for name, (node, path, dtype, assembly) in _v6_body_frame_sources(
            context
        ).items():
            direct_nodes[name] = node
            direct_paths[name] = path
            normalized_dtypes[name] = np.dtype(dtype).str
            normalized_assemblies[name] = assembly
    if context.mask_quality is not None:
        verdict_node = context.mask_quality.verdict_array
        specs[_EYE_ANGLE_MASK_QUALITY_LOGICAL_INPUT] = {
            "source_array_refs": [
                f"{context.mask_quality.run_path}/{SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY}"
            ],
            "source_dtypes": [np.dtype(verdict_node.dtype).str],
            "source_shapes": [[int(value) for value in verdict_node.shape]],
            "assembly": _mask_quality_assembly(context),
            "snapshot_dtype": np.dtype(bool).str,
            "snapshot_shape": [int(verdict_node.shape[0]), 2],
            "canonicalization": EYE_ANGLE_INPUT_PAYLOAD_CANONICALIZATION,
        }
    for name, node in direct_nodes.items():
        snapshot_dtype = normalized_dtypes.get(name, np.dtype(node.dtype).str)
        specs[name] = {
            "source_array_refs": [str(direct_paths[name])],
            "source_dtypes": [np.dtype(node.dtype).str],
            "source_shapes": [[int(value) for value in node.shape]],
            "assembly": normalized_assemblies.get(name, "owned_c_order_identity"),
            "snapshot_dtype": snapshot_dtype,
            "snapshot_shape": [int(value) for value in node.shape],
            "canonicalization": EYE_ANGLE_INPUT_PAYLOAD_CANONICALIZATION,
        }
    return {name: specs[name] for name in _context_worker_logical_inputs(context)}


def _owned_c_array(values: Any, *, dtype: Any = None) -> np.ndarray:
    array = np.array(values, dtype=dtype, copy=True, order="C")
    if array.dtype.hasobject:
        raise ValueError("Eye-angle worker inputs cannot use object-reference dtype.")
    array.setflags(write=False)
    return array


def _load_eye_angle_chunk_input_snapshot(
    context: EyeAngleInputContext,
    *,
    start_row: int,
    stop_row: int,
) -> _EyeAngleChunkInputSnapshot:
    row_count = int(context.eye_geometry.ellipse_params.shape[0])
    if (
        type(start_row) is not int
        or type(stop_row) is not int
        or not (0 <= start_row < stop_row <= row_count)
    ):
        raise ValueError("Eye-angle input snapshot row bounds are invalid.")
    row_slice = slice(start_row, stop_row)
    ellipse_geometry = _ellipse_geometry(context)
    return _EyeAngleChunkInputSnapshot(
        ellipse_params=_owned_c_array(
            ellipse_geometry.ellipse_params[row_slice]
        ),
        ellipse_success=_owned_c_array(
            ellipse_geometry.ellipse_success[row_slice]
        ),
        keypoints_roi=_owned_c_array(context.kp_group["keypoints_roi"][row_slice]),
        detection_success=_owned_c_array(
            context.detection_success_source[context.detection_success_key][row_slice],
            dtype=bool,
        ),
        instance_key=_owned_c_array(
            context.instance_key_source[context.instance_key_key][row_slice],
            dtype=np.uint64,
        ),
        source_acquisition_frame_index=_owned_c_array(
            context.frame_indices_source[context.frame_indices_key][row_slice],
            dtype=np.int64,
        ),
        **(
            {
                name: _owned_c_array(node[row_slice], dtype=dtype)
                for name, (node, _path, dtype, _assembly) in _v6_body_frame_sources(
                    context
                ).items()
            }
            if context.method_version != EYE_ANGLE_METHOD_VERSION_V5
            else {}
        ),
        **(
            {
                "eye_mask_quality_usable": _owned_c_array(
                    context.mask_quality.eye_usable(start_row, stop_row), dtype=bool
                )
            }
            if context.mask_quality is not None
            else {}
        ),
    )


def _chunk_snapshot_arrays(
    snapshot: _EyeAngleChunkInputSnapshot,
) -> dict[str, np.ndarray]:
    return {name: getattr(snapshot, name) for name in _snapshot_logical_inputs(snapshot)}


def _snapshot_logical_inputs(snapshot: _EyeAngleChunkInputSnapshot) -> tuple[str, ...]:
    present = [
        getattr(snapshot, name) is not None
        for name in _EYE_ANGLE_V6_BODY_FRAME_LOGICAL_INPUTS
    ]
    gated = snapshot.eye_mask_quality_usable is not None
    if all(present):
        return (
            _EYE_ANGLE_WORKER_LOGICAL_INPUTS_MASK_QUALITY_GATED
            if gated
            else _EYE_ANGLE_WORKER_LOGICAL_INPUTS_V6
        )
    if any(present) or gated:
        raise ValueError("Eye-angle snapshot has a partial body-frame input set.")
    return _EYE_ANGLE_WORKER_LOGICAL_INPUTS


def _receipt_version_for_inventory(names: Any) -> int:
    for version, inventory in _EYE_ANGLE_LOGICAL_INPUTS_BY_RECEIPT_VERSION.items():
        if set(names) == set(inventory):
            return version
    raise ValueError("Eye-angle logical input inventory is not a supported closed set.")


def _snapshot_payload_record(values: np.ndarray) -> dict[str, Any]:
    return {
        "dtype": np.dtype(values.dtype).str,
        "shape": [int(value) for value in values.shape],
        "canonicalization": EYE_ANGLE_INPUT_PAYLOAD_CANONICALIZATION,
        "content_sha256": array_values_sha256(values),
    }


class _StreamingArrayValuesSha256:
    """Compute the canonical full-array digest from ordered row snapshots."""

    def __init__(self, *, dtype: Any, shape: Sequence[int]) -> None:
        self._dtype = np.dtype(dtype)
        self._shape = tuple(int(value) for value in shape)
        if not self._shape or any(value < 0 for value in self._shape):
            raise ValueError("Streaming array digest requires a row-major shape.")
        if self._dtype.hasobject:
            raise ValueError("Streaming array digest cannot use object dtype.")
        header = {
            "canonicalization": ARRAY_PAYLOAD_CANONICALIZATION,
            "dtype": np.lib.format.dtype_to_descr(self._dtype),
            "shape": [int(value) for value in self._shape],
        }
        self._digest = hashlib.sha256()
        self._digest.update(
            json.dumps(
                header,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        )
        self._digest.update(b"\x00")
        self._rows = 0

    def update(self, values: np.ndarray) -> None:
        array = np.asarray(values)
        if (
            array.dtype != self._dtype
            or array.ndim != len(self._shape)
            or tuple(int(value) for value in array.shape[1:]) != self._shape[1:]
            or self._rows + int(array.shape[0]) > self._shape[0]
        ):
            raise ValueError(
                "Streaming array digest received a dtype, shape, or row extent "
                "outside its declared full array."
            )
        contiguous = np.ascontiguousarray(array)
        self._digest.update(memoryview(contiguous).cast("B"))
        self._rows += int(array.shape[0])

    def hexdigest(self) -> str:
        if self._rows != self._shape[0]:
            raise ValueError(
                "Streaming array digest does not cover the declared row extent."
            )
        return self._digest.copy().hexdigest()


class _LogicalInputReceiptAccumulator:
    """Build full-array and fixed worker-chunk digests from ordered row spans."""

    def __init__(
        self,
        *,
        dtype: Any,
        shape: Sequence[int],
        chunk_rows: int,
    ) -> None:
        self.dtype = np.dtype(dtype)
        self.shape = tuple(int(value) for value in shape)
        if not self.shape or any(value < 0 for value in self.shape):
            raise ValueError("Receipt accumulator requires one row-major shape.")
        self.ranges = tuple(_row_chunks(self.shape[0], int(chunk_rows)))
        self._full = _StreamingArrayValuesSha256(
            dtype=self.dtype,
            shape=self.shape,
        )
        self._chunks = tuple(
            _StreamingArrayValuesSha256(
                dtype=self.dtype,
                shape=(stop_row - start_row, *self.shape[1:]),
            )
            for start_row, stop_row in self.ranges
        )
        self._next_row = 0
        self._chunk_index = 0

    def update(self, *, start_row: int, values: np.ndarray) -> None:
        array = np.asarray(values)
        if start_row != self._next_row:
            raise ValueError(
                "Receipt accumulator input rows must be complete and ordered."
            )
        if (
            array.dtype != self.dtype
            or array.ndim != len(self.shape)
            or tuple(int(value) for value in array.shape[1:]) != self.shape[1:]
            or start_row + int(array.shape[0]) > self.shape[0]
        ):
            raise ValueError(
                "Receipt accumulator input differs from its declared dtype or shape."
            )
        self._full.update(array)
        source_offset = 0
        stop_row = start_row + int(array.shape[0])
        while self._next_row < stop_row:
            if self._chunk_index >= len(self.ranges):
                raise ValueError("Receipt accumulator exceeds its chunk inventory.")
            chunk_start, chunk_stop = self.ranges[self._chunk_index]
            if not (chunk_start <= self._next_row < chunk_stop):
                raise ValueError("Receipt accumulator chunk coverage is inconsistent.")
            take_stop = min(stop_row, chunk_stop)
            take_rows = take_stop - self._next_row
            self._chunks[self._chunk_index].update(
                array[source_offset : source_offset + take_rows]
            )
            self._next_row = take_stop
            source_offset += take_rows
            if self._next_row == chunk_stop:
                self._chunk_index += 1

    def full_digest(self) -> str:
        if self._next_row != self.shape[0]:
            raise ValueError(
                "Receipt accumulator does not cover its declared row extent."
            )
        return self._full.hexdigest()

    def chunk_payload(self, chunk_index: int) -> dict[str, Any]:
        if self._next_row != self.shape[0]:
            raise ValueError(
                "Receipt accumulator cannot finalize incomplete chunk coverage."
            )
        start_row, stop_row = self.ranges[chunk_index]
        return {
            "dtype": self.dtype.str,
            "shape": [stop_row - start_row, *self.shape[1:]],
            "canonicalization": EYE_ANGLE_INPUT_PAYLOAD_CANONICALIZATION,
            "content_sha256": self._chunks[chunk_index].hexdigest(),
        }


def _source_storage_row_unit(node: Any) -> tuple[int, str, list[int] | None]:
    """Return the independently decoded row unit exposed by one array.

    For a sharded Zarr array, ``chunks`` is the inner chunk shape while
    ``shards`` is only the outer file/container shape.  Receipt scans must
    advance by inner chunks: asking Zarr for an entire shard needlessly
    decodes every inner chunk in that container and defeats bounded parallel
    reading.
    """

    row_count = int(node.shape[0])
    for attribute, label in (
        ("chunks", "inner_chunk"),
        ("shards", "outer_shard_fallback"),
    ):
        try:
            raw_shape = getattr(node, attribute, None)
        except Exception:
            raw_shape = None
        if raw_shape is None:
            continue
        try:
            storage_shape = [int(value) for value in raw_shape]
        except (TypeError, ValueError):
            continue
        if storage_shape and storage_shape[0] > 0:
            return storage_shape[0], label, storage_shape
    return max(1, row_count), "full_array_fallback", None


class _AccessAlignedRowCursor:
    """Read every independently decoded row unit once while serving spans."""

    def __init__(
        self,
        node: Any,
        *,
        array_ref: str,
        dtype: Any = None,
        telemetry: Optional[dict[str, Any]] = None,
    ) -> None:
        self.node = node
        self.array_ref = str(array_ref)
        self.dtype = dtype
        self.row_count = int(node.shape[0])
        (
            self.storage_row_unit,
            self.storage_unit_kind,
            self.storage_shape,
        ) = _source_storage_row_unit(node)
        self._buffer: Optional[np.ndarray] = None
        self._buffer_start = 0
        self._buffer_stop = 0
        self._telemetry = telemetry
        if telemetry is not None:
            telemetry[self.array_ref] = {
                "storage_unit_kind": self.storage_unit_kind,
                "storage_shape": self.storage_shape,
                "storage_row_unit": int(self.storage_row_unit),
                "row_count": int(self.row_count),
                "expected_source_read_count": (
                    0
                    if self.row_count == 0
                    else (
                        self.row_count + self.storage_row_unit - 1
                    )
                    // self.storage_row_unit
                ),
                "source_read_count": 0,
                "source_rows_read": 0,
                "decoded_bytes_read": 0,
            }

    def span_from(self, start_row: int) -> tuple[int, np.ndarray]:
        if not (0 <= int(start_row) < self.row_count):
            raise ValueError("Access-aligned source row is out of bounds.")
        if self._buffer is None or not (
            self._buffer_start <= start_row < self._buffer_stop
        ):
            if self._buffer is not None and start_row != self._buffer_stop:
                raise ValueError(
                    "Access-aligned source cursor must advance monotonically."
                )
            unit_start = int(start_row)
            unit_stop = min(
                self.row_count,
                unit_start + int(self.storage_row_unit),
            )
            values = _owned_c_array(
                self.node[slice(unit_start, unit_stop)],
                dtype=self.dtype,
            )
            expected_shape = (unit_stop - unit_start, *tuple(self.node.shape[1:]))
            if tuple(int(value) for value in values.shape) != tuple(
                int(value) for value in expected_shape
            ):
                raise ValueError(
                    f"Source array {self.array_ref!r} returned an unexpected row span."
                )
            self._buffer = values
            self._buffer_start = unit_start
            self._buffer_stop = unit_stop
            if self._telemetry is not None:
                record = self._telemetry[self.array_ref]
                record["source_read_count"] += 1
                record["source_rows_read"] += int(values.shape[0])
                record["decoded_bytes_read"] += int(values.nbytes)
        offset = int(start_row) - self._buffer_start
        assert self._buffer is not None
        return self._buffer_stop, self._buffer[offset:]


def _scan_direct_receipt_input(
    node: Any,
    *,
    array_ref: str,
    accumulator: _LogicalInputReceiptAccumulator,
    dtype: Any = None,
    telemetry: Optional[dict[str, Any]] = None,
) -> None:
    cursor = _AccessAlignedRowCursor(
        node,
        array_ref=array_ref,
        dtype=dtype,
        telemetry=telemetry,
    )
    position = 0
    while position < cursor.row_count:
        stop_row, values = cursor.span_from(position)
        accumulator.update(start_row=position, values=values[: stop_row - position])
        position = stop_row


def _scan_stacked_receipt_input(
    left_node: Any,
    right_node: Any,
    *,
    left_ref: str,
    right_ref: str,
    accumulator: _LogicalInputReceiptAccumulator,
    left_authority_hash: _StreamingArrayValuesSha256,
    right_authority_hash: _StreamingArrayValuesSha256,
    telemetry: Optional[dict[str, Any]] = None,
) -> None:
    left_cursor = _AccessAlignedRowCursor(
        left_node,
        array_ref=left_ref,
        telemetry=telemetry,
    )
    right_cursor = _AccessAlignedRowCursor(
        right_node,
        array_ref=right_ref,
        telemetry=telemetry,
    )
    if left_cursor.row_count != right_cursor.row_count:
        raise ValueError("Stacked receipt source arrays have different row counts.")
    position = 0
    while position < left_cursor.row_count:
        left_stop, left_values = left_cursor.span_from(position)
        right_stop, right_values = right_cursor.span_from(position)
        stop_row = min(left_stop, right_stop)
        take_rows = stop_row - position
        left_part = left_values[:take_rows]
        right_part = right_values[:take_rows]
        left_authority_hash.update(left_part)
        right_authority_hash.update(right_part)
        accumulator.update(
            start_row=position,
            values=np.stack((left_part, right_part), axis=1),
        )
        position = stop_row


def _scan_mask_quality_receipt_input(
    node: Any,
    *,
    array_ref: str,
    columns: tuple[int, int],
    accumulator: _LogicalInputReceiptAccumulator,
    full_hash: Any,
    telemetry: Optional[dict[str, Any]] = None,
) -> None:
    """Stream the quality verdict array once: its sealed full digest and the
    eye columns that become the worker input."""

    cursor = _AccessAlignedRowCursor(
        node,
        array_ref=array_ref,
        dtype=bool,
        telemetry=telemetry,
    )
    position = 0
    while position < cursor.row_count:
        stop_row, values = cursor.span_from(position)
        part = values[: stop_row - position]
        full_hash.update(np.ascontiguousarray(part).view(np.uint8))
        accumulator.update(
            start_row=position,
            values=np.ascontiguousarray(part[:, list(columns)]),
        )
        position = stop_row


def _receipt_chunk_records(
    accumulators: Mapping[str, _LogicalInputReceiptAccumulator],
    *,
    schema_version: Optional[int] = None,
) -> list[dict[str, Any]]:
    try:
        chunk_schema_version = (
            _receipt_version_for_inventory(accumulators)
            if schema_version is None
            else int(schema_version)
        )
        inventory = _EYE_ANGLE_LOGICAL_INPUTS_BY_RECEIPT_VERSION[chunk_schema_version]
        if set(accumulators) != set(inventory):
            raise ValueError
    except (KeyError, ValueError) as exc:
        raise ValueError(
            "Receipt accumulators do not cover the worker input closure."
        ) from exc
    ranges = accumulators[inventory[0]].ranges
    if any(accumulator.ranges != ranges for accumulator in accumulators.values()):
        raise ValueError("Receipt accumulator chunk boundaries differ.")
    records: list[dict[str, Any]] = []
    for chunk_index, (start_row, stop_row) in enumerate(ranges):
        body = {
            "schema_id": EYE_ANGLE_STAGED_INPUT_CHUNK_SCHEMA_ID,
            "schema_version": chunk_schema_version,
            "chunk_index": int(chunk_index),
            "start_row": int(start_row),
            "stop_row": int(stop_row),
            "logical_inputs": {
                name: accumulators[name].chunk_payload(chunk_index)
                for name in inventory
            },
        }
        records.append({**body, "record_sha256": _canonical_json_sha256(body)})
    return records


def _keypoint_axis_receipt(context: EyeAngleInputContext) -> dict[str, Any]:
    labels = tuple(context.keypoint_labels)
    if not labels:
        raise ValueError(
            "Staged eye-angle integrity requires exact resolved keypoint labels."
        )
    return {
        "resolved_labels": [str(label) for label in labels],
        "resolved_head_keypoint_indices": {
            key: int(value) for key, value in context.keypoint_indices.items()
        },
    }


def _chunk_integrity_record(
    snapshot: _EyeAngleChunkInputSnapshot,
    *,
    chunk_index: int,
    start_row: int,
    stop_row: int,
) -> dict[str, Any]:
    body = {
        "schema_id": EYE_ANGLE_STAGED_INPUT_CHUNK_SCHEMA_ID,
        "schema_version": _receipt_version_for_inventory(
            _snapshot_logical_inputs(snapshot)
        ),
        "chunk_index": int(chunk_index),
        "start_row": int(start_row),
        "stop_row": int(stop_row),
        "logical_inputs": {
            name: _snapshot_payload_record(values)
            for name, values in _chunk_snapshot_arrays(snapshot).items()
        },
    }
    return {**body, "record_sha256": _canonical_json_sha256(body)}


def _verify_receipt_geometry_payloads(
    context: EyeAngleInputContext,
    parts: Mapping[str, Sequence[np.ndarray]],
) -> None:
    ellipse_geometry = _ellipse_geometry(context)
    v7 = context.method_version == EYE_ANGLE_METHOD_VERSION_V7
    authority_label = "eye-geometry run" if v7 else "subject-shape"
    authority = getattr(ellipse_geometry, "source_authority", None)
    allowed = authority.get("allowed_arrays") if isinstance(authority, Mapping) else None
    if not isinstance(allowed, Mapping):
        raise ValueError(
            f"Staged eye-angle integrity lacks verified {authority_label} payload authority."
        )
    relative_paths = {
        "left_params": "components/eye_left/ellipse_params",
        "right_params": "components/eye_right/ellipse_params",
        "left_success": "components/eye_left/ellipse_success",
        "right_success": "components/eye_right/ellipse_success",
    }
    for key, relative_path in relative_paths.items():
        node = ellipse_geometry.group[relative_path]
        values = (
            np.concatenate(tuple(parts[key]), axis=0)
            if parts[key]
            else np.empty(tuple(int(value) for value in node.shape), dtype=node.dtype)
        )
        declared = allowed.get(relative_path)
        if (
            not isinstance(declared, Mapping)
            or array_values_sha256(values) != declared.get("content_sha256")
        ):
            raise ValueError(
                f"Staged eye-angle snapshot for {relative_path!r} differs from "
                f"verified {authority_label} payload authority."
            )


def _verify_receipt_body_frame_payloads(
    context: EyeAngleInputContext,
    parts: Mapping[str, Sequence[np.ndarray]],
) -> None:
    """v6: full body-frame snapshots must equal the staged authority digests."""

    for name, declared in _v6_body_frame_authority_entries(context).items():
        values = np.concatenate(tuple(parts[name]), axis=0) if parts[name] else None
        if values is None or array_values_sha256(values) != declared.get("content_sha256"):
            raise ValueError(
                f"Staged eye-angle snapshot for {name!r} differs from its verified "
                "body-frame subject-shape authority."
            )


def _build_staged_eye_angle_input_integrity_receipt(
    context: EyeAngleInputContext,
    *,
    chunk_rows: int,
    fps: Optional[float],
    fps_source: str,
    _capture_telemetry: Optional[dict[str, Any]] = None,
    _read_workers: int = 1,
) -> dict[str, Any]:
    """Seal exact staged worker inputs without granting coordinate authority."""

    if type(chunk_rows) is not int or chunk_rows <= 0:
        raise ValueError("Staged eye-angle integrity chunk_rows must be positive.")
    if type(_read_workers) is not int or not (1 <= _read_workers <= 8):
        raise ValueError(
            "Staged eye-angle integrity read workers must be an integer from 1 to 8."
        )
    if fps_source not in {
        "cli_override",
        "authoritative_recording_metadata",
        "unavailable",
    }:
        raise ValueError("Staged eye-angle integrity fps_source is unsupported.")
    canonical_fps = None if fps is None else float(fps)
    if (canonical_fps is None) != (fps_source == "unavailable") or (
        canonical_fps is not None and canonical_fps <= 0.0
    ):
        raise ValueError("Staged eye-angle integrity FPS value and source disagree.")
    geometry = context.eye_geometry
    authority = getattr(geometry, "source_authority", None)
    if (
        getattr(geometry, "source_authority_mode", None)
        not in {
            "canonical_publication",
            "digest_bound_staged_subset",
            EYE_GEOMETRY_SUBJECT_SHAPE_CANDIDATE_AUTHORITY_MODE,
        }
        or not isinstance(authority, Mapping)
        or not _is_sha256(authority.get("record_sha256"))
    ):
        raise ValueError(
            "Staged eye-angle input integrity requires eligible canonical or "
            "explicitly admitted selector-ineligible subject-shape authority, "
            "or its exact digest-bound staged subset."
        )
    keypoint_authority = context.canonical_keypoint_authority
    if (
        context.keypoint_source_mode != EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
        or not isinstance(keypoint_authority, Mapping)
        or not _is_sha256(keypoint_authority.get("record_sha256"))
    ):
        raise ValueError(
            "Staged eye-angle input integrity requires the canonical base "
            "keypoints sealed by subject shape."
        )

    row_count = int(geometry.ellipse_params.shape[0])
    logical_input_specs = _logical_input_source_specs(context)
    logical_input_names = _context_worker_logical_inputs(context)
    receipt_schema_version = _context_receipt_schema_version(context)
    # v5/v6: the subject-shape run and its authority; v7: the eye-geometry run
    # and its detached authority (the subject-shape authority still binds the
    # body frame and is sealed below as before).
    ellipse_geometry = _ellipse_geometry(context)
    ellipse_authority = getattr(ellipse_geometry, "source_authority", None)
    v7_receipt = context.method_version == EYE_ANGLE_METHOD_VERSION_V7
    ellipse_authority_label = "eye-geometry run" if v7_receipt else "canonical subject-shape"
    if not isinstance(ellipse_authority, Mapping) or not _is_sha256(
        ellipse_authority.get("record_sha256")
    ):
        raise ValueError(
            f"Staged eye-angle input integrity requires the {ellipse_authority_label} "
            "authority of the ellipse arrays."
        )
    keypoint_input_names = (
        "keypoints_roi",
        "detection_success",
        "instance_key",
        "source_acquisition_frame_index",
    )
    accumulators = {
        name: _LogicalInputReceiptAccumulator(
            dtype=logical_input_specs[name]["snapshot_dtype"],
            shape=logical_input_specs[name]["snapshot_shape"],
            chunk_rows=chunk_rows,
        )
        for name in logical_input_names
    }
    geometry_paths = {
        "left_params": "components/eye_left/ellipse_params",
        "right_params": "components/eye_right/ellipse_params",
        "left_success": "components/eye_left/ellipse_success",
        "right_success": "components/eye_right/ellipse_success",
    }
    geometry_hashes = {
        name: _StreamingArrayValuesSha256(
            dtype=ellipse_geometry.group[relative_path].dtype,
            shape=ellipse_geometry.group[relative_path].shape,
        )
        for name, relative_path in geometry_paths.items()
    }
    source_array_telemetry: Optional[dict[str, Any]] = (
        {} if _capture_telemetry is not None else None
    )
    geometry_path = str(geometry.group_path)
    ellipse_path = str(ellipse_geometry.group_path)
    direct_sources = {
        "keypoints_roi": (
            context.kp_group["keypoints_roi"],
            f"{context.kp_group_path}/keypoints_roi",
            None,
        ),
        "detection_success": (
            context.detection_success_source[context.detection_success_key],
            str(context.detection_success_path),
            bool,
        ),
        "instance_key": (
            context.instance_key_source[context.instance_key_key],
            str(context.instance_key_path),
            np.uint64,
        ),
        "source_acquisition_frame_index": (
            context.frame_indices_source[context.frame_indices_key],
            str(context.frame_indices_path),
            np.int64,
        ),
    }
    scan_tasks: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = [
        (
            _scan_stacked_receipt_input,
            (
                ellipse_geometry.group[geometry_paths["left_params"]],
                ellipse_geometry.group[geometry_paths["right_params"]],
            ),
            {
                "left_ref": f"{ellipse_path}/{geometry_paths['left_params']}",
                "right_ref": f"{ellipse_path}/{geometry_paths['right_params']}",
                "accumulator": accumulators["ellipse_params"],
                "left_authority_hash": geometry_hashes["left_params"],
                "right_authority_hash": geometry_hashes["right_params"],
                "telemetry": source_array_telemetry,
            },
        ),
        (
            _scan_stacked_receipt_input,
            (
                ellipse_geometry.group[geometry_paths["left_success"]],
                ellipse_geometry.group[geometry_paths["right_success"]],
            ),
            {
                "left_ref": f"{ellipse_path}/{geometry_paths['left_success']}",
                "right_ref": f"{ellipse_path}/{geometry_paths['right_success']}",
                "accumulator": accumulators["ellipse_success"],
                "left_authority_hash": geometry_hashes["left_success"],
                "right_authority_hash": geometry_hashes["right_success"],
                "telemetry": source_array_telemetry,
            },
        ),
    ]
    if receipt_schema_version != EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION:
        # v6 body-frame inputs are sealed by this receipt only; the staged
        # subject-shape authority does not yet carry body-frame digests.
        for name, (node, array_ref, dtype, _assembly) in _v6_body_frame_sources(
            context
        ).items():
            direct_sources[name] = (node, array_ref, dtype)
    mask_quality_hash = None
    if context.mask_quality is not None:
        mask_quality_hash = hashlib.sha256()
        scan_tasks.append(
            (
                _scan_mask_quality_receipt_input,
                (context.mask_quality.verdict_array,),
                {
                    "array_ref": (
                        f"{context.mask_quality.run_path}/"
                        f"{SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY}"
                    ),
                    "columns": context.mask_quality.eye_columns,
                    "accumulator": accumulators[_EYE_ANGLE_MASK_QUALITY_LOGICAL_INPUT],
                    "full_hash": mask_quality_hash,
                    "telemetry": source_array_telemetry,
                },
            )
        )
    for name in (
        *keypoint_input_names,
        *(
            _EYE_ANGLE_V6_BODY_FRAME_LOGICAL_INPUTS
            if receipt_schema_version != EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION
            else ()
        ),
    ):
        node, array_ref, dtype = direct_sources[name]
        scan_tasks.append(
            (
                _scan_direct_receipt_input,
                (node,),
                {
                    "array_ref": array_ref,
                    "accumulator": accumulators[name],
                    "dtype": dtype,
                    "telemetry": source_array_telemetry,
                },
            )
        )
    effective_read_workers = min(int(_read_workers), len(scan_tasks))
    if effective_read_workers == 1:
        for function, args, kwargs in scan_tasks:
            function(*args, **kwargs)
    else:
        with ThreadPoolExecutor(
            max_workers=effective_read_workers,
            thread_name_prefix="eye-receipt-read",
        ) as executor:
            futures = [
                executor.submit(function, *args, **kwargs)
                for function, args, kwargs in scan_tasks
            ]
            for future in futures:
                future.result()
    if source_array_telemetry is not None:
        for array_ref, record in source_array_telemetry.items():
            if (
                record["source_read_count"]
                != record["expected_source_read_count"]
                or record["source_rows_read"] != record["row_count"]
            ):
                raise RuntimeError(
                    f"Receipt scan did not read {array_ref!r} exactly once per "
                    "independently decoded storage unit."
                )
    chunk_records = _receipt_chunk_records(
        accumulators, schema_version=receipt_schema_version
    )

    keypoint_arrays = keypoint_authority.get("arrays")
    if not isinstance(keypoint_arrays, Mapping):
        raise ValueError(
            "Canonical keypoint authority lacks its closed array inventory."
        )
    for name in keypoint_input_names:
        declared = keypoint_arrays.get(name)
        if (
            not isinstance(declared, Mapping)
            or accumulators[name].full_digest()
            != declared.get("content_sha256")
        ):
            raise ValueError(
                f"Eye-angle receipt snapshot for {name!r} differs from its "
                "canonical keypoint authority."
            )
    allowed_geometry = ellipse_authority.get("allowed_arrays")
    if not isinstance(allowed_geometry, Mapping):
        raise ValueError(
            f"{ellipse_authority_label[0].upper()}{ellipse_authority_label[1:]} "
            "authority lacks its closed eye-array inventory."
        )
    for name, relative_path in geometry_paths.items():
        declared = allowed_geometry.get(relative_path)
        if (
            not isinstance(declared, Mapping)
            or geometry_hashes[name].hexdigest() != declared.get("content_sha256")
        ):
            raise ValueError(
                f"Eye-angle receipt snapshot for {relative_path!r} differs from "
                f"its {ellipse_authority_label} authority."
            )
    if receipt_schema_version != EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION:
        for name, declared in _v6_body_frame_authority_entries(context).items():
            if accumulators[name].full_digest() != declared.get("content_sha256"):
                raise ValueError(
                    f"Eye-angle receipt snapshot for {name!r} differs from its "
                    "body-frame subject-shape authority."
                )
    mask_quality_record = (
        context.mask_quality.record if context.mask_quality is not None else None
    )
    if mask_quality_record is not None:
        assert mask_quality_hash is not None
        if mask_quality_hash.hexdigest() != mask_quality_record["arrays"][
            SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY
        ]["sha256"]:
            raise ValueError(
                "Eye-angle receipt snapshot of the quality verdicts differs from the "
                "admitted quality run record."
            )

    body = {
        "schema_id": EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_ID,
        "schema_version": receipt_schema_version,
        **(
            {"eye_angle_method_version": context.method_version}
            if receipt_schema_version != EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION
            else {}
        ),
        "integrity_scope": EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCOPE,
        "receipt_role": "materializer_private_integrity_not_coordinate_authority",
        "source_identity": _staged_input_source_identity(context),
        "source_contract_sha256": _canonical_json_sha256(
            _eye_angle_source_contracts(context)
        ),
        "subject_shape_authority_sha256": str(authority["record_sha256"]),
        "subject_shape_authority": _canonical_json_copy(authority),
        "canonical_keypoint_authority_sha256": str(
            keypoint_authority["record_sha256"]
        ),
        "canonical_keypoint_authority": _canonical_json_copy(
            keypoint_authority
        ),
        **(
            {
                "eye_geometry_run_authority_sha256": str(
                    ellipse_authority["record_sha256"]
                ),
                "eye_geometry_run_authority": _canonical_json_copy(ellipse_authority),
            }
            if v7_receipt
            else {}
        ),
        **(
            {
                "mask_quality_source_sha256": str(mask_quality_record["record_sha256"]),
                "mask_quality_source": _canonical_json_copy(dict(mask_quality_record)),
            }
            if mask_quality_record is not None
            else {}
        ),
        "keypoint_axis": _keypoint_axis_receipt(context),
        "scientific_parameters": {
            "fps": canonical_fps,
            "fps_source": fps_source,
        },
        "row_count": row_count,
        "requested_chunk_rows": int(chunk_rows),
        "logical_inputs": logical_input_specs,
        "chunks": chunk_records,
        "closed_logical_input_inventory": True,
        "normal_reader_authority": False,
        "coordinate_authority": False,
    }
    receipt = {**body, "record_sha256": _canonical_json_sha256(body)}
    # The single owned-snapshot pass above both constructs the chunk receipt
    # and streams full-array digests back to the canonical geometry/keypoint
    # authorities. Workers independently reread and attest the exact receipt
    # chunks that enter scientific computation, so a second planner scan would
    # only duplicate the same payload proof.
    validated = _validate_staged_eye_angle_input_integrity_receipt(
        context,
        receipt,
        verify_payload=False,
    )
    if _capture_telemetry is not None:
        source_records = source_array_telemetry or {}
        _capture_telemetry.clear()
        _capture_telemetry.update(
            {
                "schema_id": "palette.eye_angle_receipt_capture_telemetry",
                "schema_version": 1,
                "identity_policy": (
                    "report_only_excluded_from_scientific_identity_and_"
                    "payload_digests"
                ),
                "scan_profile": "inner_chunk_single_read_v1",
                "requested_read_workers": int(_read_workers),
                "effective_read_workers": int(effective_read_workers),
                "requested_receipt_chunk_rows": int(chunk_rows),
                "receipt_chunk_count": len(chunk_records),
                "logical_worker_inputs": list(logical_input_names),
                "authority_only_not_worker_inputs": [
                    f"{geometry_path}/relations/eye_pair/separation_px"
                ],
                "source_arrays": source_records,
                "source_array_count": len(source_records),
                "source_read_count": sum(
                    int(record["source_read_count"])
                    for record in source_records.values()
                ),
                "decoded_bytes_read": sum(
                    int(record["decoded_bytes_read"])
                    for record in source_records.values()
                ),
            }
        )
    return validated


def _canonical_chunk_integrity_record(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Staged eye-angle chunk receipt must be a mapping.")
    canonical = _canonical_json_copy(value)
    digest = canonical.pop("record_sha256", None)
    expected_fields = {
        "schema_id",
        "schema_version",
        "chunk_index",
        "start_row",
        "stop_row",
        "logical_inputs",
    }
    if set(canonical) != expected_fields:
        raise ValueError("Staged eye-angle chunk receipt fields are not exact.")
    if (
        canonical.get("schema_id") != EYE_ANGLE_STAGED_INPUT_CHUNK_SCHEMA_ID
        or type(canonical.get("schema_version")) is not int
        or canonical.get("schema_version")
        not in _EYE_ANGLE_LOGICAL_INPUTS_BY_RECEIPT_VERSION
        or not _is_sha256(digest)
        or digest != _canonical_json_sha256(canonical)
    ):
        raise ValueError("Staged eye-angle chunk receipt is unsupported or stale.")
    start_row = canonical.get("start_row")
    stop_row = canonical.get("stop_row")
    chunk_index = canonical.get("chunk_index")
    if (
        type(chunk_index) is not int
        or chunk_index < 0
        or type(start_row) is not int
        or type(stop_row) is not int
        or not (0 <= start_row < stop_row)
    ):
        raise ValueError("Staged eye-angle chunk receipt bounds are invalid.")
    logical = canonical.get("logical_inputs")
    chunk_inventory = _EYE_ANGLE_LOGICAL_INPUTS_BY_RECEIPT_VERSION[
        canonical["schema_version"]
    ]
    if not isinstance(logical, Mapping) or set(logical) != set(chunk_inventory):
        raise ValueError("Staged eye-angle chunk logical input inventory is not closed.")
    row_count = stop_row - start_row
    for name in chunk_inventory:
        record = logical.get(name)
        if not isinstance(record, Mapping) or set(record) != {
            "dtype",
            "shape",
            "canonicalization",
            "content_sha256",
        }:
            raise ValueError(
                f"Staged eye-angle chunk payload record for {name!r} is not exact."
            )
        shape = record.get("shape")
        dtype = record.get("dtype")
        try:
            canonical_dtype = np.dtype(dtype).str
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Staged eye-angle chunk dtype for {name!r} is invalid."
            ) from exc
        if (
            canonical_dtype != dtype
            or not isinstance(shape, list)
            or not shape
            or any(type(item) is not int or item < 0 for item in shape)
            or shape[0] != row_count
            or record.get("canonicalization")
            != EYE_ANGLE_INPUT_PAYLOAD_CANONICALIZATION
            or not _is_sha256(record.get("content_sha256"))
        ):
            raise ValueError(
                f"Staged eye-angle chunk payload record for {name!r} is invalid."
            )
    return {**canonical, "record_sha256": str(digest)}


def _canonical_staged_input_integrity_receipt(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Staged eye-angle input integrity receipt must be a mapping.")
    canonical = _canonical_json_copy(value)
    digest = canonical.pop("record_sha256", None)
    expected_fields = {
        "schema_id",
        "schema_version",
        "integrity_scope",
        "receipt_role",
        "source_identity",
        "source_contract_sha256",
        "subject_shape_authority_sha256",
        "subject_shape_authority",
        "canonical_keypoint_authority_sha256",
        "canonical_keypoint_authority",
        "keypoint_axis",
        "scientific_parameters",
        "row_count",
        "requested_chunk_rows",
        "logical_inputs",
        "chunks",
        "closed_logical_input_inventory",
        "normal_reader_authority",
        "coordinate_authority",
    }
    receipt_version = canonical.get("schema_version")
    if (
        type(receipt_version) is int
        and receipt_version == EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V6
    ):
        expected_fields = expected_fields | {"eye_angle_method_version"}
        if canonical.get("eye_angle_method_version") != EYE_ANGLE_METHOD_VERSION_V6:
            raise ValueError(
                "Staged eye-angle v2 receipt must name eye_angle_analysis.v6."
            )
    if (
        type(receipt_version) is int
        and receipt_version == EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V7
    ):
        expected_fields = expected_fields | {
            "eye_angle_method_version",
            "eye_geometry_run_authority_sha256",
            "eye_geometry_run_authority",
        }
        if canonical.get("eye_angle_method_version") != EYE_ANGLE_METHOD_VERSION_V7:
            raise ValueError(
                "Staged eye-angle v3 receipt must name eye_angle_analysis.v7."
            )
    if type(receipt_version) is int and (
        receipt_version in _EYE_ANGLE_MASK_QUALITY_GATED_RECEIPT_VERSIONS
    ):
        gated_method = _EYE_ANGLE_RECEIPT_VERSION_METHOD[receipt_version]
        expected_fields = expected_fields | {
            "eye_angle_method_version",
            "mask_quality_source_sha256",
            "mask_quality_source",
            *(
                ("eye_geometry_run_authority_sha256", "eye_geometry_run_authority")
                if gated_method == EYE_ANGLE_METHOD_VERSION_V7
                else ()
            ),
        }
        if canonical.get("eye_angle_method_version") != gated_method:
            raise ValueError(
                f"Staged eye-angle v{receipt_version} receipt must name {gated_method}."
            )
        record = validate_subject_mask_quality_eye_verdict_record(
            canonical.get("mask_quality_source")
        )
        if canonical.get("mask_quality_source_sha256") != record["record_sha256"]:
            raise ValueError("Nested eye-mask quality record is missing or stale.")
    if set(canonical) != expected_fields:
        raise ValueError("Staged eye-angle input integrity receipt fields are not exact.")
    if (
        canonical.get("schema_id") != EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_ID
        or type(canonical.get("schema_version")) is not int
        or canonical.get("schema_version")
        not in _EYE_ANGLE_LOGICAL_INPUTS_BY_RECEIPT_VERSION
        or canonical.get("integrity_scope")
        != EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCOPE
        or canonical.get("receipt_role")
        != "materializer_private_integrity_not_coordinate_authority"
        or canonical.get("closed_logical_input_inventory") is not True
        or canonical.get("normal_reader_authority") is not False
        or canonical.get("coordinate_authority") is not False
        or not _is_sha256(digest)
        or digest != _canonical_json_sha256(canonical)
    ):
        raise ValueError("Staged eye-angle input integrity receipt is unsupported or stale.")
    if not _is_sha256(canonical.get("source_contract_sha256")):
        raise ValueError("Staged eye-angle source-contract digest is invalid.")
    scientific_parameters = canonical.get("scientific_parameters")
    if (
        not isinstance(scientific_parameters, Mapping)
        or set(scientific_parameters) != {"fps", "fps_source"}
        or scientific_parameters.get("fps_source")
        not in {
            "cli_override",
            "authoritative_recording_metadata",
            "unavailable",
        }
    ):
        raise ValueError("Staged eye-angle scientific parameters are invalid.")
    fps_value = scientific_parameters.get("fps")
    if (
        fps_value is not None
        and (type(fps_value) not in {int, float} or float(fps_value) <= 0.0)
    ) or ((fps_value is None) != (scientific_parameters.get("fps_source") == "unavailable")):
        raise ValueError("Staged eye-angle FPS value and source disagree.")

    authority = canonical.get("subject_shape_authority")
    authority_sha = canonical.get("subject_shape_authority_sha256")
    if not isinstance(authority, Mapping) or not _is_sha256(authority_sha):
        raise ValueError("Staged eye-angle receipt lacks subject-shape authority.")
    authority_body = _canonical_json_copy(authority)
    authority_digest = authority_body.pop("record_sha256", None)
    if (
        authority_digest != authority_sha
        or not _is_sha256(authority_digest)
        or authority_digest != _canonical_json_sha256(authority_body)
        or authority.get("normal_reader_authority") is not False
    ):
        raise ValueError("Nested subject-shape authority is missing or stale.")

    keypoint_authority = _canonical_staged_keypoint_authority(
        canonical.get("canonical_keypoint_authority")
    )
    if (
        canonical.get("canonical_keypoint_authority_sha256")
        != keypoint_authority["record_sha256"]
    ):
        raise ValueError("Nested canonical keypoint authority is missing or stale.")
    canonical["canonical_keypoint_authority"] = keypoint_authority
    if receipt_version in (
        EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V7,
        EYE_ANGLE_STAGED_INPUT_INTEGRITY_SCHEMA_VERSION_V7_MASK_QUALITY_GATED,
    ):
        geometry_run_authority = canonical.get("eye_geometry_run_authority")
        issues = validate_eye_geometry_run_authority(geometry_run_authority)
        refusal = pre_release_descriptor_refusal(issues)
        if refusal is not None:
            raise ValueError(f"Nested eye-geometry run authority refused: {refusal}")
        if issues or canonical.get("eye_geometry_run_authority_sha256") != (
            geometry_run_authority.get("record_sha256")
        ):
            raise ValueError(
                "Nested eye-geometry run authority is invalid, tampered or unbound: "
                + ", ".join(sorted({issue.code for issue in issues}) or ["digest_unbound"])
                + "."
            )

    row_count = canonical.get("row_count")
    chunk_rows = canonical.get("requested_chunk_rows")
    if (
        type(row_count) is not int
        or row_count < 0
        or type(chunk_rows) is not int
        or chunk_rows <= 0
    ):
        raise ValueError("Staged eye-angle receipt row or chunk count is invalid.")
    logical_specs = canonical.get("logical_inputs")
    receipt_inventory = _EYE_ANGLE_LOGICAL_INPUTS_BY_RECEIPT_VERSION[receipt_version]
    if not isinstance(logical_specs, Mapping) or set(logical_specs) != set(
        receipt_inventory
    ):
        raise ValueError("Staged eye-angle logical input specification is not closed.")
    spec_fields = {
        "source_array_refs",
        "source_dtypes",
        "source_shapes",
        "assembly",
        "snapshot_dtype",
        "snapshot_shape",
        "canonicalization",
    }
    for name in receipt_inventory:
        spec = logical_specs.get(name)
        if not isinstance(spec, Mapping) or set(spec) != spec_fields:
            raise ValueError(
                f"Staged eye-angle logical input specification for {name!r} is not exact."
            )
        refs = spec.get("source_array_refs")
        source_dtypes = spec.get("source_dtypes")
        source_shapes = spec.get("source_shapes")
        snapshot_shape = spec.get("snapshot_shape")
        if (
            not isinstance(refs, list)
            or not refs
            or any(not isinstance(item, str) or not item for item in refs)
            or not isinstance(source_dtypes, list)
            or len(source_dtypes) != len(refs)
            or not isinstance(source_shapes, list)
            or len(source_shapes) != len(refs)
            or not isinstance(snapshot_shape, list)
            or not snapshot_shape
            or snapshot_shape[0] != row_count
            or spec.get("canonicalization")
            != EYE_ANGLE_INPUT_PAYLOAD_CANONICALIZATION
        ):
            raise ValueError(
                f"Staged eye-angle logical input specification for {name!r} is invalid."
            )
        try:
            if np.dtype(spec.get("snapshot_dtype")).str != spec.get(
                "snapshot_dtype"
            ):
                raise ValueError
            if any(np.dtype(item).str != item for item in source_dtypes):
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Staged eye-angle logical input dtype specification for {name!r} is invalid."
            ) from exc
        if any(
            not isinstance(shape, list)
            or not shape
            or any(type(item) is not int or item < 0 for item in shape)
            for shape in source_shapes
        ) or any(type(item) is not int or item < 0 for item in snapshot_shape):
            raise ValueError(
                f"Staged eye-angle logical input shape specification for {name!r} is invalid."
            )

    chunks = canonical.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError("Staged eye-angle receipt chunk inventory must be a list.")
    canonical_chunks: list[dict[str, Any]] = []
    cursor = 0
    for expected_index, raw_chunk in enumerate(chunks):
        chunk = _canonical_chunk_integrity_record(raw_chunk)
        if chunk["schema_version"] != receipt_version:
            raise ValueError(
                "Staged eye-angle chunk receipt version differs from its receipt."
            )
        if (
            chunk["chunk_index"] != expected_index
            or chunk["start_row"] != cursor
            or chunk["stop_row"] > row_count
            or chunk["stop_row"] - chunk["start_row"] > chunk_rows
            or (
                chunk["stop_row"] < row_count
                and chunk["stop_row"] - chunk["start_row"] != chunk_rows
            )
        ):
            raise ValueError(
                "Staged eye-angle chunk receipts have a gap, overlap, or wrong order."
            )
        for name in receipt_inventory:
            payload = chunk["logical_inputs"][name]
            spec = logical_specs[name]
            expected_shape = [
                chunk["stop_row"] - chunk["start_row"],
                *spec["snapshot_shape"][1:],
            ]
            if (
                payload["dtype"] != spec["snapshot_dtype"]
                or payload["shape"] != expected_shape
            ):
                raise ValueError(
                    f"Staged eye-angle chunk payload for {name!r} differs from its "
                    "logical input specification."
                )
        cursor = int(chunk["stop_row"])
        canonical_chunks.append(chunk)
    if cursor != row_count or (row_count == 0 and canonical_chunks):
        raise ValueError("Staged eye-angle chunk receipts do not cover every row exactly once.")
    canonical["chunks"] = canonical_chunks
    return {**canonical, "record_sha256": str(digest)}


def _staged_subject_shape_authority_from_input_receipt(
    receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract nested coordinate authority only after integrity-envelope validation."""

    canonical = _canonical_staged_input_integrity_receipt(receipt)
    return _canonical_json_copy(canonical["subject_shape_authority"])


def _staged_eye_geometry_run_authority_from_input_receipt(
    receipt: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    """The sealed eye-geometry run authority of a v3 (v7) receipt, else None."""

    canonical = _canonical_staged_input_integrity_receipt(receipt)
    if "eye_geometry_run_authority" not in canonical:
        return None
    return _canonical_json_copy(canonical["eye_geometry_run_authority"])


def _staged_mask_quality_record_from_input_receipt(
    receipt: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    """The sealed eye-mask quality record of a gated (v4/v5) receipt, else None."""

    canonical = _canonical_staged_input_integrity_receipt(receipt)
    if "mask_quality_source" not in canonical:
        return None
    return _canonical_json_copy(canonical["mask_quality_source"])


def _staged_keypoint_authority_from_input_receipt(
    receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract the materializer-private canonical keypoint subset receipt."""

    canonical = _canonical_staged_input_integrity_receipt(receipt)
    return _canonical_json_copy(canonical["canonical_keypoint_authority"])


def _validate_chunk_snapshot_against_receipt(
    snapshot: _EyeAngleChunkInputSnapshot,
    chunk_receipt: Mapping[str, Any],
) -> str:
    chunk = _canonical_chunk_integrity_record(chunk_receipt)
    observed = _chunk_snapshot_arrays(snapshot)
    if set(observed) != set(chunk["logical_inputs"]):
        raise ValueError(
            "Staged eye-angle worker input inventory differs from its exact "
            "integrity receipt (method version mismatch)."
        )
    errors: list[str] = []
    for name in chunk["logical_inputs"]:
        values = observed[name]
        expected = chunk["logical_inputs"][name]
        if np.dtype(values.dtype).str != expected["dtype"]:
            errors.append(f"{name}: dtype changed")
        elif [int(value) for value in values.shape] != expected["shape"]:
            errors.append(f"{name}: shape changed")
        elif array_values_sha256(values) != expected["content_sha256"]:
            errors.append(f"{name}: payload changed")
        elif (
            values.flags.writeable
            or not values.flags.c_contiguous
            or not values.flags.owndata
        ):
            errors.append(f"{name}: snapshot is not immutable owned C-order data")
    if errors:
        raise ValueError(
            "Staged eye-angle worker input differs from its exact integrity receipt: "
            + "; ".join(errors)
        )
    return str(chunk["record_sha256"])


def _complete_worker_input_attestation(
    receipt: Mapping[str, Any],
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Seal the complete receipt-chunk set attested by compute workers."""

    canonical_receipt = _canonical_staged_input_integrity_receipt(receipt)
    expected = [str(chunk["record_sha256"]) for chunk in canonical_receipt["chunks"]]
    observed_by_index: dict[int, str] = {}
    for result in results:
        timing = result.get("chunk_timing")
        if not isinstance(timing, Mapping):
            raise RuntimeError("Eye-angle worker result lacks chunk timing identity.")
        chunk_index = timing.get("chunk_index")
        receipt_sha256 = result.get("staged_input_chunk_receipt_sha256")
        if (
            type(chunk_index) is not int
            or not 0 <= chunk_index < len(expected)
            or not _is_sha256(receipt_sha256)
            or chunk_index in observed_by_index
        ):
            raise RuntimeError(
                "Eye-angle workers returned an invalid or duplicate receipt chunk."
            )
        observed_by_index[chunk_index] = str(receipt_sha256)
    if set(observed_by_index) != set(range(len(expected))):
        raise RuntimeError(
            "Eye-angle workers did not return the complete receipt chunk index set."
        )
    observed = [observed_by_index[index] for index in range(len(expected))]
    if observed != expected:
        raise RuntimeError(
            "Staged eye-angle workers did not attest the exact complete ordered "
            "chunk integrity receipt set."
        )
    body = {
        "schema_id": EYE_ANGLE_WORKER_INPUT_ATTESTATION_SCHEMA_ID,
        "schema_version": EYE_ANGLE_WORKER_INPUT_ATTESTATION_SCHEMA_VERSION,
        "evidence_profile": EYE_ANGLE_WORKER_INPUT_ATTESTATION_PROFILE,
        "staged_input_integrity_receipt_sha256": canonical_receipt["record_sha256"],
        "chunk_count": len(expected),
        "ordered_chunk_receipt_set_sha256": _canonical_json_sha256(expected),
        "complete_worker_chunk_set": True,
        "verification_location": (
            "worker_owned_c_order_snapshot_before_scientific_compute"
        ),
    }
    return {**body, "record_sha256": _canonical_json_sha256(body)}


def _canonical_worker_input_attestation(
    value: Any,
    *,
    receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and bind one complete worker attestation to its receipt."""

    if not isinstance(value, Mapping):
        raise ValueError("Eye-angle worker input attestation must be a mapping.")
    canonical = _canonical_json_copy(value)
    digest = canonical.pop("record_sha256", None)
    expected_fields = {
        "schema_id",
        "schema_version",
        "evidence_profile",
        "staged_input_integrity_receipt_sha256",
        "chunk_count",
        "ordered_chunk_receipt_set_sha256",
        "complete_worker_chunk_set",
        "verification_location",
    }
    canonical_receipt = _canonical_staged_input_integrity_receipt(receipt)
    expected_chunks = [
        str(chunk["record_sha256"]) for chunk in canonical_receipt["chunks"]
    ]
    if (
        set(canonical) != expected_fields
        or canonical.get("schema_id")
        != EYE_ANGLE_WORKER_INPUT_ATTESTATION_SCHEMA_ID
        or canonical.get("schema_version")
        != EYE_ANGLE_WORKER_INPUT_ATTESTATION_SCHEMA_VERSION
        or canonical.get("evidence_profile")
        != EYE_ANGLE_WORKER_INPUT_ATTESTATION_PROFILE
        or canonical.get("staged_input_integrity_receipt_sha256")
        != canonical_receipt["record_sha256"]
        or canonical.get("chunk_count") != len(expected_chunks)
        or canonical.get("ordered_chunk_receipt_set_sha256")
        != _canonical_json_sha256(expected_chunks)
        or canonical.get("complete_worker_chunk_set") is not True
        or canonical.get("verification_location")
        != "worker_owned_c_order_snapshot_before_scientific_compute"
        or not _is_sha256(digest)
        or digest != _canonical_json_sha256(canonical)
    ):
        raise ValueError(
            "Eye-angle worker input attestation is unsupported, stale, or unbound."
        )
    return {**canonical, "record_sha256": str(digest)}


def _validate_staged_eye_angle_input_integrity_receipt(
    context: EyeAngleInputContext,
    receipt: Mapping[str, Any],
    *,
    verify_payload: bool,
) -> dict[str, Any]:
    """Validate a private integrity receipt without minting reader authority."""

    if type(verify_payload) is not bool:
        raise ValueError("Staged eye-angle payload verification flag must be an exact bool.")
    canonical = _canonical_staged_input_integrity_receipt(receipt)
    if canonical["schema_version"] != _context_receipt_schema_version(context):
        raise ValueError(
            f"Staged eye-angle integrity receipt version {canonical['schema_version']} "
            f"cannot drive {context.method_version}; it requires version "
            f"{_context_receipt_schema_version(context)}."
        )
    geometry = context.eye_geometry
    authority = getattr(geometry, "source_authority", None)
    if (
        getattr(geometry, "source_authority_mode", None)
        not in {
            "canonical_publication",
            "digest_bound_staged_subset",
            EYE_GEOMETRY_SUBJECT_SHAPE_CANDIDATE_AUTHORITY_MODE,
        }
        or not isinstance(authority, Mapping)
        or _canonical_json_copy(authority) != canonical["subject_shape_authority"]
        or authority.get("record_sha256")
        != canonical["subject_shape_authority_sha256"]
    ):
        raise ValueError(
            "Staged eye-angle integrity receipt is not bound to this exact "
            "subject-shape source authority."
        )
    if (
        context.keypoint_source_mode != EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
        or not isinstance(context.canonical_keypoint_authority, Mapping)
        or _canonical_json_copy(context.canonical_keypoint_authority)
        != canonical["canonical_keypoint_authority"]
        or context.canonical_keypoint_authority.get("record_sha256")
        != canonical["canonical_keypoint_authority_sha256"]
    ):
        raise ValueError(
            "Staged eye-angle integrity receipt is not bound to this exact "
            "canonical keypoint source authority."
        )
    if context.method_version == EYE_ANGLE_METHOD_VERSION_V7:
        geometry_run_authority = getattr(
            context.ellipse_source, "source_authority", None
        )
        if (
            not isinstance(geometry_run_authority, Mapping)
            or _canonical_json_copy(geometry_run_authority)
            != canonical["eye_geometry_run_authority"]
        ):
            raise ValueError(
                "Staged eye-angle integrity receipt is not bound to this exact "
                "eye-geometry run authority."
            )
    if context.mask_quality is not None and (
        _canonical_json_copy(dict(context.mask_quality.record))
        != canonical.get("mask_quality_source")
    ):
        raise ValueError(
            "Staged eye-angle integrity receipt is not bound to this exact "
            "eye-mask quality record."
        )
    if canonical["source_identity"] != _staged_input_source_identity(context):
        raise ValueError("Staged eye-angle receipt names different source runs or paths.")
    if canonical["source_contract_sha256"] != _canonical_json_sha256(
        _eye_angle_source_contracts(context)
    ):
        raise ValueError("Staged eye-angle source contract differs from its receipt.")
    if canonical["keypoint_axis"] != _keypoint_axis_receipt(context):
        raise ValueError("Staged eye-angle keypoint labels or head indices changed.")
    if canonical["row_count"] != int(geometry.ellipse_params.shape[0]):
        raise ValueError("Staged eye-angle row count differs from its receipt.")
    if canonical["logical_inputs"] != _logical_input_source_specs(context):
        raise ValueError("Staged eye-angle logical input paths or metadata changed.")

    if verify_payload:
        geometry_parts: dict[str, list[np.ndarray]] = {
            "left_params": [],
            "right_params": [],
            "left_success": [],
            "right_success": [],
        }
        body_frame_parts: dict[str, list[np.ndarray]] = (
            {name: [] for name in _EYE_ANGLE_V6_BODY_FRAME_LOGICAL_INPUTS}
            if context.method_version != EYE_ANGLE_METHOD_VERSION_V5
            else {}
        )
        for chunk in canonical["chunks"]:
            snapshot = _load_eye_angle_chunk_input_snapshot(
                context,
                start_row=int(chunk["start_row"]),
                stop_row=int(chunk["stop_row"]),
            )
            _validate_chunk_snapshot_against_receipt(snapshot, chunk)
            geometry_parts["left_params"].append(snapshot.ellipse_params[:, 0, ...])
            geometry_parts["right_params"].append(snapshot.ellipse_params[:, 1, ...])
            geometry_parts["left_success"].append(snapshot.ellipse_success[:, 0, ...])
            geometry_parts["right_success"].append(snapshot.ellipse_success[:, 1, ...])
            for name in body_frame_parts:
                body_frame_parts[name].append(getattr(snapshot, name))
        _verify_receipt_geometry_payloads(context, geometry_parts)
        if body_frame_parts:
            _verify_receipt_body_frame_payloads(context, body_frame_parts)
        if context.mask_quality is not None and (
            context.mask_quality.verdict_array_sha256()
            != context.mask_quality.record["arrays"][
                SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY
            ]["sha256"]
        ):
            raise ValueError(
                "Staged eye-mask quality verdicts differ from their sealed record."
            )
    return canonical


def _load_validated_staged_frame_indices(
    context: EyeAngleInputContext,
    receipt: Mapping[str, Any],
) -> np.ndarray:
    canonical = _validate_staged_eye_angle_input_integrity_receipt(
        context,
        receipt,
        verify_payload=False,
    )
    values = _owned_c_array(
        context.frame_indices_source[context.frame_indices_key][:],
        dtype=np.int64,
    )
    if values.shape != (int(canonical["row_count"]),):
        raise ValueError(
            "Staged full source_acquisition_frame_index snapshot has the wrong shape."
        )
    for chunk in canonical["chunks"]:
        start_row = int(chunk["start_row"])
        stop_row = int(chunk["stop_row"])
        expected = chunk["logical_inputs"]["source_acquisition_frame_index"]
        observed = _owned_c_array(values[start_row:stop_row], dtype=np.int64)
        if (
            [int(value) for value in observed.shape] != expected["shape"]
            or np.dtype(observed.dtype).str != expected["dtype"]
            or array_values_sha256(observed) != expected["content_sha256"]
        ):
            raise ValueError(
                "Staged full source_acquisition_frame_index snapshot differs from "
                "its chunk integrity receipt."
            )
    return values


def _prepare_base_output_arrays(
    run_group: zarr.Group,
    *,
    total_detections: int,
    chunk_len: int,
    storage_plan: AnalysisStoragePlanReceipt | None = None,
) -> None:
    angles_group = run_group.require_group("angles")
    roi_group = angles_group.require_group("roi")
    qa_group = run_group.require_group("qa")
    qa_roi = qa_group.require_group("roi")
    support_group = run_group.require_group("support")
    body_frame_group = support_group.require_group("body_frame")
    storage_entries = eye_angle_storage_entries_by_path(storage_plan)

    _prepare_output_arrays(
        roi_group,
        [(name, (total_detections,), (chunk_len,), "f4") for name, _field in _BASE_ROI_RESULT_FIELDS],
    )
    _prepare_output_arrays(
        roi_group,
        [
            ("left_gaze_xy", (total_detections, 2), (chunk_len, 2), "f4"),
            ("right_gaze_xy", (total_detections, 2), (chunk_len, 2), "f4"),
        ],
    )
    _prepare_output_arrays(
        qa_roi,
        [
            ("valid_left", (total_detections,), (chunk_len,), "bool"),
            ("valid_right", (total_detections,), (chunk_len,), "bool"),
            ("valid_frame", (total_detections,), (chunk_len,), "bool"),
            ("reason_codes", (total_detections,), (chunk_len,), "u2"),
            ("left_major_axis_marginal", (total_detections,), (chunk_len,), "bool"),
            ("right_major_axis_marginal", (total_detections,), (chunk_len,), "bool"),
            ("major_axis_marginal", (total_detections,), (chunk_len,), "bool"),
        ],
    )
    _prepare_output_arrays(
        support_group,
        [
            ("instance_key", (total_detections,), (chunk_len,), "u8"),
            (
                "source_acquisition_frame_index",
                (total_detections,),
                (chunk_len,),
                "i8",
            ),
            ("frame_indices", (total_detections,), (chunk_len,), "i8"),
            ("time_seconds", (total_detections,), (chunk_len,), "f4"),
            ("ellipse_major", (total_detections,), (chunk_len,), "f4"),
            ("ellipse_minor", (total_detections,), (chunk_len,), "f4"),
            ("ellipse_ratio", (total_detections,), (chunk_len,), "f4"),
        ],
        storage_entries=storage_entries,
        path_prefix="support",
    )
    _prepare_output_arrays(
        body_frame_group,
        [
            ("origin_xy", (total_detections, 2), (chunk_len, 2), "f4"),
            ("forward_axis_xy", (total_detections, 2), (chunk_len, 2), "f4"),
            ("left_axis_xy", (total_detections, 2), (chunk_len, 2), "f4"),
            ("heading_deg", (total_detections,), (chunk_len,), "f4"),
            ("valid", (total_detections,), (chunk_len,), "bool"),
            ("failure_reason_bytes", (total_detections, 64), (chunk_len, 64), "u1"),
        ],
        storage_entries=storage_entries,
        path_prefix="support/body_frame",
    )
    body_frame_group.attrs.update(
        build_keypoint_body_frame_contract_attrs(
            source_refined_keypoints_run=None,
            coordinate_space=BODY_FRAME_COORDINATE_SPACE_ROI,
        )
    )
    body_frame_group.attrs["reason_encoding"] = REASON_BYTES_ENCODING
    body_frame_group.attrs["reason_bytes_width"] = REASON_BYTES_MIN_WIDTH
    body_frame_group.attrs["reason_bytes_null_terminated"] = True
    support_group["instance_key"].attrs.update(
        {
            "identity_domain": "observation_instance",
            "identity_mode": "instance_key",
            "row_axis": EYE_ANGLE_ROW_AXIS,
        }
    )
    support_group["source_acquisition_frame_index"].attrs.update(
        {
            "value_kind": "source_acquisition_frame_index",
            "row_axis": EYE_ANGLE_ROW_AXIS,
        }
    )
    support_group["frame_indices"].attrs.update(
        {
            "compatibility_alias_of": "support/source_acquisition_frame_index",
            "values_must_equal_canonical": True,
            "value_kind": "source_acquisition_frame_index",
            "row_axis": EYE_ANGLE_ROW_AXIS,
        }
    )


def _write_base_eye_angle_result(
    run_group: zarr.Group,
    row_slice: slice,
    result: EyeAngleResults,
    *,
    frame_indices: np.ndarray,
    instance_key: np.ndarray,
    time_seconds: np.ndarray,
) -> None:
    roi_group = run_group["angles"]["roi"]
    qa_roi = run_group["qa"]["roi"]
    support_group = run_group["support"]
    body_frame_group = support_group["body_frame"]

    for dataset_name, field_name in _BASE_ROI_RESULT_FIELDS:
        roi_group[dataset_name][row_slice] = getattr(result, field_name)
    roi_group["left_gaze_xy"][row_slice, :] = result.left_gaze_xy
    roi_group["right_gaze_xy"][row_slice, :] = result.right_gaze_xy
    for dataset_name, field_name in _BASE_QA_RESULT_FIELDS:
        qa_roi[dataset_name][row_slice] = getattr(result, field_name)
    support_group["instance_key"][row_slice] = instance_key
    support_group["source_acquisition_frame_index"][row_slice] = frame_indices
    support_group["frame_indices"][row_slice] = frame_indices
    support_group["time_seconds"][row_slice] = time_seconds
    for dataset_name, field_name in _BASE_SUPPORT_RESULT_FIELDS:
        support_group[dataset_name][row_slice] = getattr(result, field_name)
    body_frame_group["origin_xy"][row_slice] = result.body_frame_origin_xy
    body_frame_group["forward_axis_xy"][row_slice] = result.body_frame_forward_axis_xy
    body_frame_group["left_axis_xy"][row_slice] = result.body_frame_left_axis_xy
    body_frame_group["heading_deg"][row_slice] = result.heading_deg
    body_frame_group["valid"][row_slice] = result.body_frame_valid
    body_frame_group["failure_reason_bytes"][row_slice, :] = result.body_frame_failure_reason_bytes


def _process_and_write_eye_angle_chunk_groups(
    context: EyeAngleInputContext,
    run_group: zarr.Group,
    *,
    start_row: int,
    stop_row: int,
    chunk_index: int,
    fps: Optional[float],
    execution_backend: str,
    _staged_input_integrity_chunk: Optional[Mapping[str, Any]] = None,
    _mask_quality_chunk_sha256: Optional[str] = None,
) -> dict[str, object]:
    chunk_start = time.perf_counter()
    row_slice = slice(int(start_row), int(stop_row))
    timing: dict[str, object] = {
        "chunk_index": int(chunk_index),
        "start_row": int(start_row),
        "stop_row": int(stop_row),
        "row_count": int(stop_row - start_row),
        "execution_backend": execution_backend,
    }

    phase_start = time.perf_counter()
    integrity_chunk = (
        _canonical_chunk_integrity_record(_staged_input_integrity_chunk)
        if _staged_input_integrity_chunk is not None
        else None
    )
    if integrity_chunk is not None and (
        integrity_chunk["chunk_index"] != int(chunk_index)
        or integrity_chunk["start_row"] != int(start_row)
        or integrity_chunk["stop_row"] != int(stop_row)
    ):
        raise ValueError(
            "Staged eye-angle worker received an integrity receipt for another chunk."
        )
    snapshot = _load_eye_angle_chunk_input_snapshot(
        context,
        start_row=int(start_row),
        stop_row=int(stop_row),
    )
    chunk_receipt_sha256 = (
        _validate_chunk_snapshot_against_receipt(snapshot, integrity_chunk)
        if integrity_chunk is not None
        else None
    )
    if _mask_quality_chunk_sha256 is not None and (
        snapshot.eye_mask_quality_usable is None
        or array_values_sha256(snapshot.eye_mask_quality_usable)
        != _mask_quality_chunk_sha256
    ):
        raise ValueError(
            "Eye-angle worker quality verdicts differ from the verdicts the driver "
            "admitted for this chunk."
        )
    timing["read_seconds"] = float(time.perf_counter() - phase_start)

    phase_start = time.perf_counter()
    if context.method_version == EYE_ANGLE_METHOD_VERSION_V5:
        chunk_result = _process_chunk(
            ellipse_params=snapshot.ellipse_params,
            ellipse_success=snapshot.ellipse_success,
            keypoints_roi=snapshot.keypoints_roi,
            detection_success=snapshot.detection_success,
            keypoint_indices=context.keypoint_indices,
        )
    else:
        chunk_result, _body_frame_source = _process_chunk_v6(
            snapshot.ellipse_params,
            snapshot.ellipse_success,
            snapshot.keypoints_roi,
            snapshot.detection_success,
            keypoint_indices=context.keypoint_indices,
            body_frame_forward_axis_xy=snapshot.body_frame_forward_axis_xy,
            body_frame_left_axis_xy=snapshot.body_frame_left_axis_xy,
            body_frame_axis_valid=snapshot.body_frame_axis_valid,
            eye_mask_usable=snapshot.eye_mask_quality_usable,
        )
    timing["compute_seconds"] = float(time.perf_counter() - phase_start)

    if fps:
        chunk_time_seconds = (
            snapshot.source_acquisition_frame_index.astype(np.float64) / float(fps)
        ).astype(np.float32, copy=False)
    else:
        chunk_time_seconds = np.full(
            snapshot.source_acquisition_frame_index.shape,
            np.nan,
            dtype=np.float32,
        )

    phase_start = time.perf_counter()
    _write_base_eye_angle_result(
        run_group,
        row_slice,
        chunk_result,
        frame_indices=snapshot.source_acquisition_frame_index,
        instance_key=snapshot.instance_key,
        time_seconds=chunk_time_seconds,
    )
    timing["write_seconds"] = float(time.perf_counter() - phase_start)
    timing["valid_frame_count"] = int(chunk_result.valid_frame.sum())
    timing["total_seconds"] = float(time.perf_counter() - chunk_start)
    return {
        "chunk_timing": timing,
        "valid_frame_count": int(chunk_result.valid_frame.sum()),
        "staged_input_chunk_receipt_sha256": chunk_receipt_sha256,
        # Gated runs only: how this chunk's gated rows lost the supplied frame.
        **(
            {
                "mask_quality_body_frame_row_counts": _mask_quality_body_frame_row_counts(
                    snapshot.keypoints_roi,
                    keypoint_indices=context.keypoint_indices,
                    body_frame_forward_axis_xy=snapshot.body_frame_forward_axis_xy,
                    body_frame_left_axis_xy=snapshot.body_frame_left_axis_xy,
                    body_frame_axis_valid=snapshot.body_frame_axis_valid,
                    eye_mask_usable=snapshot.eye_mask_quality_usable,
                )
            }
            if snapshot.eye_mask_quality_usable is not None
            else {}
        ),
    }


def _process_and_write_eye_angle_chunk(
    zarr_path: str,
    *,
    subject_shape_run: Optional[str],
    refined_subject_run: Optional[str],
    keypoint_run: Optional[str],
    diagnostic_refined_keypoint_run: Optional[str],
    eye_angle_run: str,
    start_row: int,
    stop_row: int,
    chunk_index: int,
    fps: Optional[float],
    _staged_input_integrity_receipt: Optional[Mapping[str, Any]] = None,
    method_version: str = EYE_ANGLE_METHOD_VERSION_V5,
    eye_geometry_run: Optional[str] = None,
    allow_unverified_eye_geometry_pixels: bool = False,
    mask_quality_run: Optional[str] = None,
    mask_quality_store: Optional[str] = None,
    _mask_quality_record: Optional[Mapping[str, Any]] = None,
    _mask_quality_chunk_sha256: Optional[str] = None,
    allow_custom_eye_geometry_pixel_provider: bool = False,
) -> dict[str, object]:
    if (_mask_quality_record is None) != (_mask_quality_chunk_sha256 is None) or (
        _mask_quality_record is not None and _staged_input_integrity_receipt is not None
    ):
        raise ValueError(
            "A driver-validated quality record needs its chunk digest and no receipt."
        )
    staged_mask_quality_record = (
        _staged_mask_quality_record_from_input_receipt(_staged_input_integrity_receipt)
        if _staged_input_integrity_receipt is not None
        else None
    )
    staged_eye_geometry_run_authority = (
        _staged_eye_geometry_run_authority_from_input_receipt(
            _staged_input_integrity_receipt
        )
        if _staged_input_integrity_receipt is not None
        else None
    )
    staged_subject_shape_authority = (
        _staged_subject_shape_authority_from_input_receipt(
            _staged_input_integrity_receipt
        )
        if _staged_input_integrity_receipt is not None
        else None
    )
    staged_keypoint_authority = (
        _staged_keypoint_authority_from_input_receipt(
            _staged_input_integrity_receipt
        )
        if _staged_input_integrity_receipt is not None
        else None
    )
    root = open_zarr_root(zarr_path, mode="a")
    context = _resolve_eye_angle_inputs(
        root,
        subject_shape_run=subject_shape_run,
        refined_subject_run=refined_subject_run,
        keypoint_run=keypoint_run,
        diagnostic_refined_keypoint_run=diagnostic_refined_keypoint_run,
        _staged_subject_shape_authority=staged_subject_shape_authority,
        _staged_keypoint_authority=staged_keypoint_authority,
        _verify_staged_payload=(staged_subject_shape_authority is None),
        method_version=method_version,
        eye_geometry_run=eye_geometry_run,
        _staged_eye_geometry_run_authority=staged_eye_geometry_run_authority,
        allow_unverified_eye_geometry_pixels=allow_unverified_eye_geometry_pixels,
        mask_quality_run=mask_quality_run,
        _staged_mask_quality_record=staged_mask_quality_record,
        mask_quality_store=mask_quality_store,
        _validated_mask_quality_record=_mask_quality_record,
        allow_custom_eye_geometry_pixel_provider=allow_custom_eye_geometry_pixel_provider,
    )
    staged_receipt = (
        _validate_staged_eye_angle_input_integrity_receipt(
            context,
            _staged_input_integrity_receipt,
            verify_payload=False,
        )
        if _staged_input_integrity_receipt is not None
        else None
    )
    integrity_chunk = (
        staged_receipt["chunks"][int(chunk_index)]
        if staged_receipt is not None
        and 0 <= int(chunk_index) < len(staged_receipt["chunks"])
        else None
    )
    if staged_receipt is not None and integrity_chunk is None:
        raise ValueError("Staged eye-angle worker chunk is absent from its receipt.")
    run_group = root["analysis"]["eye_angle_runs"][eye_angle_run]
    return _process_and_write_eye_angle_chunk_groups(
        context,
        run_group,
        start_row=start_row,
        stop_row=stop_row,
        chunk_index=chunk_index,
        fps=fps,
        execution_backend=DASK_WORKER_EXECUTION_BACKEND,
        _staged_input_integrity_chunk=integrity_chunk,
        _mask_quality_chunk_sha256=_mask_quality_chunk_sha256,
    )


def _driver_mask_quality_chunk_digests(
    context: EyeAngleInputContext, chunks: Sequence[tuple[int, int]]
) -> list[str]:
    """Direct-writer dask runs: the driver's per-chunk digests of the admitted
    eye verdicts, read once; the full verdict array must still equal the
    admitted record (workers then need not re-validate the quality run)."""

    verdicts = context.mask_quality
    if verdicts.verdict_array_sha256() != verdicts.record["arrays"][
        SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY
    ]["sha256"]:
        raise ValueError("Quality verdicts changed after their admission.")
    return [
        array_values_sha256(
            _owned_c_array(verdicts.eye_usable(start_row, stop_row), dtype=bool)
        )
        for start_row, stop_row in chunks
    ]


def _compute_dask_tasks(
    tasks: Sequence[object],
    *,
    scheduler_key: str,
    num_workers: Optional[int],
) -> list[dict[str, object]]:
    if not tasks:
        return []
    cluster = None
    client = None
    try:
        if scheduler_key == "distributed":
            if not HAVE_DISTRIBUTED:
                raise RuntimeError(
                    "Dask distributed is not available. Install dask[distributed] or choose a different scheduler."
                )
            cluster_kwargs: dict[str, object] = {}
            if num_workers is not None:
                cluster_kwargs["n_workers"] = int(num_workers)
            cluster = LocalCluster(**cluster_kwargs)
            client = Client(cluster)
            results = list(client.gather(client.compute(list(tasks))))
        else:
            compute_kwargs: dict[str, object] = {"scheduler": scheduler_key}
            if num_workers is not None and scheduler_key != "single-threaded":
                compute_kwargs["num_workers"] = int(num_workers)
            results = list(dask.compute(*tasks, **compute_kwargs))
    finally:
        if client is not None:
            client.close()
        if cluster is not None:
            cluster.close()
    return [dict(result) for result in results]


def _remask_mask_quality_gated(
    reason_codes: np.ndarray,
    *,
    base: Mapping[str, Sequence[np.ndarray]],
    filtered: Mapping[str, Sequence[np.ndarray]],
) -> None:
    """Gated runs only: NaN every filtered variant of a gated channel in place.

    ``reason_codes`` (detection rows or video frames) carries the gate bits.
    The base channels must already be NaN where gated (the kernel did that);
    anything else is an internal error, not something to repair here.
    """

    codes = np.asarray(reason_codes, dtype=np.uint16)
    left = (codes & REASON_LEFT_EYE_MASK_QUALITY_UNUSABLE) != 0
    right = (codes & REASON_RIGHT_EYE_MASK_QUALITY_UNUSABLE) != 0
    masks = {"left": left, "right": right, "two_eye": left | right}
    for group, rows in masks.items():
        for values in base[group]:
            if np.any(np.isfinite(np.asarray(values)[rows])):
                raise RuntimeError(
                    "A mask-quality-gated sample is finite in a base channel; refusing "
                    "to write the gated run."
                )
        for values in filtered[group]:
            values[rows] = np.nan


def _checked_mask_quality_body_frame_row_counts(
    results: Sequence[Mapping[str, Any]],
    reason_codes: np.ndarray,
    *,
    sealed_record: Mapping[str, Any],
) -> dict[str, int]:
    """Gated runs only: the summed chunk body-frame row counts, checked
    against the run's written reason codes and the sealed quality record.

    The gate bits in the written reason codes must give exactly the sealed
    per-eye counts, every gated row must carry the keypoint-fallback bit, and
    the summed counts must cover every gated row once.
    """

    keys = _MASK_QUALITY_BODY_FRAME_ROW_COUNT_KEYS
    totals = {key: 0 for key in keys}
    for result in results:
        counts = result.get("mask_quality_body_frame_row_counts")
        if (
            not isinstance(counts, Mapping)
            or set(counts) != set(keys)
            or any(type(counts[key]) is not int or counts[key] < 0 for key in keys)
        ):
            raise RuntimeError(
                "A gated eye-angle chunk result lacks exact body-frame row counts."
            )
        for key in keys:
            totals[key] += int(counts[key])
    codes = np.asarray(reason_codes, dtype=np.uint16)
    left = (codes & REASON_LEFT_EYE_MASK_QUALITY_UNUSABLE) != 0
    right = (codes & REASON_RIGHT_EYE_MASK_QUALITY_UNUSABLE) != 0
    either = left | right
    observed = {
        "eye_left": int(np.count_nonzero(left)),
        "eye_right": int(np.count_nonzero(right)),
        "either_eye": int(np.count_nonzero(either)),
        "both_eyes": int(np.count_nonzero(left & right)),
    }
    if observed != dict(sealed_record["eye_unusable_row_counts"]):
        raise RuntimeError(
            f"Written eye-mask gate bits count {observed!r}, not the sealed quality "
            f"record's {dict(sealed_record['eye_unusable_row_counts'])!r}."
        )
    if np.any(either & ((codes & REASON_BODY_FRAME_KEYPOINT_FALLBACK) == 0)):
        raise RuntimeError(
            "A mask-quality-gated row does not carry the keypoint-fallback bit; "
            "its body frame may still come from the gated eye's mask."
        )
    return validate_eye_angle_mask_quality_body_frame_row_counts(
        totals, gated_row_count=observed["either_eye"]
    )


def _is_selector_eligible_eye_angle_output(
    *,
    diagnostic_output: bool,
    staged_input_integrity_receipt: Optional[Mapping[str, Any]],
    output_layout: str,
    storage_candidate: bool = False,
    method_version: str = EYE_ANGLE_METHOD_VERSION_V5,
    mask_quality_gated: bool = False,
) -> bool:
    """Allow canonical activation only for the maintained compact-v7 layout.

    A run made with the opt-in eye-mask quality gate is a named candidate and
    is never selector eligible (it must not silently replace the ungated run
    that ``latest`` consumers read).

    Both accepted method versions (eye_angle_analysis.v5, the default, and
    eye_angle_analysis.v6, accepted after its one-recording canary) follow the
    same rule.  eye_angle_analysis.v7 reads a selector-ineligible eye-geometry
    candidate and is therefore never selector eligible.  An unknown method
    version is refused.
    """

    if _require_eye_angle_method_version(method_version) == EYE_ANGLE_METHOD_VERSION_V7:
        return False
    if mask_quality_gated:
        return False
    return (
        not diagnostic_output
        and staged_input_integrity_receipt is None
        and output_layout == EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2
        and not storage_candidate
    )


def run(
    args: argparse.Namespace,
    *,
    _staged_input_integrity_receipt: Optional[Mapping[str, Any]] = None,
) -> None:
    console = Console()
    root = _open_archive_for_eye_angle(args.zarr_path)

    backend = _normalize_execution_backend(args.execution_backend)
    scheduler_key = _normalize_scheduler(args.scheduler)
    method_version = _require_eye_angle_method_version(
        getattr(args, "eye_angle_method_version", None) or EYE_ANGLE_METHOD_VERSION_V5
    )
    staged_subject_shape_authority = (
        _staged_subject_shape_authority_from_input_receipt(
            _staged_input_integrity_receipt
        )
        if _staged_input_integrity_receipt is not None
        else None
    )
    staged_keypoint_authority = (
        _staged_keypoint_authority_from_input_receipt(
            _staged_input_integrity_receipt
        )
        if _staged_input_integrity_receipt is not None
        else None
    )
    staged_eye_geometry_run_authority = (
        _staged_eye_geometry_run_authority_from_input_receipt(
            _staged_input_integrity_receipt
        )
        if _staged_input_integrity_receipt is not None
        else None
    )
    eye_geometry_run = getattr(args, "eye_geometry_run", None)
    allow_unverified_pixels = bool(
        getattr(args, "allow_unverified_eye_geometry_pixels", False)
    )
    mask_quality_run = getattr(args, "mask_quality_run", None)
    mask_quality_store = getattr(args, "mask_quality_store", None)
    if mask_quality_store is not None and mask_quality_run is None:
        raise ValueError(EYE_ANGLE_MASK_QUALITY_STORE_WITHOUT_RUN_MESSAGE)
    staged_mask_quality_record = (
        _staged_mask_quality_record_from_input_receipt(_staged_input_integrity_receipt)
        if _staged_input_integrity_receipt is not None
        else None
    )
    if (staged_mask_quality_record is not None) and mask_quality_run is None:
        raise ValueError(
            "The staged eye-angle receipt seals an eye-mask quality gate; name its "
            "quality run with --mask-quality-run."
        )
    allow_custom_pixel_provider = bool(
        getattr(args, "allow_custom_eye_geometry_pixel_provider", False)
    )
    context = _resolve_eye_angle_inputs(
        root,
        subject_shape_run=args.subject_shape_run,
        refined_subject_run=args.refined_subject_run,
        keypoint_run=args.keypoint_run,
        diagnostic_refined_keypoint_run=args.diagnostic_refined_keypoint_run,
        _staged_subject_shape_authority=staged_subject_shape_authority,
        _staged_keypoint_authority=staged_keypoint_authority,
        # Receipt-backed production validates payload chunks in the workers
        # that consume them.  Avoid a separate whole-input decoded scan before
        # those same reads; unreceipted diagnostic execution retains its
        # historical full resolver validation.
        _verify_staged_payload=(_staged_input_integrity_receipt is None),
        method_version=method_version,
        eye_geometry_run=eye_geometry_run,
        _staged_eye_geometry_run_authority=staged_eye_geometry_run_authority,
        allow_unverified_eye_geometry_pixels=allow_unverified_pixels,
        mask_quality_run=mask_quality_run,
        _staged_mask_quality_record=staged_mask_quality_record,
        mask_quality_store=mask_quality_store,
        allow_custom_eye_geometry_pixel_provider=allow_custom_pixel_provider,
    )
    mask_quality_gated = context.mask_quality_contract is not None
    staged_input_integrity_receipt = (
        _validate_staged_eye_angle_input_integrity_receipt(
            context,
            _staged_input_integrity_receipt,
            verify_payload=False,
        )
        if _staged_input_integrity_receipt is not None
        else None
    )
    allow_dirty_producer = bool(getattr(args, "allow_dirty_eye_geometry_producer", False))
    if method_version == EYE_ANGLE_METHOD_VERSION_V7:
        # Receipt-backed execution replays a materializer plan that already
        # applied (and recorded) this gate; the direct writer applies it here.
        if _staged_input_integrity_receipt is None:
            require_clean_eye_geometry_producer(
                context.ellipse_source_contract,
                allow_dirty_eye_geometry_producer=allow_dirty_producer,
            )
    elif allow_dirty_producer:
        raise ValueError(
            f"--allow-dirty-eye-geometry-producer applies only to {EYE_ANGLE_METHOD_VERSION_V7}."
        )
    eye_geometry = context.eye_geometry
    initial_input_identity = _resolved_eye_angle_input_identity(context)
    source_authority_mode = str(
        getattr(eye_geometry, "source_authority_mode", None)
        or "canonical_publication"
    )
    keypoint_run_name = context.keypoint_run_name
    total_detections = int(eye_geometry.ellipse_params.shape[0])
    chunk_size = max(1, int(args.chunk_size))
    if total_detections and chunk_size > total_detections:
        chunk_size = total_detections

    chunks = _row_chunks(total_detections, chunk_size)
    if staged_input_integrity_receipt is not None:
        receipt_chunks = [
            (int(chunk["start_row"]), int(chunk["stop_row"]))
            for chunk in staged_input_integrity_receipt["chunks"]
        ]
        if receipt_chunks != chunks:
            raise ValueError(
                "Staged eye-angle integrity receipt chunking differs from writer chunking."
            )
        frame_indices = _load_validated_staged_frame_indices(
            context,
            staged_input_integrity_receipt,
        )
    else:
        frame_indices = context.frame_indices_source[context.frame_indices_key][
            :
        ].astype(
            np.int64,
            copy=False,
        )
    if frame_indices.shape[0] != total_detections:
        raise ValueError("Mismatch between frame_indices and detection count.")

    if staged_input_integrity_receipt is not None:
        staged_parameters = staged_input_integrity_receipt["scientific_parameters"]
        expected_fps = staged_parameters["fps"]
        supplied_fps = (
            None if args.fps is None else float(args.fps)
        )
        if supplied_fps != expected_fps:
            raise ValueError(
                "Staged eye-angle FPS differs from its sealed materialization plan."
            )
        fps = None if expected_fps is None else float(expected_fps)
    else:
        fps = args.fps or get_fps(root)
        if fps is None or fps <= 0:
            fps = None
    fps_source = (
        str(staged_input_integrity_receipt["scientific_parameters"]["fps_source"])
        if staged_input_integrity_receipt is not None
        else "cli_override"
        if args.fps is not None and float(args.fps) > 0.0
        else "recording_metadata"
        if fps
        else "unavailable"
    )
    # eye_angle_analysis.v6: the median window is a duration converted to frames
    # with this same fps (the rate behind time_seconds and the deg/s channels).
    median_window_ms_param = getattr(args, "median_window_ms", None)
    median_contract: Optional[Dict[str, object]] = None
    if is_median_filtered_method_version(method_version):
        if fps is None:
            raise ValueError(
                f"{EYE_ANGLE_METHOD_VERSION_V6} needs the run's fps to convert the "
                "median window from milliseconds to frames; no fps authority is "
                "available (pass --fps or record the recording's nominal frame rate)."
            )
        median_contract = median_filter_contract(
            window_ms=(
                float(median_window_ms_param)
                if median_window_ms_param is not None
                else EYE_ANGLE_MEDIAN_WINDOW_MS
            ),
            window_ms_source=(
                EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCE_CLI
                if median_window_ms_param is not None
                else EYE_ANGLE_MEDIAN_WINDOW_MS_SOURCE_DEFAULT
            ),
            fps=float(fps),
            fps_source=fps_source,
        )
    elif median_window_ms_param is not None:
        raise ValueError(
            "--median-window-ms applies only to "
            f"{EYE_ANGLE_METHOD_VERSION_V6} (v5 stores no median variant)."
        )
    smoothing_window_param = args.smoothing_window
    valid_frame_index_mask = frame_indices >= 0
    if context.source_total_frames is not None:
        num_frames = int(context.source_total_frames)
        if np.any(frame_indices[valid_frame_index_mask] >= num_frames):
            raise ValueError(
                "Canonical acquisition-frame indices exceed their sealed full-video extent."
            )
    else:
        num_frames = (
            int(frame_indices[valid_frame_index_mask].max() + 1)
            if np.any(valid_frame_index_mask)
            else 0
        )
    chunk_len = min(chunk_size, total_detections) if total_detections else 1
    frame_chunk = min(chunk_size, num_frames) if num_frames else 1

    if args.run_name:
        resolved_run_name = args.run_name
    else:
        resolved_run_name = datetime.now(timezone.utc).strftime("eye_angle_%Y%m%d_%H%M%S")

    output_layout = str(args.layout)
    storage_profile_id = str(
        getattr(args, "storage_profile", EYE_ANGLE_LEGACY_EXPLICIT_STORAGE)
    )
    storage_candidate = is_eye_angle_storage_candidate(storage_profile_id)
    storage_plan: AnalysisStoragePlanReceipt | None = None
    if (
        is_median_filtered_method_version(method_version)
        and output_layout != EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2
    ):
        raise ValueError(
            f"{EYE_ANGLE_METHOD_VERSION_V6} requires the compact_dense_v2 layout: its "
            "median-filtered arrays are declared only for that layout."
        )
    if storage_candidate:
        if output_layout != EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2:
            raise ValueError(
                "The eye-angle byte-planned candidate requires compact_dense_v2."
            )
        if backend != SERIAL_EXECUTION_BACKEND:
            raise ValueError(
                "The eye-angle byte-planned candidate requires serial_driver so "
                "one writer owns every complete physical shard."
            )
        storage_plan = build_eye_angle_candidate_storage_plan(
            EyeAngleDimensions(
                n_roi_rows=int(total_detections),
                n_frames=int(num_frames),
                angle_block_width=int(args.dense_chunk_columns),
                median_filtered=is_median_filtered_method_version(method_version),
                moment_equivalent_ellipses=is_moment_equivalent_ellipse_method_version(
                    method_version
                ),
            )
        )

    analysis_group = root.require_group("analysis")
    parent_group = require_runs_parent(analysis_group, "eye_angle_runs")
    if resolved_run_name in parent_group:
        raise ValueError(f"Run '{resolved_run_name}' already exists in analysis/eye_angle_runs.")

    diagnostic_output = (
        context.keypoint_source_mode
        == EYE_ANGLE_KEYPOINT_SOURCE_REFINED_DIAGNOSTIC
    )
    initial_publication_attrs: dict[str, Any] = {
        # A run becomes selector eligible only after every source recheck,
        # output/provenance write, and completion marker has persisted.  This
        # remains false forever for diagnostic and staged-local outputs.
        "stage_selector_eligible": False,
        "keypoint_source_mode": context.keypoint_source_mode,
    }
    if storage_candidate:
        initial_publication_attrs.update(
            {
                EYE_ANGLE_STORAGE_CANDIDATE_ATTR: {
                    "profile_id": EYE_ANGLE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
                    "status": "selector_ineligible_candidate",
                    "activation_allowed": False,
                    "whole_shard_write_ownership": "single_serial_writer",
                },
                "publication_scope": "storage_benchmark_candidate_only",
            }
        )
    if diagnostic_output:
        initial_publication_attrs.update(
            {
                "coordinate_contract": (
                    EYE_ANGLE_REFINED_DIAGNOSTIC_COORDINATE_CONTRACT
                ),
                "legacy_unverified_diagnostic_output": True,
                "publication_scope": "historical_diagnostic_only",
            }
        )
    run_group = parent_group.create_group(
        resolved_run_name,
        attributes=initial_publication_attrs,
    )
    mark_run_started(run_group, run_name=resolved_run_name, stage="eye_angle")
    run_group.attrs["status"] = "running"
    run_group.attrs["layout"] = output_layout
    if output_layout != EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2:
        run_group.attrs.update(
            {
                "publication_scope": "legacy_compatibility_only",
                "legacy_storage_layout": True,
            }
        )
    run_group.attrs["execution_backend"] = backend
    run_group.attrs["keypoint_source_mode"] = context.keypoint_source_mode
    run_group.attrs["source_eye_geometry_authority_mode"] = source_authority_mode
    if staged_input_integrity_receipt is not None:
        run_group.attrs["staged_input_integrity_receipt_sha256"] = (
            staged_input_integrity_receipt["record_sha256"]
        )
        run_group.attrs["staged_input_integrity_scope"] = (
            staged_input_integrity_receipt["integrity_scope"]
        )
    run_group.attrs["dask_scheduler"] = scheduler_key
    run_group.attrs["dask_num_workers"] = int(args.num_workers) if args.num_workers is not None else None
    if not args.quiet:
        console.print(f"Created run group: [cyan]analysis/eye_angle_runs/{resolved_run_name}[/cyan]")

    _prepare_base_output_arrays(
        run_group,
        total_detections=total_detections,
        chunk_len=chunk_len,
        storage_plan=storage_plan,
    )
    run_group["support"]["body_frame"].attrs.update(
        _eye_angle_body_frame_contract_attrs(
            context,
            source_keypoints_run=(
                keypoint_run_name if not diagnostic_output else None
            ),
            source_refined_keypoints_run=(
                keypoint_run_name if diagnostic_output else None
            ),
        )
    )
    run_group["support"]["body_frame"].attrs.update(
        {
            "resolved_keypoint_indices": {
                key: int(value) for key, value in context.keypoint_indices.items()
            },
            "source_keypoints_roi_path": f"{context.kp_group_path}/keypoints_roi",
            "source_detection_success_path": context.detection_success_path,
        }
    )
    chunk_timings: list[dict[str, object]] = []
    stage_start = time.perf_counter()

    if backend == DASK_WORKER_EXECUTION_BACKEND:
        worker_zarr_path = str(args.zarr_path.expanduser().resolve())
        worker_refined_subject_run = (
            eye_geometry.run_name if eye_geometry.stage_group == EYE_GEOMETRY_STAGE_REFINED_SUBJECT else None
        )
        worker_subject_shape_run = (
            eye_geometry.run_name if eye_geometry.stage_group == EYE_GEOMETRY_STAGE_SUBJECT_SHAPE else None
        )
        worker_staged_input_integrity_receipt = (
            _canonical_json_copy(staged_input_integrity_receipt)
            if staged_input_integrity_receipt is not None
            else None
        )
        # Receipt-backed workers bind verdicts through the receipt; direct
        # gated workers get the driver's admitted record and chunk digests.
        worker_mask_quality_digests = (
            _driver_mask_quality_chunk_digests(context, chunks)
            if mask_quality_gated and staged_input_integrity_receipt is None
            else None
        )
        tasks = [
            delayed(_process_and_write_eye_angle_chunk)(
                worker_zarr_path,
                subject_shape_run=worker_subject_shape_run,
                refined_subject_run=worker_refined_subject_run,
                keypoint_run=(
                    keypoint_run_name
                    if context.keypoint_source_mode
                    == EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
                    else None
                ),
                diagnostic_refined_keypoint_run=(
                    keypoint_run_name
                    if context.keypoint_source_mode
                    == EYE_ANGLE_KEYPOINT_SOURCE_REFINED_DIAGNOSTIC
                    else None
                ),
                eye_angle_run=resolved_run_name,
                start_row=start_row,
                stop_row=stop_row,
                chunk_index=chunk_index,
                fps=fps,
                _staged_input_integrity_receipt=(
                    worker_staged_input_integrity_receipt
                ),
                method_version=method_version,
                **(
                    {
                        "eye_geometry_run": context.ellipse_source.run_name,
                        "allow_unverified_eye_geometry_pixels": allow_unverified_pixels,
                        "allow_custom_eye_geometry_pixel_provider": (
                            allow_custom_pixel_provider
                        ),
                    }
                    if method_version == EYE_ANGLE_METHOD_VERSION_V7
                    else {}
                ),
                **(
                    {
                        "mask_quality_run": context.mask_quality.run_name,
                        "mask_quality_store": mask_quality_store,
                    }
                    if mask_quality_gated
                    else {}
                ),
                **(
                    {
                        "_mask_quality_record": _canonical_json_copy(
                            dict(context.mask_quality.record)
                        ),
                        "_mask_quality_chunk_sha256": worker_mask_quality_digests[
                            chunk_index
                        ],
                    }
                    if worker_mask_quality_digests is not None
                    else {}
                ),
            )
            for chunk_index, (start_row, stop_row) in enumerate(chunks)
        ]
        results = _compute_dask_tasks(tasks, scheduler_key=scheduler_key, num_workers=args.num_workers)
    else:
        # Same per-chunk binding as the dask path: a verdict change made (and
        # perhaps reverted) between admission and a chunk's read is refused.
        serial_mask_quality_digests = (
            _driver_mask_quality_chunk_digests(context, chunks)
            if mask_quality_gated and staged_input_integrity_receipt is None
            else None
        )
        results = [
            _process_and_write_eye_angle_chunk_groups(
                context,
                run_group,
                start_row=start_row,
                stop_row=stop_row,
                chunk_index=chunk_index,
                fps=fps,
                execution_backend=SERIAL_EXECUTION_BACKEND,
                _staged_input_integrity_chunk=(
                    staged_input_integrity_receipt["chunks"][chunk_index]
                    if staged_input_integrity_receipt is not None
                    else None
                ),
                **(
                    {"_mask_quality_chunk_sha256": serial_mask_quality_digests[chunk_index]}
                    if serial_mask_quality_digests is not None
                    else {}
                ),
            )
            for chunk_index, (start_row, stop_row) in enumerate(chunks)
        ]
    worker_input_attestation = (
        _complete_worker_input_attestation(staged_input_integrity_receipt, results)
        if staged_input_integrity_receipt is not None
        else None
    )
    for result in sorted(results, key=lambda item: int(dict(item["chunk_timing"]).get("chunk_index") or 0)):
        chunk_timings.append(dict(result["chunk_timing"]))
    phase_seconds: dict[str, float] = {
        "parallel_chunk_compute_and_base_write": float(
            time.perf_counter() - stage_start
        )
    }
    derived_materialization_started = time.perf_counter()

    roi_group = run_group["angles"]["roi"]
    qa_roi = run_group["qa"]["roi"]
    support_group = run_group["support"]
    left_angles = roi_group["left_deg"][:]
    right_angles = roi_group["right_deg"][:]
    left_signed = roi_group["left_signed_deg"][:]
    right_signed = roi_group["right_signed_deg"][:]
    left_major_signed = roi_group["left_major_signed_deg"][:]
    right_major_signed = roi_group["right_major_signed_deg"][:]
    left_eye_angle = roi_group["left_eye_angle_deg"][:]
    right_eye_angle = roi_group["right_eye_angle_deg"][:]
    vergence_eye_angle = roi_group["vergence_eye_angle_deg"][:]
    left_minor_signed = roi_group["left_minor_signed_deg"][:]
    right_minor_signed = roi_group["right_minor_signed_deg"][:]
    vergence = roi_group["vergence_deg"][:]
    vergence_signed = roi_group["vergence_signed_deg"][:]
    vergence_major_signed = roi_group["vergence_major_signed_deg"][:]
    vergence_minor_signed = roi_group["vergence_minor_signed_deg"][:]
    version = roi_group["version_deg"][:]
    version_major = roi_group["version_major_deg"][:]
    version_minor = roi_group["version_minor_deg"][:]
    left_gaze = roi_group["left_gaze_deg"][:]
    right_gaze = roi_group["right_gaze_deg"][:]
    left_gaze_signed = roi_group["left_gaze_signed_deg"][:]
    right_gaze_signed = roi_group["right_gaze_signed_deg"][:]
    vergence_gaze = roi_group["vergence_gaze_deg"][:]
    vergence_gaze_signed = roi_group["vergence_gaze_signed_deg"][:]
    left_nasal_gaze = roi_group["left_nasal_gaze_deg"][:]
    right_nasal_gaze = roi_group["right_nasal_gaze_deg"][:]
    mean_eye_vergence_gaze = roi_group["mean_eye_vergence_gaze_deg"][:]
    version_gaze = roi_group["version_gaze_deg"][:]
    heading_deg_out = roi_group["heading_deg"][:]
    left_centroid = roi_group["left_centroid_deg"][:]
    right_centroid = roi_group["right_centroid_deg"][:]
    vergence_centroid = roi_group["vergence_centroid_deg"][:]
    valid_left = qa_roi["valid_left"][:]
    valid_right = qa_roi["valid_right"][:]
    valid_frame = qa_roi["valid_frame"][:]
    reason_codes = qa_roi["reason_codes"][:]
    major_axis_marginal = qa_roi["major_axis_marginal"][:]
    time_seconds = support_group["time_seconds"][:]
    ellipse_major = support_group["ellipse_major"][:]
    ellipse_minor = support_group["ellipse_minor"][:]
    ellipse_ratio = support_group["ellipse_ratio"][:]
    mask_quality_body_frame_row_counts = (
        _checked_mask_quality_body_frame_row_counts(
            results,
            reason_codes,
            sealed_record=context.mask_quality.record,
        )
        if mask_quality_gated
        else None
    )

    left_speed = (
        _compute_derivative(left_angles, time_seconds, valid_left, max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(left_angles, np.nan)
    )
    right_speed = (
        _compute_derivative(right_angles, time_seconds, valid_right, max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(right_angles, np.nan)
    )
    vergence_speed = (
        _compute_derivative(vergence, time_seconds, valid_frame, max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(vergence, np.nan)
    )
    vergence_signed_speed = (
        _compute_derivative(vergence_signed, time_seconds, valid_frame, max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(vergence_signed, np.nan)
    )
    version_speed = (
        _compute_derivative(version, time_seconds, valid_frame, max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(version, np.nan)
    )
    left_gaze_speed = (
        _compute_derivative(left_gaze, time_seconds, valid_left, max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(left_gaze, np.nan)
    )
    right_gaze_speed = (
        _compute_derivative(right_gaze, time_seconds, valid_right, max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(right_gaze, np.nan)
    )
    vergence_gaze_speed = (
        _compute_derivative(vergence_gaze, time_seconds, valid_frame, max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(vergence_gaze, np.nan)
    )
    vergence_gaze_signed_speed = (
        _compute_derivative(vergence_gaze_signed, time_seconds, valid_frame, max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(vergence_gaze_signed, np.nan)
    )
    version_gaze_speed = (
        _compute_derivative(version_gaze, time_seconds, valid_frame, max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(version_gaze, np.nan)
    )
    mean_eye_vergence_gaze_speed = (
        _compute_derivative(mean_eye_vergence_gaze, time_seconds, valid_frame, max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(mean_eye_vergence_gaze, np.nan)
    )

    left_accel = (
        _compute_derivative(left_speed, time_seconds, np.isfinite(left_speed), max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(left_angles, np.nan)
    )
    right_accel = (
        _compute_derivative(right_speed, time_seconds, np.isfinite(right_speed), max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(right_angles, np.nan)
    )
    vergence_accel = (
        _compute_derivative(vergence_speed, time_seconds, np.isfinite(vergence_speed), max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(vergence, np.nan)
    )
    vergence_signed_accel = (
        _compute_derivative(vergence_signed_speed, time_seconds, np.isfinite(vergence_signed_speed), max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(vergence_signed, np.nan)
    )
    version_accel = (
        _compute_derivative(version_speed, time_seconds, np.isfinite(version_speed), max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(version, np.nan)
    )
    left_gaze_accel = (
        _compute_derivative(left_gaze_speed, time_seconds, np.isfinite(left_gaze_speed), max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(left_gaze, np.nan)
    )
    right_gaze_accel = (
        _compute_derivative(right_gaze_speed, time_seconds, np.isfinite(right_gaze_speed), max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(right_gaze, np.nan)
    )
    vergence_gaze_accel = (
        _compute_derivative(vergence_gaze_speed, time_seconds, np.isfinite(vergence_gaze_speed), max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(vergence_gaze, np.nan)
    )
    vergence_gaze_signed_accel = (
        _compute_derivative(
            vergence_gaze_signed_speed,
            time_seconds,
            np.isfinite(vergence_gaze_signed_speed),
            max_dt=DERIVATIVE_MAX_DT,
        )
        if fps
        else np.full_like(vergence_gaze_signed, np.nan)
    )
    version_gaze_accel = (
        _compute_derivative(version_gaze_speed, time_seconds, np.isfinite(version_gaze_speed), max_dt=DERIVATIVE_MAX_DT)
        if fps
        else np.full_like(version_gaze, np.nan)
    )
    mean_eye_vergence_gaze_accel = (
        _compute_derivative(
            mean_eye_vergence_gaze_speed,
            time_seconds,
            np.isfinite(mean_eye_vergence_gaze_speed),
            max_dt=DERIVATIVE_MAX_DT,
        )
        if fps
        else np.full_like(mean_eye_vergence_gaze, np.nan)
    )

    window_setting = smoothing_window_param if smoothing_window_param is not None else ANGLE_SMOOTHING_WINDOW
    detection_smooth_window = _resolve_smoothing_window(total_detections, window_setting)
    if detection_smooth_window:
        left_smoothed = _smooth_signal(left_angles, detection_smooth_window).astype(np.float32, copy=False)
        right_smoothed = _smooth_signal(right_angles, detection_smooth_window).astype(np.float32, copy=False)
        vergence_smoothed = _smooth_signal(vergence, detection_smooth_window).astype(np.float32, copy=False)
        left_signed_smoothed = _smooth_signal(left_signed, detection_smooth_window).astype(np.float32, copy=False)
        right_signed_smoothed = _smooth_signal(right_signed, detection_smooth_window).astype(np.float32, copy=False)
        vergence_signed_smoothed = _smooth_signal(vergence_signed, detection_smooth_window).astype(np.float32, copy=False)
        version_smoothed = _smooth_signal(version, detection_smooth_window).astype(np.float32, copy=False)
        left_eye_angle_smoothed = _smooth_signal(left_eye_angle, detection_smooth_window).astype(np.float32, copy=False)
        right_eye_angle_smoothed = _smooth_signal(right_eye_angle, detection_smooth_window).astype(np.float32, copy=False)
        vergence_eye_angle_smoothed = _smooth_signal(vergence_eye_angle, detection_smooth_window).astype(np.float32, copy=False)
        left_minor_signed_smoothed = _smooth_signal(left_minor_signed, detection_smooth_window).astype(np.float32, copy=False)
        right_minor_signed_smoothed = _smooth_signal(right_minor_signed, detection_smooth_window).astype(np.float32, copy=False)
        vergence_minor_signed_smoothed = _smooth_signal(vergence_minor_signed, detection_smooth_window).astype(np.float32, copy=False)
        version_minor_smoothed = _smooth_signal(version_minor, detection_smooth_window).astype(np.float32, copy=False)
        left_gaze_smoothed = _smooth_signal(left_gaze, detection_smooth_window).astype(np.float32, copy=False)
        right_gaze_smoothed = _smooth_signal(right_gaze, detection_smooth_window).astype(np.float32, copy=False)
        left_gaze_signed_smoothed = _smooth_signal(left_gaze_signed, detection_smooth_window).astype(np.float32, copy=False)
        right_gaze_signed_smoothed = _smooth_signal(right_gaze_signed, detection_smooth_window).astype(np.float32, copy=False)
        vergence_gaze_smoothed = _smooth_signal(vergence_gaze, detection_smooth_window).astype(np.float32, copy=False)
        vergence_gaze_signed_smoothed = _smooth_signal(vergence_gaze_signed, detection_smooth_window).astype(np.float32, copy=False)
        left_nasal_gaze_smoothed = _smooth_signal(left_nasal_gaze, detection_smooth_window).astype(np.float32, copy=False)
        right_nasal_gaze_smoothed = _smooth_signal(right_nasal_gaze, detection_smooth_window).astype(np.float32, copy=False)
        mean_eye_vergence_gaze_smoothed = _smooth_signal(mean_eye_vergence_gaze, detection_smooth_window).astype(np.float32, copy=False)
        version_gaze_smoothed = _smooth_signal(version_gaze, detection_smooth_window).astype(np.float32, copy=False)
        left_centroid_smoothed = _smooth_signal(left_centroid, detection_smooth_window).astype(np.float32, copy=False)
        right_centroid_smoothed = _smooth_signal(right_centroid, detection_smooth_window).astype(np.float32, copy=False)
        vergence_centroid_smoothed = _smooth_signal(vergence_centroid, detection_smooth_window).astype(np.float32, copy=False)
    else:
        left_smoothed = np.array(left_angles, copy=True)
        right_smoothed = np.array(right_angles, copy=True)
        vergence_smoothed = np.array(vergence, copy=True)
        left_signed_smoothed = np.array(left_signed, copy=True)
        right_signed_smoothed = np.array(right_signed, copy=True)
        vergence_signed_smoothed = np.array(vergence_signed, copy=True)
        version_smoothed = np.array(version, copy=True)
        left_eye_angle_smoothed = np.array(left_eye_angle, copy=True)
        right_eye_angle_smoothed = np.array(right_eye_angle, copy=True)
        vergence_eye_angle_smoothed = np.array(vergence_eye_angle, copy=True)
        left_minor_signed_smoothed = np.array(left_minor_signed, copy=True)
        right_minor_signed_smoothed = np.array(right_minor_signed, copy=True)
        vergence_minor_signed_smoothed = np.array(vergence_minor_signed, copy=True)
        version_minor_smoothed = np.array(version_minor, copy=True)
        left_gaze_smoothed = np.array(left_gaze, copy=True)
        right_gaze_smoothed = np.array(right_gaze, copy=True)
        left_gaze_signed_smoothed = np.array(left_gaze_signed, copy=True)
        right_gaze_signed_smoothed = np.array(right_gaze_signed, copy=True)
        vergence_gaze_smoothed = np.array(vergence_gaze, copy=True)
        vergence_gaze_signed_smoothed = np.array(vergence_gaze_signed, copy=True)
        left_nasal_gaze_smoothed = np.array(left_nasal_gaze, copy=True)
        right_nasal_gaze_smoothed = np.array(right_nasal_gaze, copy=True)
        mean_eye_vergence_gaze_smoothed = np.array(mean_eye_vergence_gaze, copy=True)
        version_gaze_smoothed = np.array(version_gaze, copy=True)
        left_centroid_smoothed = np.array(left_centroid, copy=True)
        right_centroid_smoothed = np.array(right_centroid, copy=True)
        vergence_centroid_smoothed = np.array(vergence_centroid, copy=True)

    if mask_quality_gated:
        # The boxcar fills a NaN sample from finite neighbours; a gated sample
        # (already NaN, so never a neighbour) must stay NaN in every smoothed
        # variant of a gated channel.  Ungated runs never reach this block.
        _remask_mask_quality_gated(
            reason_codes,
            base={
                "left": (left_angles, left_signed, left_major_signed, left_eye_angle,
                         left_minor_signed, left_gaze, left_gaze_signed, left_nasal_gaze),
                "right": (right_angles, right_signed, right_major_signed, right_eye_angle,
                          right_minor_signed, right_gaze, right_gaze_signed, right_nasal_gaze),
                "two_eye": (vergence, vergence_signed, vergence_major_signed,
                            vergence_minor_signed, vergence_eye_angle, vergence_gaze,
                            vergence_gaze_signed, version, version_major, version_minor,
                            version_gaze, mean_eye_vergence_gaze),
            },
            filtered={
                "left": (left_smoothed, left_signed_smoothed, left_eye_angle_smoothed,
                         left_minor_signed_smoothed, left_gaze_smoothed,
                         left_gaze_signed_smoothed, left_nasal_gaze_smoothed),
                "right": (right_smoothed, right_signed_smoothed, right_eye_angle_smoothed,
                          right_minor_signed_smoothed, right_gaze_smoothed,
                          right_gaze_signed_smoothed, right_nasal_gaze_smoothed),
                "two_eye": (vergence_smoothed, vergence_signed_smoothed, version_smoothed,
                            vergence_eye_angle_smoothed, vergence_minor_signed_smoothed,
                            version_minor_smoothed, vergence_gaze_smoothed,
                            vergence_gaze_signed_smoothed, mean_eye_vergence_gaze_smoothed,
                            version_gaze_smoothed),
            },
        )

    left_delta = _compute_delta(left_angles)
    right_delta = _compute_delta(right_angles)
    vergence_delta = _compute_delta(vergence)
    left_signed_delta = _compute_delta(left_signed)
    right_signed_delta = _compute_delta(right_signed)
    vergence_signed_delta = _compute_delta(vergence_signed)
    version_delta = _compute_delta(version)
    left_eye_angle_delta = _compute_delta(left_eye_angle)
    right_eye_angle_delta = _compute_delta(right_eye_angle)
    vergence_eye_angle_delta = _compute_delta(vergence_eye_angle)
    left_minor_delta = _compute_delta(left_minor_signed)
    right_minor_delta = _compute_delta(right_minor_signed)
    vergence_minor_delta = _compute_delta(vergence_minor_signed)
    version_minor_delta = _compute_delta(version_minor)
    left_gaze_delta = _compute_delta(left_gaze)
    right_gaze_delta = _compute_delta(right_gaze)
    left_gaze_signed_delta = _compute_delta(left_gaze_signed)
    right_gaze_signed_delta = _compute_delta(right_gaze_signed)
    vergence_gaze_delta = _compute_delta(vergence_gaze)
    vergence_gaze_signed_delta = _compute_delta(vergence_gaze_signed)
    left_nasal_gaze_delta = _compute_delta(left_nasal_gaze)
    right_nasal_gaze_delta = _compute_delta(right_nasal_gaze)
    mean_eye_vergence_gaze_delta = _compute_delta(mean_eye_vergence_gaze)
    version_gaze_delta = _compute_delta(version_gaze)
    left_centroid_delta = _compute_delta(left_centroid)
    right_centroid_delta = _compute_delta(right_centroid)
    vergence_centroid_delta = _compute_delta(vergence_centroid)

    left_delta_smoothed = _compute_delta(left_smoothed)
    right_delta_smoothed = _compute_delta(right_smoothed)
    vergence_delta_smoothed = _compute_delta(vergence_smoothed)
    left_signed_delta_smoothed = _compute_delta(left_signed_smoothed)
    right_signed_delta_smoothed = _compute_delta(right_signed_smoothed)
    vergence_signed_delta_smoothed = _compute_delta(vergence_signed_smoothed)
    version_delta_smoothed = _compute_delta(version_smoothed)
    left_eye_angle_delta_smoothed = _compute_delta(left_eye_angle_smoothed)
    right_eye_angle_delta_smoothed = _compute_delta(right_eye_angle_smoothed)
    vergence_eye_angle_delta_smoothed = _compute_delta(vergence_eye_angle_smoothed)
    left_minor_delta_smoothed = _compute_delta(left_minor_signed_smoothed)
    right_minor_delta_smoothed = _compute_delta(right_minor_signed_smoothed)
    vergence_minor_delta_smoothed = _compute_delta(vergence_minor_signed_smoothed)
    version_minor_delta_smoothed = _compute_delta(version_minor_smoothed)
    left_gaze_delta_smoothed = _compute_delta(left_gaze_smoothed)
    right_gaze_delta_smoothed = _compute_delta(right_gaze_smoothed)
    left_gaze_signed_delta_smoothed = _compute_delta(left_gaze_signed_smoothed)
    right_gaze_signed_delta_smoothed = _compute_delta(right_gaze_signed_smoothed)
    vergence_gaze_delta_smoothed = _compute_delta(vergence_gaze_smoothed)
    vergence_gaze_signed_delta_smoothed = _compute_delta(vergence_gaze_signed_smoothed)
    left_nasal_gaze_delta_smoothed = _compute_delta(left_nasal_gaze_smoothed)
    right_nasal_gaze_delta_smoothed = _compute_delta(right_nasal_gaze_smoothed)
    mean_eye_vergence_gaze_delta_smoothed = _compute_delta(mean_eye_vergence_gaze_smoothed)
    version_gaze_delta_smoothed = _compute_delta(version_gaze_smoothed)
    left_centroid_delta_smoothed = _compute_delta(left_centroid_smoothed)
    right_centroid_delta_smoothed = _compute_delta(right_centroid_smoothed)
    vergence_centroid_delta_smoothed = _compute_delta(vergence_centroid_smoothed)

    frame_arrays, frame_valid, frame_reason = _project_detection_arrays_to_frames(
        frame_indices,
        num_frames=num_frames,
        valid_frame=valid_frame,
        reason_codes=reason_codes,
        arrays={
            "left": left_angles,
            "right": right_angles,
            "vergence": vergence,
            "vergence_signed": vergence_signed,
            "vergence_major_signed": vergence_major_signed,
            "left_eye_angle": left_eye_angle,
            "right_eye_angle": right_eye_angle,
            "vergence_eye_angle": vergence_eye_angle,
            "vergence_signed_minor": vergence_minor_signed,
            "version": version,
            "version_major": version_major,
            "version_minor": version_minor,
            "left_gaze": left_gaze,
            "right_gaze": right_gaze,
            "left_gaze_signed": left_gaze_signed,
            "right_gaze_signed": right_gaze_signed,
            "vergence_gaze": vergence_gaze,
            "vergence_gaze_signed": vergence_gaze_signed,
            "left_nasal_gaze": left_nasal_gaze,
            "right_nasal_gaze": right_nasal_gaze,
            "mean_eye_vergence_gaze": mean_eye_vergence_gaze,
            "version_gaze": version_gaze,
            "left_centroid": left_centroid,
            "right_centroid": right_centroid,
            "vergence_centroid": vergence_centroid,
        },
    )
    frame_left = frame_arrays["left"]
    frame_right = frame_arrays["right"]
    frame_vergence = frame_arrays["vergence"]
    frame_vergence_signed = frame_arrays["vergence_signed"]
    frame_vergence_major_signed = frame_arrays["vergence_major_signed"]
    frame_left_eye_angle = frame_arrays["left_eye_angle"]
    frame_right_eye_angle = frame_arrays["right_eye_angle"]
    frame_vergence_eye_angle = frame_arrays["vergence_eye_angle"]
    frame_vergence_signed_minor = frame_arrays["vergence_signed_minor"]
    frame_version = frame_arrays["version"]
    frame_version_major = frame_arrays["version_major"]
    frame_version_minor = frame_arrays["version_minor"]
    frame_left_gaze = frame_arrays["left_gaze"]
    frame_right_gaze = frame_arrays["right_gaze"]
    frame_left_gaze_signed = frame_arrays["left_gaze_signed"]
    frame_right_gaze_signed = frame_arrays["right_gaze_signed"]
    frame_vergence_gaze = frame_arrays["vergence_gaze"]
    frame_vergence_gaze_signed = frame_arrays["vergence_gaze_signed"]
    frame_left_nasal_gaze = frame_arrays["left_nasal_gaze"]
    frame_right_nasal_gaze = frame_arrays["right_nasal_gaze"]
    frame_mean_eye_vergence_gaze = frame_arrays["mean_eye_vergence_gaze"]
    frame_version_gaze = frame_arrays["version_gaze"]
    frame_left_centroid = frame_arrays["left_centroid"]
    frame_right_centroid = frame_arrays["right_centroid"]
    frame_vergence_centroid = frame_arrays["vergence_centroid"]
    frame_major_axis_marginal = _project_detection_bool_to_frames(
        frame_indices,
        num_frames=num_frames,
        values=major_axis_marginal,
    )

    frame_smooth_window = _resolve_smoothing_window(num_frames, window_setting)
    if frame_smooth_window:
        frame_left_smoothed = _smooth_signal(frame_left, frame_smooth_window).astype(np.float32, copy=False)
        frame_right_smoothed = _smooth_signal(frame_right, frame_smooth_window).astype(np.float32, copy=False)
        frame_vergence_smoothed = _smooth_signal(frame_vergence, frame_smooth_window).astype(np.float32, copy=False)
        frame_vergence_signed_smoothed = _smooth_signal(frame_vergence_signed, frame_smooth_window).astype(np.float32, copy=False)
        frame_vergence_major_signed_smoothed = _smooth_signal(frame_vergence_major_signed, frame_smooth_window).astype(np.float32, copy=False)
        frame_left_eye_angle_smoothed = _smooth_signal(frame_left_eye_angle, frame_smooth_window).astype(np.float32, copy=False)
        frame_right_eye_angle_smoothed = _smooth_signal(frame_right_eye_angle, frame_smooth_window).astype(np.float32, copy=False)
        frame_vergence_eye_angle_smoothed = _smooth_signal(frame_vergence_eye_angle, frame_smooth_window).astype(np.float32, copy=False)
        frame_version_smoothed = _smooth_signal(frame_version, frame_smooth_window).astype(np.float32, copy=False)
        frame_version_major_smoothed = _smooth_signal(frame_version_major, frame_smooth_window).astype(np.float32, copy=False)
        frame_vergence_minor_signed_smoothed = _smooth_signal(frame_vergence_signed_minor, frame_smooth_window).astype(np.float32, copy=False)
        frame_version_minor_smoothed = _smooth_signal(frame_version_minor, frame_smooth_window).astype(np.float32, copy=False)
        frame_left_gaze_smoothed = _smooth_signal(frame_left_gaze, frame_smooth_window).astype(np.float32, copy=False)
        frame_right_gaze_smoothed = _smooth_signal(frame_right_gaze, frame_smooth_window).astype(np.float32, copy=False)
        frame_left_gaze_signed_smoothed = _smooth_signal(frame_left_gaze_signed, frame_smooth_window).astype(np.float32, copy=False)
        frame_right_gaze_signed_smoothed = _smooth_signal(frame_right_gaze_signed, frame_smooth_window).astype(np.float32, copy=False)
        frame_vergence_gaze_smoothed = _smooth_signal(frame_vergence_gaze, frame_smooth_window).astype(np.float32, copy=False)
        frame_vergence_gaze_signed_smoothed = _smooth_signal(frame_vergence_gaze_signed, frame_smooth_window).astype(np.float32, copy=False)
        frame_left_nasal_gaze_smoothed = _smooth_signal(frame_left_nasal_gaze, frame_smooth_window).astype(np.float32, copy=False)
        frame_right_nasal_gaze_smoothed = _smooth_signal(frame_right_nasal_gaze, frame_smooth_window).astype(np.float32, copy=False)
        frame_mean_eye_vergence_gaze_smoothed = _smooth_signal(frame_mean_eye_vergence_gaze, frame_smooth_window).astype(np.float32, copy=False)
        frame_version_gaze_smoothed = _smooth_signal(frame_version_gaze, frame_smooth_window).astype(np.float32, copy=False)
        frame_left_centroid_smoothed = _smooth_signal(frame_left_centroid, frame_smooth_window).astype(np.float32, copy=False)
        frame_right_centroid_smoothed = _smooth_signal(frame_right_centroid, frame_smooth_window).astype(np.float32, copy=False)
        frame_vergence_centroid_smoothed = _smooth_signal(frame_vergence_centroid, frame_smooth_window).astype(np.float32, copy=False)
    else:
        frame_left_smoothed = np.array(frame_left, copy=True)
        frame_right_smoothed = np.array(frame_right, copy=True)
        frame_vergence_smoothed = np.array(frame_vergence, copy=True)
        frame_vergence_signed_smoothed = np.array(frame_vergence_signed, copy=True)
        frame_vergence_major_signed_smoothed = np.array(frame_vergence_major_signed, copy=True)
        frame_left_eye_angle_smoothed = np.array(frame_left_eye_angle, copy=True)
        frame_right_eye_angle_smoothed = np.array(frame_right_eye_angle, copy=True)
        frame_vergence_eye_angle_smoothed = np.array(frame_vergence_eye_angle, copy=True)
        frame_version_smoothed = np.array(frame_version, copy=True)
        frame_version_major_smoothed = np.array(frame_version_major, copy=True)
        frame_vergence_minor_signed_smoothed = np.array(frame_vergence_signed_minor, copy=True)
        frame_version_minor_smoothed = np.array(frame_version_minor, copy=True)
        frame_left_gaze_smoothed = np.array(frame_left_gaze, copy=True)
        frame_right_gaze_smoothed = np.array(frame_right_gaze, copy=True)
        frame_left_gaze_signed_smoothed = np.array(frame_left_gaze_signed, copy=True)
        frame_right_gaze_signed_smoothed = np.array(frame_right_gaze_signed, copy=True)
        frame_vergence_gaze_smoothed = np.array(frame_vergence_gaze, copy=True)
        frame_vergence_gaze_signed_smoothed = np.array(frame_vergence_gaze_signed, copy=True)
        frame_left_nasal_gaze_smoothed = np.array(frame_left_nasal_gaze, copy=True)
        frame_right_nasal_gaze_smoothed = np.array(frame_right_nasal_gaze, copy=True)
        frame_mean_eye_vergence_gaze_smoothed = np.array(frame_mean_eye_vergence_gaze, copy=True)
        frame_version_gaze_smoothed = np.array(frame_version_gaze, copy=True)
        frame_left_centroid_smoothed = np.array(frame_left_centroid, copy=True)
        frame_right_centroid_smoothed = np.array(frame_right_centroid, copy=True)
        frame_vergence_centroid_smoothed = np.array(frame_vergence_centroid, copy=True)

    if mask_quality_gated:
        _remask_mask_quality_gated(
            frame_reason,
            base={
                "left": (frame_left, frame_left_eye_angle, frame_left_gaze,
                         frame_left_gaze_signed, frame_left_nasal_gaze),
                "right": (frame_right, frame_right_eye_angle, frame_right_gaze,
                          frame_right_gaze_signed, frame_right_nasal_gaze),
                "two_eye": (frame_vergence, frame_vergence_signed,
                            frame_vergence_major_signed, frame_vergence_eye_angle,
                            frame_vergence_signed_minor, frame_version, frame_version_major,
                            frame_version_minor, frame_vergence_gaze,
                            frame_vergence_gaze_signed, frame_mean_eye_vergence_gaze,
                            frame_version_gaze),
            },
            filtered={
                "left": (frame_left_smoothed, frame_left_eye_angle_smoothed,
                         frame_left_gaze_smoothed, frame_left_gaze_signed_smoothed,
                         frame_left_nasal_gaze_smoothed),
                "right": (frame_right_smoothed, frame_right_eye_angle_smoothed,
                          frame_right_gaze_smoothed, frame_right_gaze_signed_smoothed,
                          frame_right_nasal_gaze_smoothed),
                "two_eye": (frame_vergence_smoothed, frame_vergence_signed_smoothed,
                            frame_vergence_major_signed_smoothed,
                            frame_vergence_eye_angle_smoothed, frame_version_smoothed,
                            frame_version_major_smoothed,
                            frame_vergence_minor_signed_smoothed,
                            frame_version_minor_smoothed, frame_vergence_gaze_smoothed,
                            frame_vergence_gaze_signed_smoothed,
                            frame_mean_eye_vergence_gaze_smoothed,
                            frame_version_gaze_smoothed),
            },
        )

    frame_left_delta = _compute_delta(frame_left)
    frame_right_delta = _compute_delta(frame_right)
    frame_vergence_delta = _compute_delta(frame_vergence)
    frame_vergence_signed_delta = _compute_delta(frame_vergence_signed)
    frame_vergence_major_delta = _compute_delta(frame_vergence_major_signed)
    frame_left_eye_angle_delta = _compute_delta(frame_left_eye_angle)
    frame_right_eye_angle_delta = _compute_delta(frame_right_eye_angle)
    frame_vergence_eye_angle_delta = _compute_delta(frame_vergence_eye_angle)
    frame_vergence_minor_delta = _compute_delta(frame_vergence_signed_minor)
    frame_version_delta = _compute_delta(frame_version)
    frame_version_major_delta = _compute_delta(frame_version_major)
    frame_version_minor_delta = _compute_delta(frame_version_minor)
    frame_left_gaze_delta = _compute_delta(frame_left_gaze)
    frame_right_gaze_delta = _compute_delta(frame_right_gaze)
    frame_left_gaze_signed_delta = _compute_delta(frame_left_gaze_signed)
    frame_right_gaze_signed_delta = _compute_delta(frame_right_gaze_signed)
    frame_vergence_gaze_delta = _compute_delta(frame_vergence_gaze)
    frame_vergence_gaze_signed_delta = _compute_delta(frame_vergence_gaze_signed)
    frame_left_nasal_gaze_delta = _compute_delta(frame_left_nasal_gaze)
    frame_right_nasal_gaze_delta = _compute_delta(frame_right_nasal_gaze)
    frame_mean_eye_vergence_gaze_delta = _compute_delta(frame_mean_eye_vergence_gaze)
    frame_version_gaze_delta = _compute_delta(frame_version_gaze)
    frame_left_centroid_delta = _compute_delta(frame_left_centroid)
    frame_right_centroid_delta = _compute_delta(frame_right_centroid)
    frame_vergence_centroid_delta = _compute_delta(frame_vergence_centroid)

    frame_left_delta_smoothed = _compute_delta(frame_left_smoothed)
    frame_right_delta_smoothed = _compute_delta(frame_right_smoothed)
    frame_vergence_delta_smoothed = _compute_delta(frame_vergence_smoothed)
    frame_vergence_signed_delta_smoothed = _compute_delta(frame_vergence_signed_smoothed)
    frame_vergence_major_delta_smoothed = _compute_delta(frame_vergence_major_signed_smoothed)
    frame_left_eye_angle_delta_smoothed = _compute_delta(frame_left_eye_angle_smoothed)
    frame_right_eye_angle_delta_smoothed = _compute_delta(frame_right_eye_angle_smoothed)
    frame_vergence_eye_angle_delta_smoothed = _compute_delta(frame_vergence_eye_angle_smoothed)
    frame_vergence_minor_delta_smoothed = _compute_delta(frame_vergence_minor_signed_smoothed)
    frame_version_delta_smoothed = _compute_delta(frame_version_smoothed)
    frame_version_major_delta_smoothed = _compute_delta(frame_version_major_smoothed)
    frame_version_minor_delta_smoothed = _compute_delta(frame_version_minor_smoothed)
    frame_left_gaze_delta_smoothed = _compute_delta(frame_left_gaze_smoothed)
    frame_right_gaze_delta_smoothed = _compute_delta(frame_right_gaze_smoothed)
    frame_left_gaze_signed_delta_smoothed = _compute_delta(frame_left_gaze_signed_smoothed)
    frame_right_gaze_signed_delta_smoothed = _compute_delta(frame_right_gaze_signed_smoothed)
    frame_vergence_gaze_delta_smoothed = _compute_delta(frame_vergence_gaze_smoothed)
    frame_vergence_gaze_signed_delta_smoothed = _compute_delta(frame_vergence_gaze_signed_smoothed)
    frame_left_nasal_gaze_delta_smoothed = _compute_delta(frame_left_nasal_gaze_smoothed)
    frame_right_nasal_gaze_delta_smoothed = _compute_delta(frame_right_nasal_gaze_smoothed)
    frame_mean_eye_vergence_gaze_delta_smoothed = _compute_delta(frame_mean_eye_vergence_gaze_smoothed)
    frame_version_gaze_delta_smoothed = _compute_delta(frame_version_gaze_smoothed)
    frame_left_centroid_delta_smoothed = _compute_delta(frame_left_centroid_smoothed)
    frame_right_centroid_delta_smoothed = _compute_delta(frame_right_centroid_smoothed)
    frame_vergence_centroid_delta_smoothed = _compute_delta(frame_vergence_centroid_smoothed)

    angles_group = run_group.require_group("angles")
    roi_group = angles_group.require_group("roi")
    frame_group = angles_group.require_group("frame")

    _prepare_output_arrays(
        roi_group,
        [
            ("left_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_signed_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_signed_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_signed_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_signed_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_signed_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_signed_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_signed_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_signed_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_eye_angle_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_eye_angle_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_eye_angle_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_eye_angle_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_eye_angle_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_eye_angle_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_eye_angle_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_eye_angle_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_eye_angle_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_eye_angle_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_eye_angle_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_eye_angle_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_signed_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_signed_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_signed_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_signed_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("version_deg", (total_detections,), (chunk_len,), "f4"),
            ("version_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("version_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("version_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_minor_signed_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_minor_signed_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_minor_signed_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_minor_signed_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_minor_signed_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_minor_signed_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_minor_signed_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_minor_signed_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_minor_signed_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_minor_signed_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_minor_signed_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_minor_signed_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("version_minor_deg", (total_detections,), (chunk_len,), "f4"),
            ("version_minor_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("version_minor_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("version_minor_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_gaze_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_gaze_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_gaze_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_gaze_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_gaze_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_gaze_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_gaze_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_gaze_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_gaze_signed_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_gaze_signed_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_gaze_signed_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_gaze_signed_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_gaze_signed_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_gaze_signed_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_gaze_signed_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_gaze_signed_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_signed_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_signed_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_signed_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_signed_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_nasal_gaze_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_nasal_gaze_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_nasal_gaze_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_nasal_gaze_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_nasal_gaze_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_nasal_gaze_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_nasal_gaze_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_nasal_gaze_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("mean_eye_vergence_gaze_deg", (total_detections,), (chunk_len,), "f4"),
            ("mean_eye_vergence_gaze_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("mean_eye_vergence_gaze_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("mean_eye_vergence_gaze_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("version_gaze_deg", (total_detections,), (chunk_len,), "f4"),
            ("version_gaze_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("version_gaze_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("version_gaze_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_speed_deg_s", (total_detections,), (chunk_len,), "f4"),
            ("right_speed_deg_s", (total_detections,), (chunk_len,), "f4"),
            ("vergence_speed_deg_s", (total_detections,), (chunk_len,), "f4"),
            ("vergence_signed_speed_deg_s", (total_detections,), (chunk_len,), "f4"),
            ("version_speed_deg_s", (total_detections,), (chunk_len,), "f4"),
            ("left_gaze_speed_deg_s", (total_detections,), (chunk_len,), "f4"),
            ("right_gaze_speed_deg_s", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_speed_deg_s", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_signed_speed_deg_s", (total_detections,), (chunk_len,), "f4"),
            ("version_gaze_speed_deg_s", (total_detections,), (chunk_len,), "f4"),
            ("mean_eye_vergence_gaze_speed_deg_s", (total_detections,), (chunk_len,), "f4"),
            ("left_accel_deg_s2", (total_detections,), (chunk_len,), "f4"),
            ("right_accel_deg_s2", (total_detections,), (chunk_len,), "f4"),
            ("vergence_accel_deg_s2", (total_detections,), (chunk_len,), "f4"),
            ("vergence_signed_accel_deg_s2", (total_detections,), (chunk_len,), "f4"),
            ("version_accel_deg_s2", (total_detections,), (chunk_len,), "f4"),
            ("left_gaze_accel_deg_s2", (total_detections,), (chunk_len,), "f4"),
            ("right_gaze_accel_deg_s2", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_accel_deg_s2", (total_detections,), (chunk_len,), "f4"),
            ("vergence_gaze_signed_accel_deg_s2", (total_detections,), (chunk_len,), "f4"),
            ("version_gaze_accel_deg_s2", (total_detections,), (chunk_len,), "f4"),
            ("mean_eye_vergence_gaze_accel_deg_s2", (total_detections,), (chunk_len,), "f4"),
            ("heading_deg", (total_detections,), (chunk_len,), "f4"),
            # Centroid-based eye-position angles
            ("left_centroid_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_centroid_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("left_centroid_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("left_centroid_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_centroid_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_centroid_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("right_centroid_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("right_centroid_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_centroid_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_centroid_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
            ("vergence_centroid_delta_deg", (total_detections,), (chunk_len,), "f4"),
            ("vergence_centroid_delta_deg_smoothed", (total_detections,), (chunk_len,), "f4"),
        ],
    )
    roi_group["left_deg_smoothed"][:] = left_smoothed
    roi_group["left_delta_deg"][:] = left_delta
    roi_group["left_delta_deg_smoothed"][:] = left_delta_smoothed
    roi_group["right_deg_smoothed"][:] = right_smoothed
    roi_group["right_delta_deg"][:] = right_delta
    roi_group["right_delta_deg_smoothed"][:] = right_delta_smoothed
    roi_group["vergence_deg_smoothed"][:] = vergence_smoothed
    roi_group["vergence_delta_deg"][:] = vergence_delta
    roi_group["vergence_delta_deg_smoothed"][:] = vergence_delta_smoothed
    roi_group["left_signed_deg_smoothed"][:] = left_signed_smoothed
    roi_group["left_signed_delta_deg"][:] = left_signed_delta
    roi_group["left_signed_delta_deg_smoothed"][:] = left_signed_delta_smoothed
    roi_group["right_signed_deg_smoothed"][:] = right_signed_smoothed
    roi_group["right_signed_delta_deg"][:] = right_signed_delta
    roi_group["right_signed_delta_deg_smoothed"][:] = right_signed_delta_smoothed
    roi_group["left_eye_angle_deg_smoothed"][:] = left_eye_angle_smoothed
    roi_group["left_eye_angle_delta_deg"][:] = left_eye_angle_delta
    roi_group["left_eye_angle_delta_deg_smoothed"][:] = left_eye_angle_delta_smoothed
    roi_group["right_eye_angle_deg_smoothed"][:] = right_eye_angle_smoothed
    roi_group["right_eye_angle_delta_deg"][:] = right_eye_angle_delta
    roi_group["right_eye_angle_delta_deg_smoothed"][:] = right_eye_angle_delta_smoothed
    roi_group["vergence_eye_angle_deg_smoothed"][:] = vergence_eye_angle_smoothed
    roi_group["vergence_eye_angle_delta_deg"][:] = vergence_eye_angle_delta
    roi_group["vergence_eye_angle_delta_deg_smoothed"][:] = vergence_eye_angle_delta_smoothed
    roi_group["vergence_signed_deg_smoothed"][:] = vergence_signed_smoothed
    roi_group["vergence_signed_delta_deg"][:] = vergence_signed_delta
    roi_group["vergence_signed_delta_deg_smoothed"][:] = vergence_signed_delta_smoothed
    roi_group["version_deg_smoothed"][:] = version_smoothed
    roi_group["version_delta_deg"][:] = version_delta
    roi_group["version_delta_deg_smoothed"][:] = version_delta_smoothed
    roi_group["left_minor_signed_deg_smoothed"][:] = left_minor_signed_smoothed
    roi_group["left_minor_signed_delta_deg"][:] = left_minor_delta
    roi_group["left_minor_signed_delta_deg_smoothed"][:] = left_minor_delta_smoothed
    roi_group["right_minor_signed_deg_smoothed"][:] = right_minor_signed_smoothed
    roi_group["right_minor_signed_delta_deg"][:] = right_minor_delta
    roi_group["right_minor_signed_delta_deg_smoothed"][:] = right_minor_delta_smoothed
    roi_group["vergence_minor_signed_deg_smoothed"][:] = vergence_minor_signed_smoothed
    roi_group["vergence_minor_signed_delta_deg"][:] = vergence_minor_delta
    roi_group["vergence_minor_signed_delta_deg_smoothed"][:] = vergence_minor_delta_smoothed
    roi_group["version_minor_deg_smoothed"][:] = version_minor_smoothed
    roi_group["version_minor_delta_deg"][:] = version_minor_delta
    roi_group["version_minor_delta_deg_smoothed"][:] = version_minor_delta_smoothed
    roi_group["left_gaze_deg_smoothed"][:] = left_gaze_smoothed
    roi_group["left_gaze_delta_deg"][:] = left_gaze_delta
    roi_group["left_gaze_delta_deg_smoothed"][:] = left_gaze_delta_smoothed
    roi_group["right_gaze_deg_smoothed"][:] = right_gaze_smoothed
    roi_group["right_gaze_delta_deg"][:] = right_gaze_delta
    roi_group["right_gaze_delta_deg_smoothed"][:] = right_gaze_delta_smoothed
    roi_group["left_gaze_signed_deg_smoothed"][:] = left_gaze_signed_smoothed
    roi_group["left_gaze_signed_delta_deg"][:] = left_gaze_signed_delta
    roi_group["left_gaze_signed_delta_deg_smoothed"][:] = left_gaze_signed_delta_smoothed
    roi_group["right_gaze_signed_deg_smoothed"][:] = right_gaze_signed_smoothed
    roi_group["right_gaze_signed_delta_deg"][:] = right_gaze_signed_delta
    roi_group["right_gaze_signed_delta_deg_smoothed"][:] = right_gaze_signed_delta_smoothed
    roi_group["vergence_gaze_deg_smoothed"][:] = vergence_gaze_smoothed
    roi_group["vergence_gaze_delta_deg"][:] = vergence_gaze_delta
    roi_group["vergence_gaze_delta_deg_smoothed"][:] = vergence_gaze_delta_smoothed
    roi_group["vergence_gaze_signed_deg_smoothed"][:] = vergence_gaze_signed_smoothed
    roi_group["vergence_gaze_signed_delta_deg"][:] = vergence_gaze_signed_delta
    roi_group["vergence_gaze_signed_delta_deg_smoothed"][:] = vergence_gaze_signed_delta_smoothed
    roi_group["left_nasal_gaze_deg_smoothed"][:] = left_nasal_gaze_smoothed
    roi_group["left_nasal_gaze_delta_deg"][:] = left_nasal_gaze_delta
    roi_group["left_nasal_gaze_delta_deg_smoothed"][:] = left_nasal_gaze_delta_smoothed
    roi_group["right_nasal_gaze_deg_smoothed"][:] = right_nasal_gaze_smoothed
    roi_group["right_nasal_gaze_delta_deg"][:] = right_nasal_gaze_delta
    roi_group["right_nasal_gaze_delta_deg_smoothed"][:] = right_nasal_gaze_delta_smoothed
    roi_group["mean_eye_vergence_gaze_deg_smoothed"][:] = mean_eye_vergence_gaze_smoothed
    roi_group["mean_eye_vergence_gaze_delta_deg"][:] = mean_eye_vergence_gaze_delta
    roi_group["mean_eye_vergence_gaze_delta_deg_smoothed"][:] = mean_eye_vergence_gaze_delta_smoothed
    roi_group["version_gaze_deg_smoothed"][:] = version_gaze_smoothed
    roi_group["version_gaze_delta_deg"][:] = version_gaze_delta
    roi_group["version_gaze_delta_deg_smoothed"][:] = version_gaze_delta_smoothed
    roi_group["left_speed_deg_s"][:] = left_speed
    roi_group["right_speed_deg_s"][:] = right_speed
    roi_group["vergence_speed_deg_s"][:] = vergence_speed
    roi_group["vergence_signed_speed_deg_s"][:] = vergence_signed_speed
    roi_group["version_speed_deg_s"][:] = version_speed
    roi_group["left_gaze_speed_deg_s"][:] = left_gaze_speed
    roi_group["right_gaze_speed_deg_s"][:] = right_gaze_speed
    roi_group["vergence_gaze_speed_deg_s"][:] = vergence_gaze_speed
    roi_group["vergence_gaze_signed_speed_deg_s"][:] = vergence_gaze_signed_speed
    roi_group["version_gaze_speed_deg_s"][:] = version_gaze_speed
    roi_group["mean_eye_vergence_gaze_speed_deg_s"][:] = mean_eye_vergence_gaze_speed
    roi_group["left_accel_deg_s2"][:] = left_accel
    roi_group["right_accel_deg_s2"][:] = right_accel
    roi_group["vergence_accel_deg_s2"][:] = vergence_accel
    roi_group["vergence_signed_accel_deg_s2"][:] = vergence_signed_accel
    roi_group["version_accel_deg_s2"][:] = version_accel
    roi_group["left_gaze_accel_deg_s2"][:] = left_gaze_accel
    roi_group["right_gaze_accel_deg_s2"][:] = right_gaze_accel
    roi_group["vergence_gaze_accel_deg_s2"][:] = vergence_gaze_accel
    roi_group["vergence_gaze_signed_accel_deg_s2"][:] = vergence_gaze_signed_accel
    roi_group["version_gaze_accel_deg_s2"][:] = version_gaze_accel
    roi_group["mean_eye_vergence_gaze_accel_deg_s2"][:] = mean_eye_vergence_gaze_accel
    # Centroid-based angles
    roi_group["left_centroid_deg_smoothed"][:] = left_centroid_smoothed
    roi_group["left_centroid_delta_deg"][:] = left_centroid_delta
    roi_group["left_centroid_delta_deg_smoothed"][:] = left_centroid_delta_smoothed
    roi_group["right_centroid_deg_smoothed"][:] = right_centroid_smoothed
    roi_group["right_centroid_delta_deg"][:] = right_centroid_delta
    roi_group["right_centroid_delta_deg_smoothed"][:] = right_centroid_delta_smoothed
    roi_group["vergence_centroid_deg_smoothed"][:] = vergence_centroid_smoothed
    roi_group["vergence_centroid_delta_deg"][:] = vergence_centroid_delta
    roi_group["vergence_centroid_delta_deg_smoothed"][:] = vergence_centroid_delta_smoothed

    _prepare_output_arrays(
        frame_group,
        [
            ("left_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("left_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_signed_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_signed_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_signed_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_signed_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_major_signed_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_major_signed_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_major_signed_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_major_signed_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("left_eye_angle_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_eye_angle_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("left_eye_angle_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_eye_angle_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_eye_angle_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_eye_angle_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_eye_angle_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_eye_angle_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_eye_angle_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_eye_angle_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_eye_angle_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_eye_angle_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_minor_signed_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_minor_signed_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_minor_signed_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_minor_signed_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("version_deg", (num_frames,), (frame_chunk,), "f4"),
            ("version_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("version_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("version_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("version_major_deg", (num_frames,), (frame_chunk,), "f4"),
            ("version_major_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("version_major_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("version_major_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("version_minor_deg", (num_frames,), (frame_chunk,), "f4"),
            ("version_minor_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("version_minor_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("version_minor_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("left_gaze_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_gaze_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("left_gaze_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_gaze_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_gaze_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_gaze_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_gaze_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_gaze_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("left_gaze_signed_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_gaze_signed_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("left_gaze_signed_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_gaze_signed_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_gaze_signed_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_gaze_signed_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_gaze_signed_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_gaze_signed_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_gaze_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_gaze_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_gaze_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_gaze_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_gaze_signed_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_gaze_signed_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_gaze_signed_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_gaze_signed_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("left_nasal_gaze_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_nasal_gaze_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("left_nasal_gaze_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_nasal_gaze_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_nasal_gaze_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_nasal_gaze_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_nasal_gaze_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_nasal_gaze_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("mean_eye_vergence_gaze_deg", (num_frames,), (frame_chunk,), "f4"),
            ("mean_eye_vergence_gaze_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("mean_eye_vergence_gaze_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("mean_eye_vergence_gaze_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("version_gaze_deg", (num_frames,), (frame_chunk,), "f4"),
            ("version_gaze_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("version_gaze_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("version_gaze_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            # Centroid-based eye-position angles
            ("left_centroid_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_centroid_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("left_centroid_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("left_centroid_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_centroid_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_centroid_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("right_centroid_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("right_centroid_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_centroid_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_centroid_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_centroid_delta_deg", (num_frames,), (frame_chunk,), "f4"),
            ("vergence_centroid_delta_deg_smoothed", (num_frames,), (frame_chunk,), "f4"),
        ],
    )
    if num_frames > 0:
        frame_group["left_deg"][:] = frame_left
        frame_group["left_deg_smoothed"][:] = frame_left_smoothed
        frame_group["left_delta_deg"][:] = frame_left_delta
        frame_group["left_delta_deg_smoothed"][:] = frame_left_delta_smoothed
        frame_group["right_deg"][:] = frame_right
        frame_group["right_deg_smoothed"][:] = frame_right_smoothed
        frame_group["right_delta_deg"][:] = frame_right_delta
        frame_group["right_delta_deg_smoothed"][:] = frame_right_delta_smoothed
        frame_group["vergence_deg"][:] = frame_vergence
        frame_group["vergence_deg_smoothed"][:] = frame_vergence_smoothed
        frame_group["vergence_delta_deg"][:] = frame_vergence_delta
        frame_group["vergence_delta_deg_smoothed"][:] = frame_vergence_delta_smoothed
        frame_group["vergence_signed_deg"][:] = frame_vergence_signed
        frame_group["vergence_signed_deg_smoothed"][:] = frame_vergence_signed_smoothed
        frame_group["vergence_signed_delta_deg"][:] = frame_vergence_signed_delta
        frame_group["vergence_signed_delta_deg_smoothed"][:] = frame_vergence_signed_delta_smoothed
        frame_group["vergence_major_signed_deg"][:] = frame_vergence_major_signed
        frame_group["vergence_major_signed_deg_smoothed"][:] = frame_vergence_major_signed_smoothed
        frame_group["vergence_major_signed_delta_deg"][:] = frame_vergence_major_delta
        frame_group["vergence_major_signed_delta_deg_smoothed"][:] = frame_vergence_major_delta_smoothed
        frame_group["left_eye_angle_deg"][:] = frame_left_eye_angle
        frame_group["left_eye_angle_deg_smoothed"][:] = frame_left_eye_angle_smoothed
        frame_group["left_eye_angle_delta_deg"][:] = frame_left_eye_angle_delta
        frame_group["left_eye_angle_delta_deg_smoothed"][:] = frame_left_eye_angle_delta_smoothed
        frame_group["right_eye_angle_deg"][:] = frame_right_eye_angle
        frame_group["right_eye_angle_deg_smoothed"][:] = frame_right_eye_angle_smoothed
        frame_group["right_eye_angle_delta_deg"][:] = frame_right_eye_angle_delta
        frame_group["right_eye_angle_delta_deg_smoothed"][:] = frame_right_eye_angle_delta_smoothed
        frame_group["vergence_eye_angle_deg"][:] = frame_vergence_eye_angle
        frame_group["vergence_eye_angle_deg_smoothed"][:] = frame_vergence_eye_angle_smoothed
        frame_group["vergence_eye_angle_delta_deg"][:] = frame_vergence_eye_angle_delta
        frame_group["vergence_eye_angle_delta_deg_smoothed"][:] = frame_vergence_eye_angle_delta_smoothed
        frame_group["vergence_minor_signed_deg"][:] = frame_vergence_signed_minor
        frame_group["vergence_minor_signed_deg_smoothed"][:] = frame_vergence_minor_signed_smoothed
        frame_group["vergence_minor_signed_delta_deg"][:] = frame_vergence_minor_delta
        frame_group["vergence_minor_signed_delta_deg_smoothed"][:] = frame_vergence_minor_delta_smoothed
        frame_group["version_deg"][:] = frame_version
        frame_group["version_deg_smoothed"][:] = frame_version_smoothed
        frame_group["version_delta_deg"][:] = frame_version_delta
        frame_group["version_delta_deg_smoothed"][:] = frame_version_delta_smoothed
        frame_group["version_major_deg"][:] = frame_version_major
        frame_group["version_major_deg_smoothed"][:] = frame_version_major_smoothed
        frame_group["version_major_delta_deg"][:] = frame_version_major_delta
        frame_group["version_major_delta_deg_smoothed"][:] = frame_version_major_delta_smoothed
        frame_group["version_minor_deg"][:] = frame_version_minor
        frame_group["version_minor_deg_smoothed"][:] = frame_version_minor_smoothed
        frame_group["version_minor_delta_deg"][:] = frame_version_minor_delta
        frame_group["version_minor_delta_deg_smoothed"][:] = frame_version_minor_delta_smoothed
        frame_group["left_gaze_deg"][:] = frame_left_gaze
        frame_group["left_gaze_deg_smoothed"][:] = frame_left_gaze_smoothed
        frame_group["left_gaze_delta_deg"][:] = frame_left_gaze_delta
        frame_group["left_gaze_delta_deg_smoothed"][:] = frame_left_gaze_delta_smoothed
        frame_group["right_gaze_deg"][:] = frame_right_gaze
        frame_group["right_gaze_deg_smoothed"][:] = frame_right_gaze_smoothed
        frame_group["right_gaze_delta_deg"][:] = frame_right_gaze_delta
        frame_group["right_gaze_delta_deg_smoothed"][:] = frame_right_gaze_delta_smoothed
        frame_group["left_gaze_signed_deg"][:] = frame_left_gaze_signed
        frame_group["left_gaze_signed_deg_smoothed"][:] = frame_left_gaze_signed_smoothed
        frame_group["left_gaze_signed_delta_deg"][:] = frame_left_gaze_signed_delta
        frame_group["left_gaze_signed_delta_deg_smoothed"][:] = frame_left_gaze_signed_delta_smoothed
        frame_group["right_gaze_signed_deg"][:] = frame_right_gaze_signed
        frame_group["right_gaze_signed_deg_smoothed"][:] = frame_right_gaze_signed_smoothed
        frame_group["right_gaze_signed_delta_deg"][:] = frame_right_gaze_signed_delta
        frame_group["right_gaze_signed_delta_deg_smoothed"][:] = frame_right_gaze_signed_delta_smoothed
        frame_group["vergence_gaze_deg"][:] = frame_vergence_gaze
        frame_group["vergence_gaze_deg_smoothed"][:] = frame_vergence_gaze_smoothed
        frame_group["vergence_gaze_delta_deg"][:] = frame_vergence_gaze_delta
        frame_group["vergence_gaze_delta_deg_smoothed"][:] = frame_vergence_gaze_delta_smoothed
        frame_group["vergence_gaze_signed_deg"][:] = frame_vergence_gaze_signed
        frame_group["vergence_gaze_signed_deg_smoothed"][:] = frame_vergence_gaze_signed_smoothed
        frame_group["vergence_gaze_signed_delta_deg"][:] = frame_vergence_gaze_signed_delta
        frame_group["vergence_gaze_signed_delta_deg_smoothed"][:] = frame_vergence_gaze_signed_delta_smoothed
        frame_group["left_nasal_gaze_deg"][:] = frame_left_nasal_gaze
        frame_group["left_nasal_gaze_deg_smoothed"][:] = frame_left_nasal_gaze_smoothed
        frame_group["left_nasal_gaze_delta_deg"][:] = frame_left_nasal_gaze_delta
        frame_group["left_nasal_gaze_delta_deg_smoothed"][:] = frame_left_nasal_gaze_delta_smoothed
        frame_group["right_nasal_gaze_deg"][:] = frame_right_nasal_gaze
        frame_group["right_nasal_gaze_deg_smoothed"][:] = frame_right_nasal_gaze_smoothed
        frame_group["right_nasal_gaze_delta_deg"][:] = frame_right_nasal_gaze_delta
        frame_group["right_nasal_gaze_delta_deg_smoothed"][:] = frame_right_nasal_gaze_delta_smoothed
        frame_group["mean_eye_vergence_gaze_deg"][:] = frame_mean_eye_vergence_gaze
        frame_group["mean_eye_vergence_gaze_deg_smoothed"][:] = frame_mean_eye_vergence_gaze_smoothed
        frame_group["mean_eye_vergence_gaze_delta_deg"][:] = frame_mean_eye_vergence_gaze_delta
        frame_group["mean_eye_vergence_gaze_delta_deg_smoothed"][:] = frame_mean_eye_vergence_gaze_delta_smoothed
        frame_group["version_gaze_deg"][:] = frame_version_gaze
        frame_group["version_gaze_deg_smoothed"][:] = frame_version_gaze_smoothed
        frame_group["version_gaze_delta_deg"][:] = frame_version_gaze_delta
        frame_group["version_gaze_delta_deg_smoothed"][:] = frame_version_gaze_delta_smoothed
        # Centroid-based angles
        frame_group["left_centroid_deg"][:] = frame_left_centroid
        frame_group["left_centroid_deg_smoothed"][:] = frame_left_centroid_smoothed
        frame_group["left_centroid_delta_deg"][:] = frame_left_centroid_delta
        frame_group["left_centroid_delta_deg_smoothed"][:] = frame_left_centroid_delta_smoothed
        frame_group["right_centroid_deg"][:] = frame_right_centroid
        frame_group["right_centroid_deg_smoothed"][:] = frame_right_centroid_smoothed
        frame_group["right_centroid_delta_deg"][:] = frame_right_centroid_delta
        frame_group["right_centroid_delta_deg_smoothed"][:] = frame_right_centroid_delta_smoothed
        frame_group["vergence_centroid_deg"][:] = frame_vergence_centroid
        frame_group["vergence_centroid_deg_smoothed"][:] = frame_vergence_centroid_smoothed
        frame_group["vergence_centroid_delta_deg"][:] = frame_vergence_centroid_delta
        frame_group["vergence_centroid_delta_deg_smoothed"][:] = frame_vergence_centroid_delta_smoothed

    qa_group = run_group.require_group("qa")
    qa_roi = qa_group.require_group("roi")
    qa_frame = qa_group.require_group("frame")

    _prepare_output_arrays(
        qa_roi,
        [
            ("valid_left", (total_detections,), (chunk_len,), "bool"),
            ("valid_right", (total_detections,), (chunk_len,), "bool"),
            ("valid_frame", (total_detections,), (chunk_len,), "bool"),
            ("reason_codes", (total_detections,), (chunk_len,), "u2"),
            ("left_major_axis_marginal", (total_detections,), (chunk_len,), "bool"),
            ("right_major_axis_marginal", (total_detections,), (chunk_len,), "bool"),
            ("major_axis_marginal", (total_detections,), (chunk_len,), "bool"),
        ],
    )

    _prepare_output_arrays(
        qa_frame,
        [
            ("valid_frame", (num_frames,), (frame_chunk,), "bool"),
            ("reason_codes", (num_frames,), (frame_chunk,), "u2"),
            ("major_axis_marginal", (num_frames,), (frame_chunk,), "bool"),
        ],
    )
    if num_frames > 0:
        qa_frame["valid_frame"][:] = frame_valid
        qa_frame["reason_codes"][:] = frame_reason
        qa_frame["major_axis_marginal"][:] = frame_major_axis_marginal

    support_group = run_group.require_group("support")
    storage_entries = eye_angle_storage_entries_by_path(storage_plan)
    _prepare_output_arrays(
        support_group,
        [
            ("instance_key", (total_detections,), (chunk_len,), "u8"),
            (
                "source_acquisition_frame_index",
                (total_detections,),
                (chunk_len,),
                "i8",
            ),
            ("frame_indices", (total_detections,), (chunk_len,), "i8"),
            ("time_seconds", (total_detections,), (chunk_len,), "f4"),
            ("ellipse_major", (total_detections,), (chunk_len,), "f4"),
            ("ellipse_minor", (total_detections,), (chunk_len,), "f4"),
            ("ellipse_ratio", (total_detections,), (chunk_len,), "f4"),
        ],
        storage_entries=storage_entries,
        path_prefix="support",
    )

    if num_frames > 0 and fps:
        frame_time = np.arange(num_frames, dtype=np.float32) / float(fps)
        if "frame_time_seconds" in support_group:
            del support_group["frame_time_seconds"]
        frame_time_entry = storage_entries.get("support/frame_time_seconds")
        if frame_time_entry is not None:
            create_eye_angle_array_from_entry(
                support_group,
                name="frame_time_seconds",
                entry=frame_time_entry,
                data=frame_time,
            )
        else:
            support_group.create_array(
                "frame_time_seconds",
                data=frame_time,
                chunks=(frame_chunk,),
                overwrite=True,
            )

    phase_seconds["derived_trace_and_frame_materialization"] = float(
        time.perf_counter() - derived_materialization_started
    )
    if output_layout == EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2:
        if fps is None or not np.isfinite(float(fps)) or float(fps) <= 0.0:
            raise ValueError(
                "Maintained compact eye-angle v7 requires a positive finite fps."
            )
        compact_packing_started = time.perf_counter()
        _write_compact_dense_layout(
            run_group,
            total_detections=total_detections,
            num_frames=num_frames,
            chunk_len=chunk_len,
            frame_chunk=frame_chunk,
            dense_chunk_rows=int(args.dense_chunk_rows),
            dense_chunk_columns=int(args.dense_chunk_columns),
            enforce_current_schema=True,
            storage_plan=storage_plan,
            median_filtered=median_contract is not None,
            median_window_frames=(
                int(median_contract["window_frames"]) if median_contract else 0
            ),
            median_min_finite=(
                int(median_contract["min_finite"]) if median_contract else 0
            ),
            moment_equivalent_ellipses=is_moment_equivalent_ellipse_method_version(
                method_version
            ),
        )
        phase_seconds["compact_dense_packing"] = float(
            time.perf_counter() - compact_packing_started
        )

    worker_chunk_summed_seconds = {
        key: float(sum(float(item.get(key, 0.0)) for item in chunk_timings))
        for key in ("read_seconds", "compute_seconds", "write_seconds", "total_seconds")
    }

    duration_seconds = float(time.perf_counter() - stage_start)
    rows_per_second = float(total_detections / duration_seconds) if duration_seconds > 0.0 else float("inf")
    timing_summary = {
        "total_detections": int(total_detections),
        "duration_seconds": duration_seconds,
        "rows_per_second": rows_per_second,
        "execution_backend": backend,
        "dask_scheduler": scheduler_key,
        "dask_num_workers": int(args.num_workers) if args.num_workers is not None else None,
        "dask_chunk_size": int(chunk_size),
        "dask_version": getattr(dask, "__version__", "unknown"),
        "chunk_count": len(chunks),
        "chunk_timing_count": len(chunk_timings),
        "phase_seconds": phase_seconds,
        "worker_chunk_summed_seconds": worker_chunk_summed_seconds,
    }
    smoothing_window_source = (
        "cli_override" if smoothing_window_param is not None else "module_default"
    )

    # Close the staged-source metadata/authority window after every worker read
    # and before completion.  Payload equality is already established by the
    # exact complete worker receipt-chunk set, so a separate whole-input
    # decoded rescan here would prove the same fact again.
    verified_root = _open_archive_for_eye_angle(args.zarr_path)
    verified_context = _resolve_eye_angle_inputs(
        verified_root,
        subject_shape_run=(
            eye_geometry.run_name
            if eye_geometry.stage_group == EYE_GEOMETRY_STAGE_SUBJECT_SHAPE
            else None
        ),
        refined_subject_run=(
            eye_geometry.run_name
            if eye_geometry.stage_group == EYE_GEOMETRY_STAGE_REFINED_SUBJECT
            else None
        ),
        keypoint_run=(
            keypoint_run_name
            if context.keypoint_source_mode == EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
            else None
        ),
        diagnostic_refined_keypoint_run=(
            keypoint_run_name
            if context.keypoint_source_mode
            == EYE_ANGLE_KEYPOINT_SOURCE_REFINED_DIAGNOSTIC
            else None
        ),
        _staged_subject_shape_authority=(
            _canonical_json_copy(staged_subject_shape_authority)
            if staged_input_integrity_receipt is not None
            else None
        ),
        _staged_keypoint_authority=(
            _canonical_json_copy(staged_keypoint_authority)
            if staged_input_integrity_receipt is not None
            else None
        ),
        _verify_staged_payload=(staged_input_integrity_receipt is None),
        method_version=method_version,
        eye_geometry_run=eye_geometry_run,
        _staged_eye_geometry_run_authority=(
            _canonical_json_copy(staged_eye_geometry_run_authority)
            if staged_eye_geometry_run_authority is not None
            else None
        ),
        allow_unverified_eye_geometry_pixels=allow_unverified_pixels,
        mask_quality_run=mask_quality_run,
        _staged_mask_quality_record=(
            _canonical_json_copy(staged_mask_quality_record)
            if staged_mask_quality_record is not None
            else None
        ),
        mask_quality_store=mask_quality_store,
        allow_custom_eye_geometry_pixel_provider=allow_custom_pixel_provider,
    )
    if staged_input_integrity_receipt is not None:
        verified_staged_receipt = (
            _validate_staged_eye_angle_input_integrity_receipt(
                verified_context,
                staged_input_integrity_receipt,
                verify_payload=False,
            )
        )
        if (
            verified_staged_receipt["record_sha256"]
            != staged_input_integrity_receipt["record_sha256"]
        ):
            raise RuntimeError(
                "Staged eye-angle input integrity receipt changed after source reads."
            )
        worker_input_attestation = _canonical_worker_input_attestation(
            worker_input_attestation,
            receipt=verified_staged_receipt,
        )
    verified_input_identity = _resolved_eye_angle_input_identity(verified_context)
    if verified_input_identity != initial_input_identity:
        raise RuntimeError(
            "Eye-angle source selection or contract changed after source reads; "
            "refusing to complete the run."
        )
    context = verified_context
    eye_geometry = context.eye_geometry

    source_contracts = json.loads(
        json.dumps(
            _eye_angle_source_contracts(verified_context),
            default=_to_serializable,
        )
    )
    algorithm_contract = json.loads(
        json.dumps(
            _eye_angle_algorithm_contract(
                verified_context,
                fps=fps,
                fps_source=fps_source,
                smoothing_window_requested=int(window_setting),
                smoothing_window_source=smoothing_window_source,
                detection_smoothing_window=int(detection_smooth_window),
                frame_smoothing_window=int(frame_smooth_window),
                **(
                    {
                        "median_window_ms": float(median_contract["window_ms"]),
                        "median_window_ms_source": str(
                            median_contract["window_ms_source"]
                        ),
                    }
                    if median_contract is not None
                    else {}
                ),
                **(
                    {
                        "mask_quality_body_frame_row_counts": (
                            mask_quality_body_frame_row_counts
                        )
                    }
                    if mask_quality_body_frame_row_counts is not None
                    else {}
                ),
            ),
            default=_to_serializable,
        )
    )
    run_group.attrs.update(
        {
            "status": "complete",
            "schema_id": EYE_ANGLE_RUN_SCHEMA_ID,
            "schema_version": (
                EYE_ANGLE_RUN_SCHEMA_VERSION
                if output_layout == EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2
                else EYE_ANGLE_LEGACY_RUN_SCHEMA_VERSION
            ),
            "layout": output_layout,
            **(
                {"storage_profile_request": storage_profile_id}
                if storage_candidate
                else {}
            ),
            "method": EYE_ANGLE_METHOD,
            "method_version": context.method_version,
            "row_axis": EYE_ANGLE_ROW_AXIS,
            "report_version": "2.0",
            "reason_code_map": eye_angle_reason_code_map(
                context.method_version, mask_quality_gated=mask_quality_gated
            ),
            # The source of the ellipses (the eye-geometry run on v7).
            **_flat_eye_geometry_source_attrs(context),
            # Gated runs only: names the admitted quality run, so the run's
            # lineage hash (built from flat source_* attrs) differs from an
            # ungated run of the same inputs.
            **(
                {"source_mask_quality_run": context.mask_quality.run_name}
                if mask_quality_gated
                else {}
            ),
            "source_subject_shape_run": eye_geometry.source_subject_shape_run,
            "source_refined_eye_run": eye_geometry.source_refined_eye_run,
            "source_refined_subject_masks_run": eye_geometry.source_refined_subject_run,
            "keypoint_source_mode": context.keypoint_source_mode,
            "source_base_keypoints_run": (
                context.keypoint_run_name
                if context.keypoint_source_mode
                == EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
                else context.source_kp_run_name
            ),
            "source_refined_keypoints_diagnostic_run": (
                context.keypoint_run_name
                if context.keypoint_source_mode
                == EYE_ANGLE_KEYPOINT_SOURCE_REFINED_DIAGNOSTIC
                else None
            ),
            "source_detection_success_path": context.detection_success_path,
            "source_instance_key_path": context.instance_key_path,
            "source_acquisition_frame_index_path": context.frame_indices_path,
            "source_frame_indices_path": context.frame_indices_path,
            "source_eye_geometry_authority_mode": source_authority_mode,
            "staged_input_integrity_receipt_sha256": (
                staged_input_integrity_receipt["record_sha256"]
                if staged_input_integrity_receipt is not None
                else None
            ),
            "staged_input_worker_attestation": (
                _canonical_json_copy(worker_input_attestation)
                if worker_input_attestation is not None
                else None
            ),
            "resolved_head_keypoint_indices": {
                key: int(value) for key, value in context.keypoint_indices.items()
            },
            "eye_angle_source_contracts": source_contracts,
            "eye_angle_algorithm_contract": algorithm_contract,
            "eye_angle_output_schema": _eye_angle_output_schema_for(
                context.method_version
            ),
            "eye_angle_variant_schema": _eye_angle_variant_schema(),
            **build_source_keypoints_attrs(
                (
                    context.keypoint_run_name
                    if context.keypoint_source_mode
                    == EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
                    else context.source_kp_run_name
                ),
                include_legacy_alias=False,
            ),
            **_eye_angle_body_frame_contract_attrs(
                context,
                source_keypoints_run=(
                    keypoint_run_name
                    if context.keypoint_source_mode
                    == EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
                    else None
                ),
                source_refined_keypoints_run=(
                    keypoint_run_name
                    if context.keypoint_source_mode
                    == EYE_ANGLE_KEYPOINT_SOURCE_REFINED_DIAGNOSTIC
                    else None
                ),
            ),
            "fps": float(fps) if fps else None,
            "fps_source": fps_source,
            "num_detections": int(total_detections),
            "num_frames": int(num_frames),
            "duration_seconds": duration_seconds,
            "rows_per_second": rows_per_second,
            "execution_backend": backend,
            "dask_scheduler": scheduler_key,
            "dask_num_workers": int(args.num_workers) if args.num_workers is not None else None,
            "dask_chunk_size": int(chunk_size),
            "dask_version": getattr(dask, "__version__", "unknown"),
            "eye_angle_timing_summary": json.loads(json.dumps(timing_summary, default=_to_serializable)),
            "valid_detection_fraction": float(valid_frame.sum() / total_detections) if total_detections else 0.0,
            "valid_frame_fraction": float(frame_valid.sum() / num_frames) if num_frames else 0.0,
            "circularity_reject_ratio": float(ELLIPSE_CIRCULARITY_THRESHOLD),
            "major_axis_marginal_dot_threshold": float(MAJOR_AXIS_MARGINAL_DOT_THRESHOLD),
            **_eye_angle_definition_attrs_for(context.method_version),
            "schema_migration_note": (
                "v5 makes the resolved ellipse major axis the canonical eye-orientation "
                "representation and derives gaze/minor direction from that major axis without clipping."
            ),
            "angle_smoothing_method": "moving_average",
            "angle_smoothing_algorithm": (
                "nan_aware_centered_boxcar_finite_count_normalized"
            ),
            "angle_smoothing_window_detections": int(detection_smooth_window) if detection_smooth_window else None,
            "angle_smoothing_window_frames": int(frame_smooth_window) if frame_smooth_window else None,
            "angle_smoothing_window_requested": int(window_setting),
            "angle_smoothing_window_source": smoothing_window_source,
            "angle_delta_method": "absolute_adjacent_finite_difference",
            "angle_derivative_method": "backward_difference_to_previous_valid_sample",
            "angle_derivative_max_dt_seconds": float(DERIVATIVE_MAX_DT),
            # Centroid-based eye-position angles are auxiliary pose context.
            "centroid_angles": True,
            "centroid_angle_definition": "atan2(rotated_eye_vector_y, rotated_eye_vector_x) in fish frame",
            "centroid_vergence_definition": "abs(left_centroid_deg) + abs(right_centroid_deg)",
        }
    )
    if is_median_filtered_method_version(context.method_version):
        # v6 only: the stored median-filtered variant and its exact procedure
        # (the same block is in eye_angle_algorithm_contract.median_filter).
        assert median_contract is not None
        run_group.attrs.update(
            {
                "angle_median_window_ms": float(median_contract["window_ms"]),
                "angle_median_window_ms_source": median_contract["window_ms_source"],
                "angle_median_window_frames": int(median_contract["window_frames"]),
                "angle_median_min_finite": int(median_contract["min_finite"]),
                "eye_angle_median_filter": median_contract,
            }
        )
    if args.include_chunk_timings:
        run_group.attrs["eye_angle_chunk_timings"] = json.loads(json.dumps(chunk_timings, default=_to_serializable))
    provenance = {
        "script": "fisheye.analysis.eye_angle_analysis",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": get_git_info(),
        "algorithm_contract": algorithm_contract,
        "source_contracts": source_contracts,
        "execution": {
            "source_eye_geometry_authority_mode": source_authority_mode,
            "staged_input_integrity_receipt_sha256": (
                staged_input_integrity_receipt["record_sha256"]
                if staged_input_integrity_receipt is not None
                else None
            ),
            "staged_input_worker_attestation": (
                _canonical_json_copy(worker_input_attestation)
                if worker_input_attestation is not None
                else None
            ),
        },
        "arguments": {
            "zarr_path": str(args.zarr_path),
            "eye_geometry_stage": eye_geometry.stage_group,
            "eye_geometry_run": eye_geometry.run_name,
            "subject_shape_run": eye_geometry.source_subject_shape_run,
            "refined_eye_run": eye_geometry.source_refined_eye_run,
            "refined_subject_run": eye_geometry.source_refined_subject_run,
            "keypoint_source_mode": context.keypoint_source_mode,
            "keypoint_run": keypoint_run_name,
            "base_keypoint_run": (
                keypoint_run_name
                if context.keypoint_source_mode
                == EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
                else context.source_kp_run_name
            ),
            "keypoints_roi_path": f"{context.kp_group_path}/keypoints_roi",
            "detection_success_path": context.detection_success_path,
            "instance_key_path": context.instance_key_path,
            "source_acquisition_frame_index_path": context.frame_indices_path,
            "resolved_head_keypoint_indices": {
                key: int(value) for key, value in context.keypoint_indices.items()
            },
            "run_name": args.run_name,
            **(
                {"ellipse_eye_geometry_run": context.ellipse_source.run_name}
                if context.method_version == EYE_ANGLE_METHOD_VERSION_V7
                else {}
            ),
            **(
                {
                    "mask_quality_run": context.mask_quality.run_name,
                    "mask_quality_store": context.mask_quality.record["quality_store"],
                }
                if mask_quality_gated
                else {}
            ),
            "chunk_size": chunk_size,
            "execution_backend": backend,
            "dask_scheduler": scheduler_key,
            "dask_num_workers": int(args.num_workers) if args.num_workers is not None else None,
            "fps_override": args.fps,
            "smoothing_window": smoothing_window_param,
            "layout": output_layout,
            **(
                {"storage_profile": storage_profile_id}
                if storage_candidate
                else {}
            ),
        },
        "outputs": {
            "left_signed_deg": True,
            "right_signed_deg": True,
            "left_major_signed_deg": True,
            "right_major_signed_deg": True,
            "left_eye_angle_deg": True,
            "right_eye_angle_deg": True,
            "vergence_eye_angle_deg": True,
            "vergence_signed_deg": True,
            "vergence_major_signed_deg": True,
            "version_deg": True,
            "version_major_deg": True,
            "left_deg_smoothed": True,
            "right_deg_smoothed": True,
            "vergence_deg_smoothed": True,
            "left_signed_deg_smoothed": True,
            "right_signed_deg_smoothed": True,
            "vergence_signed_deg_smoothed": True,
            "version_deg_smoothed": True,
            "vergence_signed_speed_deg_s": bool(fps),
            "version_speed_deg_s": bool(fps),
            "vergence_signed_accel_deg_s2": bool(fps),
            "version_accel_deg_s2": bool(fps),
            "ellipse_major": True,
            "ellipse_minor": True,
            "ellipse_ratio": True,
            "support_body_frame": True,
            "support_body_frame_origin_xy": True,
            "support_body_frame_forward_axis_xy": True,
            "support_body_frame_left_axis_xy": True,
            "support_body_frame_heading_deg": True,
            "support_body_frame_valid": True,
            "support_body_frame_failure_reason_bytes": True,
            "left_minor_signed_deg": True,
            "right_minor_signed_deg": True,
            "vergence_minor_signed_deg": True,
            "version_minor_deg": True,
            "left_minor_signed_deg_smoothed": True,
            "right_minor_signed_deg_smoothed": True,
            "vergence_minor_signed_deg_smoothed": True,
            "version_minor_deg_smoothed": True,
            "left_delta_deg": True,
            "right_delta_deg": True,
            "vergence_delta_deg": True,
            "left_signed_delta_deg": True,
            "right_signed_delta_deg": True,
            "vergence_signed_delta_deg": True,
            "version_delta_deg": True,
            "left_eye_angle_deg_smoothed": True,
            "right_eye_angle_deg_smoothed": True,
            "vergence_eye_angle_deg_smoothed": True,
            "left_eye_angle_delta_deg": True,
            "right_eye_angle_delta_deg": True,
            "vergence_eye_angle_delta_deg": True,
            "left_eye_angle_delta_deg_smoothed": True,
            "right_eye_angle_delta_deg_smoothed": True,
            "vergence_eye_angle_delta_deg_smoothed": True,
            "left_delta_deg_smoothed": True,
            "right_delta_deg_smoothed": True,
            "vergence_delta_deg_smoothed": True,
            "left_signed_delta_deg_smoothed": True,
            "right_signed_delta_deg_smoothed": True,
            "vergence_signed_delta_deg_smoothed": True,
            "version_delta_deg_smoothed": True,
            "left_minor_signed_delta_deg": True,
            "right_minor_signed_delta_deg": True,
            "vergence_minor_signed_delta_deg": True,
            "version_minor_delta_deg": True,
            "left_minor_signed_delta_deg_smoothed": True,
            "right_minor_signed_delta_deg_smoothed": True,
            "vergence_minor_signed_delta_deg_smoothed": True,
            "version_minor_delta_deg_smoothed": True,
            "left_gaze_deg": True,
            "right_gaze_deg": True,
            "left_gaze_signed_deg": True,
            "right_gaze_signed_deg": True,
            "left_gaze_xy": True,
            "right_gaze_xy": True,
            "vergence_gaze_deg": True,
            "vergence_gaze_signed_deg": True,
            "left_nasal_gaze_deg": True,
            "right_nasal_gaze_deg": True,
            "mean_eye_vergence_gaze_deg": True,
            "version_gaze_deg": True,
            "left_gaze_deg_smoothed": True,
            "right_gaze_deg_smoothed": True,
            "left_gaze_signed_deg_smoothed": True,
            "right_gaze_signed_deg_smoothed": True,
            "vergence_gaze_deg_smoothed": True,
            "vergence_gaze_signed_deg_smoothed": True,
            "left_nasal_gaze_deg_smoothed": True,
            "right_nasal_gaze_deg_smoothed": True,
            "mean_eye_vergence_gaze_deg_smoothed": True,
            "version_gaze_deg_smoothed": True,
            "left_gaze_delta_deg": True,
            "right_gaze_delta_deg": True,
            "left_gaze_signed_delta_deg": True,
            "right_gaze_signed_delta_deg": True,
            "vergence_gaze_delta_deg": True,
            "vergence_gaze_signed_delta_deg": True,
            "left_nasal_gaze_delta_deg": True,
            "right_nasal_gaze_delta_deg": True,
            "mean_eye_vergence_gaze_delta_deg": True,
            "version_gaze_delta_deg": True,
            "left_gaze_delta_deg_smoothed": True,
            "right_gaze_delta_deg_smoothed": True,
            "left_gaze_signed_delta_deg_smoothed": True,
            "right_gaze_signed_delta_deg_smoothed": True,
            "vergence_gaze_delta_deg_smoothed": True,
            "vergence_gaze_signed_delta_deg_smoothed": True,
            "left_nasal_gaze_delta_deg_smoothed": True,
            "right_nasal_gaze_delta_deg_smoothed": True,
            "mean_eye_vergence_gaze_delta_deg_smoothed": True,
            "version_gaze_delta_deg_smoothed": True,
            "left_gaze_speed_deg_s": bool(fps),
            "right_gaze_speed_deg_s": bool(fps),
            "vergence_gaze_speed_deg_s": bool(fps),
            "vergence_gaze_signed_speed_deg_s": bool(fps),
            "mean_eye_vergence_gaze_speed_deg_s": bool(fps),
            "version_gaze_speed_deg_s": bool(fps),
            "left_gaze_accel_deg_s2": bool(fps),
            "right_gaze_accel_deg_s2": bool(fps),
            "vergence_gaze_accel_deg_s2": bool(fps),
            "vergence_gaze_signed_accel_deg_s2": bool(fps),
            "mean_eye_vergence_gaze_accel_deg_s2": bool(fps),
            "version_gaze_accel_deg_s2": bool(fps),
            "frame_left_gaze_deg": True,
            "frame_right_gaze_deg": True,
            "frame_left_gaze_signed_deg": True,
            "frame_right_gaze_signed_deg": True,
            "frame_left_eye_angle_deg": True,
            "frame_right_eye_angle_deg": True,
            "frame_vergence_eye_angle_deg": True,
            "frame_vergence_gaze_deg": True,
            "frame_vergence_gaze_signed_deg": True,
            "frame_left_nasal_gaze_deg": True,
            "frame_right_nasal_gaze_deg": True,
            "frame_mean_eye_vergence_gaze_deg": True,
            "frame_version_gaze_deg": True,
            "frame_left_gaze_deg_smoothed": True,
            "frame_right_gaze_deg_smoothed": True,
            "frame_left_gaze_signed_deg_smoothed": True,
            "frame_right_gaze_signed_deg_smoothed": True,
            "frame_left_eye_angle_deg_smoothed": True,
            "frame_right_eye_angle_deg_smoothed": True,
            "frame_vergence_eye_angle_deg_smoothed": True,
            "frame_vergence_gaze_deg_smoothed": True,
            "frame_vergence_gaze_signed_deg_smoothed": True,
            "frame_left_nasal_gaze_deg_smoothed": True,
            "frame_right_nasal_gaze_deg_smoothed": True,
            "frame_mean_eye_vergence_gaze_deg_smoothed": True,
            "frame_version_gaze_deg_smoothed": True,
            "frame_left_gaze_delta_deg": True,
            "frame_right_gaze_delta_deg": True,
            "frame_left_gaze_signed_delta_deg": True,
            "frame_right_gaze_signed_delta_deg": True,
            "frame_left_eye_angle_delta_deg": True,
            "frame_right_eye_angle_delta_deg": True,
            "frame_vergence_eye_angle_delta_deg": True,
            "frame_vergence_gaze_delta_deg": True,
            "frame_vergence_gaze_signed_delta_deg": True,
            "frame_left_nasal_gaze_delta_deg": True,
            "frame_right_nasal_gaze_delta_deg": True,
            "frame_mean_eye_vergence_gaze_delta_deg": True,
            "frame_version_gaze_delta_deg": True,
            "frame_left_gaze_delta_deg_smoothed": True,
            "frame_right_gaze_delta_deg_smoothed": True,
            "frame_left_gaze_signed_delta_deg_smoothed": True,
            "frame_right_gaze_signed_delta_deg_smoothed": True,
            "frame_left_eye_angle_delta_deg_smoothed": True,
            "frame_right_eye_angle_delta_deg_smoothed": True,
            "frame_vergence_eye_angle_delta_deg_smoothed": True,
            "frame_vergence_gaze_delta_deg_smoothed": True,
            "frame_vergence_gaze_signed_delta_deg_smoothed": True,
            "frame_left_nasal_gaze_delta_deg_smoothed": True,
            "frame_right_nasal_gaze_delta_deg_smoothed": True,
            "frame_mean_eye_vergence_gaze_delta_deg_smoothed": True,
            "frame_version_gaze_delta_deg_smoothed": True,
            "frame_left_deg_smoothed": True,
            "frame_right_deg_smoothed": True,
            "frame_vergence_deg_smoothed": True,
            "frame_vergence_signed_deg_smoothed": True,
            "frame_version_deg_smoothed": True,
            "frame_vergence_minor_signed_deg": True,
            "frame_vergence_minor_signed_deg_smoothed": True,
            "frame_vergence_major_signed_deg": True,
            "frame_vergence_major_signed_deg_smoothed": True,
            "frame_left_delta_deg": True,
            "frame_right_delta_deg": True,
            "frame_vergence_delta_deg": True,
            "frame_vergence_signed_delta_deg": True,
            "frame_version_delta_deg": True,
            "frame_left_delta_deg_smoothed": True,
            "frame_right_delta_deg_smoothed": True,
            "frame_vergence_delta_deg_smoothed": True,
            "frame_vergence_signed_delta_deg_smoothed": True,
            "frame_version_delta_deg_smoothed": True,
            "frame_vergence_minor_signed_delta_deg": True,
            "frame_vergence_minor_signed_delta_deg_smoothed": True,
            "frame_vergence_major_signed_delta_deg": True,
            "frame_vergence_major_signed_delta_deg_smoothed": True,
            "frame_version_minor_delta_deg": True,
            "frame_version_minor_delta_deg_smoothed": True,
            "frame_version_major_delta_deg": True,
            "frame_version_major_delta_deg_smoothed": True,
            "frame_version_minor_deg": True,
            "frame_version_minor_deg_smoothed": True,
            "frame_version_major_deg": True,
            "frame_version_major_deg_smoothed": True,
            "qa_major_axis_marginal": True,
            # Centroid-based eye-position angles
            "left_centroid_deg": True,
            "right_centroid_deg": True,
            "vergence_centroid_deg": True,
            "left_centroid_deg_smoothed": True,
            "right_centroid_deg_smoothed": True,
            "vergence_centroid_deg_smoothed": True,
            "left_centroid_delta_deg": True,
            "right_centroid_delta_deg": True,
            "vergence_centroid_delta_deg": True,
            "left_centroid_delta_deg_smoothed": True,
            "right_centroid_delta_deg_smoothed": True,
            "vergence_centroid_delta_deg_smoothed": True,
            "frame_left_centroid_deg": True,
            "frame_right_centroid_deg": True,
            "frame_vergence_centroid_deg": True,
            "frame_left_centroid_deg_smoothed": True,
            "frame_right_centroid_deg_smoothed": True,
            "frame_vergence_centroid_deg_smoothed": True,
            "frame_left_centroid_delta_deg": True,
            "frame_right_centroid_delta_deg": True,
            "frame_vergence_centroid_delta_deg": True,
            "frame_left_centroid_delta_deg_smoothed": True,
            "frame_right_centroid_delta_deg_smoothed": True,
            "frame_vergence_centroid_delta_deg_smoothed": True,
        },
        "valid_reason_counts": _count_reason_bits(
            reason_codes,
            eye_angle_reason_code_map(
                context.method_version, mask_quality_gated=mask_quality_gated
            ),
        ),
        "frame_reason_counts": (
            _count_reason_bits(
                frame_reason,
                eye_angle_reason_code_map(
                    context.method_version, mask_quality_gated=mask_quality_gated
                ),
            )
            if num_frames
            else {}
        ),
    }
    run_group.attrs["provenance"] = json.loads(json.dumps(provenance, default=_to_serializable))
    if output_layout == EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2:
        array_issues = validate_eye_angle_compact_run(run_group)
        alias_issues = validate_eye_angle_value_aliases(run_group)
        manifest_issues = validate_eye_angle_persisted_contract_manifests(
            run_group.attrs
        )
        if array_issues or alias_issues or manifest_issues:
            raise RuntimeError(
                "Refusing to complete an invalid compact eye-angle v7 run: "
                + "; ".join(
                    [
                        *(
                            f"{item.code}:{item.path}:{item.message}"
                            for item in array_issues
                        ),
                        *(
                            f"{item.code}:{item.path}:{item.message}"
                            for item in alias_issues
                        ),
                        *(f"persisted_manifest:{item}" for item in manifest_issues),
                    ]
                )
            )
    write_best_effort_run_lineage_attrs(run_group, run_family="eye_angle_run")
    mark_run_complete(
        run_group,
        parent_group=parent_group,
        run_name=resolved_run_name,
        run_provenance=build_writer_run_provenance(
            command="fisheye.analysis.eye_angle_analysis",
            params=provenance.get("arguments", {}),
            input_run_ids={
                "eye_geometry_stage": eye_geometry.stage_group,
                "eye_geometry_run": eye_geometry.run_name,
                "subject_shape_run": eye_geometry.source_subject_shape_run,
                "refined_eye_run": eye_geometry.source_refined_eye_run,
                "refined_subject_run": eye_geometry.source_refined_subject_run,
                "keypoint_source_mode": context.keypoint_source_mode,
                "keypoint_run": keypoint_run_name,
                "base_keypoint_run": (
                    keypoint_run_name
                    if context.keypoint_source_mode
                    == EYE_ANGLE_KEYPOINT_SOURCE_CANONICAL
                    else context.source_kp_run_name
                ),
                "eye_geometry_path": eye_geometry.group_path,
                **(
                    {"ellipse_eye_geometry_run": context.ellipse_source.run_name}
                    if context.method_version == EYE_ANGLE_METHOD_VERSION_V7
                    else {}
                ),
                **(
                    {"mask_quality_run": context.mask_quality.run_name}
                    if mask_quality_gated
                    else {}
                ),
                "keypoints_path": context.kp_group_path,
                "detection_success_path": context.detection_success_path,
                "instance_key_path": context.instance_key_path,
                "source_acquisition_frame_index_path": context.frame_indices_path,
            },
            # Completion under a provenance-requiring epoch refuses an unknown
            # git_sha; the 2 s default can miss a cold network worktree.
            git_timeout_seconds=PRODUCING_CODE_GIT_TIMEOUT_SECONDS,
        ),
    )
    if _is_selector_eligible_eye_angle_output(
        diagnostic_output=diagnostic_output,
        staged_input_integrity_receipt=staged_input_integrity_receipt,
        output_layout=output_layout,
        storage_candidate=storage_candidate,
        method_version=context.method_version,
        mask_quality_gated=mask_quality_gated,
    ):
        # Publish selectors while the completed candidate still fails closed,
        # then make eligibility the final canonical activation write. Strict
        # readers therefore cannot observe a partially written eye run.
        parent_group.attrs["latest_complete"] = resolved_run_name
        parent_group.attrs["latest"] = resolved_run_name
        run_group.attrs["stage_selector_eligible"] = True
        registry_root = open_zarr_root(args.zarr_path, mode="r")
        emit_eye_angle_stage_completion(
            registry_root,
            args.zarr_path,
            run_group=registry_root[
                f"analysis/eye_angle_runs/{resolved_run_name}"
            ],
            run_name=resolved_run_name,
            source="runtime_eye_angle_analysis",
            console=console,
        )

    if not args.quiet:
        console.print(
            f"[green]✓[/green] Eye angle analysis saved to "
            f"[cyan]analysis/eye_angle_runs/{resolved_run_name}[/cyan]"
        )
        console.print(
            f"Valid detections: {valid_frame.sum()} / {total_detections} "
            f"({(valid_frame.sum() / total_detections * 100.0) if total_detections else 0:.1f}%)"
        )


def main(
    argv: Optional[Iterable[str]] = None,
    *,
    _staged_input_integrity_receipt: Optional[Mapping[str, Any]] = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run(
        args,
        _staged_input_integrity_receipt=_staged_input_integrity_receipt,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
