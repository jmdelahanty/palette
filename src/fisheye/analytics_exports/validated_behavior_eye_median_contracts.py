"""Median-filtered eye angles in the full behavior export.

This profile extends the immutable frame-clock v1 profile
(``validated_core_behavior_bout_kinematics_frame_clock_v1``) the same way
that profile extended bout-kinematics v1: every table is identical except
``eye_trace_samples``, which uses the version-2 eye-trace contract.  It adds
the six ``_median`` columns and the three per-source median-procedure columns
(``source_eye_angle_median_filter_sha256``, ``..._window_ms``,
``..._window_frames``).  For an eye-angle source whose run stores no median
filter (eye_angle_analysis.v5) the nine columns are null and its source
binding records ``median_filter: null``.  The older profiles are unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Mapping

from .arrow_contract_core import ArrowTableContract
from .contracts import EYE_TRACE_SAMPLES_TABLE
from .validated_behavior_contracts import (
    TABLE_SCHEMA_NAMESPACE,
    ValidatedBehaviorTableSpec,
)
from .validated_behavior_core_behavior_contracts import (
    _BUNDLE_PROVENANCE,
    _standalone_projection_fields,
)
from .validated_behavior_frame_clock_contracts import (
    FRAME_CLOCK_CAPABILITY_KEYS,
    FRAME_CLOCK_EXPORT_TABLE_SPECS,
)

EYE_MEDIAN_EXPORT_PROFILE_ID = (
    "validated_core_behavior_bout_kinematics_frame_clock_eye_median_v1"
)
EYE_MEDIAN_CAPABILITY_PROFILE_ID = (
    "core_behavior_bout_kinematics_frame_clock_eye_median_sources_v1"
)
# The capability roster is the frame-clock roster; only the eye-trace source
# profile changes (``eye_trace_samples_v2``).
EYE_MEDIAN_CAPABILITY_KEYS = FRAME_CLOCK_CAPABILITY_KEYS
EYE_TRACE_SAMPLES_SOURCE_PROFILE_ID_V2 = "eye_trace_samples_v2"
EYE_TRACE_PROJECTION_ID_V2 = "palette.eye_trace.projection.v2"

# The full version-2 eye-trace roster (the installed ``EYE_TRACE_SAMPLES``
# keeps the version-1 roster for every older profile).
EYE_TRACE_SAMPLES_V2 = ArrowTableContract(
    table_name=EYE_TRACE_SAMPLES_TABLE,
    fields=_BUNDLE_PROVENANCE + _standalone_projection_fields(EYE_TRACE_SAMPLES_TABLE),
    primary_key=(
        "export_run_id",
        "recording_id",
        "source_acquisition_frame_index",
    ),
    schema_namespace=TABLE_SCHEMA_NAMESPACE,
    schema_version=2,
)


def _eye_trace_spec_v2(previous: ValidatedBehaviorTableSpec) -> ValidatedBehaviorTableSpec:
    metadata = tuple(
        (key, EYE_TRACE_PROJECTION_ID_V2 if key == "source_projection" else value)
        for key, value in previous.semantic_metadata
    ) + (
        (
            "median_null_semantics",
            "the nine median columns are null on every row of a source whose run "
            "stores no median filter",
        ),
    )
    return replace(previous, contract=EYE_TRACE_SAMPLES_V2, semantic_metadata=metadata)


EYE_MEDIAN_EXPORT_TABLE_SPECS: Mapping[str, ValidatedBehaviorTableSpec] = (
    MappingProxyType(
        {
            **FRAME_CLOCK_EXPORT_TABLE_SPECS,
            EYE_TRACE_SAMPLES_TABLE: _eye_trace_spec_v2(
                FRAME_CLOCK_EXPORT_TABLE_SPECS[EYE_TRACE_SAMPLES_TABLE]
            ),
        }
    )
)


__all__ = [
    "EYE_MEDIAN_CAPABILITY_KEYS",
    "EYE_MEDIAN_CAPABILITY_PROFILE_ID",
    "EYE_MEDIAN_EXPORT_PROFILE_ID",
    "EYE_MEDIAN_EXPORT_TABLE_SPECS",
    "EYE_TRACE_PROJECTION_ID_V2",
    "EYE_TRACE_SAMPLES_SOURCE_PROFILE_ID_V2",
    "EYE_TRACE_SAMPLES_V2",
]
