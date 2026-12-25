"""Contracts for configurable analysis-workflow DAGs.

The workflow contract is intentionally declarative.  It describes dependency
ordering and temporal output policies without granting permission to execute a
stage or mutate a recording.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import yaml

from fisheye.registry.stage_catalog import canonical_stage_id, get_stage_spec

ANALYSIS_WORKFLOW_SCHEMA_ID = "palette.analysis_workflow"
ANALYSIS_WORKFLOW_LEGACY_SCHEMA_VERSION = 1
ANALYSIS_WORKFLOW_SCHEMA_VERSION = 2
# Version 3 adds ``stage_methods``.  Versions 1 and 2 keep their exact grammar
# and serialization, and 2 stays the default for workflows built in code.
ANALYSIS_WORKFLOW_STAGE_METHODS_SCHEMA_VERSION = 3
ANALYSIS_WORKFLOW_SUPPORTED_SCHEMA_VERSIONS = frozenset(
    {
        ANALYSIS_WORKFLOW_LEGACY_SCHEMA_VERSION,
        ANALYSIS_WORKFLOW_SCHEMA_VERSION,
        ANALYSIS_WORKFLOW_STAGE_METHODS_SCHEMA_VERSION,
    }
)
FRAMEWISE_RESOLUTION = "framewise"
SAMPLED_RESOLUTION = "sampled"
FRAMEWISE_ZARR_AUTHORITY = "framewise_zarr"
NODE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
NODE_KINDS = frozenset({"prerequisite", "analysis", "visualization", "export"})
TEMPORAL_PRODUCTS = frozenset(
    {"kinematics", "activity_spatial", "eye_traces", "tail_traces"}
)
STAGE_RUN_SCOPE_VALUES: Mapping[str, frozenset[str]] = MappingProxyType(
    {"track_kinematics": frozenset({"provider"})}
)
# Scientific choices a profile may fix per stage: stage -> (required fields,
# optional fields).  Accepted values are owned by the stage's own module.
STAGE_METHOD_FIELDS: Mapping[str, tuple[frozenset[str], frozenset[str]]] = (
    MappingProxyType(
        {
            "eye_angles": (
                frozenset({"method_version"}),
                frozenset({"mask_quality_gate"}),
            ),
            "eye_geometry": (frozenset({"recipe_id"}), frozenset()),
            "subject_mask_quality": (
                frozenset({"recipe_id", "recipe_version"}),
                frozenset(),
            ),
        }
    )
)
MASK_QUALITY_GATE_REQUIRED = "required"


def _positive_finite(value: object, *, label: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive finite number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return parsed


def _string_tuple(value: object, *, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be a sequence of strings")
    out = tuple(str(item).strip() for item in value)
    if any(not item for item in out):
        raise ValueError(f"{label} cannot contain empty values")
    return out


def _normalized_stage_methods(
    raw: object,
    *,
    known_stages: frozenset[str],
) -> dict[str, Mapping[str, str]]:
    """Validate the closed ``stage_methods`` grammar, without judging values."""

    if not isinstance(raw, Mapping):
        raise ValueError("stage_methods must be a mapping")
    normalized: dict[str, Mapping[str, str]] = {}
    for raw_stage, raw_fields in raw.items():
        stage_id = canonical_stage_id(str(raw_stage))
        if stage_id not in known_stages:
            raise ValueError(
                f"stage_methods references stage {stage_id!r} outside the workflow"
            )
        if stage_id not in STAGE_METHOD_FIELDS:
            raise ValueError(f"stage {stage_id!r} does not support stage_methods")
        if not isinstance(raw_fields, Mapping):
            raise ValueError(f"stage_methods.{stage_id} must be a mapping")
        required, optional = STAGE_METHOD_FIELDS[stage_id]
        unknown = sorted(set(raw_fields) - required - optional)
        if unknown:
            raise ValueError(
                f"unknown stage_methods.{stage_id} field(s): {', '.join(unknown)}"
            )
        missing = sorted(required - set(raw_fields))
        if missing:
            raise ValueError(
                f"stage_methods.{stage_id} omits field(s): {', '.join(missing)}"
            )
        for name, value in raw_fields.items():
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(
                    f"stage_methods.{stage_id}.{name} must be one exact string"
                )
        normalized[stage_id] = MappingProxyType(dict(raw_fields))
    return normalized


@dataclass(frozen=True)
class TemporalPolicy:
    """Temporal-resolution policy for analysis exports.

    Core kinematics, eye, and tail traces default to framewise resolution.
    Kinematics may be sampled only through an explicit rate override. Summary
    bin sizes remain configurable.
    """

    kinematics_resolution: str = FRAMEWISE_RESOLUTION
    kinematics_sample_rate_hz: float | None = None
    activity_spatial_bin_size_s: float = 5.0
    eye_trace_resolution: str = FRAMEWISE_RESOLUTION
    tail_trace_resolution: str = FRAMEWISE_RESOLUTION

    def __post_init__(self) -> None:
        kinematics_resolution = str(self.kinematics_resolution).strip().lower()
        if kinematics_resolution not in {
            FRAMEWISE_RESOLUTION,
            SAMPLED_RESOLUTION,
        }:
            raise ValueError("kinematics.resolution must be 'framewise' or 'sampled'")
        object.__setattr__(self, "kinematics_resolution", kinematics_resolution)
        if kinematics_resolution == FRAMEWISE_RESOLUTION:
            if self.kinematics_sample_rate_hz is not None:
                raise ValueError("framewise kinematics must not declare sample_rate_hz")
        else:
            if self.kinematics_sample_rate_hz is None:
                raise ValueError("sampled kinematics requires sample_rate_hz")
            object.__setattr__(
                self,
                "kinematics_sample_rate_hz",
                _positive_finite(
                    self.kinematics_sample_rate_hz,
                    label="kinematics.sample_rate_hz",
                ),
            )
        object.__setattr__(
            self,
            "activity_spatial_bin_size_s",
            _positive_finite(
                self.activity_spatial_bin_size_s,
                label="activity_spatial.bin_size_s",
            ),
        )
        for label, value in (
            ("eye_traces.resolution", self.eye_trace_resolution),
            ("tail_traces.resolution", self.tail_trace_resolution),
        ):
            if str(value).strip().lower() != FRAMEWISE_RESOLUTION:
                raise ValueError(f"{label} must remain {FRAMEWISE_RESOLUTION!r}")
        object.__setattr__(self, "eye_trace_resolution", FRAMEWISE_RESOLUTION)
        object.__setattr__(self, "tail_trace_resolution", FRAMEWISE_RESOLUTION)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "TemporalPolicy":
        if raw is not None and not isinstance(raw, Mapping):
            raise ValueError("temporal_policy must be a mapping")
        data = dict(raw or {})
        unknown_sections = sorted(
            set(data) - {"kinematics", "activity_spatial", "eye_traces", "tail_traces"}
        )
        if unknown_sections:
            raise ValueError(
                "unknown temporal_policy section(s): " + ", ".join(unknown_sections)
            )

        sections: dict[str, Mapping[str, Any]] = {}
        allowed_fields = {
            "kinematics": {"resolution", "sample_rate_hz", "source_authority"},
            "activity_spatial": {
                "resolution",
                "bin_size_s",
                "source_authority",
            },
            "eye_traces": {"resolution", "source_authority"},
            "tail_traces": {"resolution", "source_authority"},
        }
        for section_name, allowed in allowed_fields.items():
            section = data.get(section_name, {})
            if section is None:
                section = {}
            if not isinstance(section, Mapping):
                raise ValueError(f"temporal_policy.{section_name} must be a mapping")
            unknown_fields = sorted(set(section) - allowed)
            if unknown_fields:
                raise ValueError(
                    f"unknown temporal_policy.{section_name} field(s): "
                    + ", ".join(unknown_fields)
                )
            sections[section_name] = section

        kinematics = sections["kinematics"]
        summaries = sections["activity_spatial"]
        eyes = sections["eye_traces"]
        tail = sections["tail_traces"]
        for section_name, section in sections.items():
            source_authority = section.get("source_authority")
            if (
                source_authority is not None
                and source_authority != FRAMEWISE_ZARR_AUTHORITY
            ):
                raise ValueError(
                    f"temporal_policy.{section_name}.source_authority must be "
                    f"{FRAMEWISE_ZARR_AUTHORITY!r}"
                )
        kinematics_resolution = kinematics.get("resolution")
        if kinematics_resolution is None:
            kinematics_resolution = (
                SAMPLED_RESOLUTION
                if "sample_rate_hz" in kinematics
                else FRAMEWISE_RESOLUTION
            )
        activity_resolution = summaries.get("resolution", "fixed_time_bins")
        if activity_resolution != "fixed_time_bins":
            raise ValueError("activity_spatial.resolution must be 'fixed_time_bins'")
        return cls(
            kinematics_resolution=kinematics_resolution,
            kinematics_sample_rate_hz=kinematics.get("sample_rate_hz"),
            activity_spatial_bin_size_s=summaries.get("bin_size_s", 5.0),
            eye_trace_resolution=eyes.get("resolution", FRAMEWISE_RESOLUTION),
            tail_trace_resolution=tail.get("resolution", FRAMEWISE_RESOLUTION),
        )

    def with_overrides(
        self,
        *,
        kinematics_sample_rate_hz: float | None = None,
        activity_spatial_bin_size_s: float | None = None,
    ) -> "TemporalPolicy":
        return replace(
            self,
            kinematics_resolution=(
                self.kinematics_resolution
                if kinematics_sample_rate_hz is None
                else SAMPLED_RESOLUTION
            ),
            kinematics_sample_rate_hz=(
                self.kinematics_sample_rate_hz
                if kinematics_sample_rate_hz is None
                else kinematics_sample_rate_hz
            ),
            activity_spatial_bin_size_s=(
                self.activity_spatial_bin_size_s
                if activity_spatial_bin_size_s is None
                else activity_spatial_bin_size_s
            ),
        )

    def kinematics_export_rate_hz(self, *, source_sample_rate_hz: float) -> float:
        """Resolve the concrete rate recorded by a kinematics projection."""

        source_rate = _positive_finite(
            source_sample_rate_hz,
            label="kinematics.source_sample_rate_hz",
        )
        if self.kinematics_resolution == FRAMEWISE_RESOLUTION:
            return source_rate
        if self.kinematics_sample_rate_hz is None:  # pragma: no cover - init guard
            raise ValueError("sampled kinematics lacks sample_rate_hz")
        return self.kinematics_sample_rate_hz

    def product_policy(self, product: str | None) -> Mapping[str, object]:
        if product is None:
            return MappingProxyType({})
        if product == "kinematics":
            policy: dict[str, object] = {
                "resolution": self.kinematics_resolution,
                "source_authority": FRAMEWISE_ZARR_AUTHORITY,
            }
            if self.kinematics_resolution == SAMPLED_RESOLUTION:
                policy["sample_rate_hz"] = self.kinematics_sample_rate_hz
            return MappingProxyType(policy)
        if product == "activity_spatial":
            return MappingProxyType(
                {
                    "resolution": "fixed_time_bins",
                    "bin_size_s": self.activity_spatial_bin_size_s,
                    "source_authority": FRAMEWISE_ZARR_AUTHORITY,
                }
            )
        if product == "eye_traces":
            return MappingProxyType(
                {
                    "resolution": self.eye_trace_resolution,
                    "source_authority": FRAMEWISE_ZARR_AUTHORITY,
                }
            )
        if product == "tail_traces":
            return MappingProxyType(
                {
                    "resolution": self.tail_trace_resolution,
                    "source_authority": FRAMEWISE_ZARR_AUTHORITY,
                }
            )
        raise KeyError(f"unknown temporal product: {product!r}")

    def to_dict(self) -> dict[str, object]:
        kinematics = dict(self.product_policy("kinematics"))
        return {
            "kinematics": kinematics,
            "activity_spatial": {
                "resolution": "fixed_time_bins",
                "bin_size_s": self.activity_spatial_bin_size_s,
                "source_authority": FRAMEWISE_ZARR_AUTHORITY,
            },
            "eye_traces": {
                "resolution": self.eye_trace_resolution,
                "source_authority": FRAMEWISE_ZARR_AUTHORITY,
            },
            "tail_traces": {
                "resolution": self.tail_trace_resolution,
                "source_authority": FRAMEWISE_ZARR_AUTHORITY,
            },
        }


@dataclass(frozen=True)
class WorkflowNode:
    """One prerequisite, analysis, or export-product node in a workflow."""

    node_id: str
    kind: str
    depends_on: tuple[str, ...] = ()
    stage_id: str | None = None
    output_run_from: str | None = None
    runnable: bool = True
    temporal_product: str | None = None
    execution_policy: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        node_id = str(self.node_id).strip()
        if not NODE_ID_PATTERN.fullmatch(node_id):
            raise ValueError(f"invalid workflow node id: {self.node_id!r}")
        object.__setattr__(self, "node_id", node_id)
        kind = str(self.kind).strip().lower()
        if kind not in NODE_KINDS:
            raise ValueError(f"node {node_id!r} has unsupported kind {self.kind!r}")
        object.__setattr__(self, "kind", kind)
        dependencies = tuple(str(value).strip() for value in self.depends_on)
        if any(not NODE_ID_PATTERN.fullmatch(value) for value in dependencies):
            raise ValueError(f"node {node_id!r} has invalid dependency node id")
        if len(set(dependencies)) != len(dependencies):
            raise ValueError(f"node {node_id!r} repeats a dependency")
        object.__setattr__(self, "depends_on", dependencies)
        output_run_from = (
            str(self.output_run_from).strip()
            if self.output_run_from is not None
            else None
        )
        if output_run_from is not None and output_run_from not in dependencies:
            raise ValueError(
                f"node {node_id!r} output_run_from must name one of its dependencies"
            )
        if kind == "visualization" and output_run_from is None:
            raise ValueError(f"visualization node {node_id!r} requires output_run_from")
        if kind != "visualization" and output_run_from is not None:
            raise ValueError(
                f"only visualization nodes may declare output_run_from ({node_id!r})"
            )
        object.__setattr__(self, "output_run_from", output_run_from)
        if self.stage_id is not None:
            object.__setattr__(self, "stage_id", canonical_stage_id(str(self.stage_id)))
        if (
            kind in {"prerequisite", "analysis", "visualization"}
            and self.stage_id is None
        ):
            raise ValueError(f"node {node_id!r} requires a canonical stage_id")
        if not isinstance(self.runnable, bool):
            raise ValueError(f"node {node_id!r} runnable must be a boolean")
        if self.temporal_product is not None:
            object.__setattr__(
                self, "temporal_product", str(self.temporal_product).strip()
            )
        if (
            self.temporal_product is not None
            and self.temporal_product not in TEMPORAL_PRODUCTS
        ):
            raise ValueError(
                f"node {node_id!r} has unknown temporal_product {self.temporal_product!r}"
            )
        if self.temporal_product is not None and kind != "export":
            raise ValueError(
                f"only export nodes may declare temporal_product ({node_id!r})"
            )
        object.__setattr__(
            self,
            "execution_policy",
            (
                str(self.execution_policy).strip()
                if self.execution_policy is not None
                else None
            ),
        )
        object.__setattr__(self, "description", str(self.description).strip())

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "WorkflowNode":
        return cls(
            node_id=str(raw.get("id") or ""),
            kind=str(raw.get("kind") or "analysis"),
            depends_on=_string_tuple(raw.get("depends_on"), label="node.depends_on"),
            stage_id=(
                str(raw["stage_id"]) if raw.get("stage_id") is not None else None
            ),
            output_run_from=(
                str(raw["output_run_from"])
                if raw.get("output_run_from") is not None
                else None
            ),
            runnable=raw.get("runnable", True),
            temporal_product=(
                str(raw["temporal_product"])
                if raw.get("temporal_product") is not None
                else None
            ),
            execution_policy=(
                str(raw["execution_policy"])
                if raw.get("execution_policy") is not None
                else None
            ),
            description=str(raw.get("description") or ""),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.node_id,
            "kind": self.kind,
            "stage_id": self.stage_id,
            "depends_on": list(self.depends_on),
            "output_run_from": self.output_run_from,
            "runnable": self.runnable,
            "temporal_product": self.temporal_product,
            "execution_policy": self.execution_policy,
            "description": self.description,
        }


@dataclass(frozen=True)
class AnalysisWorkflow:
    """Validated analysis DAG plus its temporal and artifact-selection policy."""

    workflow_id: str
    description: str
    nodes: tuple[WorkflowNode, ...]
    targets: tuple[str, ...]
    temporal_policy: TemporalPolicy = field(default_factory=TemporalPolicy)
    run_selection: Mapping[str, str] = field(default_factory=dict)
    run_scopes: Mapping[str, str] = field(default_factory=dict)
    stage_methods: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    schema_id: str = ANALYSIS_WORKFLOW_SCHEMA_ID
    schema_version: int = ANALYSIS_WORKFLOW_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_id != ANALYSIS_WORKFLOW_SCHEMA_ID:
            raise ValueError(
                f"unsupported analysis workflow schema_id {self.schema_id!r}; "
                f"expected {ANALYSIS_WORKFLOW_SCHEMA_ID!r}"
            )
        schema_version = int(self.schema_version)
        if schema_version not in ANALYSIS_WORKFLOW_SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"unsupported analysis workflow schema_version {self.schema_version!r}"
            )
        object.__setattr__(self, "schema_version", schema_version)
        workflow_id = str(self.workflow_id).strip()
        if not NODE_ID_PATTERN.fullmatch(workflow_id):
            raise ValueError(f"invalid workflow_id: {self.workflow_id!r}")
        object.__setattr__(self, "workflow_id", workflow_id)
        object.__setattr__(self, "description", str(self.description).strip())
        nodes = tuple(self.nodes)
        targets = tuple(str(value).strip() for value in self.targets)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "targets", targets)
        node_by_id = {node.node_id: node for node in self.nodes}
        if len(node_by_id) != len(self.nodes):
            raise ValueError("workflow node ids must be unique")
        for node in self.nodes:
            unknown = sorted(set(node.depends_on) - set(node_by_id))
            if unknown:
                raise ValueError(
                    f"node {node.node_id!r} depends on unknown node(s): {', '.join(unknown)}"
                )
            if node.node_id in node.depends_on:
                raise ValueError(f"node {node.node_id!r} cannot depend on itself")
        unknown_targets = sorted(set(self.targets) - set(node_by_id))
        if unknown_targets:
            raise ValueError(
                f"unknown workflow target(s): {', '.join(unknown_targets)}"
            )
        if not self.targets:
            raise ValueError("analysis workflow must declare at least one target")

        stage_node_by_id = {
            node.stage_id: node for node in self.nodes if node.stage_id is not None
        }
        stage_node_count = sum(node.stage_id is not None for node in self.nodes)
        if len(stage_node_by_id) != stage_node_count:
            raise ValueError("canonical stage ids may appear only once in a workflow")
        for node in self.nodes:
            if node.stage_id is None:
                continue
            declared_stage_dependencies = {
                node_by_id[dependency].stage_id
                for dependency in node.depends_on
                if node_by_id[dependency].stage_id is not None
            }
            required_in_profile = {
                dependency
                for dependency in get_stage_spec(node.stage_id).depends_on
                if dependency in stage_node_by_id
            }
            missing = sorted(required_in_profile - declared_stage_dependencies)
            if missing:
                raise ValueError(
                    f"node {node.node_id!r} omits catalog dependency node(s): "
                    f"{', '.join(missing)}"
                )

        normalized_selection: dict[str, str] = {}
        known_stages = {
            node.stage_id for node in self.nodes if node.stage_id is not None
        }
        for raw_stage, raw_run in dict(self.run_selection).items():
            stage_id = canonical_stage_id(str(raw_stage))
            if stage_id not in known_stages:
                raise ValueError(
                    f"run_selection references stage {stage_id!r} outside the workflow"
                )
            run_name = str(raw_run).strip()
            if not run_name:
                raise ValueError(f"run_selection for {stage_id!r} cannot be empty")
            normalized_selection[stage_id] = run_name
        object.__setattr__(
            self, "run_selection", MappingProxyType(normalized_selection)
        )

        raw_scopes = dict(self.run_scopes)
        if schema_version == ANALYSIS_WORKFLOW_LEGACY_SCHEMA_VERSION and raw_scopes:
            raise ValueError("run_scopes requires analysis workflow schema_version 2")
        normalized_scopes: dict[str, str] = {}
        for raw_stage, raw_scope in raw_scopes.items():
            stage_id = canonical_stage_id(str(raw_stage))
            if stage_id not in known_stages:
                raise ValueError(
                    f"run_scopes references stage {stage_id!r} outside the workflow"
                )
            allowed = STAGE_RUN_SCOPE_VALUES.get(stage_id)
            if allowed is None:
                raise ValueError(f"stage {stage_id!r} does not support run scopes")
            scope = str(raw_scope).strip().lower()
            if scope not in allowed:
                raise ValueError(
                    f"unsupported run scope {scope!r} for stage {stage_id!r}; "
                    f"expected one of {sorted(allowed)!r}"
                )
            scoped_node = stage_node_by_id[stage_id]
            if scope == "provider" and (
                scoped_node.kind != "prerequisite"
                or scoped_node.runnable
                or scoped_node.depends_on
            ):
                raise ValueError(
                    "provider-scoped track_kinematics must be a non-runnable "
                    "sealed prerequisite with no workflow dependencies"
                )
            normalized_scopes[stage_id] = scope
        object.__setattr__(self, "run_scopes", MappingProxyType(normalized_scopes))

        if (
            schema_version < ANALYSIS_WORKFLOW_STAGE_METHODS_SCHEMA_VERSION
            and self.stage_methods
        ):
            raise ValueError(
                "stage_methods requires analysis workflow schema_version "
                f"{ANALYSIS_WORKFLOW_STAGE_METHODS_SCHEMA_VERSION}"
            )
        object.__setattr__(
            self,
            "stage_methods",
            MappingProxyType(
                _normalized_stage_methods(
                    self.stage_methods, known_stages=frozenset(known_stages)
                )
            ),
        )
        self._validate_eye_methods()

        # Import lazily to keep the contracts module independent of planner types.
        from .dag import topological_order

        self._validate_subject_mask_quality(topological_order(self))

    def _validate_eye_methods(self) -> None:
        """Require the eye nodes and the declared eye methods to agree."""

        node_by_stage = {node.stage_id: node for node in self.nodes}
        geometry_node = node_by_stage.get("eye_geometry")
        eye_node = node_by_stage.get("eye_angles")
        eye_method = self.stage_methods.get("eye_angles", {})
        geometry_method = self.stage_methods.get("eye_geometry", {})
        if geometry_node is None and not eye_method:
            return
        if geometry_node is not None and (
            geometry_node.kind != "prerequisite" or geometry_node.runnable
        ):
            raise ValueError(
                "eye_geometry must be a non-runnable prerequisite: it is produced "
                "by a separate GPU job, not by this workflow"
            )

        # Imported on use: only a profile that fixes an eye method needs the
        # accepted values, which the eye-angle writer owns.
        from fisheye.analysis.eye_angle_analysis import (
            EYE_ANGLE_METHOD_VERSION_V7,
            EYE_ANGLE_METHOD_VERSIONS,
            EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS,
            EYE_ANGLE_V7_ADMITTED_EYE_GEOMETRY_RECIPE_IDS,
        )

        version = eye_method.get("method_version")
        if version is not None and version not in EYE_ANGLE_METHOD_VERSIONS:
            raise ValueError(
                f"unknown stage_methods.eye_angles.method_version {version!r}; "
                f"expected one of {list(EYE_ANGLE_METHOD_VERSIONS)!r}"
            )
        gate = eye_method.get("mask_quality_gate")
        if gate is not None and gate != MASK_QUALITY_GATE_REQUIRED:
            raise ValueError(
                "stage_methods.eye_angles.mask_quality_gate must be "
                f"{MASK_QUALITY_GATE_REQUIRED!r} or omitted"
            )
        if (
            version in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS
            and "refined_subject_masks" not in node_by_stage
        ):
            raise ValueError(
                f"{version} requires a refined_subject_masks node, whose eye "
                "assignment method is checked at planning time"
            )
        reads_geometry = (
            eye_node is not None
            and geometry_node is not None
            and geometry_node.node_id in eye_node.depends_on
        )
        if version == EYE_ANGLE_METHOD_VERSION_V7:
            if not reads_geometry:
                raise ValueError(
                    f"{version} requires eye_angles to depend on an eye_geometry node"
                )
            recipe_id = geometry_method.get("recipe_id")
            if recipe_id not in EYE_ANGLE_V7_ADMITTED_EYE_GEOMETRY_RECIPE_IDS:
                raise ValueError(
                    f"{version} requires stage_methods.eye_geometry.recipe_id to be "
                    f"one of {sorted(EYE_ANGLE_V7_ADMITTED_EYE_GEOMETRY_RECIPE_IDS)!r}; "
                    f"got {recipe_id!r}"
                )
        elif geometry_node is not None:
            raise ValueError(
                "an eye_geometry node requires stage_methods.eye_angles."
                f"method_version {EYE_ANGLE_METHOD_VERSION_V7!r}; got {version!r}"
            )
        if (
            gate is not None
            and version not in EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS
        ):
            raise ValueError(
                "stage_methods.eye_angles.mask_quality_gate does not apply to "
                f"{version!r}"
            )

    def _validate_subject_mask_quality(self, order: tuple[str, ...]) -> None:
        """Require a runnable quality stage to be fully declared and to run first.

        A profile that requires the eye-mask gate without this stage still loads;
        planning refuses its eye angles
        (:mod:`fisheye.analysis_workflows.stage_method_admission`).
        """

        node_by_stage = {node.stage_id: node for node in self.nodes}
        quality_node = node_by_stage.get("subject_mask_quality")
        if quality_node is None:
            return
        if quality_node.kind != "analysis" or not quality_node.runnable:
            raise ValueError("subject_mask_quality must be a runnable analysis node")
        masks_node = node_by_stage.get("refined_subject_masks")
        if masks_node is None or quality_node.depends_on != (masks_node.node_id,):
            raise ValueError(
                "subject_mask_quality must depend on exactly the "
                "refined_subject_masks node"
            )
        method = self.stage_methods.get("subject_mask_quality")
        if method is None:
            raise ValueError(
                "a subject_mask_quality node requires "
                "stage_methods.subject_mask_quality"
            )
        # Imported on use, like the eye methods: the registry owns the values.
        from fisheye.shared.zarr.subject_mask_quality_recipes import (
            SUBJECT_MASK_QUALITY_RECIPES,
        )

        recipe = next(
            (
                candidate
                for candidate in SUBJECT_MASK_QUALITY_RECIPES.values()
                if candidate.profile_id == method["recipe_id"]
                and str(candidate.profile_version) == method["recipe_version"]
            ),
            None,
        )
        if recipe is None or recipe.required_extra_inputs:
            raise ValueError(
                "stage_methods.subject_mask_quality must name one registered recipe "
                "that reads only the stored refined masks; got "
                f"{method['recipe_id']!r} version {method['recipe_version']!r}"
            )
        # Importing the run rewrites the recording root.  The runner executes
        # nodes one at a time in this order, so no other node reads the recording
        # during the rewrite, and every later node reads the final root.
        # ``depends_on`` cannot express this: it is a data dependency, and would
        # make the motion and shape stages need a quality run they never read.
        earlier = [
            node_id
            for node_id in order[: order.index(quality_node.node_id)]
            if self.node_by_id[node_id].runnable
        ]
        if earlier:
            raise ValueError(
                "subject_mask_quality rewrites the recording root and must run "
                "before every other runnable node; list it before "
                + ", ".join(earlier)
            )
        eye_node = node_by_stage.get("eye_angles")
        if (
            eye_node is not None
            and quality_node.node_id in eye_node.depends_on
            and self.stage_methods.get("eye_angles", {}).get("mask_quality_gate")
            is None
        ):
            raise ValueError(
                "eye_angles depends on subject_mask_quality, so "
                "stage_methods.eye_angles.mask_quality_gate must be "
                f"{MASK_QUALITY_GATE_REQUIRED!r}"
            )

    @property
    def node_by_id(self) -> Mapping[str, WorkflowNode]:
        return MappingProxyType({node.node_id: node for node in self.nodes})

    def with_temporal_overrides(
        self,
        *,
        kinematics_sample_rate_hz: float | None = None,
        activity_spatial_bin_size_s: float | None = None,
    ) -> "AnalysisWorkflow":
        return replace(
            self,
            temporal_policy=self.temporal_policy.with_overrides(
                kinematics_sample_rate_hz=kinematics_sample_rate_hz,
                activity_spatial_bin_size_s=activity_spatial_bin_size_s,
            ),
        )

    def with_run_selection(self, updates: Mapping[str, str]) -> "AnalysisWorkflow":
        merged = dict(self.run_selection)
        merged.update(updates)
        return replace(self, run_selection=merged)

    def stage_run_scope(self, stage_id: str) -> str | None:
        """Return an explicit versioned namespace scope for one stage."""

        return self.run_scopes.get(canonical_stage_id(stage_id))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "AnalysisWorkflow":
        node_rows = raw.get("nodes")
        if isinstance(node_rows, str) or not isinstance(node_rows, Sequence):
            raise ValueError("analysis workflow nodes must be a sequence")
        nodes = tuple(
            WorkflowNode.from_mapping(row)
            for row in node_rows
            if isinstance(row, Mapping)
        )
        if len(nodes) != len(node_rows):
            raise ValueError("every analysis workflow node must be a mapping")
        run_selection = raw.get("run_selection") or {}
        if not isinstance(run_selection, Mapping):
            raise ValueError("run_selection must be a mapping")
        run_scopes = raw.get("run_scopes") or {}
        if not isinstance(run_scopes, Mapping):
            raise ValueError("run_scopes must be a mapping")
        stage_methods = raw.get("stage_methods")
        return cls(
            schema_id=str(raw.get("schema_id") or ""),
            schema_version=int(raw.get("schema_version") or 0),
            workflow_id=str(raw.get("workflow_id") or ""),
            description=str(raw.get("description") or ""),
            nodes=nodes,
            targets=_string_tuple(raw.get("targets"), label="targets"),
            temporal_policy=TemporalPolicy.from_mapping(raw.get("temporal_policy")),
            run_selection={
                str(key): str(value) for key, value in run_selection.items()
            },
            run_scopes={str(key): str(value) for key, value in run_scopes.items()},
            stage_methods={} if stage_methods is None else stage_methods,
        )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_id": self.schema_id,
            "schema_version": self.schema_version,
            "workflow_id": self.workflow_id,
            "description": self.description,
            "targets": list(self.targets),
            "temporal_policy": self.temporal_policy.to_dict(),
            "run_selection": dict(self.run_selection),
            "nodes": [node.to_dict() for node in self.nodes],
        }
        if self.schema_version >= ANALYSIS_WORKFLOW_SCHEMA_VERSION:
            payload["run_scopes"] = dict(self.run_scopes)
        if self.schema_version >= ANALYSIS_WORKFLOW_STAGE_METHODS_SCHEMA_VERSION:
            payload["stage_methods"] = {
                stage_id: dict(fields) for stage_id, fields in self.stage_methods.items()
            }
        return payload


def load_analysis_workflow(path: str | Path) -> AnalysisWorkflow:
    profile_path = Path(path).expanduser()
    payload = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"analysis workflow profile must contain a mapping: {profile_path}"
        )
    return AnalysisWorkflow.from_mapping(payload)


def default_core_behavior_profile_path() -> Path:
    return Path(__file__).resolve().parent / "profiles" / "core_behavior_v1.yaml"


def core_behavior_v2_profile_path() -> Path:
    return Path(__file__).resolve().parent / "profiles" / "core_behavior_v2.yaml"


def provider_motion_core_behavior_profile_path() -> Path:
    return (
        Path(__file__).resolve().parent
        / "profiles"
        / "core_behavior_provider_motion_v1.yaml"
    )


__all__ = [
    "ANALYSIS_WORKFLOW_SCHEMA_ID",
    "ANALYSIS_WORKFLOW_LEGACY_SCHEMA_VERSION",
    "ANALYSIS_WORKFLOW_SCHEMA_VERSION",
    "ANALYSIS_WORKFLOW_STAGE_METHODS_SCHEMA_VERSION",
    "ANALYSIS_WORKFLOW_SUPPORTED_SCHEMA_VERSIONS",
    "AnalysisWorkflow",
    "FRAMEWISE_RESOLUTION",
    "TemporalPolicy",
    "WorkflowNode",
    "core_behavior_v2_profile_path",
    "default_core_behavior_profile_path",
    "load_analysis_workflow",
    "provider_motion_core_behavior_profile_path",
]
