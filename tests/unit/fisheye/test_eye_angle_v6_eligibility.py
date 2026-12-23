"""eye_angle_analysis.v6 as an accepted, selector-eligible method version.

Section (a) pins v5 behaviour that this change must leave identical: the
writer's eligibility rule, v5 publication from a selector-ineligible
subject-shape candidate, and cohort-export plans without eye-angle sources or
written before eye-angle method versions were recorded.

Section (b) covers v6: selector-eligible through the normal production path,
selector-ineligible from a candidate subject shape or a candidate storage
profile, and readable through the production (selector-eligible) eye-trace
binder and stage availability.

Section (c) covers cohort exports: per-member eye-angle method versions in the
plan (and so the manifest) parameters, mixed cohorts refused by default, and
the explicit, recorded override.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import zarr

from fisheye.analysis import eye_angle_analysis as eye_writer
from fisheye.analysis.eye_angle_io import (
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    EyeAngleIOError,
)
from fisheye.analysis.eye_angle_storage import (
    EYE_ANGLE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
)
from fisheye.analysis_workflows.availability import discover_stage_availability
from fisheye.analysis_workflows.core_behavior_cohort_adapter import (
    core_behavior_capability_contract,
)
from fisheye.analysis_workflows.execution_profiles import (
    SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
)
from fisheye.analysis_workflows.materializers import eye_angles as mod
from fisheye.analysis_workflows.validated_behavior_cohort import (
    build_validated_behavior_bundle_set,
    build_validated_behavior_cohort_membership,
    policy_envelope,
)
from fisheye.analytics_exports import validated_behavior_cohort as cohort
from fisheye.analytics_exports.eye_trace_samples import bind_eye_trace_source
from fisheye.analytics_exports.validated_behavior_core_behavior_contracts import (
    EYE_TRACE_CAPABILITY,
)
from fisheye.analytics_exports.validated_behavior_eye_median_contracts import (
    EYE_MEDIAN_EXPORT_PROFILE_ID,
    EYE_MEDIAN_EXPORT_TABLE_SPECS,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from tests.unit.fisheye import test_eye_angle_materializer as tm
from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6

V5 = eye_writer.EYE_ANGLE_METHOD_VERSION_V5
V6 = eye_writer.EYE_ANGLE_METHOD_VERSION_V6
LAYOUT = eye_writer.EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2
LEGACY_LAYOUT = eye_writer.EYE_ANGLE_LAYOUT_HIERARCHICAL_V1


@pytest.fixture(autouse=True)
def _no_writer_registry(monkeypatch):
    monkeypatch.setattr(
        eye_writer, "emit_eye_angle_stage_completion", lambda *a, **k: False
    )


def _capture_materializer_registry(monkeypatch) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    def capture(root, zarr_path, **kwargs):  # type: ignore[no-untyped-def]
        run = kwargs["run_group"]
        events.append(
            {
                "run_name": kwargs["run_name"],
                "eligible": run.attrs.get("stage_selector_eligible"),
                "method_version": run.attrs.get("method_version"),
            }
        )
        return True

    monkeypatch.setattr(mod, "emit_eye_angle_stage_completion", capture)
    return events


# ---------------------------------------------------------------------------
# (a) v5 preservation.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method_version", [V5, V6])
def test_writer_eligibility_matrix(method_version: str) -> None:
    """v5 rows are the historical rule; v6 now follows exactly the same rule."""

    def eligible(**overrides: Any) -> bool:
        kwargs: dict[str, Any] = dict(
            diagnostic_output=False,
            staged_input_integrity_receipt=None,
            output_layout=LAYOUT,
            storage_candidate=False,
            method_version=method_version,
        )
        kwargs.update(overrides)
        return eye_writer._is_selector_eligible_eye_angle_output(**kwargs)

    assert eligible() is True
    assert eligible(output_layout=LEGACY_LAYOUT) is False
    assert eligible(diagnostic_output=True) is False
    assert eligible(staged_input_integrity_receipt={"record_sha256": "x"}) is False
    assert eligible(storage_candidate=True) is False


def test_writer_eligibility_refuses_unknown_method_version() -> None:
    with pytest.raises(ValueError):
        eye_writer._is_selector_eligible_eye_angle_output(
            diagnostic_output=False,
            staged_input_integrity_receipt=None,
            output_layout=LAYOUT,
            # eye_angle_analysis.v7 now exists (always ineligible, see
            # test_eye_angle_method_v7); v8 is still unknown.
            method_version="eye_angle_analysis.v8",
        )


def test_v5_publication_from_candidate_subject_shape_is_unchanged(
    tmp_path: Path, monkeypatch
) -> None:
    """Pins existing v5 behaviour; it is deliberately not changed here.

    A v5 run planned from an explicitly admitted selector-ineligible
    subject-shape candidate with the default (non-candidate) storage profile
    publishes selector-eligible and moves the parent selectors.  v6 does not
    (see ``test_v6_from_candidate_subject_shape_stays_ineligible``).
    """

    events = _capture_materializer_registry(monkeypatch)
    monkeypatch.setattr(
        mod,
        "git_identity",
        lambda **_kwargs: {"git_sha": "a" * 40, "git_short_sha": "a" * 8, "git_dirty": False},
    )
    source = tmp_path / "source.zarr"
    tm._build_source(source)
    owner = tm._accept_synthetic_completed_ineligible_subject_shape_candidate(
        monkeypatch, source
    )
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch",
        subject_shape_run="shape_1",
        subject_shape_candidate_owner=owner,
        keypoint_run="kp_raw_1",
        run_name="eye_1",
        chunk_rows=2,
        fps=100.0,
    )
    assert result["status"] == "complete"
    assert result["publish"]["registry_updated"] is True
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/eye_angle_runs"]
    assert parent.attrs["latest"] == "eye_1"
    assert parent.attrs["latest_complete"] == "eye_1"
    assert parent["eye_1"].attrs["stage_selector_eligible"] is True
    assert parent["eye_1"].attrs["method_version"] == V5
    assert events == [{"run_name": "eye_1", "eligible": True, "method_version": V5}]


# ---------------------------------------------------------------------------
# (b) v6 eligibility.
# ---------------------------------------------------------------------------


def test_v6_production_publication_is_selector_eligible(
    tmp_path: Path, monkeypatch
) -> None:
    events = _capture_materializer_registry(monkeypatch)
    source = tmp_path / "source.zarr"
    tmv6.build_v6_source(monkeypatch, source)
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_v6",
        eye_angle_method_version=V6,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )
    assert result["status"] == "complete"
    publication = result["publish"]
    assert publication["registry_updated"] is True
    assert publication["promotion_policy"] == (
        "complete_ineligible_then_pointers_then_eligibility_final"
    )
    assert publication["metadata_visibility_policy"][
        "consolidated_parent_selectors_must_select_published_run"
    ] is True
    assert events == [{"run_name": "eye_v6", "eligible": True, "method_version": V6}]
    for consolidated in (False, True):
        root = zarr.open_group(
            str(source), mode="r", use_consolidated=consolidated
        )
        parent = root["analysis/eye_angle_runs"]
        assert parent.attrs["latest"] == "eye_v6"
        assert parent.attrs["latest_complete"] == "eye_v6"
        run = parent["eye_v6"]
        assert run.attrs["stage_selector_eligible"] is True
        assert run.attrs["method_version"] == V6
        assert "publication_scope" not in run.attrs

    # Downstream: the production (selector-eligible) eye-trace binder used by
    # the cohort adapter's production profile accepts the v6 run, the canary
    # binder refuses it, and production stage availability selects it.
    root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    binding = bind_eye_trace_source(
        root,
        zarr_path=source,
        eye_angle_run="eye_v6",
        authority_profile_id=EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
    )
    assert binding["source_method_version"] == V6
    assert binding["selection_snapshot"]["mode"] == "explicit_run"
    assert binding["completion_snapshot"]["selector_eligible"] is True
    assert binding["median_filter"] is not None
    with pytest.raises(EyeAngleIOError, match="not selector-ineligible"):
        bind_eye_trace_source(
            root,
            zarr_path=source,
            eye_angle_run="eye_v6",
            authority_profile_id=(
                EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
            ),
        )
    availability = discover_stage_availability(source, "eye_angles")
    assert availability.available is True
    assert availability.run_name == "eye_v6"
    canary = discover_stage_availability(
        source,
        "eye_angles",
        requested_run="eye_v6",
        execution_profile_id=SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    )
    assert canary.available is False


def test_v6_from_candidate_subject_shape_stays_ineligible(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        mod,
        "emit_eye_angle_stage_completion",
        lambda *a, **k: pytest.fail("candidate publication emitted registry"),
    )
    source = tmp_path / "source.zarr"
    tmv6.build_v6_source(monkeypatch, source)
    owner = tm._accept_synthetic_completed_ineligible_subject_shape_candidate(
        monkeypatch, source
    )
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_v6",
        eye_angle_method_version=V6,
        subject_shape_candidate_owner=owner,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )
    assert result["status"] == "complete"
    assert result["publish"]["registry_updated"] is False
    assert result["publish"]["promotion_policy"] == (
        "immutable_named_candidate_no_pointer_or_registry_activation"
    )
    for consolidated in (False, True):
        root = zarr.open_group(
            str(source), mode="r", use_consolidated=consolidated
        )
        parent = root["analysis/eye_angle_runs"]
        assert parent.attrs.get("latest") is None
        assert parent.attrs.get("latest_complete") is None
        assert parent["eye_v6"].attrs["stage_selector_eligible"] is False
        assert parent["eye_v6"].attrs["palette_run_completion_status"] == "complete"


def test_v6_with_candidate_storage_profile_stays_ineligible(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        mod,
        "emit_eye_angle_stage_completion",
        lambda *a, **k: pytest.fail("candidate publication emitted registry"),
    )
    source = tmp_path / "source.zarr"
    tmv6.build_v6_source(monkeypatch, source)
    arguments = dict(tmv6._MATERIALIZE_ARGS)
    arguments.update(execution_backend="serial_driver")
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_v6_candidate",
        eye_angle_method_version=V6,
        storage_profile=EYE_ANGLE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **arguments,
    )
    assert result["status"] == "complete"
    assert result["publish"]["registry_updated"] is False
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/eye_angle_runs"]
    assert parent.attrs.get("latest") is None
    run = parent["eye_v6_candidate"]
    assert run.attrs["stage_selector_eligible"] is False
    assert run.attrs["method_version"] == V6
    # The storage-candidate scope is no longer overwritten by a v6 scope.
    assert run.attrs["publication_scope"] == "storage_benchmark_candidate_only"


def test_v6_direct_writer_run_is_selector_eligible(tmp_path: Path, monkeypatch) -> None:
    from tests.unit.fisheye.test_eye_angle_v6_median import _direct_v6_run

    source, run = _direct_v6_run(tmp_path, monkeypatch)
    assert run.attrs["stage_selector_eligible"] is True
    assert "publication_scope" not in run.attrs
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert root["analysis/eye_angle_runs"].attrs["latest"] == "eye_direct"


# ---------------------------------------------------------------------------
# (c) Cohort exports: method versions, mixed refusal, explicit override.
# ---------------------------------------------------------------------------

_COMMIT = "a" * 40
_NOW = "2026-12-20T12:00:00Z"


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _cohort_inputs(
    tmp_path: Path, method_versions: list[str | None]
) -> tuple[Path, Path]:
    """Membership + bundle set; ``None`` gives a member with no eye source."""

    analysis_root = (tmp_path / "recordings").resolve()
    receipt_root = (tmp_path / "receipts").resolve()
    bundle_root = (tmp_path / "bundles").resolve()
    for path in (analysis_root, receipt_root, bundle_root):
        path.mkdir(parents=True)
    ids = [f"recording-{index}" for index in range(len(method_versions))]
    source_members = [{"recording_id": recording_id} for recording_id in ids]
    source_path = tmp_path / "source-membership.json"
    _write_json(source_path, {"members": source_members})
    decision_path = tmp_path / "decision.md"
    decision_path.write_text("one recording is one analysis unit\n", encoding="utf-8")
    members = []
    receipts: dict[str, list[dict[str, Any]]] = {}
    for ordinal, recording_id in enumerate(ids, start=1):
        receipt_path = receipt_root / recording_id / "receipt.json"
        _write_json(receipt_path, {"status": "complete"})
        receipts[recording_id] = [
            {
                "role": "fixture_admission",
                "path": str(receipt_path.resolve()),
                "file_sha256": _file_sha256(receipt_path),
                "record_sha256": _digest(f"receipt-{recording_id}"),
                "schema_id": "fixture.receipt",
                "schema_version": 1,
            }
        ]
        members.append(
            {
                "source_ordinal": ordinal,
                "dataset_id": f"dataset-{ordinal}",
                "recording_id": recording_id,
                "analysis_zarr": str(analysis_root / f"{recording_id}.zarr"),
                "protocol_names": ["core-behavior"],
                "protocol_hashes": [_digest("protocol")],
                "source_member_sha256": canonical_json_sha256(
                    {"recording_id": recording_id}
                ),
                "source_subject_ids": [f"subject-{ordinal}"],
                "source_subject_identity_status": "capture_time_non_authoritative",
                "acquisition_batch_id": None,
                "acquisition_batch_identity_status": "missing_historical_not_inferred",
                "analysis_unit_kind": "recording",
                "analysis_unit_id": recording_id,
                "membership_state": "admitted",
                "reason_code": None,
                "disposition_evidence": {
                    "evidence_type": "fixture_decision_v1",
                    "detail": "exact fixture authority accepted",
                    "path": None,
                    "file_sha256": None,
                    "record_sha256": None,
                },
                "admission_receipts": receipts[recording_id],
            }
        )
    membership = build_validated_behavior_cohort_membership(
        membership_id="eye-method-versions",
        source_membership={
            "adapter_id": "eye_method_version_fixture_v1",
            "schema_id": "fixture.closed_membership",
            "schema_version": 1,
            "profile": "eye_method_version_fixture_v1",
            "path": str(source_path.resolve()),
            "file_sha256": _file_sha256(source_path),
            "record_sha256": _digest("source-membership"),
            "member_count": len(ids),
            "source_members_sha256": canonical_json_sha256(
                [canonical_json_sha256(item) for item in source_members]
            ),
        },
        members=members,
        analysis_zarr_root=analysis_root,
        admission_receipt_root=receipt_root,
        analysis_unit_policy=policy_envelope(
            {
                "policy_id": "recording_scoped_fixture_v1",
                "analysis_unit_kind": "recording",
                "member_id_field": "recording_id",
                "decision_evidence": {
                    "path": str(decision_path.resolve()),
                    "file_sha256": _file_sha256(decision_path),
                },
            }
        ),
        acquisition_batch_policy=policy_envelope(
            {
                "policy_id": "missing_batch_fixture_v1",
                "missing_identity_status": "missing_historical_not_inferred",
                "authoritative_identity_status": "authoritative",
                "inference_allowed": False,
            }
        ),
        temporal_alignment_policy=policy_envelope(
            {
                "policy_id": "framewise_fixture_v1",
                "temporal_alignment_requirement": "exact_acquisition_frame",
            }
        ),
        palette_commit=_COMMIT,
        created_at_utc=_NOW,
    )
    membership_path = tmp_path / "membership.json"
    _write_json(membership_path, membership)
    contract = core_behavior_capability_contract(EYE_MEDIAN_EXPORT_PROFILE_ID)
    bundle_members = []
    for recording_id, version in zip(ids, method_versions, strict=True):
        bundle_path = bundle_root / f"{recording_id}.bundle.json"
        _write_json(bundle_path, {"status": "complete"})
        capabilities = {}
        for key in contract["keys"]:
            binding: dict[str, Any] = {"fixture_binding": key}
            if key == EYE_TRACE_CAPABILITY and version is not None:
                binding = {
                    "profile_id": "eye_trace_samples_v2",
                    "source_binding": {
                        "stage_id": "eye_angles",
                        "recording_id": recording_id,
                        "run_name": f"eye_{recording_id}",
                        "source_method_version": version,
                    },
                }
            capabilities[key] = {
                "state": "complete",
                "reason_code": None,
                "detail": None,
                "binding": binding,
            }
        bundle_members.append(
            {
                "recording_id": recording_id,
                "bundle_state": "complete",
                "reason_code": None,
                "bundle": {
                    "adapter_id": "core_behavior_fixture",
                    "path": str(bundle_path.resolve()),
                    "file_sha256": _file_sha256(bundle_path),
                    "record_sha256": _digest(f"bundle-{recording_id}"),
                    "schema_id": "fixture.core_behavior_bundle",
                    "schema_version": 1,
                    "method_id": "fixture_core_behavior_bundle_v1",
                    "status": "complete",
                    "receipt_bindings": receipts[recording_id],
                    "binding_inventory_sha256": _digest("binding-inventory"),
                },
                "capabilities": capabilities,
            }
        )
    bundle_set = build_validated_behavior_bundle_set(
        bundle_set_id="eye-method-version-bundles",
        membership=membership,
        membership_path=membership_path,
        membership_file_sha256=_file_sha256(membership_path),
        bundle_root=bundle_root,
        bundle_profile={
            "adapter_id": "core_behavior_fixture",
            "export_profile_id": EYE_MEDIAN_EXPORT_PROFILE_ID,
        },
        capability_contract=contract,
        members=bundle_members,
        palette_commit=_COMMIT,
        created_at_utc=_NOW,
    )
    bundle_set_path = tmp_path / "bundle-set.json"
    _write_json(bundle_set_path, bundle_set)
    return membership_path, bundle_set_path


def _plan(
    tmp_path: Path, membership_path: Path, bundle_set_path: Path, **kwargs: Any
) -> dict[str, Any]:
    return cohort.build_validated_behavior_export_plan(
        membership_path=membership_path,
        bundle_set_path=bundle_set_path,
        export_run_id="eye-method-version-export",
        shard_root=(tmp_path / "shards").resolve(),
        publication_root=(tmp_path / "publication").resolve(),
        palette_commit=_COMMIT,
        palette_repo=Path(__file__).resolve().parents[3],
        table_specs=EYE_MEDIAN_EXPORT_TABLE_SPECS,
        export_profile_id=EYE_MEDIAN_EXPORT_PROFILE_ID,
        created_at_utc=_NOW,
        **kwargs,
    )


def _read_plan(tmp_path: Path, plan: dict[str, Any]) -> Any:
    path = tmp_path / f"plan-{plan['plan_sha256'][:12]}.json"
    cohort.write_validated_behavior_export_plan(path, plan)
    return cohort.read_validated_behavior_export_plan(
        path, table_specs=EYE_MEDIAN_EXPORT_TABLE_SPECS
    )


def _resealed_without_method_versions(plan: dict[str, Any]) -> dict[str, Any]:
    """A plan as written before method versions were recorded."""

    body = {key: value for key, value in plan.items() if key != "plan_sha256"}
    body["parameters"] = dict(cohort.DEFAULT_EXPORT_PARAMETERS)
    return {**body, "plan_sha256": canonical_json_sha256(body)}


def test_cohort_without_eye_sources_keeps_default_parameters(tmp_path: Path) -> None:
    membership, bundle_set = _cohort_inputs(tmp_path, [None, None])
    plan = _plan(tmp_path, membership, bundle_set)
    assert plan["parameters"] == cohort.DEFAULT_EXPORT_PARAMETERS
    _read_plan(tmp_path, plan)
    with pytest.raises(cohort.ValidatedBehaviorExportError, match="no eye-angle source"):
        _plan(
            tmp_path,
            membership,
            bundle_set,
            allow_mixed_eye_angle_method_versions=True,
        )


def test_legacy_uniform_plan_without_method_versions_still_validates(
    tmp_path: Path,
) -> None:
    membership, bundle_set = _cohort_inputs(tmp_path, [V5, V5])
    legacy = _resealed_without_method_versions(_plan(tmp_path, membership, bundle_set))
    plan, _membership, _bundle_set = _read_plan(tmp_path, legacy)
    assert cohort.EYE_ANGLE_METHOD_VERSIONS_PARAMETER not in plan["parameters"]


@pytest.mark.parametrize("version", [V5, V6])
def test_uniform_cohort_records_every_member_method_version(
    tmp_path: Path, version: str
) -> None:
    membership, bundle_set = _cohort_inputs(tmp_path, [version, version])
    plan = _plan(tmp_path, membership, bundle_set)
    record = plan["parameters"][cohort.EYE_ANGLE_METHOD_VERSIONS_PARAMETER]
    assert record == {
        "policy_id": cohort.EYE_ANGLE_METHOD_VERSION_POLICY_REFUSE_MIXED,
        "mixed_method_versions_override": False,
        "mixed": False,
        "method_versions": [version],
        "members": [
            {
                "member_ordinal": 1,
                "recording_id": "recording-0",
                "eye_angle_run": "eye_recording-0",
                "eye_angle_method_version": version,
            },
            {
                "member_ordinal": 2,
                "recording_id": "recording-1",
                "eye_angle_run": "eye_recording-1",
                "eye_angle_method_version": version,
            },
        ],
    }
    # The default parameters stay untouched; the record is added per plan.
    assert cohort.EYE_ANGLE_METHOD_VERSIONS_PARAMETER not in (
        cohort.DEFAULT_EXPORT_PARAMETERS
    )
    _read_plan(tmp_path, plan)


def test_mixed_cohort_is_refused_by_default_naming_members(tmp_path: Path) -> None:
    membership, bundle_set = _cohort_inputs(tmp_path, [V5, V6, None])
    with pytest.raises(cohort.ValidatedBehaviorExportError) as excinfo:
        _plan(tmp_path, membership, bundle_set)
    message = str(excinfo.value)
    assert "recording-0" in message and V5 in message
    assert "recording-1" in message and V6 in message
    assert "recording-2" not in message
    assert "allow_mixed_eye_angle_method_versions" in message
    assert "--allow-mixed-eye-angle-method-versions" in message


def test_mixed_cohort_override_is_recorded_and_validated(tmp_path: Path) -> None:
    membership, bundle_set = _cohort_inputs(tmp_path, [V5, V6])
    plan = _plan(
        tmp_path,
        membership,
        bundle_set,
        allow_mixed_eye_angle_method_versions=True,
    )
    record = plan["parameters"][cohort.EYE_ANGLE_METHOD_VERSIONS_PARAMETER]
    assert record["policy_id"] == (
        cohort.EYE_ANGLE_METHOD_VERSION_POLICY_ALLOW_MIXED_OVERRIDE
    )
    assert record["mixed_method_versions_override"] is True
    assert record["mixed"] is True
    assert record["method_versions"] == [V5, V6]
    assert [item["eye_angle_method_version"] for item in record["members"]] == [V5, V6]
    _read_plan(tmp_path, plan)

    # A plan that drops the override (or the whole record) for a mixed cohort
    # does not validate, nor does a stale or altered record.
    body = {key: value for key, value in plan.items() if key != "plan_sha256"}
    for label, parameters in (
        ("legacy", dict(cohort.DEFAULT_EXPORT_PARAMETERS)),
        (
            "override dropped",
            {
                **plan["parameters"],
                cohort.EYE_ANGLE_METHOD_VERSIONS_PARAMETER: {
                    **record,
                    "policy_id": cohort.EYE_ANGLE_METHOD_VERSION_POLICY_REFUSE_MIXED,
                    "mixed_method_versions_override": False,
                },
            },
        ),
        (
            "member version altered",
            {
                **plan["parameters"],
                cohort.EYE_ANGLE_METHOD_VERSIONS_PARAMETER: {
                    **record,
                    "members": [
                        {**record["members"][0], "eye_angle_method_version": V6},
                        record["members"][1],
                    ],
                },
            },
        ),
    ):
        forged_body = {**body, "parameters": parameters}
        forged = {**forged_body, "plan_sha256": canonical_json_sha256(forged_body)}
        with pytest.raises(cohort.ValidatedBehaviorExportError):
            _read_plan(tmp_path / label.replace(" ", "_"), forged)


def test_caller_parameters_cannot_preempt_the_method_version_record(
    tmp_path: Path,
) -> None:
    membership, bundle_set = _cohort_inputs(tmp_path, [V5, V6])
    with pytest.raises(cohort.ValidatedBehaviorExportError, match="derived"):
        _plan(
            tmp_path,
            membership,
            bundle_set,
            parameters={
                **cohort.DEFAULT_EXPORT_PARAMETERS,
                cohort.EYE_ANGLE_METHOD_VERSIONS_PARAMETER: {"policy_id": "anything"},
            },
        )


def test_export_cli_exposes_the_override() -> None:
    from fisheye.utils import materialize_validated_behavior_cohort_export as cli

    common = [
        "plan",
        "--membership", "/tmp/m.json",
        "--bundle-set", "/tmp/b.json",
        "--export-run-id", "run",
        "--plan-output", "/tmp/p.json",
        "--shard-root", "/tmp/s",
        "--publication-root", "/tmp/r",
    ]
    assert cli._parser().parse_args(common).allow_mixed_eye_angle_method_versions is False
    assert (
        cli._parser()
        .parse_args([*common, "--allow-mixed-eye-angle-method-versions"])
        .allow_mixed_eye_angle_method_versions
        is True
    )
