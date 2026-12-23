"""Runtime verification of selector-ineligible eye-angle candidates whose
subject-shape supplier is a normal selector-eligible publication.

Gated v6/v7 and ungated v7 eye-angle runs are always selector-ineligible
candidates; the subject shape they read is usually a selector-eligible
canonical publication.  The shared fixtures accept the synthetic subject
shape with a metadata stub that *echoes* whatever eligibility it is asked
for, which hides lifecycle mismatches.  Here that stub is replaced by one
that reports the publication's actual ``stage_selector_eligible`` and refuses
another expectation, as the real
``validate_sealed_subject_shape_publication_metadata`` does (its
``_require_state``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import zarr

from fisheye.analysis_workflows.execution_profiles import (
    PRODUCTION_EXECUTION_PROFILE_ID,
    SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
)
from fisheye.analysis_workflows.runtime_verification import (
    verify_persisted_stage_output,
)
from fisheye.shared import eye_geometry_source as eye_geometry_source_mod
from fisheye.shared.eye_geometry_source import (
    EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_AUTHORITY_SCOPE,
)
from tests.unit.fisheye import test_eye_angle_mask_quality_gate as gate

V6 = gate.V6
V7 = gate.V7
SHAPE_PATH = "analysis/subject_shape_runs/shape_1"
_no_registry = gate._no_registry


def install_truthful_subject_shape_metadata(monkeypatch) -> None:
    """Report the publication's real eligibility; refuse any other expectation."""

    echoing = eye_geometry_source_mod.validate_sealed_subject_shape_publication_metadata

    def truthful(root, path, *, expected_selector_eligible, expected_publication_owner, **kwargs):
        actual = root[path].attrs.get("stage_selector_eligible")
        if actual is not expected_selector_eligible:
            raise ValueError(
                "Subject-shape publication state must be exact status='complete', "
                f"eligible={expected_selector_eligible!r}."
            )
        return echoing(
            root,
            path,
            expected_selector_eligible=actual,
            expected_publication_owner=expected_publication_owner,
            **kwargs,
        )

    monkeypatch.setattr(
        eye_geometry_source_mod,
        "validate_sealed_subject_shape_publication_metadata",
        truthful,
    )


def verify(source: Path, run: str, *, profile: str, subject_shape: str = "shape_1"):
    return verify_persisted_stage_output(
        source,
        "eye_angles",
        requested_run=run,
        dependency_runs={"subject_shape": subject_shape},
        execution_profile_id=profile,
    )


def _run_attrs(source: Path, run: str) -> dict:
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    return dict(root[f"analysis/eye_angle_runs/{run}"].attrs)


def _set_shape_eligibility(source: Path, eligible: bool) -> None:
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    root[SHAPE_PATH].attrs["stage_selector_eligible"] = eligible
    zarr.consolidate_metadata(str(source))


def _assert_seal_is_canonical(attrs: dict) -> None:
    authority = attrs["eye_angle_source_contracts"]["eye_geometry"]["source_authority"]
    assert authority["authority_scope"] == EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_AUTHORITY_SCOPE
    assert "candidate_admission" not in authority


def _build(tmp_path, monkeypatch, method: str):
    if method == V6:
        source, members = gate.build_gated_v6_source(tmp_path, monkeypatch)
    else:
        source, members = gate.build_gated_v7_source(tmp_path, monkeypatch)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    # A normal selector-eligible subject-shape publication, named by latest.
    assert root[SHAPE_PATH].attrs["stage_selector_eligible"] is True
    assert root["analysis/subject_shape_runs"].attrs["latest"] == "shape_1"
    return source, members


@pytest.mark.parametrize(
    "method,gated",
    [(V6, True), (V7, True), (V7, False)],
    ids=["gated_v6", "gated_v7", "ungated_v7"],
)
def test_ineligible_candidate_over_eligible_subject_shape_verifies_under_canary(
    tmp_path, monkeypatch, method, gated
) -> None:
    source, members = _build(tmp_path, monkeypatch, method)
    install_truthful_subject_shape_metadata(monkeypatch)
    extra = gate.gate_args(members) if gated else ()
    gate.run_writer(source, "eye_candidate", method, *extra)
    zarr.consolidate_metadata(str(source))
    attrs = _run_attrs(source, "eye_candidate")
    assert attrs["stage_selector_eligible"] is False
    assert ("mask_quality" in attrs["eye_angle_source_contracts"]) is gated
    _assert_seal_is_canonical(attrs)

    accepted = verify(source, "eye_candidate", profile=SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID)
    assert accepted.available is True, accepted.reason

    # Still refused: the production profile (the run is a candidate) ...
    production = verify(source, "eye_candidate", profile=PRODUCTION_EXECUTION_PROFILE_ID)
    assert production.available is False
    # (refused already by availability discovery, before the strict verifier)
    assert "not selector-eligible" in (production.reason or ""), production.reason
    # ... another planned subject shape ...
    wrong = verify(
        source,
        "eye_candidate",
        profile=SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
        subject_shape="another_shape",
    )
    assert wrong.available is False
    assert "planned subject-shape authority" in (wrong.reason or "")
    # ... and a subject shape that is no longer the selector-eligible
    # publication the run sealed (now a candidate).
    _set_shape_eligibility(source, False)
    demoted = verify(source, "eye_candidate", profile=SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID)
    assert demoted.available is False
    assert "sealed it as a selector-eligible publication" in (demoted.reason or ""), demoted.reason
    # The sealed source_contract_attrs carry stage_selector_eligible=True.
    assert "Staged source contract attrs differ" in (demoted.reason or "")


def test_eligible_eye_angle_run_lifecycle_is_unchanged(tmp_path, monkeypatch) -> None:
    """An ungated v6 run is a selector-eligible publication: it verifies under
    the production profile and is refused under the canary profile, as before."""

    source, _members = _build(tmp_path, monkeypatch, V6)
    install_truthful_subject_shape_metadata(monkeypatch)
    gate.run_writer(source, "eye_plain", V6)
    zarr.consolidate_metadata(str(source))
    attrs = _run_attrs(source, "eye_plain")
    assert attrs["stage_selector_eligible"] is True
    _assert_seal_is_canonical(attrs)

    production = verify(source, "eye_plain", profile=PRODUCTION_EXECUTION_PROFILE_ID)
    assert production.available is True, production.reason
    canary = verify(source, "eye_plain", profile=SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID)
    assert canary.available is False
    # Production still requires the subject shape to be selector eligible.
    _set_shape_eligibility(source, False)
    demoted = verify(source, "eye_plain", profile=PRODUCTION_EXECUTION_PROFILE_ID)
    assert demoted.available is False
    assert "Staged source contract attrs differ" in (demoted.reason or ""), demoted.reason


def test_lifecycle_rule_by_profile_seal_and_run_kind() -> None:
    """The expected subject-shape lifecycle, from the profile, the sealed
    authority's scope and contract attrs, and whether the run is
    selector-ineligible by construction."""

    from fisheye.analysis_workflows.execution_profiles import (
        resolve_workflow_execution_profile,
    )
    from fisheye.analysis_workflows.runtime_verification import (
        _expected_subject_shape_selector_eligibility as expected,
    )
    from fisheye.shared.eye_geometry_source import (
        EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_CANDIDATE_AUTHORITY_SCOPE,
    )

    production = resolve_workflow_execution_profile(PRODUCTION_EXECUTION_PROFILE_ID)
    canary = resolve_workflow_execution_profile(SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID)
    canonical = {
        "authority_scope": EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_AUTHORITY_SCOPE,
        "source_contract_attrs": {"stage_selector_eligible": True},
    }
    candidate = {
        "authority_scope": EYE_GEOMETRY_STAGED_SUBJECT_SHAPE_CANDIDATE_AUTHORITY_SCOPE,
        "source_contract_attrs": {"stage_selector_eligible": False},
        "candidate_admission": {},
    }
    gated_v6 = {"method_version": V6, "eye_angle_source_contracts": {"mask_quality": {}}}
    ungated_v6 = {"method_version": V6, "eye_angle_source_contracts": {}}
    ungated_v7 = {"method_version": V7, "eye_angle_source_contracts": {}}
    # Production: always selector eligible, whatever the seal says.
    for attrs in (gated_v6, ungated_v6, ungated_v7):
        assert expected(attrs, canonical, production) is True
        assert expected(attrs, candidate, production) is True
    # Canary, candidate seal: a selector-ineligible subject shape (as before).
    for attrs in (gated_v6, ungated_v6, ungated_v7):
        assert expected(attrs, candidate, canary) is False
    # Canary, canonical seal: selector eligible for runs ineligible by construction.
    assert expected(gated_v6, canonical, canary) is True
    assert expected(ungated_v7, canonical, canary) is True
    with pytest.raises(ValueError, match="supported only for eye_angle_analysis.v7 and mask-quality-gated"):
        expected(ungated_v6, canonical, canary)
    # A canonical scope whose sealed attrs do not say eligible is not trusted
    # to widen anything (the authority validator refuses it later).
    odd = dict(canonical, source_contract_attrs={"stage_selector_eligible": False})
    assert expected(gated_v6, odd, canary) is False
