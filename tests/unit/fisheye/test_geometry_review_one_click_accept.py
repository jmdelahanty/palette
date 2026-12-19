"""One press of Accept in the geometry review app records a complete decision."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from apps.marimo.components.geometry_review import (
    GeometryApprovalCandidateOption,
    GeometryApprovalDetectionOption,
    GeometryEvidenceError,
    one_click_approval_defaults,
    one_click_approval_values,
)
from fisheye.registry.geometry_review_approval import APPROVAL_CHOICES

APP_SOURCE = Path(__file__).resolve().parents[3] / "apps/marimo/geometry_review.py"

CANDIDATE = GeometryApprovalCandidateOption(
    run_id="acquisition_candidate_a",
    candidate_kind="acquisition",
    candidate_record_sha256="a" * 64,
)
DETECTION = GeometryApprovalDetectionOption(
    group_path="detect_runs/detect_a",
    run_id="detect_a",
    row_count=10,
    binding_sha256="b" * 64,
)


def test_defaults_without_arguments_are_rig_dish_unresolved_no_margin() -> None:
    defaults = one_click_approval_defaults({})

    assert defaults.selected_candidate_kind == "acquisition"
    assert defaults.selected_candidate_kind in APPROVAL_CHOICES
    assert defaults.semantic_compatibility == "projected_edges_unresolved"
    assert defaults.gate_margin_mm is None
    assert defaults.registry_update == "job"
    assert defaults.decision_reason.strip()
    assert defaults.gate_description == "the rig's dish"


def test_margin_is_recorded_in_description_reason_and_only_for_rig_dish() -> None:
    defaults = one_click_approval_defaults({"gate-margin-mm": "1.5"})

    assert defaults.gate_margin_mm == 1.5
    assert defaults.gate_description == "the rig's dish plus 1.5 mm"
    assert "1.5 mm" in defaults.decision_reason
    assert defaults.margin_for("acquisition") == 1.5
    assert defaults.margin_for("palette") is None


def test_explicit_arguments_override_every_default() -> None:
    defaults = one_click_approval_defaults(
        {
            "accept-gate": "palette",
            "accept-edge-relationship": "different_feature_confirmed",
            "accept-reason": "Rig dish visibly off on this session.",
            "registry-update": "none",
        }
    )

    assert defaults.selected_candidate_kind == "palette"
    assert defaults.semantic_compatibility == "different_feature_confirmed"
    assert defaults.decision_reason == "Rig dish visibly off on this session."
    assert defaults.registry_update == "none"
    assert defaults.gate_margin_mm is None


@pytest.mark.parametrize(
    "arguments",
    [
        {"accept-gate": "nominal"},
        {"accept-edge-relationship": "looks_fine"},
        {"gate-margin-mm": "-1"},
        {"gate-margin-mm": "wide"},
        {"gate-margin-mm": "1.5", "accept-gate": "palette"},
        {"registry-update": "later"},
    ],
)
def test_bad_launch_arguments_are_refused(arguments: dict[str, str]) -> None:
    with pytest.raises(GeometryEvidenceError):
        one_click_approval_defaults(arguments)


def test_accept_values_are_the_complete_request_decision() -> None:
    defaults = one_click_approval_defaults({"gate-margin-mm": 1.5})

    values = one_click_approval_values(
        defaults,
        candidates=(CANDIDATE,),
        detections=(DETECTION,),
        reviewer="operator",
        reviewed_at_utc="2026-12-19T12:00:00Z",
    )

    assert values == {
        "selected_candidate_kind": "acquisition",
        "semantic_compatibility": "projected_edges_unresolved",
        "acquisition_candidate_run": "acquisition_candidate_a",
        "source_detection_group_path": "detect_runs/detect_a",
        "reviewer": "operator",
        "reviewed_at_utc": "2026-12-19T12:00:00Z",
        "decision_reason": defaults.decision_reason,
    }


@pytest.mark.parametrize(
    ("candidates", "detections", "reviewer"),
    [
        ((), (DETECTION,), "operator"),
        ((CANDIDATE, CANDIDATE), (DETECTION,), "operator"),
        ((CANDIDATE,), (), "operator"),
        ((CANDIDATE,), (DETECTION, DETECTION), "operator"),
        ((CANDIDATE,), (DETECTION,), "  "),
    ],
)
def test_accept_never_guesses_between_sources_or_reviewers(
    candidates: tuple, detections: tuple, reviewer: str
) -> None:
    with pytest.raises(GeometryEvidenceError):
        one_click_approval_values(
            one_click_approval_defaults({}),
            candidates=candidates,
            detections=detections,
            reviewer=reviewer,
            reviewed_at_utc="2026-12-19T12:00:00Z",
        )


def test_app_has_one_accept_button_and_no_typed_confirmation() -> None:
    source = APP_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)

    run_buttons = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "run_button"
    ]
    assert len(run_buttons) == 1
    labels = [
        keyword.value.value
        for keyword in run_buttons[0].keywords
        if keyword.arg == "label"
    ]
    assert labels == ["Accept"]
    assert "Typed confirmation" not in source
    assert '"confirmation"' not in source
    # Both the button and the detailed form pass the margin and registry choice.
    assert "gate_margin_mm=accept_defaults.margin_for(" in source
    assert "registry_update=accept_defaults.registry_update" in source
