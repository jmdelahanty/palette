"""One press of Accept in the geometry review app records a complete decision."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest

from apps.marimo.components.geometry_review import (
    GeometryApprovalCandidateOption,
    GeometryApprovalDetectionOption,
    GeometryEvidenceError,
    approval_progress_by_dataset,
    approval_status_text,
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


def _write_request(root: Path, request_id: str, dataset_id: str, reviewed: str) -> None:
    (root / "requests").mkdir(parents=True, exist_ok=True)
    (root / "requests" / f"{request_id}.json").write_text(
        json.dumps(
            {
                "request_id": request_id,
                "identity": {
                    "dataset": {"dataset_id": dataset_id},
                    "decision": {
                        "reviewed_at_utc": reviewed,
                        "selected_candidate_kind": "acquisition",
                    },
                },
                "pipeline": {"registered_gate_margin_mm": 1.5},
            }
        ),
        encoding="utf-8",
    )


def _write_run(
    root: Path, request_id: str, statuses: list[tuple[str, str]], *, jobs: int = 4
) -> None:
    run = root / "runs" / request_id
    (run / "status").mkdir(parents=True, exist_ok=True)
    (run / "lsf_submission.json").write_text(
        json.dumps({"jobs": [{"job_key": f"job_{index}"} for index in range(jobs)]}),
        encoding="utf-8",
    )
    for order, (job_key, status) in enumerate(statuses):
        path = run / "status" / f"{job_key}.{order}.json"
        path.write_text(
            json.dumps({"job_key": job_key, "status": status}), encoding="utf-8"
        )
        os.utime(path, ns=(1_000_000_000 + order, 1_000_000_000 + order))


def test_approval_progress_reports_done_running_failed_planned_and_waiting(
    tmp_path: Path,
) -> None:
    _write_request(tmp_path, "req_done", "ds_done", "2026-12-19T17:00:40.1Z")
    _write_run(tmp_path, "req_done", [(f"job_{i}", "succeeded") for i in range(4)])
    _write_request(tmp_path, "req_running", "ds_running", "2026-12-19T17:12:27.0Z")
    _write_run(tmp_path, "req_running", [("job_0", "succeeded"), ("job_1", "running")])
    _write_request(tmp_path, "req_failed", "ds_failed", "2026-12-19T17:39:49.3Z")
    _write_run(
        tmp_path,
        "req_failed",
        [("job_0", "succeeded"), ("job_1", "succeeded"), ("job_2", "failed")],
    )
    _write_request(tmp_path, "req_planned", "ds_planned", "2026-12-19T18:00:00.0Z")

    progress = approval_progress_by_dataset(tmp_path)

    assert {key: value.state for key, value in progress.items()} == {
        "ds_done": "done",
        "ds_running": "running",
        "ds_failed": "failed",
        "ds_planned": "planned",
    }
    assert approval_status_text(progress["ds_done"]) == "✓ accepted 17:00Z · 4/4 jobs done"
    assert approval_status_text(progress["ds_failed"]).startswith("✗ accepted 17:39Z · A JOB FAILED")
    assert approval_status_text(progress["ds_running"]).startswith("… accepted 17:12Z")
    assert approval_status_text(progress["ds_planned"]).startswith("· dry-run plan 18:00Z")
    assert approval_status_text(progress.get("ds_untouched")) == "○ waiting for review"
    assert progress["ds_done"].gate_margin_mm == 1.5
    assert approval_progress_by_dataset(None) == {}


def test_a_resubmitted_job_counts_by_its_newest_status(tmp_path: Path) -> None:
    _write_request(tmp_path, "req_retry", "ds_retry", "2026-12-19T17:39:49.3Z")
    _write_run(
        tmp_path,
        "req_retry",
        [
            ("job_0", "succeeded"),
            ("job_1", "succeeded"),
            ("job_2", "failed"),
            ("job_2", "succeeded"),
            ("job_3", "succeeded"),
        ],
    )

    assert approval_progress_by_dataset(tmp_path)["ds_retry"].state == "done"


def test_latest_request_wins_and_unreadable_files_are_skipped(tmp_path: Path) -> None:
    _write_request(tmp_path, "req_old", "ds", "2026-12-19T10:00:00.0Z")
    _write_request(tmp_path, "req_new", "ds", "2026-12-19T17:00:00.0Z")
    (tmp_path / "requests" / "broken.json").write_text("{not json", encoding="utf-8")

    progress = approval_progress_by_dataset(tmp_path)

    assert list(progress) == ["ds"]
    assert progress["ds"].request_id == "req_new"


def test_app_shows_statuses_and_moves_on_after_a_decision() -> None:
    source = APP_SOURCE.read_text(encoding="utf-8")

    assert "approval_progress_by_dataset(approval_root)" in source
    assert "set_accept_tick(lambda value: value + 1)" in source
    assert "mo.ui.refresh(" in source
    assert "queue_status_output" in source
