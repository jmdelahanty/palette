"""Preservation goldens for the packaged ``core_behavior_v1`` workflow.

The golden was recorded from main ``dfc109da6``, before any
``core_behavior_v2`` work. It pins everything the planner and the command
renderer emit for v1: the parsed profile, node actions and reasons, output run
names, exact argv (including the eye-angle admission command), and the
execution-report fields that do not depend on the host or the clock.

A failure here means v1 changed. Do not re-record the golden to make another
change pass; v1 changes need their own declared, versioned decision.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fisheye.analysis_workflows import (
    StageAvailability,
    build_workflow_execution_plan,
    default_core_behavior_profile_path,
    load_analysis_workflow,
    plan_analysis_workflow,
)
from fisheye.analysis_workflows.execution_profiles import (
    PRODUCTION_EXECUTION_PROFILE_ID,
    SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
)
from fisheye.utils.execute_analysis_workflow import execute_workflow_plan
from fisheye.utils.plan_analysis_workflow import build_plan_payload

GOLDEN_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "analysis_workflow_goldens"
    / "core_behavior_v1_dfc109da6.json"
)
# Never created: rendering resolves paths without reading them.
ZARR_PATH = Path("/palette-golden/recording_analysis.zarr")
ALL_TARGETS = (
    "kinematics_samples",
    "activity_spatial_summaries",
    "bout_kinematics",
    "eye_traces",
    "tail_traces",
)
HOST_AND_CLOCK_REPORT_FIELDS = frozenset(
    {"created_at_utc", "completed_at_utc", "host", "lsf_job_id", "palette_git"}
)
ANALYSIS_STAGES = (
    "tracks",
    "track_kinematics",
    "swim_bouts",
    "track_kinematics_visualization",
    "bout_kinematics",
    "eye_angles",
    "subject_shape",
    "tail_kinematics",
)


def _availability(available: dict[str, str]) -> dict[str, StageAvailability]:
    stage_ids = ("refined_keypoints", "refined_subject_masks", *ANALYSIS_STAGES)
    return {
        stage_id: StageAvailability(
            stage_id=stage_id,
            available=stage_id in available,
            run_name=available.get(stage_id),
            reason="complete" if stage_id in available else "missing",
        )
        for stage_id in stage_ids
    }


def _rendered_report(
    available: dict[str, str],
    *,
    targets: tuple[str, ...],
    execution_profile_id: str = PRODUCTION_EXECUTION_PROFILE_ID,
    materialize: tuple[str, ...] = (),
) -> dict[str, object]:
    workflow = load_analysis_workflow(default_core_behavior_profile_path())
    plan = plan_analysis_workflow(
        workflow,
        _availability(available),
        targets=targets,
        execution_profile_id=execution_profile_id,
        materialize_stage_ids=materialize,
    )
    execution = build_workflow_execution_plan(
        workflow,
        plan,
        zarr_path=ZARR_PATH,
        execution_id="golden_01",
        num_workers=24,
        export_root="/palette-golden/exports",
        scratch_root="/palette-golden/scratch",
        admission_receipt_root="/palette-golden/operation/admission_receipts",
        python_executable="/palette/python",
        execution_profile_id=execution_profile_id,
    )
    report = execute_workflow_plan(
        ZARR_PATH,
        execution,
        workflow_payload=workflow.to_dict(),
        apply=False,
        report_path=None,
    )
    return {
        key: value
        for key, value in report.items()
        if key not in HOST_AND_CLOCK_REPORT_FIELDS
    } | {"report_fields": sorted(report)}


def _write_group(path: Path, attributes: dict[str, object] | None = None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "zarr.json").write_text(
        json.dumps(
            {
                "zarr_format": 3,
                "node_type": "group",
                "attributes": dict(attributes or {}),
            }
        ),
        encoding="utf-8",
    )


def _plan_payload_from_metadata(tmp_path: Path) -> dict[str, object]:
    """Plan v1 through the metadata-only resolver on a metadata-only store.

    The selected refined masks record a keypoint-distance eye assignment and
    the selected eye-angle run is v5: v1 accepts both, and must keep doing so.
    """

    root = tmp_path / "recording_analysis.zarr"
    _write_group(root)
    for parent, run_name, attributes in (
        ("refined_keypoints_runs", "kp_a", {}),
        (
            "refined_subject_masks_runs",
            "masks_a",
            {
                "eyes_union_assignment_summary": {
                    "assignment_method": "keypoint_distance_golden"
                }
            },
        ),
        ("analysis/subject_shape_runs", "shape_a", {}),
        (
            "analysis/eye_angle_runs",
            "eyes_a",
            {"method_version": "eye_angle_analysis.v5"},
        ),
    ):
        _write_group(root / parent, {"latest": run_name, "latest_complete": run_name})
        _write_group(
            root / parent / run_name,
            {
                "palette_run_completion_status": "complete",
                "stage_selector_eligible": True,
                **attributes,
            },
        )
    payload = build_plan_payload(
        load_analysis_workflow(default_core_behavior_profile_path()), root
    )
    text = json.dumps(payload)
    assert str(tmp_path) in text
    return json.loads(text.replace(str(tmp_path), "/palette-golden"))


def build_payloads(tmp_path: Path) -> dict[str, object]:
    return {
        "production_legacy_refined_masks_run_everything": _rendered_report(
            {
                "refined_keypoints": "refined/kp_a",
                "refined_subject_masks": "masks_a",
            },
            targets=ALL_TARGETS,
        ),
        "production_mask_bundle_reuse_motion": _rendered_report(
            {
                "refined_keypoints": "refined/kp_a",
                "refined_subject_masks": "bundle/bundle_a",
                "tracks": "tracks_a",
                "track_kinematics": "motion_a",
            },
            targets=ALL_TARGETS,
        ),
        "production_reuse_eye_angles": _rendered_report(
            {
                "refined_keypoints": "refined/kp_a",
                "refined_subject_masks": "bundle/bundle_a",
                "subject_shape": "shape_a",
                "eye_angles": "eyes_a",
            },
            targets=("eye_traces",),
        ),
        "canary_eye_and_tail": _rendered_report(
            {
                "refined_keypoints": "refined/kp_a",
                "refined_subject_masks": "masks_a",
                "subject_shape": "shape_a",
            },
            targets=("eye_angles", "tail_kinematics"),
            execution_profile_id=SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
            materialize=("eye_angles", "tail_kinematics"),
        ),
        "metadata_plan_accepts_v5_and_keypoint_assigned_masks": (
            _plan_payload_from_metadata(tmp_path)
        ),
    }


@pytest.fixture(scope="module")
def observed(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    payloads = build_payloads(tmp_path_factory.mktemp("core_behavior_v1"))
    return json.loads(json.dumps(payloads))


GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_golden_scenarios_are_all_compared(observed: dict[str, object]) -> None:
    assert set(observed) == set(GOLDEN)


@pytest.mark.parametrize("scenario", sorted(GOLDEN))
def test_core_behavior_v1_planner_and_command_output_is_unchanged(
    observed: dict[str, object],
    scenario: str,
) -> None:
    assert observed[scenario] == GOLDEN[scenario]


def test_core_behavior_v1_never_names_an_eye_angle_method_or_geometry_run() -> None:
    """v1 leaves the method to the materializer default (v5)."""

    text = GOLDEN_PATH.read_text(encoding="utf-8")

    assert "fisheye.analysis_workflows.materializers.eye_angles" in text
    assert "--eye-angle-method-version" not in text
    assert "--eye-geometry-run" not in text
