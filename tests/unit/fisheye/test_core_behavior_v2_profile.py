"""The packaged ``core_behavior_v2`` profile, its method declaration and refusals.

Metadata-only stores (``zarr.json`` groups) drive the real resolver, the real
eye-assignment evidence reader and the real planner. ``_ungated`` drops the
profile's mask-quality requirement and stage in memory, to test the method and
eye-geometry rules on their own; it is not a supported profile. The quality
stage itself is tested in ``test_core_behavior_v2_quality_stage``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from fisheye.analysis.eye_angle_analysis import (
    EYE_ANGLE_METHOD_VERSION_V5,
    EYE_ANGLE_METHOD_VERSION_V6,
    EYE_ANGLE_METHOD_VERSION_V7,
    EYE_ANGLE_V6_REQUIRED_EYE_ASSIGNMENT_METHOD,
)
from fisheye.analysis_workflows import (
    AnalysisWorkflow,
    StageAvailability,
    build_workflow_execution_plan,
    core_behavior_v2_profile_path,
    default_core_behavior_profile_path,
    load_analysis_workflow,
    plan_analysis_workflow,
)
from fisheye.analysis_workflows.availability import discover_stage_availability
from fisheye.analysis_workflows.execution import WorkflowExecutionError
from fisheye.analysis_workflows.execution_profiles import (
    PRODUCTION_EXECUTION_PROFILE_ID,
    SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
)
from fisheye.analysis_workflows.stage_method_admission import (
    EYE_MASK_QUALITY_GATE_UNAVAILABLE,
    admit_declared_stage_method,
)
from fisheye.utils.plan_analysis_workflow import build_availability, build_plan_payload
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.utils.plan_analysis_workflow import main as plan_main

CANARY = SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID
COMPONENT = EYE_ANGLE_V6_REQUIRED_EYE_ASSIGNMENT_METHOD
KEYPOINT = "subject_eyes_union_keypoint_assignment_v1"
RECIPE = "darkness_weighted_second_moments_in_refined_mask_v2"
RECIPE_V1 = "darkness_weighted_second_moments_in_refined_mask_v1"
V7 = EYE_ANGLE_METHOD_VERSION_V7

# The refined run's core run manifest, and the records by which subject shape,
# eye geometry and the quality run each seal that refined run.
_MASKS_PAYLOAD = {"stage": "refined_subject_masks", "run_name": "masks_a"}
MASKS_MANIFEST = {
    "payload": _MASKS_PAYLOAD,
    "payload_digest": canonical_json_sha256(_MASKS_PAYLOAD),
}
MASKS_PATH = "refined_subject_masks_runs/masks_a"


def _shape_binding(
    run_path: str = MASKS_PATH, digest: str = MASKS_MANIFEST["payload_digest"]
) -> dict[str, object]:
    record = {
        "authorities": {
            "refined_run_path": run_path,
            "refined_manifest_payload_digest": digest,
        }
    }
    return {
        "subject_shape_source_binding": record,
        "subject_shape_source_binding_sha256": canonical_json_sha256(record),
    }


def _geometry_refined_source(
    run_path: str = MASKS_PATH, digest: str = MASKS_MANIFEST["payload_digest"]
) -> dict[str, object]:
    return {"run_path": run_path, "run_manifest": {"payload_digest": digest}}


def _raw(path: Path | None = None) -> dict:
    return yaml.safe_load(
        (path or core_behavior_v2_profile_path()).read_text(encoding="utf-8")
    )


def _ungated() -> AnalysisWorkflow:
    raw = _raw()
    del raw["stage_methods"]["eye_angles"]["mask_quality_gate"]
    _drop_quality_stage(raw)
    return AnalysisWorkflow.from_mapping(raw)


def _drop_quality_stage(raw: dict) -> None:
    del raw["stage_methods"]["subject_mask_quality"]
    del raw["run_selection"]["subject_mask_quality"]
    raw["nodes"] = [n for n in raw["nodes"] if n["id"] != "subject_mask_quality"]
    eye = next(n for n in raw["nodes"] if n["id"] == "eye_angles")
    eye["depends_on"] = ["subject_shape", "eye_geometry"]


# ---------------------------------------------------------------------------
# Profile and grammar
# ---------------------------------------------------------------------------


def test_v2_is_v1_plus_the_eye_geometry_and_quality_nodes_and_their_methods() -> None:
    v1 = _raw(default_core_behavior_profile_path())
    v2 = _raw()

    assert v2.pop("stage_methods") == {
        "eye_angles": {"method_version": V7, "mask_quality_gate": "required"},
        "eye_geometry": {"recipe_id": RECIPE},
        "subject_mask_quality": {
            "recipe_id": "subject_v1_lr_eye_pair_connectivity_observation_local",
            "recipe_version": "1",
        },
    }
    assert v2["run_selection"].pop("eye_geometry") == "latest"
    assert v2["run_selection"].pop("subject_mask_quality") == "latest"
    nodes_v1 = {node.pop("id"): node for node in v1.pop("nodes")}
    nodes_v2 = {node.pop("id"): node for node in v2.pop("nodes")}
    geometry = nodes_v2.pop("eye_geometry")
    geometry.pop("description")
    assert geometry == {
        "kind": "prerequisite",
        "stage_id": "eye_geometry",
        "runnable": False,
        "depends_on": ["refined_subject_masks"],
    }
    quality = nodes_v2.pop("subject_mask_quality")
    quality.pop("description")
    assert quality == {
        "kind": "analysis",
        "stage_id": "subject_mask_quality",
        "depends_on": ["refined_subject_masks"],
        "execution_policy": "node_local_compute_validate_import_first",
    }
    assert nodes_v2["eye_angles"].pop("depends_on") == [
        "subject_shape",
        "eye_geometry",
        "subject_mask_quality",
    ]
    assert nodes_v1["eye_angles"].pop("depends_on") == ["subject_shape"]
    for nodes in (nodes_v1, nodes_v2):
        nodes["eye_angles"].pop("description")
        nodes["refined_subject_masks"].pop("description")
    assert nodes_v2 == nodes_v1
    for raw in (v1, v2):
        for name in ("workflow_id", "schema_version", "description"):
            raw.pop(name)
    assert v2 == v1


def test_v2_round_trips_and_only_schema_three_serializes_stage_methods() -> None:
    workflow = load_analysis_workflow(core_behavior_v2_profile_path())
    payload = json.loads(json.dumps(workflow.to_dict()))

    assert workflow.workflow_id == "core_behavior_v2"
    assert payload["schema_version"] == 3
    assert payload["stage_methods"]["eye_angles"]["method_version"] == V7
    assert AnalysisWorkflow.from_mapping(payload).to_dict() == workflow.to_dict()
    v1 = load_analysis_workflow(default_core_behavior_profile_path())
    assert dict(v1.stage_methods) == {}
    assert "stage_methods" not in v1.to_dict()


@pytest.mark.parametrize("schema_version", (1, 2))
def test_older_schema_versions_refuse_stage_methods(schema_version: int) -> None:
    raw = _raw()
    raw["schema_version"] = schema_version

    with pytest.raises(ValueError, match="stage_methods requires .* schema_version 3"):
        AnalysisWorkflow.from_mapping(raw)


def _set(path: str, value: object):
    def edit(raw: dict) -> None:
        *parents, last = path.split(".")
        target = raw
        for name in parents:
            target = target[name]
        if value is None:
            del target[last]
        else:
            target[last] = value

    return edit


def _node(node_id: str, **values: object):
    def edit(raw: dict) -> None:
        next(n for n in raw["nodes"] if n["id"] == node_id).update(values)

    return edit


@pytest.mark.parametrize(
    ("edit", "message"),
    (
        (_set("stage_methods.eye_angles.method_version", None), "omits field"),
        (_set("stage_methods.eye_angles.method_version", "v7"), "unknown .*method_version"),
        (_set("stage_methods.eye_angles.method_version", 7), "one exact string"),
        (_set("stage_methods.eye_angles.extra", "x"), "unknown stage_methods.eye_angles"),
        (_set("stage_methods.eye_angles.mask_quality_gate", "off"), "mask_quality_gate must"),
        (_set("stage_methods.eye_geometry", None), "recipe_id"),
        (_set("stage_methods.eye_geometry.recipe_id", "other_v1"), "recipe_id"),
        (_set("stage_methods.swim_bouts", {"method_version": "x"}), "does not support"),
        (_set("stage_methods.chaser_response", {"method_version": "x"}), "outside|unknown"),
        (_set("stage_methods", ["eye_angles"]), "must be a mapping"),
        (_set("stage_methods", None), "eye_geometry node requires"),
        (
            _set("stage_methods.eye_angles.method_version", EYE_ANGLE_METHOD_VERSION_V6),
            "eye_geometry node requires",
        ),
        (_node("eye_angles", depends_on=["subject_shape"]), "depend on an eye_geometry"),
        (_node("eye_geometry", runnable=True), "non-runnable prerequisite|prerequisite"),
        (_node("eye_geometry", kind="analysis", runnable=True), "separate GPU job"),
    ),
)
def test_inconsistent_method_declarations_are_refused(edit, message: str) -> None:
    raw = copy.deepcopy(_raw())
    edit(raw)

    with pytest.raises((ValueError, KeyError), match=message):
        AnalysisWorkflow.from_mapping(raw)


# ---------------------------------------------------------------------------
# Metadata-only recording
# ---------------------------------------------------------------------------


def _group(path: Path, attributes: dict[str, object] | None = None) -> None:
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


def _add_run(
    root: Path,
    parent: str,
    run_name: str,
    attributes: dict[str, object] | None = None,
    *,
    eligible: bool,
) -> None:
    for ancestor in reversed(Path(parent).parents):
        if not (root / ancestor / "zarr.json").exists():
            _group(root / ancestor)
    _group(
        root / parent,
        {"latest": run_name, "latest_complete": run_name} if eligible else {},
    )
    _group(
        root / parent / run_name,
        {
            "palette_run_completion_status": "complete",
            "stage_selector_eligible": eligible,
            **(attributes or {}),
        },
    )


def _recording(
    tmp_path: Path, *, assignment: str | None = COMPONENT, eligible: bool = False
) -> Path:
    root = tmp_path / "recording_analysis.zarr"
    _group(root)
    summary = {
        "assignment_method": assignment,
        "assignment_parameters": {"minimum_pair_area_ratio": 0.3},
    }
    _add_run(root, "refined_keypoints_runs", "kp_a", eligible=eligible)
    _add_run(
        root,
        "refined_subject_masks_runs",
        "masks_a",
        {
            "run_manifest": MASKS_MANIFEST,
            **({"eyes_union_assignment_summary": summary} if assignment else {}),
        },
        eligible=eligible,
    )
    _add_run(
        root,
        "analysis/subject_shape_runs",
        "shape_a",
        _shape_binding(),
        eligible=eligible,
    )
    _add_eye_geometry(root)
    return root


def _add_eye_geometry(root: Path, run_name: str = "geometry_a", **changes) -> None:
    attributes = {
        "source_refined_subject_masks_run": "masks_a",
        "eye_geometry_scientific_identity": {
            "recipe": {"recipe_id": RECIPE},
            "refined_source": _geometry_refined_source(),
        },
        **changes,
    }
    _add_run(
        root, "analysis/eye_geometry_runs", run_name, attributes, eligible=False
    )


def _eye_run_attrs(method_version: str, geometry_run: str = "geometry_a") -> dict:
    if method_version != V7:
        return {"method_version": method_version}
    return {
        "method_version": V7,
        "source_eye_geometry_stage": "analysis/eye_geometry_runs",
        "source_eye_geometry_run": geometry_run,
        "source_geometry_kind": "eye_geometry_run_eye_geometry",
        "eye_angle_source_contracts": {
            "ellipse_source": {
                "run_name": geometry_run,
                "stage_group": "analysis/eye_geometry_runs",
            }
        },
    }


CANARY_RUNS = {
    "refined_keypoints": "kp_a",
    "refined_subject_masks": "masks_a",
    "subject_shape": "shape_a",
    "eye_geometry": "geometry_a",
}


def _plan(
    root: Path,
    workflow: AnalysisWorkflow | None = None,
    *,
    runs: dict[str, str] | None = None,
    targets: tuple[str, ...] = ("eye_angles",),
    force: tuple[str, ...] = ("eye_angles",),
    profile: str = CANARY,
):
    workflow = (workflow or _ungated()).with_run_selection(
        {**CANARY_RUNS, **(runs or {})} if profile == CANARY else (runs or {})
    )
    availability = build_availability(
        workflow, root, forced_unavailable=force, execution_profile_id=profile
    )
    return workflow, plan_analysis_workflow(
        workflow,
        availability,
        targets=targets,
        execution_profile_id=profile,
        materialize_stage_ids=force,
    )


def _node_plan(plan, node_id: str):
    return next(node for node in plan.nodes if node.node_id == node_id)


def _render(root: Path, workflow, plan, *, profile: str = CANARY):
    return build_workflow_execution_plan(
        workflow,
        plan,
        zarr_path=root,
        execution_id="v2_test",
        num_workers=4,
        export_root=root.parent / "exports",
        scratch_root=root.parent / "scratch",
        admission_receipt_root=root.parent / "receipts",
        python_executable="/palette/python",
        execution_profile_id=profile,
    )


def _eye_command(execution):
    return next(c for c in execution.commands if c.stage_id == "eye_angles")


def _value(argv: tuple[str, ...], flag: str) -> str:
    assert argv.count(flag) == 1, (flag, argv)
    return argv[argv.index(flag) + 1]


# ---------------------------------------------------------------------------
# Command rendering
# ---------------------------------------------------------------------------


def test_v7_admission_and_apply_commands_name_the_method_and_geometry_run(
    tmp_path: Path,
) -> None:
    root = _recording(tmp_path)
    workflow, plan = _plan(root)
    assert _node_plan(plan, "eye_geometry").action == "reuse"
    assert _node_plan(plan, "eye_angles").action == "run"

    execution = _render(root, workflow, plan)
    eye = _eye_command(execution)

    for argv in (eye.admission.argv, eye.argv):
        assert _value(argv, "--eye-angle-method-version") == V7
        assert _value(argv, "--eye-geometry-run") == "geometry_a"


def test_rendered_v7_arguments_are_accepted_by_the_eye_angle_materializer(
    tmp_path: Path,
) -> None:
    from fisheye.analysis_workflows.materializers import eye_angles

    root = _recording(tmp_path)
    workflow, plan = _plan(root)
    execution = _render(root, workflow, plan)
    eye = _eye_command(execution)
    for argv in (eye.admission.argv, eye.argv):
        module = argv.index("fisheye.analysis_workflows.materializers.eye_angles")
        args = eye_angles._build_parser().parse_args(list(argv[module + 1 :]))
        assert args.eye_angle_method_version == V7
        assert args.eye_geometry_run == "geometry_a"


def test_only_a_profile_that_declares_the_method_renders_it(tmp_path: Path) -> None:
    root = _recording(tmp_path)
    v1 = load_analysis_workflow(default_core_behavior_profile_path())
    runs = {k: v for k, v in CANARY_RUNS.items() if k != "eye_geometry"}
    workflow = v1.with_run_selection(runs)
    availability = build_availability(
        workflow,
        root,
        forced_unavailable=("eye_angles",),
        execution_profile_id=CANARY,
    )
    plan = plan_analysis_workflow(
        workflow,
        availability,
        targets=("eye_angles",),
        execution_profile_id=CANARY,
        materialize_stage_ids=("eye_angles",),
    )
    execution = _render(root, workflow, plan)

    text = json.dumps(execution.to_dict()["commands"])
    assert "materializers.eye_angles" in text
    assert "--eye-angle-method-version" not in text
    assert "--eye-geometry-run" not in text


# ---------------------------------------------------------------------------
# Mask-quality gate: refused when no quality stage would produce the run
# ---------------------------------------------------------------------------


def _gated_without_quality_stage() -> AnalysisWorkflow:
    raw = _raw()
    _drop_quality_stage(raw)
    return AnalysisWorkflow.from_mapping(raw)


def test_a_required_gate_without_a_quality_stage_is_refused_in_both_lifecycles(
    tmp_path: Path,
) -> None:
    gated = _gated_without_quality_stage()
    for name, eligible, profile, force in (
        ("canary", False, CANARY, ("eye_angles",)),
        ("production", True, PRODUCTION_EXECUTION_PROFILE_ID, ()),
    ):
        root = _recording(tmp_path / name, eligible=eligible)
        workflow, plan = _plan(root, gated, profile=profile, force=force)
        node = _node_plan(plan, "eye_angles")
        assert (node.action, node.reason) == (
            "blocked",
            EYE_MASK_QUALITY_GATE_UNAVAILABLE,
        )
        with pytest.raises(WorkflowExecutionError, match="refusing to compute them ungated"):
            _render(root, workflow, plan, profile=profile)


def test_command_builder_refuses_a_declared_gate_even_if_planning_let_it_through(
    tmp_path: Path,
) -> None:
    root = _recording(tmp_path)
    _, plan = _plan(root)

    with pytest.raises(WorkflowExecutionError, match="mask_quality_gate"):
        _render(
            root, _gated_without_quality_stage().with_run_selection(CANARY_RUNS), plan
        )


# ---------------------------------------------------------------------------
# Component-assignment refusal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("assignment", "detail"),
    ((KEYPOINT, KEYPOINT), (None, "records no eyes_union assignment method")),
)
@pytest.mark.parametrize("force", ((), ("eye_angles",)))
def test_masks_without_component_assignment_block_the_eye_branch(
    tmp_path: Path, assignment: str | None, detail: str, force: tuple[str, ...]
) -> None:
    root = _recording(tmp_path, assignment=assignment)
    workflow, plan = _plan(root, force=force, targets=("eye_traces",))
    node = _node_plan(plan, "eye_angles")

    assert node.action == "blocked"
    for text in (V7, COMPONENT, "'masks_a'", detail, "Re-finalize"):
        assert text in node.reason
    assert _node_plan(plan, "eye_traces").action == "blocked"
    with pytest.raises(WorkflowExecutionError, match="Re-finalize"):
        _render(root, workflow, plan)


def test_an_existing_v7_run_is_not_reused_on_refused_masks(tmp_path: Path) -> None:
    root = _recording(tmp_path, assignment=KEYPOINT)
    _add_run(
        root, "analysis/eye_angle_runs", "eyes_a", _eye_run_attrs(V7), eligible=False
    )
    _, plan = _plan(root, runs={"eye_angles": "eyes_a"}, force=())

    assert _node_plan(plan, "eye_angles").action == "blocked"


def test_unreadable_assignment_evidence_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.shared import eye_geometry_source

    def unreadable(*_args, **_kwargs):
        raise OSError("receipt sidecar is missing")

    monkeypatch.setattr(
        eye_geometry_source, "build_refined_eye_assignment_evidence", unreadable
    )
    _, plan = _plan(_recording(tmp_path))
    node = _node_plan(plan, "eye_angles")

    assert node.action == "blocked"
    assert "receipt sidecar is missing" in node.reason


def test_missing_masks_report_the_missing_prerequisite_not_the_method(
    tmp_path: Path,
) -> None:
    _, plan = _plan(_recording(tmp_path), runs={"refined_subject_masks": "absent"})
    node = _node_plan(plan, "eye_angles")

    assert node.action == "blocked"
    assert "Re-finalize" not in node.reason


def test_refused_masks_do_not_block_tail_or_motion_targets(tmp_path: Path) -> None:
    root = _recording(tmp_path, assignment=KEYPOINT, eligible=True)
    shipped = load_analysis_workflow(core_behavior_v2_profile_path())
    _, plan = _plan(
        root,
        shipped,
        targets=("tail_traces", "kinematics_samples"),
        force=(),
        profile=PRODUCTION_EXECUTION_PROFILE_ID,
    )

    assert "eye_angles" not in {node.node_id for node in plan.nodes}
    assert "blocked" not in {node.action for node in plan.nodes}


@pytest.mark.parametrize("method", (COMPONENT, KEYPOINT))
def test_published_bundle_masks_are_judged_by_their_sealed_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """Real bundle publication: no attribute summary, only the bound sidecar."""

    from fisheye.shared.zarr.subject_mask_bundle_publication import (
        activate_subject_mask_bundle,
    )
    from tests.unit.fisheye import (
        test_refined_eye_assignment_published_evidence as published,
    )

    root = published._publish(
        tmp_path, monkeypatch, eye_left=(method, published.COMPONENT_PARAMETERS)
    )
    activate_subject_mask_bundle(analysis_zarr=root, bundle_id="bundle_001")
    masks = discover_stage_availability(root, "refined_subject_masks")
    assert (masks.available, masks.run_name) == (True, "bundle/bundle_001")

    status = admit_declared_stage_method(
        _ungated(),
        root,
        StageAvailability(stage_id="eye_angles", available=False, reason="no run"),
        statuses={"refined_subject_masks": masks},
    )

    if method == COMPONENT:
        assert status.refusal is None
    else:
        assert status.refusal is not None and KEYPOINT in status.refusal


# ---------------------------------------------------------------------------
# Eye-geometry prerequisite and reuse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("requested", ("latest", "geometry_a"))
def test_production_cannot_select_an_eye_geometry_run(
    tmp_path: Path, requested: str
) -> None:
    root = _recording(tmp_path, eligible=True)
    # Even a parent that (wrongly) names a latest run is not a selection.
    _group(
        root / "analysis/eye_geometry_runs",
        {"latest": "geometry_a", "latest_complete": "geometry_a"},
    )
    _, plan = _plan(
        root,
        runs={"eye_geometry": requested},
        force=(),
        profile=PRODUCTION_EXECUTION_PROFILE_ID,
    )
    node = _node_plan(plan, "eye_geometry")

    assert node.action == "blocked"
    assert "no selection contract" in node.reason
    assert _node_plan(plan, "eye_angles").action == "blocked"


@pytest.mark.parametrize(
    ("changes", "requested", "reason"),
    (
        ({}, "latest", "latest discovery is forbidden"),
        ({}, "absent", "metadata is missing"),
        ({"source_refined_subject_masks_run": "masks_b"}, "geometry_a", "masks_b"),
        ({"palette_run_completion_status": "running"}, "geometry_a", "not complete"),
        ({"stage_selector_eligible": True}, "geometry_a", "literal False"),
        (
            {"eye_geometry_scientific_identity": {"recipe": {"recipe_id": "other"}}},
            "geometry_a",
            "'other'",
        ),
        ({"eye_geometry_scientific_identity": None}, "geometry_a", "records recipe None"),
    ),
)
def test_canary_needs_one_exact_matching_eye_geometry_run(
    tmp_path: Path, changes: dict, requested: str, reason: str
) -> None:
    root = _recording(tmp_path)
    _add_eye_geometry(root, **changes)
    _, plan = _plan(root, runs={"eye_geometry": requested})
    node = _node_plan(plan, "eye_geometry")

    assert node.action == "blocked"
    assert reason in node.reason
    assert _node_plan(plan, "eye_angles").action == "blocked"


@pytest.mark.parametrize(
    ("attrs", "action", "reason"),
    (
        (_eye_run_attrs(V7), "reuse", ""),
        (_eye_run_attrs(EYE_ANGLE_METHOD_VERSION_V5), "run", "declares"),
        (_eye_run_attrs(V7, "geometry_b"), "run", "'geometry_b'"),
    ),
)
def test_reuse_needs_the_declared_method_and_the_planned_geometry_run(
    tmp_path: Path, attrs: dict, action: str, reason: str
) -> None:
    root = _recording(tmp_path)
    _add_run(root, "analysis/eye_angle_runs", "eyes_a", attrs, eligible=False)
    workflow = _ungated().with_run_selection({**CANARY_RUNS, "eye_angles": "eyes_a"})
    status = build_availability(workflow, root, execution_profile_id=CANARY)["eye_angles"]

    assert status.available is (action == "reuse"), status.reason
    assert status.refusal is None
    assert reason in status.reason


def test_real_eye_geometry_and_v7_runs_resolve_and_are_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs written by the real producers carry the attributes read above."""

    from tests.unit.fisheye import test_eye_angle_method_v7 as v7

    monkeypatch.setattr(
        v7.eye_writer, "emit_eye_angle_stage_completion", lambda *a, **k: False
    )
    root = v7._materialize_v7(tmp_path, monkeypatch)
    selection = {
        "eye_geometry": v7.GEOMETRY_RUN,
        "eye_angles": "eye_v7",
        "subject_shape": "shape_1",
        "refined_subject_masks": v7.REFINED_RUN,
    }
    # The producer fixture writes recipe v1; the packaged profile declares v2.
    raw = _raw()
    del raw["stage_methods"]["eye_angles"]["mask_quality_gate"]
    _drop_quality_stage(raw)
    raw["stage_methods"]["eye_geometry"]["recipe_id"] = RECIPE_V1
    workflow = AnalysisWorkflow.from_mapping(raw).with_run_selection(selection)
    masks = StageAvailability(
        stage_id="refined_subject_masks",
        available=True,
        run_name=v7.REFINED_RUN,
        artifact_path=f"refined_subject_masks_runs/{v7.REFINED_RUN}",
    )
    shape = StageAvailability(
        stage_id="subject_shape", available=True, run_name="shape_1"
    )
    statuses = build_availability(
        workflow,
        root,
        forced_available={"refined_subject_masks": masks, "subject_shape": shape},
        execution_profile_id=CANARY,
    )

    for stage_id, run_name in (
        ("eye_geometry", v7.GEOMETRY_RUN),
        ("eye_angles", "eye_v7"),
    ):
        status = statuses[stage_id]
        assert status.available, status.reason
        assert status.run_name == run_name

    # The packaged profile declares recipe v2, so the same v1 run is not admitted.
    packaged = build_availability(
        _ungated().with_run_selection(selection),
        root,
        forced_available={"refined_subject_masks": masks, "subject_shape": shape},
        execution_profile_id=CANARY,
    )["eye_geometry"]
    assert not packaged.available
    assert RECIPE_V1 in packaged.reason and RECIPE in packaged.reason


# ---------------------------------------------------------------------------
# Public planner path
# ---------------------------------------------------------------------------


def test_planner_cli_and_payload_report_the_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _recording(tmp_path, assignment=KEYPOINT, eligible=True)
    argv = [str(root), "--config", str(core_behavior_v2_profile_path()), "--json"]
    assert plan_main(argv) == 0
    payload = json.loads(capsys.readouterr().out)
    eye = next(n for n in payload["plan"]["nodes"] if n["node_id"] == "eye_angles")

    assert eye["action"] == "blocked"
    assert "Re-finalize" in eye["reason"]
    v1 = build_plan_payload(
        load_analysis_workflow(default_core_behavior_profile_path()), root
    )
    eye_v1 = next(n for n in v1["plan"]["nodes"] if n["node_id"] == "eye_angles")
    assert eye_v1["action"] == "run"
