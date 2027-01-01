"""The ``subject_mask_quality`` stage of ``core_behavior_v2``.

Planning and rendering use metadata-only stores.  The reuse and post-run
verification rules are also checked on a run written by the real quality driver.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from fisheye.analysis_workflows import (
    AnalysisWorkflow,
    StageAvailability,
    build_workflow_execution_plan,
    core_behavior_v2_profile_path,
    load_analysis_workflow,
    plan_analysis_workflow,
)
from fisheye.analysis_workflows.availability import discover_stage_availability
from fisheye.analysis_workflows.dag import topological_order
from fisheye.analysis_workflows.execution import WorkflowExecutionError
from fisheye.analysis_workflows.execution_profiles import (
    PRODUCTION_EXECUTION_PROFILE_ID as PRODUCTION,
)
from fisheye.analysis_workflows.runtime_verification import (
    verify_persisted_stage_output,
)
from fisheye.cluster.subject_masks import publish_refined_member_quality as driver
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.utils import execute_analysis_workflow as runner
from fisheye.utils.plan_analysis_workflow import build_availability
from tests.unit.fisheye import test_publish_refined_member_quality_import as import_tests
from tests.unit.fisheye.test_core_behavior_v2_profile import (
    CANARY,
    MASKS_MANIFEST,
    RECIPE as GEOMETRY_RECIPE,
    V7,
    _add_run,
    _eye_command,
    _eye_run_attrs,
    _geometry_refined_source,
    _node_plan,
    _plan,
    _raw,
    _recording,
    _render,
    _shape_binding,
    _value,
)

# The driver tests' activated-bundle recording with a standalone quality run.
bundle_template = import_tests.bundle_template
bundle = import_tests.bundle
clean_producer = import_tests.clean_producer

QUALITY = "subject_mask_quality"
FAMILY = "subject_mask_quality_runs"
RECIPE_ID = "subject_v1_lr_eye_pair_connectivity_observation_local"
MODULE = "fisheye.cluster.subject_masks.publish_refined_member_quality"
FORCE = (QUALITY, "eye_angles")
SELECTOR_ATTRS = {"latest", "latest_complete", "latest_pending", "authoritative_run"}


def _shipped() -> AnalysisWorkflow:
    return load_analysis_workflow(core_behavior_v2_profile_path())


def _quality_attrs(
    refined_run: str = "masks_a", recipe_id: str = RECIPE_ID, version: int = 1
) -> dict[str, object]:
    return {
        "run_manifest": {
            "payload": {
                "source_refined_subject_mask_snapshot": {
                    "run_name": refined_run,
                    "manifest_digest": canonical_json_sha256(MASKS_MANIFEST),
                },
                "logical_schema": {
                    "profile": {"profile_id": recipe_id, "profile_version": version}
                },
            }
        }
    }


def _quality_command(execution):
    return next(c for c in execution.commands if c.stage_id == QUALITY)


# ---------------------------------------------------------------------------
# Rendered commands
# ---------------------------------------------------------------------------


def test_admission_and_apply_commands_are_exact(tmp_path: Path) -> None:
    root = _recording(tmp_path)
    workflow, plan = _plan(root, _shipped(), force=FORCE)
    quality = _quality_command(_render(root, workflow, plan))

    run = "subject_mask_quality_v2_test"
    scratch = tmp_path / "scratch"
    receipt = str(tmp_path / "receipts" / f"subject_mask_quality__{run}.json")
    base = (
        "/palette/python", "-m", MODULE, "materialize",
        "--analysis-zarr", str(root),
        "--refined-run", "masks_a",
        "--quality-recipe", RECIPE_ID,
        "--quality-recipe-version", "1",
        "--output-run", run,
        "--staging-root", str(scratch / "subject_mask_quality_staging" / run),
        "--scratch-root", str(scratch),
        "--compute-workers", "4",
    )  # fmt: skip
    assert quality.output_run == run
    assert quality.admission.receipt_path == receipt
    assert quality.admission.argv == (
        *base, "--write-admission-receipt", receipt, "--json"
    )  # fmt: skip
    assert quality.argv == (*base, "--admission-receipt", receipt, "--apply", "--json")


def test_rendered_arguments_are_accepted_by_the_quality_driver(tmp_path: Path) -> None:
    parser = driver.build_parser()
    verbs = next(a.choices for a in parser._actions if isinstance(a.choices, dict))
    if "materialize" not in verbs:
        pytest.skip("the driver's materialize verb is not in this tree yet")
    root = _recording(tmp_path)
    workflow, plan = _plan(root, _shipped(), force=FORCE)
    quality = _quality_command(_render(root, workflow, plan))
    for argv, apply in ((quality.admission.argv, False), (quality.argv, True)):
        args = parser.parse_args(list(argv[3:]))
        assert args.apply is apply
        assert args.quality_recipe_version == 1
        assert (args.admission_receipt is not None) is apply
        assert (args.admission_receipt_output is not None) is not apply


def test_eye_angles_are_gated_by_the_run_this_plan_produces(tmp_path: Path) -> None:
    root = _recording(tmp_path)
    workflow, plan = _plan(root, _shipped(), force=FORCE)
    execution = _render(root, workflow, plan)
    eye = _eye_command(execution)

    for argv in (eye.admission.argv, eye.argv):
        assert _value(argv, "--mask-quality-run") == "subject_mask_quality_v2_test"
        assert _value(argv, "--eye-geometry-run") == "geometry_a"
        assert "--mask-quality-store" not in argv


def test_eye_angle_materializer_accepts_the_gated_arguments(tmp_path: Path) -> None:
    from fisheye.analysis_workflows.materializers import eye_angles

    root = _recording(tmp_path)
    workflow, plan = _plan(root, _shipped(), force=FORCE)
    eye = _eye_command(_render(root, workflow, plan))
    for argv in (eye.admission.argv, eye.argv):
        args = eye_angles._build_parser().parse_args(list(argv[3:]))
        assert args.mask_quality_run == "subject_mask_quality_v2_test"
        assert args.mask_quality_store is None


def test_run_name_and_staging_root_change_with_the_execution_id(tmp_path: Path) -> None:
    root = _recording(tmp_path)
    workflow, plan = _plan(root, _shipped(), force=FORCE)

    def render(execution_id: str, **overrides):
        return _quality_command(
            build_workflow_execution_plan(
                workflow,
                plan,
                zarr_path=root,
                execution_id=execution_id,
                num_workers=16,
                scratch_root=tmp_path / "scratch",
                admission_receipt_root=tmp_path / "receipts",
                python_executable="/palette/python",
                execution_profile_id=CANARY,
                **overrides,
            )
        )

    commands = (
        render("first"),
        render("second"),
        render("second", output_run_overrides={QUALITY: "chosen_name"}),
    )
    assert [c.output_run for c in commands] == [
        "subject_mask_quality_first",
        "subject_mask_quality_second",
        "chosen_name",
    ]
    assert len({_value(c.argv, "--staging-root") for c in commands}) == 3
    assert len({c.admission.receipt_path for c in commands}) == 3


def test_a_spent_run_name_is_refused_before_anything_runs(tmp_path: Path) -> None:
    root = _recording(tmp_path)
    _add_run(
        root, FAMILY, "subject_mask_quality_v2_test",
        {"palette_run_completion_status": "failed"}, eligible=False,
    )  # fmt: skip
    workflow, plan = _plan(root, _shipped(), force=FORCE)
    execution = _render(root, workflow, plan)

    with pytest.raises(WorkflowExecutionError, match="refusing existing output run"):
        runner.execute_workflow_plan(
            root,
            execution,
            workflow_payload=workflow.to_dict(),
            apply=False,
            report_path=None,
        )


@pytest.mark.parametrize("inside", (False, True))
def test_scratch_root_is_required_outside_the_recording(
    tmp_path: Path, inside: bool
) -> None:
    root = _recording(tmp_path)
    workflow, plan = _plan(root, _shipped(), force=FORCE)

    with pytest.raises(WorkflowExecutionError, match="scratch_root"):
        build_workflow_execution_plan(
            workflow,
            plan,
            zarr_path=root,
            execution_id="v2_test",
            num_workers=4,
            scratch_root=root / "scratch" if inside else None,
            admission_receipt_root=tmp_path / "receipts",
            python_executable="/palette/python",
            execution_profile_id=CANARY,
        )


def test_no_command_names_a_selector_and_dry_run_changes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _recording(tmp_path)
    before = {p: p.read_bytes() for p in root.rglob("zarr.json")}
    argv = [str(root), "--config", str(core_behavior_v2_profile_path())]
    argv += ["--execution-profile", CANARY, "--execution-id", "v2_test"]
    argv += ["--target", "eye_angles", "--scratch-root", str(tmp_path / "scratch")]
    for stage, run in (
        ("refined_keypoints", "kp_a"),
        ("refined_subject_masks", "masks_a"),
        ("subject_shape", "shape_a"),
        ("eye_geometry", "geometry_a"),
    ):
        argv += ["--stage-run", f"{stage}={run}"]
    for stage in FORCE:
        argv += ["--force-stage", stage]
    assert runner.main([*argv, "--json"]) == 0
    commands = json.loads(capsys.readouterr().out)["execution_plan"]["commands"]

    assert [c["stage_id"] for c in commands] == [QUALITY, "eye_angles"]
    for command in commands:
        words = {*command["argv"], *command["admission"]["argv"]}
        assert not words & SELECTOR_ATTRS
    assert {p: p.read_bytes() for p in root.rglob("zarr.json")} == before


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


def test_the_quality_run_is_imported_before_any_other_node_runs(tmp_path: Path) -> None:
    workflow = _shipped()
    runnable = [n for n in topological_order(workflow) if workflow.node_by_id[n].runnable]
    assert runnable[0] == QUALITY

    # Only the prerequisites exist, so every runnable node of the profile runs.
    availability = {
        node.stage_id: StageAvailability(
            stage_id=node.stage_id,
            available=not node.runnable,
            run_name=None if node.runnable else f"{node.node_id}_a",
        )
        for node in workflow.nodes
        if node.stage_id is not None
    }
    plan = plan_analysis_workflow(workflow, availability)
    commands = _render(
        tmp_path / "recording_analysis.zarr", workflow, plan, profile=PRODUCTION
    ).commands
    assert commands[0].stage_id == QUALITY
    assert {c.node_id for c in commands} == set(runnable)


def test_other_branches_neither_need_nor_wait_for_the_quality_run(
    tmp_path: Path,
) -> None:
    """Ordering is not a data dependency: these targets plan without it."""

    root = _recording(tmp_path, eligible=True)
    _, plan = _plan(
        root,
        _shipped(),
        targets=("tail_traces", "kinematics_samples", "activity_spatial_summaries"),
        force=(),
        profile=PRODUCTION,
    )
    assert plan.ready
    assert QUALITY not in {node.node_id for node in plan.nodes}
    assert _node_plan(plan, "subject_shape").action == "reuse"


def _quality_node(raw: dict) -> dict:
    return next(n for n in raw["nodes"] if n["id"] == QUALITY)


def _last(raw: dict) -> None:
    node = _quality_node(raw)
    raw["nodes"].remove(node)
    raw["nodes"].append(node)


def _method(**values: str):
    return lambda raw: raw["stage_methods"][QUALITY].update(values)


@pytest.mark.parametrize(
    ("edit", "message"),
    (
        (_last, "must run before every other runnable node"),
        (lambda raw: _quality_node(raw).update(depends_on=[]), "omits catalog dependency"),
        (
            lambda raw: _quality_node(raw).update(
                depends_on=["refined_subject_masks", "refined_keypoints"]
            ),
            "depend on exactly",
        ),
        (lambda raw: _quality_node(raw).update(runnable=False), "runnable analysis node"),
        (lambda raw: raw["stage_methods"].pop(QUALITY), "requires stage_methods"),
        (_method(recipe_id="unknown_recipe"), "registered recipe"),
        (_method(recipe_version="2"), "registered recipe"),
        # Registered, but needs the raw member's probabilities.
        (_method(recipe_id="subject_v1_lr_raw_agreement_observation_local"), "registered recipe"),
        (
            lambda raw: raw["stage_methods"]["eye_angles"].pop("mask_quality_gate"),
            "mask_quality_gate must be 'required'",
        ),
    ),
)
def test_inconsistent_quality_stages_do_not_load(edit, message: str) -> None:
    raw = copy.deepcopy(_raw())
    edit(raw)

    with pytest.raises(ValueError, match=message):
        AnalysisWorkflow.from_mapping(raw)


# ---------------------------------------------------------------------------
# Reuse
# ---------------------------------------------------------------------------


def test_an_exact_named_run_is_reused_and_gates_the_eye_angles(tmp_path: Path) -> None:
    root = _recording(tmp_path)
    _add_run(root, FAMILY, "quality_a", _quality_attrs(), eligible=False)
    workflow, plan = _plan(root, _shipped(), runs={QUALITY: "quality_a"})
    assert _node_plan(plan, QUALITY).action == "reuse"

    execution = _render(root, workflow, plan)
    assert [c.stage_id for c in execution.commands] == ["eye_angles"]
    assert _value(execution.commands[0].argv, "--mask-quality-run") == "quality_a"


@pytest.mark.parametrize("profile", (CANARY, PRODUCTION))
@pytest.mark.parametrize("requested", ("latest", "latest_complete"))
def test_a_selector_never_resolves_a_quality_run(
    tmp_path: Path, profile: str, requested: str
) -> None:
    root = _recording(tmp_path)
    _add_run(root, FAMILY, "quality_a", _quality_attrs(), eligible=False)
    metadata = root / FAMILY / "zarr.json"
    payload = json.loads(metadata.read_text("utf-8"))
    payload["attributes"] = {"latest": "quality_a", "latest_complete": "quality_a"}
    metadata.write_text(json.dumps(payload), "utf-8")

    status = discover_stage_availability(
        root, QUALITY, requested_run=requested, execution_profile_id=profile
    )
    assert not status.available
    assert status.run_name is None
    assert "no selection contract" in status.reason


def test_canary_computes_a_quality_run_only_when_asked(tmp_path: Path) -> None:
    _, plan = _plan(_recording(tmp_path), _shipped(), force=("eye_angles",))
    node = _node_plan(plan, QUALITY)

    assert node.action == "blocked"
    assert "explicit materialization request" in node.reason
    assert _node_plan(plan, "eye_angles").action == "blocked"


@pytest.mark.parametrize(
    ("attributes", "requested", "reason"),
    (
        (_quality_attrs("masks_b"), "quality_a", "measured refined masks 'masks_b'"),
        (_quality_attrs(recipe_id="other"), "quality_a", "records recipe 'other'"),
        (_quality_attrs(version=2), "quality_a", "version '2'"),
        ({}, "quality_a", "measured refined masks None"),
        (
            {**_quality_attrs(), "palette_run_completion_status": "failed"},
            "quality_a",
            "not complete",
        ),
        (
            {**_quality_attrs(), "stage_selector_eligible": True},
            "quality_a",
            "literal False",
        ),
        (_quality_attrs(), "absent", "metadata is missing"),
    ),
)
@pytest.mark.parametrize("profile", (CANARY, PRODUCTION))
def test_an_unusable_named_run_blocks_instead_of_being_recomputed(
    tmp_path: Path, profile: str, attributes: dict, requested: str, reason: str
) -> None:
    root = _recording(tmp_path, eligible=profile == PRODUCTION)
    _add_run(root, FAMILY, "quality_a", attributes, eligible=False)
    _, plan = _plan(
        root,
        _shipped(),
        runs={QUALITY: requested},
        force=(),
        targets=(QUALITY,),
        profile=profile,
    )
    node = _node_plan(plan, QUALITY)

    assert node.action == "blocked"
    assert reason in node.reason
    assert not plan.ready


def _gated_eye_attrs(run_name: str, store: str = "recording_archive") -> dict:
    attrs = _eye_run_attrs(V7)
    attrs["eye_angle_source_contracts"]["mask_quality"] = {
        "quality_run": {"run_name": run_name, "quality_store": store}
    }
    return attrs


@pytest.mark.parametrize(
    ("attributes", "reason"),
    (
        (_gated_eye_attrs("quality_a"), None),
        (_eye_run_attrs(V7), "is not gated"),
        (_gated_eye_attrs("quality_b"), "'quality_b', not the planned 'quality_a'"),
        (_gated_eye_attrs("quality_a", "/elsewhere/q.zarr"), "outside this recording"),
    ),
)
def test_eye_angles_are_reused_only_when_the_planned_quality_run_gated_them(
    tmp_path: Path, attributes: dict, reason: str | None
) -> None:
    root = _recording(tmp_path)
    _add_run(root, FAMILY, "quality_a", _quality_attrs(), eligible=False)
    _add_run(root, "analysis/eye_angle_runs", "eyes_a", attributes, eligible=False)
    _, plan = _plan(
        root, _shipped(), runs={QUALITY: "quality_a", "eye_angles": "eyes_a"}, force=()
    )
    node = _node_plan(plan, "eye_angles")

    if reason is None:
        assert node.action == "reuse"
    else:
        assert node.action == "blocked"
        assert reason in node.reason


def test_a_real_imported_run_of_the_active_bundle_resolves_and_verifies(
    bundle: dict,
) -> None:
    recording = bundle["recording"]
    masks = discover_stage_availability(recording, "refined_subject_masks")
    assert masks.run_name == "bundle/bundle_member"
    run = import_tests.RUN
    arguments = {
        "requested_run": run,
        "dependency_runs": {"refined_subject_masks": masks.run_name},
    }
    missing = verify_persisted_stage_output(recording, QUALITY, **arguments)
    assert not missing.available

    imported = driver.import_refined_member_quality(**import_tests._args(bundle))
    assert imported["selectors_touched"] == []

    verified = verify_persisted_stage_output(recording, QUALITY, **arguments)
    assert verified.available, verified.reason
    workflow = _shipped().with_run_selection({QUALITY: run})
    status = build_availability(workflow, recording)[QUALITY]
    assert status.available, status.reason
    assert status.artifact_path == f"{FAMILY}/{run}"
    # The bundle's own quality member was computed with the default recipe.
    other = workflow.with_run_selection({QUALITY: "quality_default_member"})
    refused = build_availability(other, recording)[QUALITY]
    assert refused.refusal is not None


def test_a_bundle_authority_renders_its_exact_refined_run(bundle: dict) -> None:
    recording, base = bundle["recording"], bundle["base"]
    workflow, plan = _plan(
        recording, _shipped(), targets=(QUALITY,), force=(), profile=PRODUCTION
    )
    assert _node_plan(plan, "refined_subject_masks").selected_run.startswith("bundle/")
    execution = build_workflow_execution_plan(
        workflow,
        plan,
        zarr_path=recording,
        execution_id="v2_test",
        num_workers=4,
        scratch_root=base / "scratch",
        admission_receipt_root=base / "receipts",
        python_executable="/palette/python",
    )
    assert _value(execution.commands[0].argv, "--refined-run") == "refined_member"


# ---------------------------------------------------------------------------
# One refined run behind subject shape, eye geometry and the quality run
# ---------------------------------------------------------------------------


def _set_attrs(root: Path, run_path: str, **changes: object) -> None:
    metadata = root / run_path / "zarr.json"
    payload = json.loads(metadata.read_text("utf-8"))
    for name, value in changes.items():
        if value is None:
            payload["attributes"].pop(name, None)
        else:
            payload["attributes"][name] = value
    metadata.write_text(json.dumps(payload), "utf-8")


OTHER_DIGEST = "0" * 64
SHAPE = "analysis/subject_shape_runs/shape_a"
GEOMETRY = "analysis/eye_geometry_runs/geometry_a"
IDENTITY = {"recipe": {"recipe_id": GEOMETRY_RECIPE}}
UNBOUND_SHAPE = {
    "subject_shape_source_binding": None,
    "subject_shape_source_binding_sha256": None,
}


@pytest.mark.parametrize(
    ("run_path", "changes", "reason"),
    (
        (SHAPE, _shape_binding(digest=OTHER_DIGEST), "subject-shape run 'shape_a' seals"),
        (
            SHAPE,
            _shape_binding(run_path="refined_subject_masks_runs/masks_b"),
            "subject-shape run 'shape_a' seals",
        ),
        (SHAPE, UNBOUND_SHAPE, "seals no refined run (it is not bundle-sourced)"),
        (
            SHAPE,
            {"subject_shape_source_binding_sha256": OTHER_DIGEST},
            "cannot be established",
        ),
        (
            GEOMETRY,
            {
                "eye_geometry_scientific_identity": {
                    **IDENTITY,
                    "refined_source": _geometry_refined_source(digest=OTHER_DIGEST),
                }
            },
            "eye-geometry run 'geometry_a' seals refined run",
        ),
        (
            GEOMETRY,
            {"eye_geometry_scientific_identity": IDENTITY},
            "eye-geometry run 'geometry_a' seals refined run None",
        ),
        (
            f"{FAMILY}/quality_a",
            {
                "run_manifest": {
                    "payload": {
                        **_quality_attrs()["run_manifest"]["payload"],
                        "source_refined_subject_mask_snapshot": {
                            "run_name": "masks_a",
                            "manifest_digest": OTHER_DIGEST,
                        },
                    }
                }
            },
            "mask-quality run 'quality_a' seals refined run 'masks_a' manifest",
        ),
        (
            "refined_subject_masks_runs/masks_a",
            {"run_manifest": None},
            "carries no run_manifest payload digest",
        ),
    ),
)
def test_eye_angles_are_refused_unless_every_source_seals_the_selected_refined_run(
    tmp_path: Path, run_path: str, changes: dict[str, object], reason: str
) -> None:
    root = _recording(tmp_path)
    _add_run(root, FAMILY, "quality_a", _quality_attrs(), eligible=False)
    _, plan = _plan(root, _shipped(), runs={QUALITY: "quality_a"})
    assert _node_plan(plan, "eye_angles").action == "run"

    _set_attrs(root, run_path, **changes)
    _, plan = _plan(root, _shipped(), runs={QUALITY: "quality_a"})
    node = _node_plan(plan, "eye_angles")

    assert node.action == "blocked"
    assert reason in node.reason


def test_an_ungated_profile_accepts_a_subject_shape_run_without_a_binding(
    tmp_path: Path,
) -> None:
    """Without the gate the writer compares its own evidence, not the binding."""

    root = _recording(tmp_path)
    _set_attrs(root, SHAPE, **UNBOUND_SHAPE)
    _, plan = _plan(root)

    assert _node_plan(plan, "eye_angles").action == "run"
