"""The Ultralytics whole-recording keypoint plan is pinned by two goldens.

``golden/whole_recording_keypoint_planner`` holds every rendered form of the
plan for three fixtures:

- the command line with its defaults (``--dry-run --json`` output, the
  ``--dry-run`` text with its bsub command templates, and the four files of the
  materialized plan bundle);
- a plan whose caches are still to be built by one shared upstream job;
- a plan with a signed pixel-provider record, a separate crop-geometry run,
  non-default resources and the optional input-mode and stride assertions.

The original golden was captured before a second keypoint producer
(TailCycleNet) was added.  The plan has changed once since, on purpose and only
in two places: the last job (candidate validation) no longer opens the
registry, and the plan records that the registry update is deferred to the
workstation.  So:

- the plan as it is now is compared with the current golden, byte for byte;
- everything except that job and that record is still compared with the
  original golden, so the prediction and finalize jobs stay what they were
  before the producer choice.

Only values that follow the temporary directory are replaced before comparing:
the directory itself and the digests of the two kinds of manifest that contain
it.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
from pathlib import Path

import pytest

from fisheye.cluster.keypoints import whole_recording as planner
from fisheye.cluster.lsf import LsfResources, build_bsub_command, shell_join
from tests.unit.fisheye.test_whole_recording_keypoint_planner import (
    _build_plan,
    _write_json,
)

GOLDEN_DIR = Path(__file__).parent / "golden" / "whole_recording_keypoint_planner"
ORIGINAL_GOLDEN = GOLDEN_DIR / "ultralytics_plan_before_producer_choice.json.gz"
CURRENT_GOLDEN = GOLDEN_DIR / "ultralytics_plan_registry_deferred.json.gz"
VALIDATION_JOB_KEY = "registry_finalize"
DEFERRED_REGISTRY_UPDATE_KEY = "deferred_registry_update"
PLACEHOLDER = "<TMP>"
RUN_LABEL = "goodcopbadcop_20260710"
BUNDLE_FILES = (
    "plan.json",
    "lsf_plan.json",
    "targets.normalized.json",
    "zarr_paths.txt",
)


def _normalize(text: str, root: Path, fixture: Path) -> str:
    """Replace the temporary root and the manifest digests that contain it."""

    replacements: list[tuple[str, str]] = []
    targets_manifest = fixture / "targets.json"
    replacements.append(
        (
            hashlib.sha256(targets_manifest.read_bytes()).hexdigest(),
            "<TARGET_MANIFEST_SHA256>",
        )
    )
    for cache_manifest in sorted((fixture / "caches").glob("*.flat_roi_cache.json")):
        replacements.append(
            (
                hashlib.sha256(cache_manifest.read_bytes()).hexdigest(),
                f"<CACHE_MANIFEST_SHA256:{cache_manifest.name.split('.')[0]}>",
            )
        )
    for value, placeholder in replacements:
        text = text.replace(value, placeholder)
    return text.replace(str(root.resolve()), PLACEHOLDER)


def _plan_text(plan: planner.WholeRecordingWorkflowPlan) -> str:
    """Render the plan record in field order, then every bsub command."""

    commands = "\n".join(
        shell_join(build_bsub_command(job))
        for job in plan.lsf_workflow.topological_jobs()
    )
    return json.dumps(plan.to_json(), indent=1) + "\n" + commands + "\n"


def _run_cli(argv: list[str]) -> str:
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        assert planner.main(argv) == 0
    return stream.getvalue()


def collect_ultralytics_plan_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, str]:
    """Return every rendered form of the Ultralytics plan, normalized."""

    root = tmp_path.resolve()
    artifacts: dict[str, str] = {}

    # A. The command line with its defaults.  ``_build_plan`` installs the
    # registry and model stand-ins; the command line then plans the same inputs.
    fixture_a = root / "a"
    _build_plan(fixture_a, monkeypatch)
    run_root = fixture_a / "run_cli"
    argv = [
        "--manifest",
        str(fixture_a / "targets.json"),
        "--run-label",
        RUN_LABEL,
        "--run-root",
        str(run_root),
        "--palette-repo",
        str(fixture_a / "repo"),
        "--palette-commit",
        "a" * 40,
        "--registry",
        str(fixture_a / "registry.sqlite"),
        "--model-set-id",
        "pose_set",
        "--model-run-id",
        "pose_run",
        "--model-input-contract",
        str(fixture_a / "pose_model_input_contract.json"),
        "--min-roi-size",
        "348",
    ]
    artifacts["cli/dry_run_json.stdout"] = _normalize(
        _run_cli([*argv, "--dry-run", "--json"]), root, fixture_a
    )
    artifacts["cli/dry_run_text.stdout"] = _normalize(
        _run_cli([*argv, "--dry-run"]), root, fixture_a
    )
    for name in BUNDLE_FILES:
        artifacts[f"cli/bundle/{name}"] = _normalize(
            (run_root / name).read_text(encoding="utf-8"), root, fixture_a
        )
    artifacts["cli/bundle/listing"] = "\n".join(
        sorted(
            str(path.relative_to(run_root)) + ("/" if path.is_dir() else "")
            for path in run_root.rglob("*")
        )
    )

    # B. Caches that one shared upstream job still has to build.
    fixture_b = root / "b"
    plan_b = _build_plan(
        fixture_b, monkeypatch, planned_caches=True, shared_cache_bundle=True
    )
    artifacts["planned_shared_cache/plan"] = _normalize(
        _plan_text(plan_b), root, fixture_b
    )

    # C. Provider record, separate crop-geometry run, assertions and resources.
    fixture_c = root / "c"
    _build_plan(fixture_c, monkeypatch, target_count=1)
    manifest_c = fixture_c / "targets.json"
    payload = json.loads(manifest_c.read_text(encoding="utf-8"))
    payload["targets"][0]["geometry_crop_run"] = "crop_strict_geometry_v2"
    payload["targets"][0]["roi_provider_record_sha256"] = "e" * 64
    _write_json(manifest_c, payload)
    monkeypatch.setattr(
        planner,
        "validate_crop_run_provider_record",
        lambda **kwargs: {
            "schema_id": "palette.roi_pixel_provider_record.v1",
            "record_sha256": kwargs["expected_record_sha256"],
            "crop_run": kwargs["crop_run"],
            "row_count": 2,
        },
    )
    plan_c = planner.build_plan(
        manifest_path=manifest_c,
        run_label="provider_assertions_20261220",
        repo=fixture_c / "repo",
        palette_commit="a" * 40,
        registry=fixture_c / "registry.sqlite",
        run_root=fixture_c / "run_c",
        model_set_id="pose_set",
        model_run_id="pose_run",
        model_input_contract_path=fixture_c / "pose_model_input_contract.json",
        pose_schema="traditional_v2",
        min_roi_size=348,
        batch_size=64,
        device="cuda:0",
        input_mode="numpy-list",
        model_input_stride=32,
        progress_every_batches=5,
        keypoint_roi_shard_rows=None,
        prediction_resources=LsfResources(
            queue="gpu_a100", ncores=12, mem_gb=96, gpus=2, walltime="6:30"
        ),
        refinement_resources=LsfResources(
            queue="local", ncores=2, mem_gb=24, walltime="2:00"
        ),
        refine_chunk_size=512,
        refine_scheduler="processes",
        refine_num_workers=2,
        refine_memory_limit="8GB",
        finalizer_resources=LsfResources(queue="short", ncores=2, mem_gb=4),
    )
    artifacts["provider_and_assertions/plan"] = _normalize(
        _plan_text(plan_c), root, fixture_c
    )
    return artifacts


def read_golden(path: Path) -> dict[str, str]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _plan_without_validation_job_and_deferred_record(text: str) -> str:
    plan = json.loads(text)
    plan.pop(DEFERRED_REGISTRY_UPDATE_KEY, None)
    workflow = plan["lsf_workflow"] if "lsf_workflow" in plan else plan
    before = len(workflow["jobs"])
    workflow["jobs"] = [
        job for job in workflow["jobs"] if job["job_key"] != VALIDATION_JOB_KEY
    ]
    assert len(workflow["jobs"]) == before - 1
    return json.dumps(plan, indent=1)


def _lines_without_validation_job_and_deferred_record(text: str) -> str:
    lines = text.splitlines()
    kept = [
        line
        for line in lines
        if f"--job-key {VALIDATION_JOB_KEY} " not in line
        and not line.startswith(("  registry_update:", "  registry_rescan "))
    ]
    assert len(kept) < len(lines)
    return "\n".join(kept)


def without_validation_job_and_deferred_record(name: str, text: str) -> str:
    """Drop the two things that changed on purpose; keep every other byte.

    What is left holds every prediction, finalize and cache job (command,
    resources, dependency, metadata, bsub template), every target record and
    every other plan field.
    """

    if name in (
        "cli/dry_run_json.stdout",
        "cli/bundle/plan.json",
        "cli/bundle/lsf_plan.json",
    ):
        return _plan_without_validation_job_and_deferred_record(text)
    if name == "cli/dry_run_text.stdout":
        return _lines_without_validation_job_and_deferred_record(text)
    if name.endswith("/plan"):
        # The plan record in field order, then one bsub command per line.
        end_of_record = text.index("\n}\n") + 3
        return (
            _plan_without_validation_job_and_deferred_record(text[:end_of_record])
            + "\n"
            + _lines_without_validation_job_and_deferred_record(text[end_of_record:])
        )
    return text


def test_ultralytics_plan_is_byte_identical_to_the_current_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    golden = read_golden(CURRENT_GOLDEN)
    artifacts = collect_ultralytics_plan_artifacts(tmp_path, monkeypatch)

    assert sorted(artifacts) == sorted(golden)
    for name in sorted(golden):
        assert artifacts[name] == golden[name], name


def test_prediction_and_finalize_jobs_are_byte_identical_to_the_pre_producer_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = read_golden(ORIGINAL_GOLDEN)
    artifacts = collect_ultralytics_plan_artifacts(tmp_path, monkeypatch)

    assert sorted(artifacts) == sorted(original)
    for name in sorted(original):
        assert without_validation_job_and_deferred_record(
            name, artifacts[name]
        ) == without_validation_job_and_deferred_record(name, original[name]), name


def test_what_is_set_aside_is_only_the_validation_job_and_the_deferred_record() -> None:
    """The comparison with the original golden must not quietly skip more."""

    original = read_golden(ORIGINAL_GOLDEN)
    cli_plan = json.loads(original["cli/dry_run_json.stdout"])
    kept = json.loads(
        without_validation_job_and_deferred_record(
            "cli/dry_run_json.stdout", original["cli/dry_run_json.stdout"]
        )
    )

    assert [job["job_key"] for job in kept["lsf_workflow"]["jobs"]] == [
        "predict:target_0",
        "refine:target_0",
        "predict:target_1",
        "refine:target_1",
    ]
    for job in kept["lsf_workflow"]["jobs"]:
        (reference,) = [
            item
            for item in cli_plan["lsf_workflow"]["jobs"]
            if item["job_key"] == job["job_key"]
        ]
        assert job == reference
    kept["lsf_workflow"]["jobs"] = cli_plan["lsf_workflow"]["jobs"]
    assert kept == cli_plan

    text = original["cli/dry_run_text.stdout"]
    kept_lines = without_validation_job_and_deferred_record(
        "cli/dry_run_text.stdout", text
    ).splitlines()
    dropped = [line for line in text.splitlines() if line not in kept_lines]
    assert len(dropped) == 1 and dropped[0].startswith("  bsub -J kp_registry_")
    assert sum("--job-key predict:" in line for line in kept_lines) == 2
    assert sum("--job-key refine:" in line for line in kept_lines) == 2

    for name in ("planned_shared_cache/plan", "provider_and_assertions/plan"):
        kept_text = without_validation_job_and_deferred_record(name, original[name])
        assert "--job-key predict:target_0 " in kept_text
        assert "--job-key refine:target_0 " in kept_text
        assert f"--job-key {VALIDATION_JOB_KEY} " not in kept_text
    assert "--job-key cache_bundle:000" not in original["planned_shared_cache/plan"]
    assert (
        '"job_key": "cache_bundle:000"'
        in without_validation_job_and_deferred_record(
            "planned_shared_cache/plan", original["planned_shared_cache/plan"]
        )
    )
    for name in (
        "cli/bundle/listing",
        "cli/bundle/targets.normalized.json",
        "cli/bundle/zarr_paths.txt",
    ):
        assert without_validation_job_and_deferred_record(name, original[name]) == (
            original[name]
        )


def test_the_deliberate_change_is_the_registry_free_validation_job_and_the_record() -> (
    None
):
    original = json.loads(read_golden(ORIGINAL_GOLDEN)["cli/dry_run_json.stdout"])
    current = json.loads(read_golden(CURRENT_GOLDEN)["cli/dry_run_json.stdout"])

    def validation_job(plan: dict) -> dict:
        (job,) = [
            job
            for job in plan["lsf_workflow"]["jobs"]
            if job["job_key"] == VALIDATION_JOB_KEY
        ]
        return job

    before, after = validation_job(original), validation_job(current)
    assert "--registry" in before["command"]
    assert "--registry" not in after["command"]
    assert "PALETTE_DISABLE_REGISTRY_WRITES=1" not in before["command"]
    assert "PALETTE_DISABLE_REGISTRY_WRITES=1" in after["command"]
    assert "registry" in before["metadata"] and "registry" not in after["metadata"]
    assert after["metadata"]["registry_access"] == "none"
    # Same job otherwise: name, resources, dependency, log paths, outputs.
    for field in ("job_name", "resources", "dependency", "stdout_path", "stderr_path"):
        assert after[field] == before[field], field
    outputs = [
        after["command"][index + 1]
        for index, value in enumerate(after["command"])
        if value in ("--expected-output", "--output-json", "--status-json")
    ]
    assert outputs == [
        before["command"][index + 1]
        for index, value in enumerate(before["command"])
        if value in ("--expected-output", "--output-json", "--status-json")
    ]

    assert DEFERRED_REGISTRY_UPDATE_KEY not in original
    record = current[DEFERRED_REGISTRY_UPDATE_KEY]
    assert record["status"] == "deferred_to_workstation_rescan"
    assert record["omitted_registry_job_keys"] == []
    assert record["registry"] == current["registry"]
    assert record["analysis_zarrs"] == [
        target["target"]["analysis_zarr"] for target in current["targets"]
    ]
    assert current["schema"] == original["schema"]


def test_golden_fixtures_cover_what_the_plan_can_render() -> None:
    """The golden is only a guard if its fixtures reach the planner's branches."""

    golden = read_golden(CURRENT_GOLDEN)
    cli_plan = json.loads(golden["cli/dry_run_json.stdout"])
    jobs = {job["job_key"]: job for job in cli_plan["lsf_workflow"]["jobs"]}

    assert cli_plan["schema"] == "palette.whole_recording_keypoint_bsub_plan.v5"
    assert sorted(jobs) == [
        "predict:target_0",
        "predict:target_1",
        "refine:target_0",
        "refine:target_1",
        "registry_finalize",
    ]
    assert jobs["predict:target_0"]["resources"] == {
        "queue": "gpu_l4",
        "ncores": 4,
        "mem_gb": 32,
        "gpus": 1,
        "walltime": None,
        "span_hosts": None,
        "extra_lsf_args": [],
    }
    assert json.loads(golden["cli/bundle/plan.json"]) == cli_plan
    assert (
        "bsub -J kp_goodcopbadcop_20260710_target_0"
        in golden["cli/dry_run_text.stdout"]
    )
    assert "cache_bundle:000" in golden["planned_shared_cache/plan"]
    provider = golden["provider_and_assertions/plan"]
    assert "--roi-provider-record-sha256 " + "e" * 64 in provider
    assert "--terminal-crop-run crop_001" in provider
    assert "--crop-run crop_strict_geometry_v2" in provider
    assert "-W 6:30" in provider and "-gpu num=2" in provider
