"""The Ultralytics whole-recording keypoint plan must not change.

The golden was captured from the planner as it was before a second keypoint
producer (TailCycleNet) was added: see ``golden/whole_recording_keypoint_planner``.
It holds every rendered form of the plan for three fixtures:

- the command line with its defaults (``--dry-run --json`` output, the
  ``--dry-run`` text with its bsub command templates, and the four files of the
  materialized plan bundle);
- a plan whose caches are still to be built by one shared upstream job;
- a plan with a signed pixel-provider record, a separate crop-geometry run,
  non-default resources and the optional input-mode and stride assertions.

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

GOLDEN = (
    Path(__file__).parent
    / "golden"
    / "whole_recording_keypoint_planner"
    / "ultralytics_plan_before_producer_choice.json.gz"
)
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


def read_golden() -> dict[str, str]:
    with gzip.open(GOLDEN, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def test_ultralytics_plan_is_byte_identical_to_the_pre_change_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    golden = read_golden()
    artifacts = collect_ultralytics_plan_artifacts(tmp_path, monkeypatch)

    assert sorted(artifacts) == sorted(golden)
    for name in sorted(golden):
        assert artifacts[name] == golden[name], name


def test_golden_fixtures_cover_what_the_plan_can_render() -> None:
    """The golden is only a guard if its fixtures reach the planner's branches."""

    golden = read_golden()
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
