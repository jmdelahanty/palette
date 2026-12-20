"""--eye-assignment-method through the clip-package utility and the cluster
planners that render subject-mask finalization commands.

Preservation goldens were captured at HEAD a63a5beb5 before the option existed.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.utils import finalize_subject_mask_clip_package as clip_mod
from tests.unit.fisheye import numeric_golden
from tests.unit.fisheye.clip_package_eye_fixture import build_clip_package_source
from tests.unit.fisheye.test_finalize_subject_masks import (
    _patch_refined_subject_provenance,
)

COMPONENT_METHOD = "subject_eyes_union_component_assignment_v1"
KEYPOINT_METHOD = "subject_eyes_union_keypoint_assignment_v1"

CLIP_PACKAGE_DEFAULT_GOLDEN = "9b48569c0cf02542377ceaa3c0077376bac289b4f643aedea8cc19a07904965a"


def _arrays(group: zarr.Group) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}

    def walk(node: zarr.Group, prefix: str) -> None:
        for name in sorted(node.array_keys()):
            out[f"{prefix}{name}"] = np.asarray(node[name][:])
        for name in sorted(node.group_keys()):
            walk(node[name], f"{prefix}{name}/")

    walk(group, "")
    return out


def _arrays_digest(group: "zarr.Group | dict[str, np.ndarray]") -> str:
    """Raw-bytes digest: exact on one machine, NOT comparable across machines."""

    arrays = group if isinstance(group, dict) else _arrays(group)
    hasher = hashlib.sha256()
    for path, data in arrays.items():
        hasher.update(f"{path}|{data.dtype}|{data.shape}".encode())
        hasher.update(np.ascontiguousarray(data).tobytes())
    return hasher.hexdigest()


_VOLATILE_PACKAGE_KEYS = {
    "created_at_utc",
    "package_path",
    "source_zarr_path",
    "staged_zarr_path",
    "host",
    "lsb_jobid",
    "lsb_jobindex",
}


def _run_clip_package(tmp_path: Path, monkeypatch, **kwargs) -> tuple[dict, zarr.Group]:
    _patch_refined_subject_provenance(monkeypatch)
    source = build_clip_package_source(tmp_path / "source.zarr")
    result = clip_mod.finalize_subject_mask_clip_package(
        source_zarr=source,
        subject_shard_run="subject_masks_clip_a",
        target_crop_run="crop_collection",
        refined_run="r_clip",
        package_path=tmp_path / "pkg.tar.gz",
        staging_root=tmp_path / "stage",
        components=("subject_body", "eyes_union", "swim_bladder"),
        chunk_size=1,
        execution_backend="serial_driver",
        postcompute_backend="serial",
        assignment_keypoint_group="keypoints_runs",
        assignment_keypoints_run="kp_collection",
        cleanup=False,
        **kwargs,
    )
    with tarfile.open(tmp_path / "pkg.tar.gz", "r:gz") as tar:
        member = tar.extractfile("package.json")
        assert member is not None
        package = json.loads(member.read().decode("utf-8"))
    run = zarr.open_group(
        str(Path(result["staged_zarr_path"]) / "refined_subject_masks_runs/r_clip"),
        mode="r",
    )
    return package, run


def _clip_fingerprint(
    package: dict, run: zarr.Group, arrays: "dict[str, np.ndarray] | None" = None
) -> str:
    stable_package = {
        key: value for key, value in package.items() if key not in _VOLATILE_PACKAGE_KEYS
    }
    summary = stable_package.pop("summary")
    record = {
        "package_keys": sorted(stable_package),
        "package_stable": {
            key: value
            for key, value in stable_package.items()
            if key not in {"summary"}
        },
        "summary_keys": sorted(summary),
        "summary_method": summary.get("eye_assignment_method"),
        "science_digest": run.attrs["subject_mask_scientific_identity"]["digest"],
        "arrays": _arrays_digest(run if arrays is None else arrays),
        "assignment_summary": run.attrs["eyes_union_assignment_summary"],
        "run_attr_keys": sorted(
            key for key in run.attrs if not key.startswith("clip_package_")
        ),
    }
    return hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()


def test_default_clip_package_is_unchanged(tmp_path, monkeypatch) -> None:
    package, run = _run_clip_package(tmp_path, monkeypatch)
    arrays = _arrays(run)
    golden = numeric_golden.load_or_write("clip_package_default_keypoint_assignment", arrays)
    # Provenance (exact): stored arrays + live package/attrs reproduce the golden.
    assert (
        _clip_fingerprint(package, run, numeric_golden.substitute(arrays, golden))
        == CLIP_PACKAGE_DEFAULT_GOLDEN
    )
    numeric_golden.assert_matches(arrays, golden)
    assert "eye_assignment_method" not in package


# ---------------------------------------------------------------------------
# Planner preservation goldens (HEAD a63a5beb5), tmp paths normalized.
# ---------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from fisheye.cluster import clipped_inference as clipped_workflow  # noqa: E402
from fisheye.cluster.subject_masks import recording as recording_mod  # noqa: E402
from fisheye.utils import plan_clipped_collection_subject_masks_bsub as collection_mod  # noqa: E402
from fisheye.utils import run_subject_mask_batch_pipeline as pipeline_mod  # noqa: E402

CLIPPED_FULL_GOLDEN = "269afc7cedf2f955cfb28bb9f4a577c9ee56a986b6c54c34610613409de2a243"
CLIPPED_DOWNSTREAM_GOLDEN = "baa0c7fc1ebf808cb6ee1c1830407f9487cdca3ec7f93943843e7235af46b00f"
COLLECTION_PACKAGES_GOLDEN = "52c3ad551f25c90c7d77b98ea8e3446accce93b94d7fd6f96920edf1fd976e58"
COLLECTION_DIRECT_GOLDEN = "c3c1ce321736e7af68867e35eacaa3f5cc82636a012ed6982b7429c7a9db1e98"
PIPELINE_FINALIZE_GOLDEN = "4f11d6ec6672742260db0071b89d85df684faf75849aa2d678a22d63af9d355b"
RECORDING_FINALIZATION_GOLDEN = "85125c81b3d831db884af2961ca77372af8daa456d2f1b60256d01b1b2ff5b99"


def _normalized(payload: object, tmp_path: Path) -> str:
    text = json.dumps(payload, sort_keys=True, default=str)
    text = text.replace(str(tmp_path.resolve()), "<TMP>").replace(str(tmp_path), "<TMP>")
    return hashlib.sha256(text.encode()).hexdigest()


def _clipped_plan(tmp_path: Path, monkeypatch, *, eye_assignment_method=None, **kwargs):
    import functools

    from tests.unit.fisheye.test_clipped_inference import _build_fixture_plan

    original = clipped_workflow.build_plan
    if eye_assignment_method is not None:
        clipped_workflow.build_plan = functools.partial(
            original, eye_assignment_method=eye_assignment_method
        )
    try:
        return _build_fixture_plan(tmp_path, monkeypatch, work_unit_count=2, **kwargs)
    finally:
        clipped_workflow.build_plan = original


def _collection_plan(tmp_path: Path, *, eye_assignment_method=None, **kwargs):
    import functools

    from tests.unit.fisheye import test_plan_clipped_collection_subject_masks_bsub as fixture

    original = fixture.build_plan
    if eye_assignment_method is not None:
        fixture.build_plan = functools.partial(
            original, eye_assignment_method=eye_assignment_method
        )
    try:
        return fixture._build_subject_mask_plan(tmp_path, **kwargs)
    finally:
        fixture.build_plan = original


def _pipeline_args(**overrides):
    values = dict(
        finalize_chunk_size=256,
        metric_level="cheap",
        finalize_execution_backend="process_shards",
        finalize_num_workers=2,
        finalize_dense_mask_row_chunk=128,
        finalize_postcompute_backend="process_shards",
        finalize_postcompute_chunk_size=None,
        finalize_postcompute_num_workers=None,
        mask_storage="dense_uint8",
        mask_rle_validation_mode="invariants",
        write_eye_geometry=True,
        write_component_contours=False,
        write_sampled_component_contours=True,
        sampled_contour_row_chunk=1024,
        sampled_contour_k=[],
        retain_source_seeds=False,
        progress_dir=None,
        overwrite=False,
        require_production_proof=True,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _pipeline_plan(tmp_path: Path):
    zarr_path = tmp_path / "recording_analysis.zarr"
    root = zarr.open_group(str(zarr_path), mode="w")
    root.require_group("subject_mask_shard_runs").create_group("subject_run")
    return pipeline_mod.ArchivePlan(
        zarr_path=str(zarr_path),
        subject_run="subject_run",
        refined_run="refined_draft",
        crop_run="crop_run",
        assignment_keypoint_group="refined_keypoints_runs",
        assignment_keypoint_run="refined_keypoints",
        has_subject_runs=True,
        has_refined_subject_runs=False,
        run_inference=False,
        run_finalization=True,
        subject_output_parent=pipeline_mod.SUBJECT_MASK_SHARD_OUTPUT_PARENT,
    )


def _recording_args(tmp_path: Path, **overrides):
    from tests.unit.fisheye.test_subject_mask_recording_cluster import _args

    args = _args(tmp_path, stage="finalization")
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def planner_fingerprints(tmp_path: Path, monkeypatch) -> dict[str, str]:
    full = _clipped_plan(tmp_path / "full", monkeypatch)
    downstream = _clipped_plan(
        tmp_path / "downstream",
        monkeypatch,
        workflow_scope=clipped_workflow.WORKFLOW_SCOPE_DOWNSTREAM,
    )
    packages = _collection_plan(tmp_path / "packages", finalization_mode="per_clip_packages")
    direct = _collection_plan(tmp_path / "direct")
    pipeline_cmd = pipeline_mod._finalization_command(
        _pipeline_args(), _pipeline_plan(tmp_path / "pipeline")
    )
    recording_cmd = recording_mod._pipeline_args(
        _recording_args(tmp_path / "recording"), cache_manifest=None
    )
    return {
        "clipped_full": _normalized(full.to_json(), tmp_path / "full"),
        "clipped_downstream": _normalized(downstream.to_json(), tmp_path / "downstream"),
        "collection_packages": _normalized(packages.to_json(), tmp_path / "packages"),
        "collection_direct": _normalized(direct.to_json(), tmp_path / "direct"),
        "pipeline": _normalized(pipeline_cmd[3:], tmp_path / "pipeline"),
        "recording": _normalized(recording_cmd, tmp_path / "recording"),
    }


def test_default_planner_outputs_are_unchanged(tmp_path, monkeypatch) -> None:
    assert planner_fingerprints(tmp_path, monkeypatch) == {
        "clipped_full": CLIPPED_FULL_GOLDEN,
        "clipped_downstream": CLIPPED_DOWNSTREAM_GOLDEN,
        "collection_packages": COLLECTION_PACKAGES_GOLDEN,
        "collection_direct": COLLECTION_DIRECT_GOLDEN,
        "pipeline": PIPELINE_FINALIZE_GOLDEN,
        "recording": RECORDING_FINALIZATION_GOLDEN,
    }


WHOLE_RECORDING_GOLDEN = "efad5a2de7e3cd91620bd84d373091b7b39734a2b53f44b97f610bea392b730d"


def _whole_recording_plan(tmp_path: Path, monkeypatch, **kwargs):
    from fisheye.cluster import whole_recording_analysis as analysis_planner
    from fisheye.cluster.lsf import LsfResources
    from tests.unit.fisheye.test_whole_recording_keypoint_planner import _build_plan

    keypoint_plan = _build_plan(tmp_path, monkeypatch, target_count=1)
    return analysis_planner.build_plan(
        keypoint_plan=keypoint_plan,
        run_root=tmp_path / "combined",
        mask_run_label="masks_20261219",
        mask_inference_resources=LsfResources(queue="gpu_l4", ncores=8, mem_gb=48, gpus=1),
        mask_finalization_resources=LsfResources(queue="short", ncores=16, mem_gb=32),
        handoff_package_dir=tmp_path / "handoff",
        **kwargs,
    )


def whole_recording_fingerprint(tmp_path: Path, monkeypatch) -> str:
    """Plan digest with tmp paths and path-dependent sha256 values neutralized."""

    import re

    text = json.dumps(
        _whole_recording_plan(tmp_path, monkeypatch).to_json(), sort_keys=True, default=str
    )
    text = text.replace(str(tmp_path.resolve()), "<TMP>").replace(str(tmp_path), "<TMP>")
    text = re.sub(r"\b[0-9a-f]{64}\b", "<SHA>", text)
    return hashlib.sha256(text.encode()).hexdigest()


def test_default_whole_recording_plan_is_unchanged(tmp_path, monkeypatch) -> None:
    assert whole_recording_fingerprint(tmp_path, monkeypatch) == WHOLE_RECORDING_GOLDEN


# ---------------------------------------------------------------------------
# With the option.
# ---------------------------------------------------------------------------


def _method_args(command) -> list[str]:
    command = list(command)
    return [
        command[index + 1]
        for index, value in enumerate(command)
        if value == "--eye-assignment-method"
    ]


def test_clip_package_records_component_method_like_direct_finalizer(
    tmp_path, monkeypatch
) -> None:
    from fisheye.refinement.subject_eye_assignment import eye_assignment_method_parameters

    package, run = _run_clip_package(
        tmp_path, monkeypatch, eye_assignment_method=COMPONENT_METHOD
    )
    assert package["eye_assignment_method"] == COMPONENT_METHOD
    assert package["summary"]["eye_assignment_method"] == COMPONENT_METHOD
    summary = dict(run.attrs["eyes_union_assignment_summary"])
    assert summary["assignment_method"] == COMPONENT_METHOD
    assert summary["assignment_parameters"] == eye_assignment_method_parameters(
        COMPONENT_METHOD
    )
    sources = run.attrs["subject_mask_scientific_identity"]["payload"][
        "inference_contract"
    ]["component_sources_and_policies"]
    for component in ("eye_left", "eye_right"):
        assert sources[component]["assignment_method"] == COMPONENT_METHOD
        assert sources[component]["assignment_parameters"] == summary["assignment_parameters"]


def test_clip_package_refuses_unknown_method_before_staging(tmp_path) -> None:
    with pytest.raises(ValueError, match="eye_assignment_method must be one of"):
        clip_mod.finalize_subject_mask_clip_package(
            source_zarr=tmp_path / "missing.zarr",
            subject_shard_run="s",
            target_crop_run="c",
            refined_run="r",
            package_path=tmp_path / "p.tar.gz",
            staging_root=tmp_path / "stage",
            eye_assignment_method="nope",
        )
    assert not (tmp_path / "stage").exists()
    with pytest.raises(SystemExit):
        clip_mod.build_arg_parser().parse_args(
            [
                "--source-zarr", "x", "--subject-shard-run", "s", "--target-crop-run", "c",
                "--refined-run", "r", "--package-path", "p", "--eye-assignment-method", "nope",
            ]
        )
    args = clip_mod.build_arg_parser().parse_args(
        [
            "--source-zarr", "x", "--subject-shard-run", "s", "--target-crop-run", "c",
            "--refined-run", "r", "--package-path", "p",
        ]
    )
    assert args.eye_assignment_method == KEYPOINT_METHOD


@pytest.mark.parametrize(
    "scope", [clipped_workflow.WORKFLOW_SCOPE_FULL, clipped_workflow.WORKFLOW_SCOPE_DOWNSTREAM]
)
def test_clipped_inference_renders_and_records_method(tmp_path, monkeypatch, scope) -> None:
    plan = _clipped_plan(
        tmp_path, monkeypatch, workflow_scope=scope, eye_assignment_method=COMPONENT_METHOD
    )
    assert plan.to_json()["eye_assignment_method"] == COMPONENT_METHOD
    package_commands: list[list[str]] = []

    def collect(node) -> None:
        if isinstance(node, list):
            if node and all(isinstance(item, str) for item in node) and (
                "fisheye.utils.finalize_subject_mask_clip_package" in node
            ):
                package_commands.append(node)
                return
            for item in node:
                collect(item)
        elif isinstance(node, dict):
            for item in node.values():
                collect(item)

    collect(json.loads(json.dumps(plan.lsf_workflow.to_json(), default=str)))
    assert package_commands
    for command in package_commands:
        assert _method_args(command) == [COMPONENT_METHOD]
    lsf_text = json.dumps(plan.lsf_workflow.to_json(), default=str)
    assert lsf_text.count("finalize_subject_mask_clip_package") <= lsf_text.count(
        COMPONENT_METHOD
    )


def test_clipped_inference_refuses_unknown_or_inapplicable_method(tmp_path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="eye_assignment_method must be one of"):
        _clipped_plan(tmp_path / "a", monkeypatch, eye_assignment_method="nope")
    with pytest.raises(ValueError, match="applies only to workflow scopes"):
        _clipped_plan(
            tmp_path / "b",
            monkeypatch,
            eye_assignment_method=COMPONENT_METHOD,
            workflow_scope=clipped_workflow.WORKFLOW_SCOPE_KEYPOINTS,
        )


@pytest.mark.parametrize("mode", ["collection_direct", "per_clip_packages"])
def test_collection_planner_renders_and_records_method(tmp_path, mode) -> None:
    plan = _collection_plan(tmp_path, finalization_mode=mode, eye_assignment_method=COMPONENT_METHOD)
    assert plan.to_json()["eye_assignment_method"] == COMPONENT_METHOD
    if mode == "collection_direct":
        assert _method_args(plan.finalize_command) == [COMPONENT_METHOD]
    else:
        assert all(
            _method_args(clip.finalizer_command) == [COMPONENT_METHOD]
            for clip in plan.clips
            if clip.finalizer_command is not None
        )
    with pytest.raises(ValueError, match="eye_assignment_method must be one of"):
        _collection_plan(tmp_path / "bad", finalization_mode=mode, eye_assignment_method="nope")


def test_batch_pipeline_recording_and_whole_recording_render_method(tmp_path, monkeypatch) -> None:
    cmd = pipeline_mod._finalization_command(
        _pipeline_args(eye_assignment_method=COMPONENT_METHOD), _pipeline_plan(tmp_path / "p")
    )
    assert _method_args(cmd) == [COMPONENT_METHOD]
    default_cmd = pipeline_mod._finalization_command(
        _pipeline_args(eye_assignment_method=KEYPOINT_METHOD), _pipeline_plan(tmp_path / "p2")
    )
    assert _method_args(default_cmd) == []

    recording_cmd = recording_mod._pipeline_args(
        _recording_args(tmp_path / "r", eye_assignment_method=COMPONENT_METHOD),
        cache_manifest=None,
    )
    assert _method_args(recording_cmd) == [COMPONENT_METHOD]
    parsed = pipeline_mod.build_parser().parse_args(recording_cmd) if hasattr(
        pipeline_mod, "build_parser"
    ) else None
    if parsed is not None:
        assert parsed.eye_assignment_method == COMPONENT_METHOD

    whole = _whole_recording_plan(
        tmp_path / "w", monkeypatch, mask_eye_assignment_method=COMPONENT_METHOD
    )
    jobs = {job.job_key: job for job in whole.lsf_workflow.jobs}
    finalize = jobs["mask_finalize:target_0"]
    assert COMPONENT_METHOD in json.dumps(finalize.command if not hasattr(finalize.command, "to_json") else finalize.command.to_json(), default=str)
    assert finalize.metadata["eye_assignment_method"] == COMPONENT_METHOD
    with pytest.raises(ValueError, match="mask_eye_assignment_method must be one of"):
        _whole_recording_plan(tmp_path / "w2", monkeypatch, mask_eye_assignment_method="nope")
