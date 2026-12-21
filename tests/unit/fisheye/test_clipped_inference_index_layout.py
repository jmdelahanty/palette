"""Layout-neutral clipped index resolution in the clipped orchestrator.

Fixtures build a real sealed acquisition record for both clipped layouts:

* legacy (2026-08-06 sleepyfish): index files at the recording root,
  recording-relative clip video paths under ``clips/clip_NNNNNN``;
* current intake: index files under ``derived/recording_frame_index`` and
  clip media under ``cams/acquisition/external_recorder/clips``.

Only registry/model resolution is patched; the acquisition authority, frame
index and clip-index readers run unpatched.  The legacy golden was captured
from the unchanged planner at 06fbf90b1 before the reader change.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fisheye.cluster import clipped_inference as workflow
from fisheye.shared.clipped_video_collection import (
    build_clipped_video_collection_metadata,
)
from fisheye.shared.model_input_transform import resolve_model_input_transform
from fisheye.shared.pixel_frame_authority import (
    ACQUISITION_CAMERA_FRAME_SCHEMA_ID,
    ACQUISITION_CAMERA_FRAME_SCHEMA_VERSION,
    PIXEL_FRAME_AUTHORITY_CANONICALIZATION,
    parse_source_video_metadata,
)
from fisheye.shared.pose_model_input_contract import PoseModelInputRuntimePlan
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

GOLDEN_DIR = Path(__file__).parent / "golden" / "clipped_inference_index_layout"
LEGACY = "legacy"
CURRENT = "current"
CURRENT_INDEX_DIR = "derived/recording_frame_index"
CAMERA = "2010093"
CLIP_FRAMES = (5, 4, 6)
FIXED_MTIME_NS = 1_754_500_000_000_000_000
PLACEHOLDER = "<TMP>"


def _write_zarr_group(path: Path, attributes: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "zarr.json").write_text(
        json.dumps({"zarr_format": 3, "node_type": "group", "attributes": attributes}),
        encoding="utf-8",
    )


def _pin(path: Path) -> None:
    os.utime(path, ns=(FIXED_MTIME_NS, FIXED_MTIME_NS))


def seed_sealed_clipped_recording(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    layout: str,
    name: str = "sleepyfish_cam2010093",
    clip_frames: tuple[int, ...] = CLIP_FRAMES,
) -> dict[str, Path | str]:
    """Create one sealed clipped recording in the requested on-disk layout."""

    recording_id = f"{name}:zfixture"
    recording_dir = (root / "recordings" / name).resolve()
    if layout == LEGACY:
        index_dir = recording_dir
        media_root = Path("clips")
        media_name = f"Cam{CAMERA}_{name}.mp4"
    elif layout == CURRENT:
        index_dir = recording_dir / CURRENT_INDEX_DIR
        media_root = Path("cams/acquisition/external_recorder/clips")
        media_name = f"Cam{CAMERA}_external.mp4"
    else:  # pragma: no cover - fixture misuse
        raise ValueError(layout)
    index_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    frames: dict[str, list] = {
        "camera_serial": [],
        "clip_id": [],
        "clip_index": [],
        "clip_local_frame_index": [],
        "parent_frame_index": [],
        "video_path": [],
    }
    probes: dict[Path, dict] = {}
    start = 0
    for clip_index, count in enumerate(clip_frames):
        clip_id = f"clip_{clip_index:06d}"
        relative_video = media_root / clip_id / media_name
        video = recording_dir / relative_video
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(f"video {clip_id}".encode())
        _pin(video)
        probes[video.resolve()] = {
            "width": 64,
            "height": 48,
            "total_frames": count,
            "fps": 100.0,
            "codec": "hevc",
            "pix_fmt": "yuvj420p",
            "video_color_range": "pc",
            "video_color_space": None,
            "video_color_transfer": None,
            "video_color_primaries": None,
        }
        # Legacy rows carry recording-relative paths; current intake writes
        # absolute paths.
        declared_video = (
            relative_video.as_posix() if layout == LEGACY else str(video)
        )
        rows.append(
            {
                "camera_serial": CAMERA,
                "clip_id": clip_id,
                "clip_index": clip_index,
                "frame_count": count,
                "recording_id": recording_id,
                "video_path": declared_video,
            }
        )
        for local in range(count):
            frames["camera_serial"].append(CAMERA)
            frames["clip_id"].append(clip_id)
            frames["clip_index"].append(clip_index)
            frames["clip_local_frame_index"].append(local)
            frames["parent_frame_index"].append(start + local)
            frames["video_path"].append(declared_video)
        start += count
    n_frames = start
    table = pa.table(
        {
            **{key: value for key, value in frames.items() if key != "clip_index"},
            "clip_index": pa.array(frames["clip_index"], type=pa.int32()),
        }
    )
    frame_index = index_dir / "recording_frame_index.parquet"
    pq.write_table(table, frame_index)
    clip_index_payload: dict = {"recording_id": recording_id, "rows": rows}
    if layout == CURRENT:
        clip_index_payload["clips"] = rows
    clip_index = index_dir / "recording_clip_index.json"
    clip_index.write_text(json.dumps(clip_index_payload, indent=2), encoding="utf-8")
    manifest = index_dir / "recording_frame_index_manifest.json"
    manifest.write_text(
        json.dumps({"status": "ok", "camera_serials": [CAMERA], "row_count": n_frames}),
        encoding="utf-8",
    )
    for path in (frame_index, clip_index, manifest):
        _pin(path)
    monkeypatch.setattr(
        "fisheye.shared.import_video_metadata.probe_ffprobe_video_metadata",
        lambda path: dict(probes[Path(path).resolve()]),
    )
    relative_index_dir = index_dir.relative_to(recording_dir).as_posix()
    prefix = "" if relative_index_dir == "." else f"{relative_index_dir}/"
    metadata = build_clipped_video_collection_metadata(
        recording_dir,
        clip_index_path=f"{prefix}recording_clip_index.json",
        frame_index_path=f"{prefix}recording_frame_index.parquet",
        frame_manifest_path=f"{prefix}recording_frame_index_manifest.json",
    )
    collection = metadata["collection"]
    record = {
        "schema_id": ACQUISITION_CAMERA_FRAME_SCHEMA_ID,
        "schema_version": ACQUISITION_CAMERA_FRAME_SCHEMA_VERSION,
        "recording_id": recording_id,
        "camera_id": CAMERA,
        "source_video_metadata": metadata,
        "source_video_metadata_sha256": canonical_json_sha256(
            parse_source_video_metadata(metadata)
        ),
        "width_px": 64,
        "height_px": 48,
        "source_total_frames": n_frames,
        "frame_domain": {
            "mode": "external_clipped_recording_frame_index_v1",
            "source": "source_video_metadata.collection.recording_frame_index",
            "first_frame_index": 0,
            "last_frame_index_inclusive": n_frames - 1,
            "recording_frame_index_relative_path": collection[
                "recording_frame_index"
            ]["relative_path"],
            "recording_frame_index_sha256": collection["recording_frame_index"][
                "sha256"
            ],
            "collection_sha256": collection["collection_sha256"],
        },
        "frame_array": None,
        "frame_index": None,
        "frame_count": n_frames,
        "import_ownership": {
            "record_ref": (
                f"/analysis/acquisition_camera_frames/{CAMERA}"
                "@acquisition_import_ownership"
            ),
            "record_sha256": "b" * 64,
        },
        "canonicalization": PIXEL_FRAME_AUTHORITY_CANONICALIZATION,
    }
    zarr_path = recording_dir / "zarr" / f"{name}_analysis.zarr"
    authority_path = f"analysis/acquisition_camera_frames/{CAMERA}"
    root_attrs: dict = {"recording_id": recording_id}
    if layout == LEGACY:
        root_attrs["analysis_layout"] = "clipped_recording_shell"
    _write_zarr_group(zarr_path, root_attrs)
    _write_zarr_group(
        zarr_path / "raw_video",
        {
            "acquisition_authority_publication_status": {
                "status": "published_canonical_v1",
                "authority_path": authority_path,
            }
        },
    )
    _write_zarr_group(
        zarr_path / authority_path,
        {
            "acquisition_camera_frame": record,
            "acquisition_camera_frame_sha256": canonical_json_sha256(record),
        },
    )
    return {
        "recording_id": recording_id,
        "recording_dir": recording_dir,
        "analysis_zarr": zarr_path,
        "clip_index": clip_index,
        "frame_index": frame_index,
        "manifest": manifest,
        "record_sha256": canonical_json_sha256(record),
    }


def _patch_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, clip_frames=CLIP_FRAMES
) -> Path:
    """Patch registry/model resolution only; layout readers stay real."""

    model = tmp_path / "models" / "model.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"model")
    contract_path = tmp_path / "models" / "pose_input_contract.json"
    contract_path.write_text("{}\n", encoding="utf-8")
    detect_binding = workflow.ModelBinding(
        "detect", "detect_set", "detect_run", model, "d" * 64
    )
    subject_binding = workflow.ModelBinding(
        "subject_masks", "mask_set", "mask_run", model, "m" * 64
    )
    monkeypatch.setattr(
        workflow, "validate_registered_analysis_zarr", lambda **_kwargs: None
    )
    monkeypatch.setattr(
        workflow, "_resolve_ranked_binding", lambda **_kwargs: detect_binding
    )
    monkeypatch.setattr(
        workflow, "_resolve_subject_binding", lambda **_kwargs: subject_binding
    )
    monkeypatch.setattr(workflow, "_verify_binding", lambda _binding: None)
    monkeypatch.setattr(
        workflow,
        "_resolve_pose_schema_binding_document",
        lambda **_kwargs: {
            "schema_id": "palette.pose_model_schema_binding",
            "schema_version": 1,
            "binding_sha256": "b" * 64,
        },
    )
    runtime = PoseModelInputRuntimePlan(
        transform=resolve_model_input_transform(
            (512, 512), mode="identity", model_hw=(512, 512)
        ),
        network_shape_hw=(256, 256),
        model_stride=32,
        input_mode="numpy-list",
        profile_id="fixture_pose_runtime_v1",
        classification="training_source_geometry_exact",
        contract_path=contract_path,
        contract_sha256="a" * 64,
        contract_payload_digest="b" * 64,
    )
    contract = SimpleNamespace(
        training_source_shape_hw=(512, 512),
        document={"schema_id": "palette.pose_model_input_contract", "fixture": True},
        plan_for_native_shape=lambda _shape: runtime,
        to_json=lambda: {"path": str(contract_path), "sha256": "a" * 64},
    )
    monkeypatch.setattr(
        workflow, "load_pose_model_input_contract", lambda *_a, **_k: contract
    )
    monkeypatch.setattr(workflow, "_repo_commit", lambda _repo: "c" * 40)
    monkeypatch.setattr(
        workflow,
        "resolve_pose_model_binding",
        lambda **_kwargs: SimpleNamespace(
            set_id="pose_set",
            run_id="pose_run",
            model_path=model,
            model_sha256="p" * 64,
        ),
    )

    # The finalized refined run's row partition is detection content, not
    # layout: derive it from the frame intervals the planner resolved.
    def _rows(*, frame_intervals, **_kwargs):
        return dict(frame_intervals)

    monkeypatch.setattr(workflow, "_refined_clip_crop_row_intervals", _rows)
    return contract_path


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    (repo / "scripts" / "py").write_text("#!/bin/sh\n", encoding="utf-8")
    (repo / "configs" / "fisheye").mkdir(parents=True, exist_ok=True)
    (repo / "configs" / "fisheye" / "yolo_detect_config.yaml").write_text(
        "{}\n", encoding="utf-8"
    )
    (repo / "configs" / "fisheye" / "default.yaml").write_text(
        "{}\n", encoding="utf-8"
    )
    return repo


def write_target_manifest(tmp_path: Path, seeded: dict, *, scope: str) -> Path:
    row = {
        "target_id": "sleepyfish_cam2010093",
        "recording_id": seeded["recording_id"],
        "recording_dir": str(seeded["recording_dir"]),
        "analysis_zarr": str(seeded["analysis_zarr"]),
    }
    if scope == workflow.WORKFLOW_SCOPE_DOWNSTREAM:
        row["finalized_refined_detect_run"] = "finalized_refined_cam2010093"
    manifest = tmp_path / f"targets_{scope}.json"
    manifest.write_text(
        json.dumps({"schema": workflow.TARGET_MANIFEST_SCHEMA, "targets": [row]}),
        encoding="utf-8",
    )
    return manifest


def build_fixture_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    layout: str,
    scope: str,
    **plan_options,
) -> workflow.ClippedInferencePlan:
    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=layout)
    contract_path = _patch_models(monkeypatch, tmp_path)
    targets = workflow.load_target_manifest(
        write_target_manifest(tmp_path, seeded, scope=scope)
    )
    keypoint_profile = (
        workflow.STRICT_V2_KEYPOINT_PUBLICATION_PROFILE
        if scope == workflow.WORKFLOW_SCOPE_KEYPOINTS
        else workflow.COMPATIBILITY_KEYPOINT_SHARD_AGGREGATE_PROFILE
    )
    return workflow.build_plan(
        targets=targets,
        run_label="sleepyfish_layout_20261220",
        repo=_repo(tmp_path),
        registry_path=tmp_path / "registry.sqlite",
        run_root=tmp_path / "run",
        detection_set_id="detect_set",
        detection_run_id="detect_run",
        workflow_scope=scope,
        pose_set_id="pose_set",
        pose_run_id="pose_run",
        pose_model_input_contract_path=contract_path,
        subject_mask_set_id="mask_set",
        subject_mask_run_id="mask_run",
        cache_root=tmp_path / "cache_root",
        package_root=tmp_path / "package_root",
        keypoint_publication_profile=keypoint_profile,
        **plan_options,
    )


def normalized_plan_text(plan: workflow.ClippedInferencePlan, tmp_path: Path) -> str:
    """Return the rendered plan and LSF DAG with only volatile values replaced.

    The tmp root and the acquisition-record digest (which seals per-file
    stat fingerprints, hence inode/mtime of the fixture files) vary per run.
    """

    document = {
        "plan": plan.to_json(),
        "lsf_workflow": plan.lsf_workflow.to_json(),
    }
    text = json.dumps(document, indent=1, sort_keys=True)
    record_sha256 = workflow.load_native_archive_authority(plan.targets[0]).frame.record_sha256
    text = text.replace(str(tmp_path.resolve()), PLACEHOLDER).replace(
        record_sha256, "<RECORD_SHA256>"
    )
    # The preprocessing digest covers the run-root contract path (tmp root).
    preprocessing = plan.keypoint_preprocessing_manifest or {}
    digest = str(preprocessing.get("preprocessing_digest") or "")
    if digest:
        text = text.replace(digest, "<PREPROCESSING_DIGEST>")
    return text


def golden_path(scope: str) -> Path:
    return GOLDEN_DIR / f"legacy_{scope}_plan.json.gz"


def read_golden(scope: str) -> str:
    with gzip.open(golden_path(scope), "rt", encoding="utf-8") as handle:
        return handle.read()


GOLDEN_SCOPES = (workflow.WORKFLOW_SCOPE_DOWNSTREAM, workflow.WORKFLOW_SCOPE_KEYPOINTS)


@pytest.mark.parametrize("scope", GOLDEN_SCOPES)
def test_legacy_layout_plan_is_byte_identical_to_pre_change_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    # The downstream scope now ends with a package cleanup job by default. The
    # opt-out must reproduce the pre-change plan byte for byte.
    plan = build_fixture_plan(
        tmp_path,
        monkeypatch,
        layout=LEGACY,
        scope=scope,
        cleanup_nrs_after_success=False,
    )

    assert normalized_plan_text(plan, tmp_path) == read_golden(scope)


def _target_for(seeded: dict) -> workflow.CampaignTarget:
    return workflow.CampaignTarget(
        target_id="sleepyfish_cam2010093",
        recording_id=str(seeded["recording_id"]),
        recording_dir=Path(seeded["recording_dir"]),
        analysis_zarr=Path(seeded["analysis_zarr"]),
    )


@pytest.mark.parametrize("layout", (LEGACY, CURRENT))
def test_sealed_record_resolves_index_paths_for_both_layouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=layout)

    resolved = workflow.resolve_clipped_recording_indexes(
        _target_for(seeded), recording_dir=Path(seeded["recording_dir"])
    )

    assert resolved.basis == "sealed_collection"
    assert resolved.recording_clip_index == seeded["clip_index"]
    assert resolved.recording_frame_index == seeded["frame_index"]


def _commands(plan: workflow.ClippedInferencePlan) -> list[str]:
    return [json.dumps(job, sort_keys=True) for job in plan.lsf_workflow.to_json()["jobs"]]


@pytest.mark.parametrize("scope", GOLDEN_SCOPES)
def test_current_layout_plans_through_derived_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    plan = build_fixture_plan(tmp_path, monkeypatch, layout=CURRENT, scope=scope)
    recording = Path(plan.targets[0].recording_dir)
    derived_frame_index = recording / CURRENT_INDEX_DIR / "recording_frame_index.parquet"
    text = json.dumps(
        {"plan": plan.to_json(), "lsf": plan.lsf_workflow.to_json()}, sort_keys=True
    )

    # No rendered path points at the legacy root index location.
    assert str(recording / "recording_frame_index.parquet") not in text
    assert str(recording / "recording_clip_index.json") not in text
    (target_plan,) = plan.target_plans
    assert [clip["clip_id"] for clip in target_plan["clips"]] == [
        "clip_000000",
        "clip_000001",
        "clip_000002",
    ]
    assert [(clip["frame_start"], clip["frame_stop"]) for clip in target_plan["clips"]] == [
        (0, 5),
        (5, 9),
        (9, 15),
    ]
    for clip in target_plan["clips"]:
        assert clip["video_path"].startswith(
            str(recording / "cams/acquisition/external_recorder/clips")
        )
    if scope == workflow.WORKFLOW_SCOPE_KEYPOINTS:
        # Job-time readers receive the derived frame index explicitly.
        assert str(derived_frame_index) in text
    # Planning wrote nothing into the recording directory.
    assert not (recording / "recording_frame_index.parquet").exists()
    assert not (recording / "recording_clip_index.json").exists()


@pytest.mark.parametrize("layout", (LEGACY, CURRENT))
def test_materialized_bundle_reads_the_resolved_clip_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    plan = build_fixture_plan(
        tmp_path, monkeypatch, layout=layout, scope=workflow.WORKFLOW_SCOPE_DOWNSTREAM
    )
    before = sorted(p for p in Path(plan.targets[0].recording_dir).rglob("*"))

    workflow.materialize_plan_bundle(plan)

    detection_plan = json.loads(
        Path(plan.target_plans[0]["detection_plan_path"]).read_text(encoding="utf-8")
    )
    assert [unit["clip_id"] for unit in detection_plan["work_units"]] == [
        "clip_000000",
        "clip_000001",
        "clip_000002",
    ]
    assert sorted(p for p in Path(plan.targets[0].recording_dir).rglob("*")) == before


def test_conflicting_index_copies_refuse_and_name_both_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=CURRENT)
    recording = Path(seeded["recording_dir"])
    stray = recording / "recording_clip_index.json"
    stray.write_text(json.dumps({"rows": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="two different recording clip index") as info:
        workflow.resolve_clipped_recording_indexes(
            _target_for(seeded), recording_dir=recording
        )
    assert str(stray) in str(info.value)
    assert str(seeded["clip_index"]) in str(info.value)


def test_identical_index_copy_at_other_location_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=CURRENT)
    recording = Path(seeded["recording_dir"])
    copy = recording / "recording_frame_index.parquet"
    copy.write_bytes(Path(seeded["frame_index"]).read_bytes())

    resolved = workflow.resolve_clipped_recording_indexes(
        _target_for(seeded), recording_dir=recording
    )
    assert resolved.recording_frame_index == seeded["frame_index"]


@pytest.mark.parametrize("layout", (LEGACY, CURRENT))
def test_missing_sealed_index_refuses_and_names_known_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=layout)
    recording = Path(seeded["recording_dir"])
    Path(seeded["clip_index"]).unlink()

    with pytest.raises(ValueError, match="does not verify") as info:
        workflow.resolve_clipped_recording_indexes(
            _target_for(seeded), recording_dir=recording
        )
    message = str(info.value)
    assert str(recording / "recording_clip_index.json") in message
    assert str(recording / CURRENT_INDEX_DIR / "recording_clip_index.json") in message
    # The manifest loader refuses the same target before planning.
    with pytest.raises(ValueError, match="does not verify"):
        workflow.load_target_manifest(
            write_target_manifest(
                tmp_path, seeded, scope=workflow.WORKFLOW_SCOPE_DOWNSTREAM
            )
        )


def test_tampered_sealed_index_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=CURRENT)
    clip_index = Path(seeded["clip_index"])
    payload = json.loads(clip_index.read_text(encoding="utf-8"))
    payload["rows"][0]["frame_count"] = 99
    clip_index.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="does not verify"):
        workflow.resolve_clipped_recording_indexes(
            _target_for(seeded), recording_dir=Path(seeded["recording_dir"])
        )


def _unseal(seeded: dict) -> None:
    """Rewrite the record as a historical, non-collection acquisition record."""

    authority = Path(seeded["analysis_zarr"]) / f"analysis/acquisition_camera_frames/{CAMERA}"
    attrs = json.loads((authority / "zarr.json").read_text())["attributes"]
    record = attrs["acquisition_camera_frame"]
    record["source_video_metadata"] = {"schema_id": "palette.source_video_metadata.v1"}
    record["frame_domain"] = {"mode": "external_video_sequential_frame_index_v1"}
    _write_zarr_group(
        authority,
        {
            "acquisition_camera_frame": record,
            "acquisition_camera_frame_sha256": canonical_json_sha256(record),
        },
    )


@pytest.mark.parametrize("layout", (LEGACY, CURRENT))
def test_unsealed_record_resolves_by_single_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=layout)
    _unseal(seeded)

    resolved = workflow.resolve_clipped_recording_indexes(
        _target_for(seeded), recording_dir=Path(seeded["recording_dir"])
    )

    assert resolved.basis == "location_probe"
    assert resolved.recording_clip_index == seeded["clip_index"]
    assert resolved.recording_frame_index == seeded["frame_index"]


def test_unsealed_record_refuses_missing_and_conflicting_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=LEGACY)
    _unseal(seeded)
    recording = Path(seeded["recording_dir"])
    target = _target_for(seeded)
    derived = recording / CURRENT_INDEX_DIR
    derived.mkdir(parents=True)
    (derived / "recording_clip_index.json").write_text("{}", encoding="utf-8")
    (derived / "recording_frame_index.parquet").write_bytes(
        Path(seeded["frame_index"]).read_bytes()
    )

    with pytest.raises(ValueError, match="two different index files") as info:
        workflow.resolve_clipped_recording_indexes(target, recording_dir=recording)
    assert str(seeded["clip_index"]) in str(info.value)
    assert str(derived / "recording_clip_index.json") in str(info.value)

    (derived / "recording_clip_index.json").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        workflow.resolve_clipped_recording_indexes(target, recording_dir=recording)

    (derived / "recording_frame_index.parquet").unlink()
    Path(seeded["clip_index"]).unlink()
    Path(seeded["frame_index"]).unlink()
    with pytest.raises(FileNotFoundError, match="no recording clip/frame index") as info:
        workflow.resolve_clipped_recording_indexes(target, recording_dir=recording)
    assert str(recording / "recording_clip_index.json") in str(info.value)
    assert str(derived / "recording_clip_index.json") in str(info.value)


def test_malformed_clip_index_refuses_downstream_work_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=CURRENT)
    bad = tmp_path / "bad_clip_index.json"
    bad.write_text(json.dumps({"clips": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="no rows array"):
        workflow._clipped_layout_work_units(
            _target_for(seeded), camera_serial=CAMERA, clip_index_path=bad
        )


# --- Stage 1b: one resolution per planning process -------------------------


@pytest.mark.parametrize("layout", (LEGACY, CURRENT))
@pytest.mark.parametrize("scope", GOLDEN_SCOPES)
def test_plan_and_materialize_hash_the_indexes_once_per_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str, scope: str
) -> None:
    import fisheye.shared.clipped_video_collection as collection_module

    hashed: list[str] = []
    real_sha256 = collection_module._file_sha256
    real_seed = seed_sealed_clipped_recording

    def seed_then_count(*args, **kwargs):
        seeded = real_seed(*args, **kwargs)
        monkeypatch.setattr(
            collection_module,
            "_file_sha256",
            lambda path: (hashed.append(Path(path).name), real_sha256(path))[1],
        )
        return seeded

    monkeypatch.setitem(globals(), "seed_sealed_clipped_recording", seed_then_count)
    plan = build_fixture_plan(tmp_path, monkeypatch, layout=layout, scope=scope)
    workflow.materialize_plan_bundle(plan)

    # Before stage 1b: manifest load, build_plan and materialize each hashed
    # all three index files (9 hashes = 3 passes).  Now exactly one pass.
    assert sorted(hashed) == [
        "recording_clip_index.json",
        "recording_frame_index.parquet",
        "recording_frame_index_manifest.json",
    ]


def test_carried_resolution_must_belong_to_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=CURRENT)
    target = _target_for(seeded)
    foreign = workflow.ClippedRecordingIndexes(
        recording_clip_index=tmp_path / "elsewhere" / "recording_clip_index.json",
        recording_frame_index=tmp_path / "elsewhere" / "recording_frame_index.parquet",
        basis="sealed_collection",
    )
    with pytest.raises(ValueError, match="not inside"):
        workflow.target_recording_indexes(replace(target, indexes=foreign))


# --- Stage 1b: validator frame universe -------------------------------------


def _validator_target(seeded: dict) -> dict:
    return {
        "target_id": "sleepyfish_cam2010093",
        "recording_id": seeded["recording_id"],
        "recording_dir": str(seeded["recording_dir"]),
        "analysis_zarr": str(seeded["analysis_zarr"]),
    }


def test_validator_frame_count_keeps_the_legacy_root_attr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.cluster import clipped_inference_validate as validate

    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=LEGACY)
    n_frames = sum(CLIP_FRAMES)

    assert (
        validate._recording_frame_count(
            {"recording_frame_index_row_count": n_frames}, _validator_target(seeded)
        )
        == n_frames
    )
    with pytest.raises(RuntimeError, match="disagree"):
        validate._recording_frame_count(
            {"recording_frame_index_row_count": n_frames + 1},
            _validator_target(seeded),
        )


@pytest.mark.parametrize("layout", (LEGACY, CURRENT))
def test_validator_frame_count_uses_sealed_authority_without_root_attr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    from fisheye.cluster import clipped_inference_validate as validate

    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=layout)

    assert validate._recording_frame_count({}, _validator_target(seeded)) == sum(
        CLIP_FRAMES
    )


def test_validator_frame_count_refuses_unverifiable_index_without_root_attr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.cluster import clipped_inference_validate as validate

    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=CURRENT)
    Path(seeded["frame_index"]).write_bytes(b"not parquet")

    with pytest.raises(ValueError, match="does not verify"):
        validate._recording_frame_count({}, _validator_target(seeded))


# --- Stage 1b: native detection campaign ------------------------------------

CAMPAIGN_GOLDEN = GOLDEN_DIR / "legacy_native_detection_campaign_plan.json.gz"


def build_campaign_plan(
    campaign_module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, layout: str
):
    seeded = seed_sealed_clipped_recording(tmp_path, monkeypatch, layout=layout)
    model = tmp_path / "models" / "campaign.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"weights")
    monkeypatch.setattr(campaign_module, "_repo_commit", lambda _repo: "4" * 40)
    monkeypatch.setattr(
        campaign_module, "validate_registered_analysis_zarr", lambda **_k: None
    )
    monkeypatch.setattr(
        campaign_module,
        "resolve_detection_model_binding",
        lambda **_k: workflow.ModelBinding(
            "detect", "detect_set", "detect_run", model, "3" * 64
        ),
    )
    targets = workflow.load_target_manifest(
        write_target_manifest(tmp_path, seeded, scope="detection")
    )
    return campaign_module.build_plan(
        targets=targets,
        run_label="layout_canary",
        repo=_repo(tmp_path),
        registry_path=tmp_path / "registry.sqlite",
        run_root=tmp_path / "campaign_run",
        detection_set_id="detect_set",
        detection_run_id="detect_run",
        detect_array_concurrency=1,
    )


def normalized_campaign_text(plan, tmp_path: Path) -> str:
    text = json.dumps(plan.to_json(), indent=1, sort_keys=True)
    record_sha256 = workflow.load_native_archive_authority(
        plan.targets[0]
    ).frame.record_sha256
    return text.replace(str(tmp_path.resolve()), PLACEHOLDER).replace(
        record_sha256, "<RECORD_SHA256>"
    )


def test_legacy_native_detection_campaign_plan_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.cluster import native_detection_campaign as campaign

    plan = build_campaign_plan(campaign, tmp_path, monkeypatch, layout=LEGACY)

    with gzip.open(CAMPAIGN_GOLDEN, "rt", encoding="utf-8") as handle:
        assert normalized_campaign_text(plan, tmp_path) == handle.read()


def test_current_layout_native_detection_campaign_uses_derived_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.cluster import native_detection_campaign as campaign

    plan = build_campaign_plan(campaign, tmp_path, monkeypatch, layout=CURRENT)
    recording = Path(plan.targets[0].recording_dir)
    text = json.dumps(plan.to_json(), sort_keys=True)

    assert str(recording / CURRENT_INDEX_DIR / "recording_frame_index.parquet") in text
    assert str(recording / "recording_frame_index.parquet") not in text
    assert [unit["clip_id"] for unit in plan.detection_plans[0]["work_units"]] == [
        "clip_000000",
        "clip_000001",
        "clip_000002",
    ]
    assert plan.detection_plans[0]["recording_clip_index"] == str(
        recording / CURRENT_INDEX_DIR / "recording_clip_index.json"
    )
