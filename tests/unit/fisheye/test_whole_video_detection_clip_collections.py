"""Registry clip-collection (unified v2) targets in the whole-video planner.

Fixtures build a real sealed acquisition record: the clipped collection
metadata comes from the intake producer (ffprobe patched), and the planner's
authority path parses and live-verifies it unpatched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fisheye.cluster import native_detection_authority as authority_module
from fisheye.cluster.clipped_detection import DetectionModelSpec
from fisheye.cluster.recording_layout import FrameMappingMode, RecordingLayout
from fisheye.cluster.whole_video_detection import (
    AUTHORITATIVE_FULL_FRAME_ROLE,
    CLIP_COLLECTION_SOURCE_PROFILE,
    build_plan,
    materialize_plan_bundle,
)
from fisheye.registry.db import Registry
from fisheye.shared.clipped_video_collection import (
    ClippedVideoCollectionEvidenceError,
    build_clipped_video_collection_metadata,
)
from fisheye.shared.pixel_frame_authority import (
    ACQUISITION_CAMERA_FRAME_SCHEMA_ID,
    ACQUISITION_CAMERA_FRAME_SCHEMA_VERSION,
    PIXEL_FRAME_AUTHORITY_CANONICALIZATION,
    parse_source_video_metadata,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

INDEX_DIR = "derived/recording_frame_index"
WIDTH = 64
HEIGHT = 48


def _write_zarr_group(path: Path, attributes: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "zarr.json").write_text(
        json.dumps(
            {"zarr_format": 3, "node_type": "group", "attributes": attributes}
        ),
        encoding="utf-8",
    )


def _seed_unified_recording(
    registry: Registry,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str,
    camera_id: str,
    clip_frame_counts: tuple[int, ...],
) -> dict[str, Path | str]:
    """Create one sealed unified recording and its registry clip stream."""

    recording_id = f"source_recording_{name}"
    recording_dir = (root / f"{name}_Cam{camera_id}").resolve()
    index_dir = recording_dir / INDEX_DIR
    index_dir.mkdir(parents=True)
    width = 4 if len(clip_frame_counts) == 1 else 6
    clips: list[dict] = []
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
    for clip_index, count in enumerate(clip_frame_counts):
        clip_id = f"clip_{clip_index:0{width}d}"
        video = (
            recording_dir
            / "cams/acquisition/external_recorder/clips"
            / clip_id
            / f"Cam{camera_id}_external.mp4"
        )
        video.parent.mkdir(parents=True)
        video.write_bytes(f"video {clip_id}".encode())
        probes[video.resolve()] = {
            "width": WIDTH,
            "height": HEIGHT,
            "total_frames": count,
            "fps": 100.0,
            "codec": "hevc",
            "pix_fmt": "yuvj420p",
            "video_color_range": "pc",
            "video_color_space": None,
            "video_color_transfer": None,
            "video_color_primaries": None,
        }
        clips.append(
            {
                "camera_serial": camera_id,
                "clip_id": clip_id,
                "clip_index": clip_index,
                "frame_count": count,
                "recording_id": recording_id,
                "video_path": str(video),
            }
        )
        for local in range(count):
            frames["camera_serial"].append(camera_id)
            frames["clip_id"].append(clip_id)
            frames["clip_index"].append(clip_index)
            frames["clip_local_frame_index"].append(local)
            frames["parent_frame_index"].append(start + local)
            frames["video_path"].append(str(video))
        start += count
    n_frames = start
    table = pa.table(
        {
            **{key: value for key, value in frames.items() if key != "clip_index"},
            "clip_index": pa.array(frames["clip_index"], type=pa.int32()),
        }
    )
    pq.write_table(table, index_dir / "recording_frame_index.parquet")
    clip_index_payload = {
        "recording_id": recording_id,
        "mode": "rolling_clips",
        "clips": clips,
        "rows": clips,
    }
    (index_dir / "recording_clip_index.json").write_text(
        json.dumps(clip_index_payload, indent=2), encoding="utf-8"
    )
    (index_dir / "recording_frame_index_manifest.json").write_text(
        json.dumps(
            {"status": "ok", "camera_serials": [camera_id], "row_count": n_frames}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "fisheye.shared.import_video_metadata.probe_ffprobe_video_metadata",
        lambda path: dict(probes[Path(path).resolve()]),
    )
    metadata = build_clipped_video_collection_metadata(
        recording_dir,
        clip_index_path=f"{INDEX_DIR}/recording_clip_index.json",
        frame_index_path=f"{INDEX_DIR}/recording_frame_index.parquet",
        frame_manifest_path=f"{INDEX_DIR}/recording_frame_index_manifest.json",
    )
    collection = metadata["collection"]
    record = {
        "schema_id": ACQUISITION_CAMERA_FRAME_SCHEMA_ID,
        "schema_version": ACQUISITION_CAMERA_FRAME_SCHEMA_VERSION,
        "recording_id": recording_id,
        "camera_id": camera_id,
        "source_video_metadata": metadata,
        "source_video_metadata_sha256": canonical_json_sha256(
            parse_source_video_metadata(metadata)
        ),
        "width_px": WIDTH,
        "height_px": HEIGHT,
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
                f"/analysis/acquisition_camera_frames/{camera_id}"
                "@acquisition_import_ownership"
            ),
            "record_sha256": "b" * 64,
        },
        "canonicalization": PIXEL_FRAME_AUTHORITY_CANONICALIZATION,
    }
    zarr_path = recording_dir / "zarr" / f"{recording_dir.name}_analysis.zarr"
    authority_path = f"analysis/acquisition_camera_frames/{camera_id}"
    _write_zarr_group(zarr_path, {"recording_id": recording_id})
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

    dataset_id = f"dataset_{name}_{camera_id}"
    registry.upsert_dataset(
        dataset_id,
        session_uuid=f"session_{name}",
        zarr_path=zarr_path,
        recording_id=recording_id,
        zarr_use="analysis",
        zarr_origin="recording_analysis",
    )
    registry.upsert_recording(
        recording_id=recording_id,
        session_uuid=f"session_{name}",
        recording_name=recording_dir.name,
        recording_path=str(recording_dir),
        recording_type="behavior",
        camera_id=camera_id,
    )
    contract = {
        "camera_id": camera_id,
        "frame_clock": "recording_frame_id",
        "frame_count": n_frames,
        "member_count": len(clip_frame_counts),
        "output_kind": "full",
        "recording_clip_index": f"{INDEX_DIR}/recording_clip_index.json",
        "source_profile": CLIP_COLLECTION_SOURCE_PROFILE,
    }
    registry.conn.execute(
        """
        INSERT INTO acquisition_video_streams (
            dataset_id, stream_key, recording_id, zarr_use, output_kind,
            camera_id, frame_clock, frame_count, availability_status,
            inventory_status, contract_json, files_json, updated_utc
        ) VALUES (?, 'full', ?, 'analysis', 'full', ?, 'recording_frame_id', ?,
                  'ok', 'ok', ?, ?, '2026-11-30T00:00:00Z')
        """,
        (
            dataset_id,
            recording_id,
            camera_id,
            n_frames,
            json.dumps(contract, sort_keys=True),
            json.dumps(
                {
                    "recording_clip_index": {
                        "exists": True,
                        "path": f"{INDEX_DIR}/recording_clip_index.json",
                    }
                }
            ),
        ),
    )
    registry.conn.commit()
    return {
        "recording_id": recording_id,
        "recording_dir": recording_dir,
        "zarr_path": zarr_path,
        "frame_index": index_dir / "recording_frame_index.parquet",
        "clip_index": index_dir / "recording_clip_index.json",
    }


@pytest.fixture
def planner_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "py").write_text("#!/bin/sh\n", encoding="utf-8")
    model_path = tmp_path / "models" / "detect.pt"
    model_path.parent.mkdir()
    model_path.write_bytes(b"model")
    model = DetectionModelSpec(
        set_id="detect_set",
        run_id="detect_model_run",
        path=model_path,
        sha256="d" * 64,
    )
    monkeypatch.setattr(
        "fisheye.cluster.whole_video_detection.resolve_detection_model_for_targets",
        lambda *_args, **_kwargs: model,
    )
    monkeypatch.setattr(
        "fisheye.cluster.whole_video_detection._repo_commit",
        lambda _repo: "e" * 40,
    )
    registry_path = tmp_path / "registry.sqlite"
    Registry(registry_path).close()
    return {"repo": repo, "model": model, "registry_path": registry_path}


def _seed(
    planner_env: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **kwargs,
) -> dict[str, Path | str]:
    registry = Registry(planner_env["registry_path"])
    try:
        return _seed_unified_recording(
            registry, tmp_path / "recordings", monkeypatch, **kwargs
        )
    finally:
        registry.close()


def _plan(planner_env: dict, tmp_path: Path, recording_ids, **kwargs):
    model = planner_env["model"]
    return build_plan(
        registry_path=planner_env["registry_path"],
        repo=planner_env["repo"],
        run_root=tmp_path / "run",
        run_label="unified_canary",
        detection_set_id=model.set_id,
        detection_run_id=model.run_id,
        recording_ids=tuple(recording_ids),
        max_concurrent=4,
        **kwargs,
    )


def _arg(command, flag: str) -> str:
    return command[list(command).index(flag) + 1]


def test_one_clip_unified_recording_plans_through_indexed_clip_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planner_env: dict,
) -> None:
    seeded = _seed(
        planner_env,
        tmp_path,
        monkeypatch,
        name="a1",
        camera_id="2010093",
        clip_frame_counts=(12,),
    )
    plan = _plan(planner_env, tmp_path, [seeded["recording_id"]])

    (item,) = plan.targets
    assert item.target.layout is RecordingLayout.CLIPPED_COLLECTION
    assert item.stream_role is None
    (unit,) = item.target.work_units
    assert unit.source_partition_id == "clip_0000"
    assert unit.frame_count == 12
    assert unit.frame_mapping.mode is FrameMappingMode.RECORDING_FRAME_INDEX
    assert unit.frame_mapping.recording_frame_index == seeded["frame_index"]

    array_job = plan.lsf_workflow.jobs[0]
    (task,) = array_job.execution_group.tasks
    command = task.command
    assert "fisheye.utils.run_clipped_detection_work_unit" in command
    assert _arg(command, "--frame-mapping-mode") == "recording_frame_index"
    assert _arg(command, "--recording-frame-index") == str(seeded["frame_index"])
    assert _arg(command, "--clip-id") == "clip_0000"
    assert _arg(command, "--target-group-path") == (
        "clips/clip_0000/cameras/2010093/detection_artifact_runs/"
        "detect_artifact_unified_canary"
    )
    publish = plan.lsf_workflow.jobs[1]
    rendered = " ".join(publish.command)
    assert "fisheye.utils.assemble_clipped_native_detection" in rendered
    assert "--frame-mapping-mode recording_frame_index" in rendered
    assert f"--recording-frame-index {seeded['frame_index']}" in rendered
    assert "--n-frames 12" in rendered
    assert rendered.count("--work-unit-report") == 1
    assert str(seeded["recording_dir"] / "recording_frame_index.parquet") not in rendered

    payload = materialize_plan_bundle(plan)
    target_json = payload["targets"][0]
    assert target_json["layout"] == "clipped_collection"
    assert target_json["stream_source_profile"] == CLIP_COLLECTION_SOURCE_PROFILE
    assert target_json["clip_collection"]["n_frames"] == 12
    assert target_json["clip_collection"]["members"][0]["frame_stop"] == 12

    registry = Registry(planner_env["registry_path"])
    try:
        row = registry.conn.execute(
            "SELECT role, video_path, source FROM acquisition_video_streams "
            "WHERE recording_id = ?",
            (seeded["recording_id"],),
        ).fetchone()
    finally:
        registry.close()
    assert tuple(row) == (None, None, None)


def test_multi_clip_unified_recording_plans_one_task_per_clip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planner_env: dict,
) -> None:
    seeded = _seed(
        planner_env,
        tmp_path,
        monkeypatch,
        name="b4",
        camera_id="2010094",
        clip_frame_counts=(5, 7, 3),
    )
    plan = _plan(planner_env, tmp_path, [seeded["recording_id"]])

    (item,) = plan.targets
    assert [unit.frame_count for unit in item.target.work_units] == [5, 7, 3]
    members = item.clip_collection.members
    assert [(m.frame_start, m.frame_stop) for m in members] == [
        (0, 5),
        (5, 12),
        (12, 15),
    ]
    tasks = plan.lsf_workflow.jobs[0].execution_group.tasks
    assert len(tasks) == 3
    assert [_arg(task.command, "--clip-id") for task in tasks] == [
        "clip_000000",
        "clip_000001",
        "clip_000002",
    ]
    assert len({_arg(task.command, "--target-group-path") for task in tasks}) == 3
    publish = " ".join(plan.lsf_workflow.jobs[1].command)
    assert publish.count("--work-unit-report") == 3
    assert "--n-frames 15" in publish
    assert plan.max_concurrent == 3
    assert plan.lsf_workflow.jobs[0].execution_group.max_concurrent == 3


def test_mixed_cohort_keeps_legacy_identity_and_adds_indexed_clips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planner_env: dict,
) -> None:
    from tests.unit.fisheye.test_whole_video_detection import _seed_recording

    seeded = _seed(
        planner_env,
        tmp_path,
        monkeypatch,
        name="c1",
        camera_id="2010095",
        clip_frame_counts=(9,),
    )
    registry = Registry(planner_env["registry_path"])
    try:
        _seed_recording(
            registry,
            tmp_path / "recordings",
            recording_id="2026-08-10T19-38-32Z_arena_1_goodbatbadbat",
            camera_id="2010093",
        )
    finally:
        registry.close()
    real = authority_module.load_native_archive_authority

    def authority(target):
        if target.layout is RecordingLayout.CLIPPED_COLLECTION:
            return real(target)
        pointer = authority_module.NativeDetectionAuthoritySpec(
            record_ref="/analysis/acquisition_camera_frames/2010093@record",
            record_sha256="a" * 64,
        )
        return authority_module.NativeArchiveAuthority(
            recording_identity=target.recording_id,
            camera_serial="2010093",
            n_frames=12,
            source_width=640,
            source_height=480,
            frame=pointer,
            pixel=pointer,
        )

    monkeypatch.setattr(
        "fisheye.cluster.whole_video_detection.load_native_archive_authority",
        authority,
    )
    plan = _plan(
        planner_env,
        tmp_path,
        [seeded["recording_id"], "2026-08-10T19-38-32Z_arena_1_goodbatbadbat"],
    )
    modes = {
        item.target.recording_id: item.target.layout for item in plan.targets
    }
    assert modes == {
        "2026-08-10T19-38-32Z_arena_1_goodbatbadbat": RecordingLayout.WHOLE_VIDEO,
        seeded["recording_id"]: RecordingLayout.CLIPPED_COLLECTION,
    }
    tasks = plan.lsf_workflow.jobs[0].execution_group.tasks
    assert sorted(_arg(task.command, "--frame-mapping-mode") for task in tasks) == [
        "identity",
        "recording_frame_index",
    ]
    legacy = next(
        task for task in tasks if _arg(task.command, "--frame-mapping-mode") == "identity"
    )
    assert "--recording-frame-index" not in legacy.command
    assert plan.targets[0].stream_role == AUTHORITATIVE_FULL_FRAME_ROLE


def _rewrite_clip_index(path: Path, mutate) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for clip in payload["clips"]:
        mutate(clip)
    payload["rows"] = payload["clips"]
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_refuses_clip_frame_counts_that_do_not_sum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planner_env: dict,
) -> None:
    seeded = _seed(
        planner_env,
        tmp_path,
        monkeypatch,
        name="d2",
        camera_id="2010093",
        clip_frame_counts=(4, 6),
    )
    _rewrite_clip_index(
        seeded["clip_index"],
        lambda clip: clip.update(frame_count=clip["frame_count"] + 1),
    )
    with pytest.raises(ValueError, match="sum to 12; the registry stream declares 10"):
        _plan(planner_env, tmp_path, [seeded["recording_id"]])


def test_refuses_missing_clip_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planner_env: dict,
) -> None:
    seeded = _seed(
        planner_env,
        tmp_path,
        monkeypatch,
        name="e2",
        camera_id="2010093",
        clip_frame_counts=(4, 6),
    )
    clip_index = json.loads(seeded["clip_index"].read_text(encoding="utf-8"))
    Path(clip_index["clips"][1]["video_path"]).unlink()
    with pytest.raises(FileNotFoundError, match="Clip video 'clip_000001'.*not live"):
        _plan(planner_env, tmp_path, [seeded["recording_id"]])


def test_refuses_clip_index_for_another_camera(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planner_env: dict,
) -> None:
    seeded = _seed(
        planner_env,
        tmp_path,
        monkeypatch,
        name="f1",
        camera_id="2010093",
        clip_frame_counts=(8,),
    )
    _rewrite_clip_index(
        seeded["clip_index"], lambda clip: clip.update(camera_serial="2010096")
    )
    with pytest.raises(
        ValueError, match=r"lists camera\(s\) \['2010096'\]; the registry stream is camera '2010093'"
    ):
        _plan(planner_env, tmp_path, [seeded["recording_id"]])


def test_refuses_stream_without_role_video_or_clip_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planner_env: dict,
) -> None:
    seeded = _seed(
        planner_env,
        tmp_path,
        monkeypatch,
        name="g1",
        camera_id="2010093",
        clip_frame_counts=(8,),
    )
    registry = Registry(planner_env["registry_path"])
    try:
        registry.conn.execute(
            "UPDATE acquisition_video_streams SET contract_json = NULL, "
            "files_json = NULL WHERE recording_id = ?",
            (seeded["recording_id"],),
        )
        registry.conn.commit()
    finally:
        registry.close()
    with pytest.raises(
        ValueError,
        match=(
            "requires exactly one available 'ingest_authoritative_full_frame' stream "
            "with a video, or one 'rolling_clip_collection_v1' clip-collection full "
            "stream; found 0 and 0"
        ),
    ):
        _plan(planner_env, tmp_path, [seeded["recording_id"]])


def test_refuses_frame_index_that_differs_from_sealed_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planner_env: dict,
) -> None:
    seeded = _seed(
        planner_env,
        tmp_path,
        monkeypatch,
        name="h2",
        camera_id="2010093",
        clip_frame_counts=(4, 6),
    )
    table = pq.read_table(seeded["frame_index"])
    pq.write_table(table.slice(0, table.num_rows), seeded["frame_index"], compression="gzip")
    with pytest.raises(ClippedVideoCollectionEvidenceError, match="recording_frame_index"):
        _plan(planner_env, tmp_path, [seeded["recording_id"]])
