"""The unified ``recording_overview`` view: camera, context and encoder columns."""

from __future__ import annotations

from pathlib import Path

from fisheye.registry.db import Registry
from fisheye.registry.migrations import ADDITIVE_MIGRATIONS, MIGRATION_METHODS
from fisheye.registry.recording_overview_view import (
    RECORDING_OVERVIEW_V1_SQL,
    STREAM_ENCODER_COLUMNS,
)
from fisheye.utils.check_training_registry import _load_recording_overview_rows

from tests.unit.fisheye.registry_test_fixtures import registry_from_empty_template

MIGRATION = next(entry for entry in MIGRATION_METHODS if entry[1] == "recording_overview_unified_acquisition")
V1_COLUMNS = (
    "recording_id", "session_uuid", "recording_name", "recording_path", "started_utc",
    "recording_type", "recording_subtype", "behavior_mode", "artifact_schema_id",
    "experiment_context_status", "experiment_context_source", "experiment_context_status_detail",
    "stimulus_runs_available", "dish_design", "rig_id", "arena_id", "camera_id", "protocol_name",
    "dataset_count", "training_dataset_count", "analysis_dataset_count", "inference_dataset_count",
    "export_dataset_count", "active_dataset_count", "missing_dataset_count", "last_seen_utc",
)

LEGACY_ACQUISITION = {
    "fps": 60.0, "video_codec": "hevc", "video_pix_fmt": "gray", "exposure": 2000.0,
    "exposure_unit": "us", "gain": 1.5, "frame_rate": 60.0, "pixel_format": "Mono8",
    "binning": "1", "adc": "8", "camera_model": "acA2440", "camera_serial": "2010093",
    "encoder_name": "nvenc", "encoder_codec": "hevc", "encoder_preset": "p1",
    "encoder_tuning": "ll", "encoder_rc": "vbr", "encoder_target_bps": 45000000,
    "encoder_res_width": 4512, "encoder_res_height": 4512, "encoder_fps": 60.0,
}


def _recording(registry: Registry, recording_id: str, **fields) -> None:
    registry.upsert_recording(
        recording_id=recording_id, session_uuid=f"session-{recording_id}",
        recording_name=recording_id, recording_type="behavior", **fields,
    )


def _dataset(
    registry: Registry, dataset_id: str, recording_id: str, *, zarr_use: str = "analysis",
    last_seen: str = "2026-11-01T00:00:00Z", status: str = "active",
    acquisition: dict | None = None, context: dict | None = None,
) -> None:
    registry.upsert_dataset(
        dataset_id, session_uuid=f"session-{recording_id}",
        zarr_path=Path(f"/x/{dataset_id}.zarr"), recording_id=recording_id,
        artifact_kind="source_recording" if zarr_use == "analysis" else "derived_training_merge",
        zarr_use=zarr_use,
    )
    registry.conn.execute(
        "UPDATE datasets SET last_seen_utc = ?, status = ? WHERE dataset_id = ?;",
        (last_seen, status, dataset_id),
    )
    registry.upsert_provenance(
        dataset_id, provenance={}, context=context or {}, protocol_name=None,
        protocol_hash=None, acquisition=acquisition or {},
    )


def _encoder(stream_key: str, output_kind: str, **fields) -> dict:
    row = {
        "stream_key": stream_key, "output_kind": output_kind, "camera_id": "2010093",
        "summary_status": "read", "summary_sha256": "0" * 64, "updated_utc": "t",
        "encoder_codec": "hevc",
    }
    row.update(fields)
    if row["summary_status"] != "read":
        row["summary_sha256"] = None
    return row


def _cqp_crop(qp: int, stream_key: str = "crop") -> dict:
    return _encoder(
        stream_key, "crop", tuning="hq", rate_control_strategy="cqp", const_qp=qp, gop_length=1,
        encoder_profile_name="external_crop_hevc_cqp_gop1",
        crop_compression_status="admitted", crop_compression_rule="palette.orange_crop_cqp_gop1.v1",
        crop_compression_qp=qp, crop_compression_lossless=0,
    )


FULL_VBR = _encoder(
    "full", "full", encoder_name="nvenc", tuning="ll", preset="p1", rate_control_strategy="vbr",
    quality_value=20, target_bps=45000000, max_bps=60000000, gop_length=25,
    source_format="mono8", output_width=4512, output_height=4512,
)


def _rows(registry: Registry) -> dict:
    rows = registry.conn.execute("SELECT * FROM recording_overview;").fetchall()
    ids = [row["recording_id"] for row in rows]
    assert len(ids) == len(set(ids)), ids
    return {row["recording_id"]: dict(row) for row in rows}


def _seed(registry: Registry) -> None:
    # Legacy: camera and MP4-tag encoder fields in provenance, no encoder rows.
    _recording(registry, "legacy", rig_id="pancake0", arena_id="arena_1", camera_id="2010093")
    _dataset(registry, "legacy-a", "legacy", acquisition=LEGACY_ACQUISITION)
    # v2: context in recordings, QP29 crop and VBR full in the encoder table, plus
    # an older analysis dataset and a training export of the same recording.
    _recording(
        registry, "v2", rig_id="omnifin0", arena_id="arena_2", camera_id="2010094",
        canvas_name="shadow", protocol_name="dot_contrast", dish_design="disc_35mm",
        recording_intent="stimulus_experiment", data_origin="acquired",
    )
    _dataset(registry, "v2-old", "v2", last_seen="2026-10-01T00:00:00Z")
    _dataset(registry, "v2-a", "v2", acquisition={"fps": 60.0, "video_codec": "hevc"})
    _dataset(registry, "v2-train", "v2", zarr_use="training", last_seen="2026-12-01T00:00:00Z")
    registry.replace_acquisition_video_stream_encoders("v2-a", [FULL_VBR, _cqp_crop(29)])
    registry.replace_acquisition_video_stream_encoders("v2-old", [_cqp_crop(18)])
    registry.replace_acquisition_video_stream_encoders("v2-train", [_cqp_crop(5)])
    # v2 lossless crop.
    _recording(registry, "v2-lossless", camera_id="2010095")
    _dataset(registry, "v2l-a", "v2-lossless")
    registry.replace_acquisition_video_stream_encoders(
        "v2l-a",
        [_encoder("crop", "crop", tuning="lossless", crop_compression_status="admitted",
                  crop_compression_rule="palette.orange_crop_lossless.v1",
                  crop_compression_qp=0, crop_compression_lossless=1)],
    )
    # A recording with no datasets, and one whose only analysis dataset is missing.
    _recording(registry, "empty")
    _recording(registry, "gone")
    _dataset(registry, "gone-a", "gone", status="missing")
    registry.conn.commit()


def test_migration_is_registered_and_additive() -> None:
    assert MIGRATION[2].endswith("_recording_overview_unified_acquisition")
    assert MIGRATION[0] in ADDITIVE_MIGRATIONS


def test_legacy_and_v2_recordings_share_the_columns(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        _seed(registry)
        rows = _rows(registry)
    finally:
        registry.close()

    assert sorted(rows) == ["empty", "gone", "legacy", "v2", "v2-lossless"]
    legacy = rows["legacy"]
    assert legacy["acquisition_dataset_id"] == "legacy-a"
    assert (legacy["rig_id"], legacy["arena_id"], legacy["camera_id"]) == ("pancake0", "arena_1", "2010093")
    for name in ("fps", "exposure", "exposure_unit", "gain", "frame_rate", "pixel_format",
                 "binning", "adc", "camera_model", "camera_serial"):
        assert legacy[name] == LEGACY_ACQUISITION[name], name
    assert legacy["provenance_encoder_rc"] == "vbr"
    assert legacy["provenance_encoder_target_bps"] == 45000000
    assert (legacy["full_encoder_rows"], legacy["crop_encoder_rows"]) == (0, 0)
    assert legacy["full_encoder_codec"] is None and legacy["crop_compression_qp"] is None

    v2 = rows["v2"]
    assert v2["acquisition_dataset_id"] == "v2-a"
    assert v2["acquisition_dataset_candidates"] == 2
    assert v2["dataset_count"] == 3
    assert (v2["rig_id"], v2["canvas_name"], v2["protocol_name"], v2["dish_design"]) == (
        "omnifin0", "shadow", "dot_contrast", "disc_35mm",
    )
    assert (v2["recording_intent"], v2["data_origin"]) == ("stimulus_experiment", "acquired")
    assert v2["provenance_encoder_codec"] is None
    assert (v2["full_encoder_rows"], v2["full_encoder_summaries_read"], v2["full_encoder_conflict"]) == (1, 1, 0)
    assert (v2["full_rate_control_strategy"], v2["full_const_qp"], v2["full_target_bps"]) == ("vbr", None, 45000000)
    assert (v2["full_output_width"], v2["full_gop_length"]) == (4512, 25)
    assert v2["crop_compression_rule"] == "palette.orange_crop_cqp_gop1.v1"
    assert (v2["crop_compression_qp"], v2["crop_compression_lossless"], v2["crop_const_qp"]) == (29, 0, 29)

    lossless = rows["v2-lossless"]
    assert (lossless["crop_compression_qp"], lossless["crop_compression_lossless"]) == (0, 1)
    assert lossless["full_encoder_rows"] == 0 and lossless["full_encoder_codec"] is None


def test_recordings_without_encoder_rows_or_datasets_are_null(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        _seed(registry)
        rows = _rows(registry)
    finally:
        registry.close()

    for recording_id in ("empty", "gone"):
        row = rows[recording_id]
        assert row["acquisition_dataset_id"] is None
        assert (row["full_encoder_rows"], row["crop_encoder_rows"]) == (0, 0)
        assert row["full_encoder_conflict"] is None and row["crop_compression_status"] is None
        assert row["fps"] is None and row["camera_serial"] is None
    assert rows["gone"]["missing_dataset_count"] == 1


def test_unread_summary_and_disagreeing_streams_are_explicit(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        _recording(registry, "multi")
        _dataset(registry, "multi-a", "multi")
        registry.replace_acquisition_video_stream_encoders(
            "multi-a",
            [_encoder("full", "full", summary_status="missing", encoder_codec=None),
             _cqp_crop(29, "crop_a"), _cqp_crop(18, "crop_b")],
        )
        row = _rows(registry)["multi"]
    finally:
        registry.close()

    assert (row["full_encoder_rows"], row["full_encoder_summaries_read"]) == (1, 0)
    assert row["full_encoder_conflict"] == 0 and row["full_encoder_codec"] is None
    assert (row["crop_encoder_rows"], row["crop_encoder_conflict"]) == (2, 1)
    assert row["crop_compression_qp"] is None
    assert row["crop_compression_rule"] == "palette.orange_crop_cqp_gop1.v1"


def test_recording_context_falls_back_to_the_provenance_snapshot(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        # Registered before its recording row: provenance holds the context snapshot.
        registry.upsert_dataset(
            "early-a", session_uuid="s", zarr_path=Path("/x/early.zarr"), recording_id="early",
            artifact_kind="source_recording", zarr_use="analysis",
        )
        registry.upsert_provenance(
            "early-a", provenance={}, protocol_name="proto", protocol_hash=None,
            context={"rig_id": "rig_p", "arena_id": "arena_p", "camera_id": "cam_p", "canvas_name": "canvas_p"},
        )
        _recording(registry, "early", rig_id="rig_r")
        row = _rows(registry)["early"]
    finally:
        registry.close()

    assert row["rig_id"] == "rig_r"
    assert (row["arena_id"], row["camera_id"], row["canvas_name"], row["protocol_name"]) == (
        "arena_p", "cam_p", "canvas_p", "proto",
    )


def test_original_columns_match_the_previous_definition(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        _seed(registry)
        registry.conn.execute(
            RECORDING_OVERVIEW_V1_SQL.replace("CREATE VIEW recording_overview", "CREATE TEMP VIEW v1_overview")
        )
        columns = ", ".join(V1_COLUMNS)
        old = registry.conn.execute(f"SELECT {columns} FROM v1_overview ORDER BY recording_id;").fetchall()
        new = registry.conn.execute(f"SELECT {columns} FROM recording_overview ORDER BY recording_id;").fetchall()
        names = [row[1] for row in registry.conn.execute("PRAGMA table_info(recording_overview);")]
    finally:
        registry.close()

    assert [tuple(row) for row in new] == [tuple(row) for row in old]
    assert tuple(names[: len(V1_COLUMNS)]) == V1_COLUMNS
    assert {f"full_{name}" for name in STREAM_ENCODER_COLUMNS} <= set(names)
    assert {f"crop_{name}" for name in STREAM_ENCODER_COLUMNS} <= set(names)


def test_migration_applies_on_a_previous_schema_registry(tmp_path: Path) -> None:
    path = tmp_path / "registry.sqlite"
    registry = registry_from_empty_template(path)
    try:
        _seed(registry)
        previous = MIGRATION[0] - 1
        registry.conn.execute("DROP VIEW recording_overview;")
        registry.conn.execute(RECORDING_OVERVIEW_V1_SQL)
        registry.conn.execute("DELETE FROM schema_version WHERE version > ?;", (previous,))
        registry.conn.commit()
    finally:
        registry.close()

    registry = Registry(path)
    try:
        version, additive = registry.conn.execute(
            "SELECT version, additive FROM schema_version WHERE version = ?;", (MIGRATION[0],)
        ).fetchone()
        rows = _rows(registry)
        consumer = _load_recording_overview_rows(registry, set_filter=None)
    finally:
        registry.close()

    assert (version, additive) == (MIGRATION[0], 1)
    assert rows["v2"]["crop_compression_qp"] == 29
    assert sorted(row.recording_id for row in consumer) == sorted(rows)
    assert {row.recording_id: row.dataset_count for row in consumer}["v2"] == 3
