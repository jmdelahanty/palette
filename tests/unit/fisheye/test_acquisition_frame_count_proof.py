"""The declared frame-count proof: the builder's record and every refusal of its reader.

The record sits beside a single-video recording's frame domain record. These
tests build the node the way an import does (the real frame-domain stamper on
a small analysis Zarr) and a real frame table file. Nothing here starts a job
or opens a registry.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import zarr

import fisheye.shared.acquisition_frame_count_proof as proof_module
from fisheye.shared.acquisition_frame_count_proof import (
    ACQUISITION_FRAME_COUNT_PROOF_ATTR,
    ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID,
    ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION,
    CONTAINER_FRAME_COUNT_FFPROBE_STREAM_NB_FRAMES,
    CONTAINER_FRAME_COUNT_METHODS,
    PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS,
    SUPPORTED_DECLARED_FRAME_COUNT_PROOFS,
    AcquisitionFrameCountProofError,
    acquisition_frame_count_proof_record,
    require_declared_frame_count_proof,
)
from fisheye.shared.coordinate_record import (
    bind_persisted_coordinate_record,
    stamp_and_bind_persisted_coordinate_record,
)
from fisheye.shared.pixel_frame_authority import (
    stamp_acquisition_camera_frame,
    stamp_acquisition_import_ownership,
)

RECORDING = "20260806_goodbatbadbat_solo"
CAMERA = "24595093"
VIDEO = "video/full.mp4"
VIDEO_BYTES = b"full-frame video"
VIDEO_SHA256 = hashlib.sha256(VIDEO_BYTES).hexdigest()
FRAME_TABLE = "video/full_meta.csv"
FRAMES = 40
OTHER_SHA256 = "0" * 64


def _recording(tmp_path: Path, *, frames: int = FRAMES, **record_arguments) -> SimpleNamespace:
    """A single-video recording whose frame count the intake has declared."""

    recording = tmp_path / "recordings" / RECORDING
    (recording / "video").mkdir(parents=True)
    (recording / VIDEO).write_bytes(VIDEO_BYTES)
    table = "frame_id\n" + "".join(f"{index}\n" for index in range(frames))
    (recording / FRAME_TABLE).write_text(table)
    table_sha256 = hashlib.sha256(table.encode()).hexdigest()
    analysis = recording / "zarr" / f"{RECORDING}_analysis.zarr"
    root = zarr.open_group(str(analysis), mode="w", zarr_format=3)
    stat = (recording / VIDEO).stat()
    root.attrs.update({
        "recording_path": str(recording),
        "recording_id": RECORDING,
        "camera_id": CAMERA,
        "source_video": Path(VIDEO).name,
        "source_video_path": str(recording / VIDEO),
        "source_path": str(recording / VIDEO),
        "total_frames": frames,
        "source_video_metadata": {
            "source_video": Path(VIDEO).name,
            "source_path": str(recording / VIDEO),
            "width": 64,
            "height": 48,
            "total_frames": frames,
            "fps": 30.0,
            "codec": "hevc",
            "pix_fmt": "yuv420p",
            "video_color_range": "tv",
            "source_video_colorimetry_source": "ffprobe_stream",
            "camera_id": CAMERA,
            "schema_id": "palette.source_video_metadata.v2",
            "layout": "single_video",
            "locator": {"kind": "recording_relative", "relative_path": VIDEO},
            "file_fingerprint": {
                "strategy": "stat_v1",
                "value": VIDEO_SHA256,
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "relocation_stable": False,
            },
        },
    })
    node = root.require_group("analysis").require_group("acquisition_camera_frames").create_group(CAMERA)
    frame = stamp_acquisition_camera_frame(
        root, node, import_ownership=stamp_acquisition_import_ownership(root, node)
    )
    video = dict(root.attrs["source_video_metadata"])
    arguments = dict(
        source_total_frames=frames,
        frame_record_ref=frame.record_ref,
        frame_record_sha256=frame.record_sha256,
        source_video_locator=video["locator"],
        source_video_fingerprint=video["file_fingerprint"],
        source_video_sha256=VIDEO_SHA256,
        container_frame_count_method=CONTAINER_FRAME_COUNT_FFPROBE_STREAM_NB_FRAMES,
        frame_table_relative_path=FRAME_TABLE,
        frame_table_sha256=table_sha256,
        method_details={"ffprobe": "7.1"},
    )
    arguments.update(record_arguments)
    built = acquisition_frame_count_proof_record(**arguments)
    stamped = stamp_and_bind_persisted_coordinate_record(
        node, built, attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR)
    return SimpleNamespace(
        recording=recording, analysis=analysis, frames=frames, frame=frame, video=video,
        table_sha256=table_sha256, built=built, record_sha256=stamped.record_sha256,
    )


def _node(made: SimpleNamespace) -> zarr.Group:
    """The node as a reader meets it: reopened from disk, attributes read back."""

    return zarr.open_group(str(made.analysis), mode="r+", use_consolidated=False)[
        f"analysis/acquisition_camera_frames/{CAMERA}"]


def _require(made: SimpleNamespace, **changed) -> dict[str, str]:
    arguments = dict(
        recording_dir=made.recording,
        frame_record_ref=made.frame.record_ref,
        frame_record_sha256=made.frame.record_sha256,
        video=made.video,
        total_frames=made.frames,
        clock_row_count=made.frames,
    )
    arguments.update(changed)
    return require_declared_frame_count_proof(_node(made), **arguments)


def _restamp_proof(made: SimpleNamespace, **changes) -> None:
    node = _node(made)
    record = dict(node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR])
    for name, value in changes.items():
        if isinstance(value, dict) and isinstance(record.get(name), dict):
            record[name] = {**record[name], **value}
        elif value is None:
            record.pop(name)
        else:
            record[name] = value
    stamp_and_bind_persisted_coordinate_record(
        node, record, attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR)


def _edit_proof_without_its_digest(made: SimpleNamespace) -> None:
    node = _node(made)
    record = dict(node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR])
    record["source_total_frames"] = FRAMES + 1
    node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR] = record


def _change_the_frame_table(made: SimpleNamespace) -> None:
    table = made.recording / FRAME_TABLE
    table.write_text(table.read_text() + f"{FRAMES}\n")


def _remove_the_frame_table(made: SimpleNamespace) -> None:
    (made.recording / FRAME_TABLE).unlink()


def test_the_builders_record_is_the_declared_grammar(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    assert made.built == {
        "schema_id": "palette.acquisition_frame_count_proof",
        "schema_version": 1,
        "proof": "container_frame_count_equals_contiguous_frame_table_rows_v1",
        "decoded_count": False,
        "source_total_frames": FRAMES,
        "acquisition_camera_frame": {
            "record_ref": f"/analysis/acquisition_camera_frames/{CAMERA}@acquisition_camera_frame",
            "record_sha256": made.frame.record_sha256,
        },
        "source_video_locator": {"kind": "recording_relative", "relative_path": VIDEO},
        "source_video_fingerprint": made.video["file_fingerprint"],
        "source_video_sha256": VIDEO_SHA256,
        "container_frame_count": {"value": FRAMES, "method": "ffprobe_stream_nb_frames"},
        "frame_table": {
            "locator": {"kind": "recording_relative", "relative_path": FRAME_TABLE},
            "sha256": made.table_sha256,
            "row_count": FRAMES,
            "first_frame_id": 0,
            "frame_ids_contiguous": True,
        },
        "method_details": {"ffprobe": "7.1"},
    }
    assert ACQUISITION_FRAME_COUNT_PROOF_ATTR == "acquisition_frame_count_proof"
    assert ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID == made.built["schema_id"]
    assert ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION == made.built["schema_version"]
    assert SUPPORTED_DECLARED_FRAME_COUNT_PROOFS == {PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS}
    assert CONTAINER_FRAME_COUNT_METHODS == {"ffprobe_stream_nb_frames"}


def test_the_builders_record_validates_and_the_reader_returns_its_method_and_digest(
    tmp_path: Path,
) -> None:
    made = _recording(tmp_path)
    node = _node(made)
    # Stored beside the frame domain record, with its digest.
    assert dict(node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR]) == made.built
    assert node.attrs[f"{ACQUISITION_FRAME_COUNT_PROOF_ATTR}_sha256"] == made.record_sha256
    assert "acquisition_camera_frame" in node.attrs
    assert _require(made) == {
        "proof": PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS,
        "record_sha256": made.record_sha256,
    }
    # The reader writes nothing.
    assert bind_persisted_coordinate_record(
        _node(made), attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR
    ).record_sha256 == made.record_sha256


def test_a_recording_that_declares_no_proof_is_refused(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    node = _node(made)
    del node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR]
    with pytest.raises(AcquisitionFrameCountProofError,
                       match=r"the recording declares no frame-count proof \(acquisition_frame_count_proof\)"):
        _require(made)


@pytest.mark.parametrize("change,reason", [
    pytest.param(_edit_proof_without_its_digest, "acquisition_frame_count_proof does not verify",
                 id="digest_does_not_verify"),
    pytest.param(lambda made: _restamp_proof(made, proof="somebody_counted_them"),
                 "proof is 'somebody_counted_them', not a known method", id="unknown_proof"),
    pytest.param(lambda made: _restamp_proof(made, decoded_count=True),
                 "decoded_count must be false", id="decoded_count_true"),
    pytest.param(lambda made: _restamp_proof(made, source_total_frames=FRAMES - 1),
                 f"source_total_frames is {FRAMES - 1}, expected {FRAMES}", id="wrong_totals"),
    pytest.param(lambda made: _restamp_proof(made, container_frame_count={"value": FRAMES - 1}),
                 f"the container's frame count is {FRAMES - 1}, but "
                 f"source_video_metadata.total_frames is {FRAMES}", id="container_count"),
    pytest.param(lambda made: _restamp_proof(made, frame_table={"row_count": FRAMES + 2}),
                 f"the frame table has {FRAMES + 2} rows, but "
                 f"source_video_metadata.total_frames is {FRAMES}", id="row_count"),
    pytest.param(lambda made: _restamp_proof(made, frame_table={"first_frame_id": 1}),
                 "not declared contiguous from 0", id="first_frame_id"),
    pytest.param(lambda made: _restamp_proof(made, frame_table={"frame_ids_contiguous": False}),
                 "not declared contiguous from 0", id="contiguity"),
    pytest.param(lambda made: _restamp_proof(
                     made, frame_table={"locator": {"kind": "recording_relative",
                                                    "relative_path": "../x.csv"}}),
                 "frame_table.locator must be a recording-relative path",
                 id="locator_leaves_the_recording"),
    pytest.param(lambda made: _restamp_proof(
                     made, acquisition_camera_frame={"record_sha256": OTHER_SHA256}),
                 "acquisition_camera_frame is", id="frame_domain_binding"),
    pytest.param(lambda made: _restamp_proof(
                     made, source_video_locator={"relative_path": "video/another.mp4"}),
                 "source_video_locator is", id="video_locator"),
    pytest.param(lambda made: _restamp_proof(made, source_video_fingerprint={"size_bytes": 1}),
                 "source_video_fingerprint is", id="fingerprint"),
    pytest.param(lambda made: _restamp_proof(made, source_video_sha256="not-a-digest"),
                 "source_video_sha256 is not 64 lowercase hex", id="checksum_malformed"),
    pytest.param(lambda made: _restamp_proof(made, source_video_sha256=None),
                 r"missing \['source_video_sha256'\]", id="checksum_missing"),
    pytest.param(lambda made: _restamp_proof(made, container_frame_count={"method": "counted_by_eye"}),
                 "container_frame_count.method 'counted_by_eye' is not a known method",
                 id="unknown_method"),
    pytest.param(lambda made: _restamp_proof(made, counted_by="hand"),
                 r"unknown \['counted_by'\]", id="unknown_key"),
    pytest.param(lambda made: _restamp_proof(made, frame_table=None),
                 r"missing \['frame_table'\]", id="missing_key"),
    pytest.param(_change_the_frame_table, "not the declared", id="frame_table_changed"),
    pytest.param(_remove_the_frame_table, "is not a file inside the recording",
                 id="frame_table_missing"),
])
def test_a_declared_frame_count_that_does_not_hold_is_refused(tmp_path: Path, change, reason) -> None:
    made = _recording(tmp_path)
    assert _require(made)["record_sha256"] == made.record_sha256
    change(made)
    with pytest.raises(AcquisitionFrameCountProofError, match=reason):
        _require(made)


@pytest.mark.parametrize("change,reason", [
    pytest.param(lambda made: _restamp_proof(made, schema_version=2),
                 "is not palette.acquisition_frame_count_proof version 1", id="schema_version"),
    pytest.param(lambda made: _restamp_proof(made, schema_id="palette.another_record"),
                 "is not palette.acquisition_frame_count_proof version 1", id="schema_id"),
    pytest.param(lambda made: _restamp_proof(made, decoded_count=0),
                 "decoded_count must be false", id="decoded_count_zero_is_not_false"),
    pytest.param(lambda made: _restamp_proof(made, container_frame_count={"tool": "ffprobe"}),
                 "container_frame_count must hold a whole-number value", id="container_extra_field"),
    pytest.param(lambda made: _restamp_proof(made, container_frame_count={"value": float(FRAMES)}),
                 "container_frame_count must hold a whole-number value",
                 id="container_count_not_whole"),
    pytest.param(lambda made: _restamp_proof(made, frame_table={"header_rows": 1}),
                 "frame_table must hold exactly", id="frame_table_extra_field"),
    pytest.param(lambda made: _restamp_proof(made, frame_table={"row_count": float(FRAMES)}),
                 "the frame table has 40.0 rows", id="row_count_not_whole"),
    pytest.param(lambda made: _restamp_proof(
                     made, frame_table={"locator": {"kind": "absolute", "relative_path": FRAME_TABLE}}),
                 "frame_table.locator must be a recording-relative path", id="locator_kind"),
    pytest.param(lambda made: _restamp_proof(
                     made, frame_table={"locator": {"kind": "recording_relative",
                                                    "relative_path": "/etc/hosts"}}),
                 "frame_table.locator must be a recording-relative path", id="locator_absolute"),
    pytest.param(lambda made: _restamp_proof(made, frame_table={"sha256": "ABC"}),
                 "frame_table.sha256 is not 64 lowercase hex", id="frame_table_checksum_malformed"),
    pytest.param(lambda made: _restamp_proof(made, method_details="ffprobe 7.1"),
                 "method_details must be an object", id="method_details_not_an_object"),
])
def test_the_remaining_refusals_of_the_reader(tmp_path: Path, change, reason) -> None:
    made = _recording(tmp_path)
    change(made)
    with pytest.raises(AcquisitionFrameCountProofError, match=reason):
        _require(made)


def test_a_frame_table_reached_through_a_link_out_of_the_recording_is_refused(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    outside = tmp_path / "outside.csv"
    outside.write_bytes((made.recording / FRAME_TABLE).read_bytes())
    (made.recording / FRAME_TABLE).unlink()
    (made.recording / FRAME_TABLE).symlink_to(outside)
    with pytest.raises(AcquisitionFrameCountProofError, match="is not a file inside the recording"):
        _require(made)


@pytest.mark.parametrize("changed,reason", [
    pytest.param({"total_frames": FRAMES + 1},
                 f"source_total_frames is {FRAMES}, expected {FRAMES + 1}", id="total_frames"),
    pytest.param({"frame_record_sha256": OTHER_SHA256}, "acquisition_camera_frame is",
                 id="frame_record_sha256"),
    pytest.param({"frame_record_ref": "/analysis/acquisition_camera_frames/other@acquisition_camera_frame"},
                 "acquisition_camera_frame is", id="frame_record_ref"),
    pytest.param({"video": {"locator": {"kind": "recording_relative", "relative_path": VIDEO}}},
                 "source_video_fingerprint is", id="video_without_a_fingerprint"),
])
def test_a_proof_of_another_recording_state_is_refused(tmp_path: Path, changed, reason) -> None:
    """The same record, held against a frame record or video it was not made for."""

    made = _recording(tmp_path)
    with pytest.raises(AcquisitionFrameCountProofError, match=reason):
        _require(made, **changed)


def test_the_optional_field_of_the_declared_proof_may_be_left_out(tmp_path: Path) -> None:
    made = _recording(tmp_path, method_details=None)
    assert "method_details" not in made.built
    assert _require(made)["proof"] == PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS

    _restamp_proof(made, method_details={"ffprobe": "7.1", "command": ["ffprobe", "-show_streams"]})
    with_details = _require(made)
    assert with_details["proof"] == PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS
    # The details are part of the digest, and are not interpreted.
    assert with_details["record_sha256"] != made.record_sha256

    _restamp_proof(made, method_details=None)
    assert _require(made)["record_sha256"] == made.record_sha256


# The cross-check against the recording's published frame clock. The caller
# reads both values from the resolved clock; these tests pass them directly.


def test_a_clock_with_the_declared_row_count_passes(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    assert _require(made, clock_row_count=FRAMES)["record_sha256"] == made.record_sha256


@pytest.mark.parametrize("clock_rows", [FRAMES - 1, FRAMES + 1, 0])
def test_a_clock_with_another_row_count_is_refused(tmp_path: Path, clock_rows: int) -> None:
    made = _recording(tmp_path)
    with pytest.raises(
        AcquisitionFrameCountProofError,
        match=f"acquisition_frame_count_proof: the frame table is declared to have {FRAMES} rows, "
              f"but the recording's published frame clock has {clock_rows}\\.",
    ):
        _require(made, clock_row_count=clock_rows)


def test_the_clock_row_count_is_required_and_cannot_be_skipped(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    arguments = dict(
        recording_dir=made.recording, frame_record_ref=made.frame.record_ref,
        frame_record_sha256=made.frame.record_sha256, video=made.video, total_frames=FRAMES,
    )
    with pytest.raises(TypeError, match="clock_row_count"):
        require_declared_frame_count_proof(_node(made), **arguments)
    for not_a_count in (None, True, float(FRAMES), str(FRAMES)):
        with pytest.raises(TypeError, match="clock_row_count must be the published frame clock's row count"):
            require_declared_frame_count_proof(
                _node(made), clock_row_count=not_a_count, **arguments)


def test_a_clock_built_from_the_declared_frame_table_passes(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    assert _require(made, clock_frame_table_sha256=made.table_sha256) == {
        "proof": PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS,
        "record_sha256": made.record_sha256,
    }


def test_a_clock_built_from_another_file_is_refused(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    with pytest.raises(
        AcquisitionFrameCountProofError,
        match=f"acquisition_frame_count_proof: the frame table is declared with sha256 "
              f"{made.table_sha256}, but the recording's published frame clock was built from "
              f"a file with sha256 {OTHER_SHA256}\\.",
    ):
        _require(made, clock_frame_table_sha256=OTHER_SHA256)
    # Not a string: a caller error, not a refusal of the record.
    with pytest.raises(TypeError, match="clock_frame_table_sha256 must be a SHA-256 hex string or None"):
        _require(made, clock_frame_table_sha256=bytes.fromhex(made.table_sha256))


def test_without_the_clocks_checksum_only_the_row_count_is_compared(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    assert _require(made, clock_frame_table_sha256=None) == _require(made)
    # The row count is still held to the clock when the checksum agrees.
    with pytest.raises(AcquisitionFrameCountProofError, match="published frame clock has 39"):
        _require(made, clock_row_count=FRAMES - 1, clock_frame_table_sha256=made.table_sha256)


def test_a_record_that_does_not_hold_is_refused_before_the_clock_is_compared(tmp_path: Path) -> None:
    """The record's own refusals come first, so their messages do not change."""

    made = _recording(tmp_path)
    _restamp_proof(made, frame_table={"row_count": FRAMES + 2})
    with pytest.raises(AcquisitionFrameCountProofError,
                       match=f"the frame table has {FRAMES + 2} rows, but source_video_metadata"):
        _require(made, clock_row_count=FRAMES + 2)


# What the module depends on, and who writes the record.

SRC = Path(proof_module.__file__).resolve().parents[2]


def _imported_modules(path: Path) -> set[str]:
    imported: set[str] = set()
    for statement in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(statement, ast.Import):
            imported.update(alias.name for alias in statement.names)
        elif isinstance(statement, ast.ImportFrom):
            assert statement.level == 0, f"{path} has a relative import"
            imported.add(str(statement.module))
            imported.update(f"{statement.module}.{alias.name}" for alias in statement.names)
    return imported


def test_the_module_reads_neither_the_clock_nor_the_intake() -> None:
    """The caller resolves the clock and passes two values; this module imports neither."""

    imported = _imported_modules(Path(proof_module.__file__))
    assert {name for name in imported if name.startswith("fisheye")} == {
        "fisheye.shared.coordinate_record",
        "fisheye.shared.coordinate_record.CoordinateRecordError",
        "fisheye.shared.coordinate_record.bind_persisted_coordinate_record",
        "fisheye.shared.source_video_metadata",
        "fisheye.shared.source_video_metadata.SOURCE_VIDEO_LOCATOR_RECORDING_RELATIVE",
    }
    assert not [name for name in imported if "acquisition_frame_clock" in name]
    assert not [name for name in imported
                if name == "fisheye.intake" or name.startswith("fisheye.intake.")]
    assert not hasattr(proof_module, "resolve_acquisition_frame_clock")


def test_nothing_in_src_builds_the_record_yet() -> None:
    """One writer: the intake that admits the recording.

    Today nothing on main builds the record: the intake's writer is not merged.
    When it lands, it is the one file this list names; any other file here is a
    second writer and needs the grammar's owner to agree.
    """

    assert SRC.name == "src" and (SRC / "fisheye" / "shared").is_dir()
    builders = sorted(
        str(path.relative_to(SRC))
        for path in SRC.rglob("*.py")
        if path != Path(proof_module.__file__).resolve()
        and "acquisition_frame_count_proof_record" in path.read_text(encoding="utf-8")
    )
    assert builders == []
