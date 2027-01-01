"""The declared frame-count proof: the builder's record and every refusal of its reader.

The record sits beside a single-video recording's frame domain record. These
tests build the node the way an import does (the real frame-domain stamper on
a small analysis Zarr) and a real frame table file. Nothing here starts a job
or opens a registry.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import zarr

import fisheye.shared.acquisition_frame_count_proof as proof_module
from fisheye.shared.acquisition_frame_count_proof import (
    ACQUISITION_FRAME_COUNT_PROOF_ATTR,
    ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID,
    ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION,
    CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256,
    CLOCK_CROSS_CHECK_ROW_COUNT_ONLY,
    CLOCK_SOURCE_KIND_EXTERNAL_PRODUCER_FRAME_TABLE,
    CLOCK_SOURCE_KINDS,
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
# A clock built by the sealed-route loaders: its record carries no checksum of
# the file it was built from.
SEALED_ROUTE_CLOCK_KIND = "orange_camera_metadata_csv"
EXTERNAL_CLOCK_KIND = "external_producer_frame_table_csv"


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
        container_frame_count=frames,
        frame_table_row_count=frames,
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
        arguments=arguments,
    )


def _result(made: SimpleNamespace, *, cross_check: str = CLOCK_CROSS_CHECK_ROW_COUNT_ONLY) -> dict:
    """What the reader returns for the fixture's record as built."""

    return {
        "proof": PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS,
        "record_sha256": made.record_sha256,
        "source_total_frames": made.frames,
        "source_video_sha256": VIDEO_SHA256,
        "clock_cross_check": cross_check,
    }


def _node(made: SimpleNamespace) -> zarr.Group:
    """The node as a reader meets it: reopened from disk, attributes read back."""

    return zarr.open_group(str(made.analysis), mode="r+", use_consolidated=False)[
        f"analysis/acquisition_camera_frames/{CAMERA}"]


def _require(made: SimpleNamespace, **changed) -> dict:
    arguments = dict(
        recording_dir=made.recording,
        frame_record_ref=made.frame.record_ref,
        frame_record_sha256=made.frame.record_sha256,
        video=made.video,
        total_frames=made.frames,
        clock_row_count=made.frames,
        clock_source_kind=SEALED_ROUTE_CLOCK_KIND,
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
    result = _require(made)
    assert result == _result(made)
    # The count comes back as the record holds it: a plain integer.
    assert type(result["source_total_frames"]) is int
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
    # The record's three counts are held to each other first, then to the recording.
    pytest.param(lambda made: _restamp_proof(made, source_total_frames=FRAMES - 1),
                 f"the container's frame count is {FRAMES}, but source_total_frames is {FRAMES - 1}",
                 id="wrong_totals"),
    pytest.param(lambda made: _restamp_proof(
                     made, source_total_frames=FRAMES - 1,
                     container_frame_count={"value": FRAMES - 1}, frame_table={"row_count": FRAMES - 1}),
                 f"source_total_frames is {FRAMES - 1}, expected {FRAMES}",
                 id="a_consistent_record_of_another_count"),
    pytest.param(lambda made: _restamp_proof(made, container_frame_count={"value": FRAMES - 1}),
                 f"the container's frame count is {FRAMES - 1}, but "
                 f"source_total_frames is {FRAMES}", id="container_count"),
    pytest.param(lambda made: _restamp_proof(made, frame_table={"row_count": FRAMES + 2}),
                 f"the frame table has {FRAMES + 2} rows, but "
                 f"source_total_frames is {FRAMES}", id="row_count"),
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
                 r"frame_table.row_count must be a whole number of at least 1, not 40\.0",
                 id="row_count_not_whole"),
    pytest.param(lambda made: _restamp_proof(
                     made, acquisition_camera_frame={"record_sha256": "not-a-digest"}),
                 "acquisition_camera_frame must hold exactly the frame domain record's record_ref",
                 id="frame_record_checksum_malformed"),
    pytest.param(lambda made: _restamp_proof(made, acquisition_camera_frame={"record_ref": ""}),
                 "acquisition_camera_frame must hold exactly", id="frame_record_ref_empty"),
    pytest.param(lambda made: _restamp_proof(made, acquisition_camera_frame={"node": "x"}),
                 "acquisition_camera_frame must hold exactly", id="frame_record_extra_field"),
    pytest.param(lambda made: _restamp_proof(made, proof=["container"]),
                 "not a known method", id="proof_not_a_string"),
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
    pytest.param({"video": {"locator": {"kind": "recording_relative", "relative_path": VIDEO},
                            "file_fingerprint": {"strategy": "stat_v1", "size_bytes": 1}}},
                 "source_video_fingerprint is", id="video_with_another_fingerprint"),
    pytest.param({"video": {"locator": {"kind": "recording_relative", "relative_path": "video/b.mp4"},
                            "file_fingerprint": {"strategy": "stat_v1"}}},
                 "source_video_locator is", id="video_with_another_locator"),
])
def test_a_proof_of_another_recording_state_is_refused(tmp_path: Path, changed, reason) -> None:
    """The same record, held against a frame record or video it was not made for."""

    made = _recording(tmp_path)
    with pytest.raises(AcquisitionFrameCountProofError, match=reason):
        _require(made, **changed)


def test_the_optional_field_of_the_declared_proof_may_be_left_out(tmp_path: Path) -> None:
    made = _recording(tmp_path, method_details=None)
    assert "method_details" not in made.built
    assert _require(made) == _result(made)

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
        clock_source_kind=SEALED_ROUTE_CLOCK_KIND,
    )
    with pytest.raises(TypeError, match="clock_row_count"):
        require_declared_frame_count_proof(_node(made), **arguments)
    for not_a_count in (None, True, float(FRAMES), str(FRAMES)):
        with pytest.raises(TypeError, match="clock_row_count must be the published frame clock's row count"):
            require_declared_frame_count_proof(
                _node(made), clock_row_count=not_a_count, **arguments)


def test_a_clock_built_from_the_declared_frame_table_passes(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    # The result says which cross-check was applied, so a consumer can record it.
    assert _require(made, clock_frame_table_sha256=made.table_sha256) == _result(
        made, cross_check=CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256)
    assert CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256 == "row_count_and_frame_table_sha256"
    assert CLOCK_CROSS_CHECK_ROW_COUNT_ONLY == "row_count_only"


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
    assert _require(made, clock_frame_table_sha256=None) == _require(made) == _result(
        made, cross_check=CLOCK_CROSS_CHECK_ROW_COUNT_ONLY)
    # The row count is still held to the clock when the checksum agrees.
    with pytest.raises(AcquisitionFrameCountProofError, match="published frame clock has 39"):
        _require(made, clock_row_count=FRAMES - 1, clock_frame_table_sha256=made.table_sha256)


def test_a_record_that_does_not_hold_is_refused_before_the_clock_is_compared(tmp_path: Path) -> None:
    """The record's own refusals come first."""

    made = _recording(tmp_path)
    _restamp_proof(made, frame_table={"row_count": FRAMES + 2})
    with pytest.raises(AcquisitionFrameCountProofError,
                       match=f"the frame table has {FRAMES + 2} rows, but source_total_frames"):
        _require(made, clock_row_count=FRAMES + 2)


def test_the_clock_source_kind_is_required_and_cannot_be_skipped(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    arguments = dict(
        recording_dir=made.recording, frame_record_ref=made.frame.record_ref,
        frame_record_sha256=made.frame.record_sha256, video=made.video, total_frames=FRAMES,
        clock_row_count=FRAMES,
    )
    with pytest.raises(TypeError, match="clock_source_kind"):
        require_declared_frame_count_proof(_node(made), **arguments)
    for not_a_kind in (None, "", b"orange_camera_metadata_csv", 1):
        with pytest.raises(TypeError, match="clock_source_kind must be the published frame clock "
                                            "record's source.kind as a non-empty str"):
            require_declared_frame_count_proof(
                _node(made), clock_source_kind=not_a_kind, **arguments)


def test_a_clock_built_from_an_external_frame_table_must_bring_its_checksum(tmp_path: Path) -> None:
    """For that kind of clock a caller cannot fall back to the weaker check by leaving it out."""

    made = _recording(tmp_path)
    assert CLOCK_SOURCE_KIND_EXTERNAL_PRODUCER_FRAME_TABLE == EXTERNAL_CLOCK_KIND
    with pytest.raises(
        AcquisitionFrameCountProofError,
        match="acquisition_frame_count_proof: the recording's published frame clock has source "
              "kind 'external_producer_frame_table_csv', which records its frame table's SHA-256; "
              r"clock_frame_table_sha256 must be passed for it and was not\.",
    ):
        _require(made, clock_source_kind=EXTERNAL_CLOCK_KIND)
    with pytest.raises(AcquisitionFrameCountProofError, match="must be passed for it and was not"):
        _require(made, clock_source_kind=EXTERNAL_CLOCK_KIND, clock_frame_table_sha256=None)
    assert _require(
        made, clock_source_kind=EXTERNAL_CLOCK_KIND, clock_frame_table_sha256=made.table_sha256
    ) == _result(made, cross_check=CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256)
    with pytest.raises(AcquisitionFrameCountProofError, match="was built from a file with sha256"):
        _require(made, clock_source_kind=EXTERNAL_CLOCK_KIND, clock_frame_table_sha256=OTHER_SHA256)
    # The row count is held first for this kind too.
    with pytest.raises(AcquisitionFrameCountProofError, match="published frame clock has 39"):
        _require(made, clock_source_kind=EXTERNAL_CLOCK_KIND, clock_row_count=FRAMES - 1)


@pytest.mark.parametrize("kind", [SEALED_ROUTE_CLOCK_KIND, "recording_frame_index_parquet"])
def test_for_a_sealed_route_clock_kind_the_checksum_is_optional_and_compared_when_given(
    tmp_path: Path, kind: str,
) -> None:
    made = _recording(tmp_path)
    assert _require(made, clock_source_kind=kind) == _result(
        made, cross_check=CLOCK_CROSS_CHECK_ROW_COUNT_ONLY)
    assert _require(made, clock_source_kind=kind, clock_frame_table_sha256=made.table_sha256) == (
        _result(made, cross_check=CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256))
    with pytest.raises(AcquisitionFrameCountProofError, match="was built from a file with sha256"):
        _require(made, clock_source_kind=kind, clock_frame_table_sha256=OTHER_SHA256)


@pytest.mark.parametrize("kind", [
    "a_kind_this_module_has_never_heard_of",
    "external_producer_frame_table",          # the external kind without its suffix
    "EXTERNAL_PRODUCER_FRAME_TABLE_CSV",      # upper case
    " external_producer_frame_table_csv",     # a leading space
    "external_producer_frame_table_csv ",     # a trailing space
    "typo",
])
def test_a_clock_kind_the_clock_module_does_not_write_is_refused(tmp_path: Path, kind: str) -> None:
    """An unknown or misspelled kind must not quietly get the row-count-only check."""

    made = _recording(tmp_path)
    for extra in ({}, {"clock_frame_table_sha256": made.table_sha256}):
        with pytest.raises(AcquisitionFrameCountProofError, match="is not one this check knows"):
            _require(made, clock_source_kind=kind, **extra)


def _clock_module_source_kinds() -> set[str]:
    """Every ``source_kind=`` the clock module's source passes, as a string."""

    import ast

    clock = importlib.import_module("fisheye.shared.acquisition_frame_clock")
    tree = ast.parse(Path(clock.__file__).read_text(encoding="utf-8"))
    constants = {
        target.id: node.value.value
        for node in tree.body if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }
    kinds: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            if keyword.arg != "source_kind":
                continue
            value = keyword.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                kinds.add(value.value)
            elif isinstance(value, ast.Name) and value.id in constants:
                kinds.add(constants[value.id])
    return kinds


def test_the_clock_kinds_are_the_clock_modules_own() -> None:
    """The proof module spells the kinds itself because it must not import the clock module.

    The set here must be exactly the kinds the clock module's source writes. A
    clock kind added there fails this test until it is placed in
    ``CLOCK_SOURCE_KINDS`` on purpose, with a decision on what it is held to.
    """

    clock = importlib.import_module("fisheye.shared.acquisition_frame_clock")
    # The clock module names the external kind (#696); the two are one string.
    assert clock.EXTERNAL_FRAME_TABLE_SOURCE_KIND == CLOCK_SOURCE_KIND_EXTERNAL_PRODUCER_FRAME_TABLE
    written = _clock_module_source_kinds()
    assert len(written) >= 3, written
    assert written == set(CLOCK_SOURCE_KINDS)
    assert {SEALED_ROUTE_CLOCK_KIND, "recording_frame_index_parquet", EXTERNAL_CLOCK_KIND} == set(
        CLOCK_SOURCE_KINDS)


def test_a_frame_table_that_is_a_link_to_the_video_is_refused(tmp_path: Path) -> None:
    """The record compares the two paths as text; the reader compares the files they resolve to."""

    made = _recording(tmp_path)
    table = made.recording / FRAME_TABLE
    table.unlink()
    table.symlink_to(made.recording / VIDEO)
    with pytest.raises(AcquisitionFrameCountProofError, match="resolves to the video itself"):
        _require(made)


def test_a_count_has_no_upper_bound() -> None:
    """Stated, not a defect: any whole number of at least 1 is a valid count, 2**63 included."""

    built = acquisition_frame_count_proof_record(
        source_total_frames=2**63, container_frame_count=2**63, frame_table_row_count=2**63,
        frame_record_ref="/analysis/acquisition_camera_frames/cam@acquisition_camera_frame",
        frame_record_sha256="a" * 64,
        source_video_locator={"kind": "recording_relative", "relative_path": "video/full.mp4"},
        source_video_fingerprint={"strategy": "stat_v1", "value": "b" * 64},
        source_video_sha256="c" * 64,
        container_frame_count_method=CONTAINER_FRAME_COUNT_FFPROBE_STREAM_NB_FRAMES,
        frame_table_relative_path="video/full_meta.csv", frame_table_sha256="d" * 64,
    )
    assert built["source_total_frames"] == 2**63


# One fact, one form: what a version 1 record may hold.


def _counts(value) -> dict:
    return dict(source_total_frames=value, container_frame_count={"value": value},
                frame_table={"row_count": value})


@pytest.mark.parametrize("changes,total_frames,reason", [
    pytest.param(dict(source_total_frames=float(FRAMES)), FRAMES,
                 r"source_total_frames must be a whole number of at least 1, not 40\.0",
                 id="source_total_frames_float"),
    pytest.param(dict(source_total_frames=True), FRAMES,
                 "source_total_frames must be a whole number of at least 1, not True",
                 id="source_total_frames_bool"),
    pytest.param(dict(source_total_frames=str(FRAMES)), FRAMES,
                 "source_total_frames must be a whole number of at least 1, not '40'",
                 id="source_total_frames_text"),
    pytest.param(dict(schema_version=1.0), FRAMES,
                 "is not palette.acquisition_frame_count_proof version 1", id="schema_version_float"),
    pytest.param(dict(schema_version=True), FRAMES,
                 "is not palette.acquisition_frame_count_proof version 1", id="schema_version_bool"),
    pytest.param(dict(frame_table={"first_frame_id": False}), FRAMES,
                 "not declared contiguous from 0", id="first_frame_id_bool"),
    pytest.param(dict(frame_table={"first_frame_id": 0.0}), FRAMES,
                 "not declared contiguous from 0", id="first_frame_id_float"),
    pytest.param(dict(frame_table={"frame_ids_contiguous": 1}), FRAMES,
                 "not declared contiguous from 0", id="frame_ids_contiguous_one_is_not_true"),
    pytest.param(dict(decoded_count=None), FRAMES,
                 r"missing \['decoded_count'\]", id="decoded_count_absent"),
    pytest.param(_counts(0), 0,
                 "source_total_frames must be a whole number of at least 1, not 0",
                 id="every_count_zero_and_the_caller_agrees"),
    pytest.param(_counts(-5), -5,
                 "source_total_frames must be a whole number of at least 1, not -5",
                 id="every_count_negative_and_the_caller_agrees"),
    pytest.param(_counts(1e30), 1e30,
                 r"source_total_frames must be a whole number of at least 1, not 1e\+30",
                 id="every_count_1e30_and_the_caller_agrees"),
    pytest.param(dict(container_frame_count={"value": 0}), FRAMES,
                 "container_frame_count.value must be a whole number of at least 1, not 0",
                 id="container_count_zero"),
    pytest.param(dict(container_frame_count={"value": True}), FRAMES,
                 "container_frame_count must hold a whole-number value", id="container_count_bool"),
    pytest.param(dict(frame_table={"row_count": True}), FRAMES,
                 "frame_table.row_count must be a whole number of at least 1, not True",
                 id="row_count_bool"),
    pytest.param(dict(frame_table={"row_count": -1}), FRAMES,
                 "frame_table.row_count must be a whole number of at least 1, not -1",
                 id="row_count_negative"),
])
def test_a_count_or_version_in_another_form_is_refused(
    tmp_path: Path, changes, total_frames, reason,
) -> None:
    """A float, a boolean, zero or a negative count is not the same record as the integer."""

    made = _recording(tmp_path)
    _restamp_proof(made, **changes)
    with pytest.raises(AcquisitionFrameCountProofError, match=reason):
        _require(made, total_frames=total_frames, clock_row_count=FRAMES)


@pytest.mark.parametrize("total_frames", [str(FRAMES), FRAMES + 0.9, float(FRAMES), True, None, 0, -5])
def test_the_recordings_own_frame_count_is_not_rounded_or_converted(
    tmp_path: Path, total_frames,
) -> None:
    made = _recording(tmp_path)
    with pytest.raises(
        AcquisitionFrameCountProofError,
        match="the recording's total_frames must be a whole number of at least 1, not ",
    ):
        _require(made, total_frames=total_frames)


def test_a_single_frame_video_is_a_count(tmp_path: Path) -> None:
    made = _recording(tmp_path, frames=1)
    assert _require(made) == _result(made)
    assert _require(made)["source_total_frames"] == 1


@pytest.mark.parametrize("empty", [None, {}])
def test_a_record_without_the_videos_locator_or_fingerprint_is_refused(tmp_path: Path, empty) -> None:
    """Older metadata can hold neither; a record made for it would bind to nothing."""

    made = _recording(tmp_path)
    video_without_either = {
        name: value for name, value in made.video.items()
        if name not in ("locator", "file_fingerprint")
    }
    if empty is not None:
        video_without_either.update(locator={}, file_fingerprint={})
    node = _node(made)
    record = dict(node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR])
    record.update(source_video_locator=empty, source_video_fingerprint=empty)
    stamp_and_bind_persisted_coordinate_record(
        node, record, attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR)
    with pytest.raises(AcquisitionFrameCountProofError,
                       match="source_video_locator must be a non-empty object, not "):
        _require(made, video=video_without_either)
    # One of the two is not enough either.
    record["source_video_locator"] = made.video["locator"]
    stamp_and_bind_persisted_coordinate_record(
        node, record, attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR)
    with pytest.raises(AcquisitionFrameCountProofError,
                       match="source_video_fingerprint must be a non-empty object, not "):
        _require(made, video=video_without_either)


@pytest.mark.parametrize("video,reason", [
    pytest.param({"locator": {"kind": "recording_relative", "relative_path": VIDEO}},
                 "source_video_metadata.file_fingerprint must be a non-empty object",
                 id="no_fingerprint"),
    pytest.param({"file_fingerprint": {"strategy": "stat_v1"}},
                 "source_video_metadata.locator must be a non-empty object", id="no_locator"),
    pytest.param({"locator": {}, "file_fingerprint": {"strategy": "stat_v1"}},
                 "source_video_metadata.locator must be a non-empty object", id="empty_locator"),
    pytest.param({}, "source_video_metadata.locator must be a non-empty object", id="neither"),
    pytest.param(None, "source_video_metadata.locator must be a non-empty object",
                 id="no_metadata"),
])
def test_metadata_without_a_locator_or_fingerprint_cannot_hold_a_proof(
    tmp_path: Path, video, reason,
) -> None:
    made = _recording(tmp_path)
    with pytest.raises(AcquisitionFrameCountProofError,
                       match=f"the recording's {reason} for acquisition_frame_count_proof "
                             "to be held against it"):
        _require(made, video=video)


@pytest.mark.parametrize("locator,reason", [
    pytest.param({"kind": "recording_relative", "relative_path": FRAME_TABLE, "size_bytes": 1},
                 r"frame_table.locator must hold exactly \['kind', 'relative_path'\]; "
                 r"unknown \['size_bytes'\]", id="extra_key"),
    pytest.param({"kind": "recording_relative", "relative_path": "video/./full_meta.csv"},
                 "is not in its one form", id="dot_segment"),
    pytest.param({"kind": "recording_relative", "relative_path": "./video/full_meta.csv"},
                 "is not in its one form", id="leading_dot_segment"),
    pytest.param({"kind": "recording_relative", "relative_path": "video/full_meta.csv/"},
                 "is not in its one form", id="trailing_slash"),
    pytest.param({"kind": "recording_relative", "relative_path": "video//full_meta.csv"},
                 "is not in its one form", id="empty_segment"),
    pytest.param({"kind": "recording_relative", "relative_path": "video\\full_meta.csv"},
                 "is not in its one form", id="backslash"),
    pytest.param({"kind": "recording_relative", "relative_path": "video/full_meta.csv\x00"},
                 "is not in its one form", id="nul"),
    pytest.param({"kind": "recording_relative", "relative_path": "video/../video/full_meta.csv"},
                 "frame_table.locator must be a recording-relative path", id="parent_segment"),
    pytest.param({"kind": "recording_relative", "relative_path": ""},
                 "frame_table.locator must be a recording-relative path", id="empty_path"),
    pytest.param({"kind": "recording_relative", "relative_path": VIDEO},
                 r"frame_table.locator names the video itself \(video/full.mp4\); "
                 "the frame table is another file", id="the_video_itself"),
])
def test_a_frame_table_locator_has_one_spelling_and_is_not_the_video(
    tmp_path: Path, locator, reason,
) -> None:
    made = _recording(tmp_path)
    node = _node(made)
    record = copy.deepcopy(dict(node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR]))
    record["frame_table"]["locator"] = locator
    stamp_and_bind_persisted_coordinate_record(
        node, record, attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR)
    with pytest.raises(AcquisitionFrameCountProofError, match=reason):
        _require(made)


def test_the_video_is_recognised_under_another_spelling_of_its_own_path(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    _restamp_proof(made, source_video_locator={"relative_path": "video/./full_meta.csv"})
    with pytest.raises(AcquisitionFrameCountProofError, match="names the video itself"):
        _require(made)


@pytest.mark.parametrize("details", [
    {"decoded_count": True},
    {"ffprobe": "7.1", "source_total_frames": FRAMES + 1},
    {"row_count": 13},
    {"value": 13},
    {"sha256": OTHER_SHA256},
    {"method_details": {}},
])
def test_method_details_may_not_look_like_a_claim(tmp_path: Path, details) -> None:
    made = _recording(tmp_path)
    _restamp_proof(made, method_details=details)
    clash = sorted(set(details) - {"ffprobe"})
    with pytest.raises(
        AcquisitionFrameCountProofError,
        match="method_details uses record field names as keys "
              rf"\(\['{clash[0]}'\]\); it carries no claim and may not look like one",
    ):
        _require(made)


def test_method_details_is_not_read_beyond_its_own_keys(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    _restamp_proof(made, method_details={"ffprobe": {"version": "7.1", "value": "nb_frames=40"},
                                         "counted_twice": True})
    assert _require(made)["proof"] == PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS


# What the record does not show. These are limits, stated in the module and the
# doc, and pinned here so a change to any of them is a decision.


def test_the_reader_never_reads_the_video(tmp_path: Path) -> None:
    """The video's checksum is carried and returned, not verified."""

    made = _recording(tmp_path)
    video = made.recording / VIDEO
    video.write_bytes(b"another video altogether")
    assert _require(made) == _result(made)
    video.unlink()
    assert _require(made) == _result(made)
    # A checksum that is no file's is accepted for the same reason.
    _restamp_proof(made, source_video_sha256=OTHER_SHA256)
    assert _require(made)["source_video_sha256"] == OTHER_SHA256


def test_against_a_sealed_route_clock_only_the_row_count_is_held(tmp_path: Path) -> None:
    """A table of 13 rows with ids 7..19, declared as 40 rows from 0, is accepted."""

    made = _recording(tmp_path)
    table = "frame_id\n" + "".join(f"{index}\n" for index in range(7, 20))
    (made.recording / FRAME_TABLE).write_text(table)
    table_sha256 = hashlib.sha256(table.encode()).hexdigest()
    _restamp_proof(made, frame_table={"sha256": table_sha256})
    accepted = _require(made, clock_row_count=FRAMES, clock_source_kind=SEALED_ROUTE_CLOCK_KIND)
    assert accepted["clock_cross_check"] == CLOCK_CROSS_CHECK_ROW_COUNT_ONLY
    assert accepted["source_total_frames"] == FRAMES
    # A clock built from an external producer's table cannot be used this way:
    # its checksum is required, and it is the checksum of the table it parsed.
    with pytest.raises(AcquisitionFrameCountProofError, match="must be passed for it and was not"):
        _require(made, clock_row_count=FRAMES, clock_source_kind=EXTERNAL_CLOCK_KIND)
    with pytest.raises(AcquisitionFrameCountProofError, match="was built from a file with sha256"):
        _require(made, clock_row_count=FRAMES, clock_source_kind=EXTERNAL_CLOCK_KIND,
                 clock_frame_table_sha256=made.table_sha256)


# The builder: the same content rules, before anything is stamped.


def test_the_builder_takes_the_three_counts_separately_and_refuses_unequal_ones(
    tmp_path: Path,
) -> None:
    made = _recording(tmp_path)
    assert acquisition_frame_count_proof_record(**made.arguments) == made.built
    with pytest.raises(
        AcquisitionFrameCountProofError,
        match=f"the container's frame count is {FRAMES - 1}, but source_total_frames is {FRAMES}",
    ):
        acquisition_frame_count_proof_record(**{**made.arguments, "container_frame_count": FRAMES - 1})
    with pytest.raises(
        AcquisitionFrameCountProofError,
        match=f"the frame table has {FRAMES + 1} rows, but source_total_frames is {FRAMES}",
    ):
        acquisition_frame_count_proof_record(**{**made.arguments, "frame_table_row_count": FRAMES + 1})
    # Each count is required.
    for name in ("source_total_frames", "container_frame_count", "frame_table_row_count"):
        arguments = {key: value for key, value in made.arguments.items() if key != name}
        with pytest.raises(TypeError, match=name):
            acquisition_frame_count_proof_record(**arguments)


@pytest.mark.parametrize("changed,reason", [
    pytest.param({"source_total_frames": "12", "container_frame_count": "12",
                  "frame_table_row_count": "12"},
                 "source_total_frames must be a whole number of at least 1, not '12'",
                 id="counts_as_text"),
    pytest.param({"source_total_frames": 40.9, "container_frame_count": 40.9,
                  "frame_table_row_count": 40.9},
                 r"source_total_frames must be a whole number of at least 1, not 40\.9",
                 id="counts_not_whole"),
    pytest.param({"source_total_frames": 0, "container_frame_count": 0, "frame_table_row_count": 0},
                 "source_total_frames must be a whole number of at least 1, not 0", id="counts_zero"),
    pytest.param({"source_total_frames": True, "container_frame_count": True,
                  "frame_table_row_count": True},
                 "source_total_frames must be a whole number of at least 1, not True",
                 id="counts_bool"),
    pytest.param({"container_frame_count": float(FRAMES)},
                 "container_frame_count must hold a whole-number value", id="container_count_float"),
    pytest.param({"frame_table_row_count": float(FRAMES)},
                 r"frame_table.row_count must be a whole number of at least 1, not 40\.0",
                 id="row_count_float"),
    pytest.param({"container_frame_count_method": "made_up"},
                 "container_frame_count.method 'made_up' is not a known method",
                 id="unknown_method"),
    pytest.param({"container_frame_count_method": None},
                 "container_frame_count must hold a whole-number value and the method",
                 id="no_method"),
    pytest.param({"source_video_sha256": "not-a-sha"},
                 "source_video_sha256 is not 64 lowercase hex", id="video_checksum_malformed"),
    pytest.param({"source_video_sha256": VIDEO_SHA256.upper()},
                 "source_video_sha256 is not 64 lowercase hex", id="video_checksum_upper_case"),
    pytest.param({"source_video_sha256": None},
                 "source_video_sha256 is not 64 lowercase hex", id="video_checksum_absent"),
    pytest.param({"source_video_sha256": int("1" * 64)},
                 "source_video_sha256 is not 64 lowercase hex", id="video_checksum_a_number"),
    pytest.param({"frame_table_sha256": int("1" * 64)},
                 "frame_table.sha256 is not 64 lowercase hex", id="table_checksum_a_number"),
    pytest.param({"frame_table_sha256": "abc"},
                 "frame_table.sha256 is not 64 lowercase hex", id="table_checksum_malformed"),
    pytest.param({"frame_record_sha256": "abc"},
                 "acquisition_camera_frame must hold exactly", id="frame_record_checksum_malformed"),
    pytest.param({"frame_record_ref": ""},
                 "acquisition_camera_frame must hold exactly", id="frame_record_ref_empty"),
    pytest.param({"frame_record_ref": None},
                 "acquisition_camera_frame must hold exactly", id="frame_record_ref_absent"),
    pytest.param({"frame_table_relative_path": "../../etc/passwd"},
                 "frame_table.locator must be a recording-relative path", id="path_leaves_the_recording"),
    pytest.param({"frame_table_relative_path": "/etc/passwd"},
                 "frame_table.locator must be a recording-relative path", id="path_absolute"),
    pytest.param({"frame_table_relative_path": ""},
                 "frame_table.locator must be a recording-relative path", id="path_empty"),
    pytest.param({"frame_table_relative_path": Path(FRAME_TABLE)},
                 "frame_table.locator must be a recording-relative path", id="path_not_text"),
    pytest.param({"frame_table_relative_path": "video/./full_meta.csv"},
                 "is not in its one form", id="path_not_in_its_one_form"),
    pytest.param({"frame_table_relative_path": VIDEO},
                 "names the video itself", id="path_is_the_video"),
    pytest.param({"source_video_locator": {}},
                 "source_video_locator must be a non-empty object", id="locator_empty"),
    pytest.param({"source_video_locator": None},
                 "source_video_locator must be a non-empty object", id="locator_absent"),
    pytest.param({"source_video_fingerprint": {}},
                 "source_video_fingerprint must be a non-empty object", id="fingerprint_empty"),
    pytest.param({"source_video_fingerprint": "stat_v1"},
                 "source_video_fingerprint must be a non-empty object", id="fingerprint_not_an_object"),
    pytest.param({"method_details": {"decoded_count": True}},
                 "method_details uses record field names as keys", id="method_details_claim"),
    pytest.param({"method_details": "ffprobe 7.1"},
                 "method_details must be an object", id="method_details_not_an_object"),
])
def test_the_builder_refuses_what_the_reader_would(tmp_path: Path, changed, reason) -> None:
    made = _recording(tmp_path)
    with pytest.raises(AcquisitionFrameCountProofError, match=reason):
        acquisition_frame_count_proof_record(**{**made.arguments, **changed})


def test_the_builder_and_the_reader_hold_a_record_to_one_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    made = _recording(tmp_path)
    seen: list[dict] = []
    original = proof_module._require_record_content

    def spy(record):
        seen.append(copy.deepcopy(dict(record)))
        return original(record)

    monkeypatch.setattr(proof_module, "_require_record_content", spy)
    built = acquisition_frame_count_proof_record(**made.arguments)
    _require(made)
    assert seen == [built, built]


def test_the_builder_copies_what_it_is_given(tmp_path: Path) -> None:
    made = _recording(tmp_path)
    arguments = copy.deepcopy(made.arguments)
    built = acquisition_frame_count_proof_record(**arguments)
    arguments["source_video_locator"]["relative_path"] = "video/another.mp4"
    arguments["source_video_fingerprint"]["size_bytes"] = 1
    arguments["method_details"]["ffprobe"] = "8.0"
    assert built == made.built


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
