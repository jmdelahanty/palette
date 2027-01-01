"""``import-external``: one folder from another Orange becomes store recordings.

docs/design/2026-12-24-external-orange-intake, rollout step 3. The fixture is
shaped like what branch ``rob_minimal`` writes. Unless a test says otherwise
the video bytes are a placeholder, the container probe and the chroma
measurement are supplied by the test, and no media tool is needed. Every
import goes into a store root under ``tmp_path``; nothing is registered.
"""

from __future__ import annotations

import ast
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import threading

import pytest
import zarr

from fisheye.intake import __main__ as intake_cli
from fisheye.intake import delivery, discover, import_external
from fisheye.intake import external_import as external
from fisheye.intake.delivery import claim
from fisheye.intake.external_import import (
    CHROMA_METHOD,
    DELIVERY_ATTR,
    EXTERNAL_IMPORT_LOCK_KIND,
    RECORD_ATTR,
    RECORD_SCHEMA,
    RESULT_SCHEMA,
    STATUS_NAME,
    ExternalImportVerificationError,
    measure_chroma_planes,
    verify_external_import,
)
from fisheye.intake.outcomes import (
    EXIT_DONE,
    EXIT_HELD,
    EXIT_REFUSED,
    IntakeHeld,
    IntakeRefused,
)
from fisheye.shared.acquisition_frame_clock import (
    EXTERNAL_FRAME_TABLE_SOURCE_KIND,
    AcquisitionFrameClockError,
    load_acquisition_frame_clock_source,
    load_published_acquisition_frame_clock,
    resolve_acquisition_frame_clock,
)
from fisheye.shared.intake_class import (
    INTAKE_CLASS_EXTERNAL,
    INTAKE_CLASS_SEALED,
    INTAKE_CLASSES,
)
from fisheye.shared.pixel_frame_authority import load_persisted_acquisition_camera_authority
from fisheye.shared.recording_import_receipt import (
    EXTERNAL_RECORDING_IMPORT_PRODUCER_ID,
    RecordingImportReceipt,
    recording_import_receipt_paths,
)
from fisheye.shared.recording_manifest_context import validate_recording_manifest_context
from fisheye.shared.recording_transfer_snapshot import (
    CONTROL_DIR,
    MARKER_NAME,
    TransferSnapshotError,
)
from fisheye.shared.source_recording_identity import (
    SESSION_ID_MINTING_PROFILE,
    load_source_recording_identity_claim,
    minted_session_id,
    recording_id_from_session_camera,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.utils import organize_transfer_recordings as organizer
from tests.unit.fisheye.test_fisheye_intake import FIXTURES, _stub_checkout, _tree
from tests.unit.fisheye.test_intake_external_inspect import (
    CAMERA_T0,
    HEADER,
    PROFILE,
    ROWS,
    SERIAL,
    STEP_NS,
    SYSTEM_T0,
    _blank,
    _camera_at_25_per_second,
    _camera_drop,
    _date_like_system_clock,
    _gap,
    _probe,
    _rows,
    _system_clock,
    _text_in,
    _two_extra_values,
    _write_table,
)

REPO = Path(__file__).resolve().parents[3]
OTHER_SERIAL = "2002744"
VIDEO_BYTES = b"placeholder video bytes"
MISSING_FACTS = (
    "acquisition_session_id", "camera_settings", "orange_version", "rig", "arena", "dish",
    "subject", "experiment_context",
)

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="the default chroma measurement decodes with ffmpeg",
)
not_root = pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")


@pytest.fixture(autouse=True)
def clean_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_checkout(monkeypatch)


# ---------------------------------------------------------------- helpers


def _folder(
    tmp_path: Path,
    rows: list[list[int]] | None = None,
    *,
    header: str = HEADER,
    serials: tuple[str, ...] = (SERIAL,),
    name: str = "2026_11_11_18_05_57",
    keyframes: bool = False,
) -> Path:
    folder = tmp_path / name
    folder.mkdir()
    for index, serial in enumerate(serials):
        (folder / f"Cam{serial}.mp4").write_bytes(VIDEO_BYTES + serial.encode())
        table = [list(row) for row in (_rows() if rows is None else rows)]
        for row in table:
            if isinstance(row[1], int):
                row[1] += index  # each camera has its own timestamps
        _write_table(folder / f"Cam{serial}_meta.csv", table, header)
        if keyframes:
            (folder / f"Cam{serial}_keyframe.csv").write_text("0\n30\n")
    return folder


def _store(tmp_path: Path) -> Path:
    # Current-source identity requires the store to be a "recordings" folder.
    store = tmp_path / "recordings"
    store.mkdir(exist_ok=True)
    return store


def _neutral(_path: Path, _probed) -> dict:
    return {"method": "stated_by_the_test", "frames_sampled": 3, "minimum": 128, "maximum": 128}


def _coloured(_path: Path, _probed) -> dict:
    return {"method": "stated_by_the_test", "frames_sampled": 3, "minimum": 96, "maximum": 171}


def _run(tmp_path: Path, folder: Path, *, attempt: str = "a1", probe=None, chroma=_neutral):
    return import_external(
        folder, PROFILE, store_root=_store(tmp_path), run_dir=tmp_path / "runs" / attempt,
        probe_video=probe or _probe(), measure_chroma=chroma,
    )


def _source_state(folder: Path) -> dict[str, tuple]:
    """Names, bytes, modes and modification times: what "as it was" means."""

    return {
        path.name: (
            ("link", os.readlink(path)) if path.is_symlink()
            else ("dir",) if path.is_dir()
            else (
                hashlib.sha256(path.read_bytes()).hexdigest() if os.access(path, os.R_OK) else None,
                stat.S_IMODE(path.lstat().st_mode),
                path.lstat().st_mtime_ns,
            )
        )
        for path in sorted(folder.iterdir())
    }


def _everything(root: Path) -> list[tuple[str, int, int]]:
    return sorted(
        (str(path.relative_to(root)), path.lstat().st_size, path.lstat().st_mtime_ns)
        for path in root.rglob("*")
    )


def _one(result) -> dict:
    (recording,) = result.to_json()["recordings"]
    return recording


def _root(recording: dict):
    return zarr.open_group(recording["zarr_path"], mode="r", use_consolidated=False)


def _manifest(recording: dict) -> dict:
    return json.loads((Path(recording["recording_dir"]) / "recording_manifest.json").read_text())


def _recording_dirs(store: Path) -> list[Path]:
    return sorted(path for path in store.iterdir() if path.name != ".transfer_intake")


def _refused(tmp_path: Path, folder: Path, *, under_claim: bool = False, **options) -> IntakeRefused:
    """The import is refused; the source is as it was and the store holds no recording."""

    store, before = _store(tmp_path), _source_state(folder)
    with pytest.raises(IntakeRefused) as caught:
        _run(tmp_path, folder, **options)
    assert _source_state(folder) == before
    assert _recording_dirs(store) == []
    if not under_claim:
        # Refused before the claim: no lock file and no run directory either.
        assert list(store.iterdir()) == [] and not (tmp_path / "runs").exists()
    return caught.value


def _does_not_fit(tmp_path: Path, folder: Path, problem: str, **options) -> IntakeRefused:
    error = _refused(tmp_path, folder, **options)
    assert error.code == "external_folder_does_not_fit_profile"
    assert problem in error.details["problem_codes"], error.details["problem_codes"]
    assert error.details["producer_profile_id"] == PROFILE
    return error


# ------------------------------------------------------------ a folder that fits


def test_a_rob_minimal_shaped_folder_becomes_one_recording_in_the_named_store(tmp_path) -> None:
    folder = _folder(tmp_path)
    (folder / "snapshot.png").write_bytes(b"not a camera file")
    table_sha256 = hashlib.sha256((folder / f"Cam{SERIAL}_meta.csv").read_bytes()).hexdigest()

    document = _run(tmp_path, folder).to_json()

    assert document["schema"] == RESULT_SCHEMA and document["status"] == "imported"
    assert document["intake_class"] == "external_unsealed_v1"
    assert document["producer_profile_id"] == PROFILE
    assert document["producer_profile_selection"] == (
        "chosen_by_the_person_starting_the_import_not_proven"
    )
    assert document["registered"] is False
    (recording,) = document["recordings"]
    session = minted_session_id(camera_serial=SERIAL, frame_table_sha256=table_sha256)
    assert recording["state"] == "imported"
    assert recording["session_uuid"] == session
    assert recording["recording_id"] == recording_id_from_session_camera(
        session_uuid=session, camera_id=SERIAL
    )

    # The store layout is the sealed route's: <session id>_Cam<camera id>.
    store = tmp_path / "recordings"
    recording_dir = store / f"{session}_Cam{SERIAL}"
    assert _recording_dirs(store) == [recording_dir]
    assert Path(recording["recording_dir"]) == recording_dir
    assert Path(recording["zarr_path"]) == (
        recording_dir / "zarr" / f"{recording_dir.name}_analysis.zarr"
    )
    assert sorted(path.name for path in (recording_dir / "cams").iterdir()) == [
        f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv",
    ]
    assert (recording_dir / "cams" / f"Cam{SERIAL}.mp4").read_bytes() == VIDEO_BYTES + SERIAL.encode()

    # The source names are gone only now; what the profile does not name stays.
    assert recording["source_names_retired"] == [f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv"]
    assert [path.name for path in folder.iterdir()] == ["snapshot.png"]
    assert document["names_left_in_source"] == ["snapshot.png"]

    status = json.loads((tmp_path / "runs" / "a1" / STATUS_NAME).read_text())
    assert status["status"] == "complete" and status["registry"] is None
    assert status["result"] == document


def test_the_analysis_root_states_the_identity_the_class_and_the_video(tmp_path) -> None:
    recording = _one(_run(tmp_path, _folder(tmp_path)))
    root, recording_dir = _root(recording), Path(recording["recording_dir"])
    attrs = dict(root.attrs)

    assert attrs["recording_id"] == recording["recording_id"]
    assert attrs["session_uuid"] == recording["session_uuid"]
    assert attrs["camera_id"] == SERIAL
    assert attrs["recording_path"] == str(recording_dir)
    assert attrs["intake_class"] == "external_unsealed_v1"
    assert attrs["producer_profile_id"] == PROFILE
    assert attrs["session_id_minting"] == recording["session_id_minting"]
    assert attrs["source_recording_identity_profile"] == "palette.source_recording_identity.v2"
    assert attrs["experiment_context_status"] == "absent"
    assert (attrs["recording_type"], attrs["recording_subtype"], attrs["behavior_mode"]) == (
        "behavior", "free", "free",
    )
    # The Zarr lies in <recording>/zarr/, where the training-store sealer looks.
    assert Path(recording["zarr_path"]).parent == recording_dir / "zarr"

    video = attrs["source_video_metadata"]
    assert video["schema_id"] == "palette.source_video_metadata.v2"
    assert video["layout"] == "single_video"
    assert video["locator"] == {
        "kind": "recording_relative", "relative_path": f"cams/Cam{SERIAL}.mp4",
    }
    assert (video["total_frames"], video["width"], video["height"]) == (ROWS, 6400, 6400)
    assert video["camera_id"] == SERIAL
    assert video["file_fingerprint"]["size_bytes"] == len(VIDEO_BYTES) + len(SERIAL)

    # The frame-domain record is written by its owner, from frame 0.
    _ownership, frame = load_persisted_acquisition_camera_authority(
        root, expected_camera_id=SERIAL
    )
    domain = frame.record.to_dict()["frame_domain"]
    assert domain["mode"] == "external_video_sequential_frame_index_v1"
    assert domain["first_frame_index"] == 0
    assert frame.record.source_total_frames == ROWS

    # No acquisition crop stream: the full stream is the only one.
    assert sorted(root["analysis/acquisition_video_streams/streams"].group_keys()) == ["full"]
    assert attrs["acquisition_crop_video_available"] is False
    # Neither attribute the registry would read a start date from.
    assert "session_start_iso8601_utc" not in attrs and "started_utc" not in attrs


def test_the_manifest_is_the_operator_form_the_context_check_accepts(tmp_path) -> None:
    recording = _one(_run(tmp_path, _folder(tmp_path)))
    manifest = _manifest(recording)

    validate_recording_manifest_context(manifest)  # unchanged, and it accepts the manifest
    assert set(manifest) == {
        "source_recording_identity_profile", "recording_id", "session_uuid", "camera_id",
        "recording_id_mapping_profile", "session_id_minting", "recording_name",
        "recording_type", "recording_subtype", "behavior_mode", "recording_context_origin",
        "artifact_schema_id", "intake_class", "producer_profile_id", "external_delivery",
        "video_streams",
    }
    assert manifest["recording_type"] == "behavior"
    assert manifest["recording_subtype"] == manifest["behavior_mode"] == "free"
    # A default of the route, never somebody's declaration.
    assert manifest["recording_context_origin"] == "external_route_default_not_declared"
    assert "context_source" not in manifest and "preflight" not in manifest
    assert manifest["artifact_schema_id"] == "video_only_v1"
    assert manifest["intake_class"] == "external_unsealed_v1"
    assert manifest["producer_profile_id"] == PROFILE
    assert manifest["recording_name"] == Path(recording["recording_dir"]).name
    assert manifest["recording_id"] == recording["recording_id"]
    assert manifest["video_streams"] == {
        "streams": {
            "full": {
                "output_kind": "full",
                "video": f"cams/Cam{SERIAL}.mp4",
                "frame_clock_metadata": f"cams/Cam{SERIAL}_meta.csv",
            }
        }
    }


def test_the_published_clock_is_the_profile_s_and_never_states_clock_realtime(tmp_path) -> None:
    recording = _one(_run(tmp_path, _folder(tmp_path)))
    root = _root(recording)
    resolved, source = load_published_acquisition_frame_clock(
        root, recording_dir=recording["recording_dir"]
    )

    assert resolved.record["source"]["kind"] == EXTERNAL_FRAME_TABLE_SOURCE_KIND
    assert resolved.row_count == ROWS and resolved.camera_id == SERIAL
    evidence = resolved.record["clock_semantic_evidence"]
    assert evidence["producer_profile"]["profile_id"] == PROFILE
    assert evidence["frame_table"]["sha256"] == recording["session_id_minting"]["frame_table_sha256"]
    assert evidence["frame_table"]["locator"] == f"cams/Cam{SERIAL}_meta.csv"
    system = resolved.record["clock_surfaces"]["system_timestamp_ns"]
    assert system["source_api"] == "clock_gettime(CLOCK_MONOTONIC_RAW)"
    assert not source.system_timestamp_valid.any() and source.camera_timestamp_valid.all()
    assert int(source.camera_timestamp_ns[0]) == CAMERA_T0

    # Nothing in the clock run, the root or the manifest states the wall clock.
    run = root[resolved.group_path]
    written = json.dumps(
        [dict(run.attrs), dict(root.attrs), resolved.record, _manifest(recording)], default=str
    )
    assert "CLOCK_REALTIME" not in written
    assert "CLOCK_MONOTONIC_RAW" in written


def test_the_identity_claim_names_the_minting_profile_and_what_it_was_minted_from(tmp_path) -> None:
    recording = _one(_run(tmp_path, _folder(tmp_path)))
    recording_dir = Path(recording["recording_dir"])
    claim_document = load_source_recording_identity_claim(
        recording_dir / "recording_manifest.json", Path(recording["zarr_path"])
    ).as_dict()

    assert claim_document["schema_id"] == "palette.source_recording_identity_claim.v2"
    assert claim_document["session_id_minting"] == {
        "profile": SESSION_ID_MINTING_PROFILE,
        "camera_serial": SERIAL,
        "frame_table_sha256": hashlib.sha256(
            (recording_dir / "cams" / f"Cam{SERIAL}_meta.csv").read_bytes()
        ).hexdigest(),
    }
    assert claim_document["identity"]["recording_id_mapping_profile"] == (
        "palette.source_recording_id.session_camera_sha256.v1"
    )
    (receipt_path,) = recording_import_receipt_paths(Path(recording["zarr_path"]))
    receipt = json.loads(receipt_path.read_text())
    assert receipt["identity_claim"] == claim_document


def test_the_receipt_binds_the_record_and_the_record_states_every_file(tmp_path) -> None:
    folder = _folder(tmp_path, keyframes=True)
    digests = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}
    recording = _one(_run(tmp_path, folder))
    record = dict(_root(recording).attrs)[RECORD_ATTR]
    receipt = RecordingImportReceipt.from_path(Path(recording["receipt_path"]))

    assert receipt.producer_id == EXTERNAL_RECORDING_IMPORT_PRODUCER_ID
    assert receipt.producer_id == "fisheye.intake.external_import.import_external"
    assert receipt.config_sha256 == canonical_json_sha256(record)
    assert receipt.config_sha256 == recording["external_intake_record_sha256"]
    assert receipt.receipt_sha256 == recording["receipt_sha256"]
    assert receipt.target_relative_path == f"zarr/{Path(recording['zarr_path']).name}"

    assert record["schema_id"] == RECORD_SCHEMA
    assert record["intake_class"] == "external_unsealed_v1"
    assert record["producer_profile_id"] == PROFILE
    assert record["producer_profile"]["source_commit"] == "34d0021260ce8ef690004f34bd078de2e7ee7a33"
    # The video's full sha256, measured at import, is bound through the record.
    assert record["files"]["video"]["sha256"] == digests[f"Cam{SERIAL}.mp4"]
    assert record["facts"]["video"]["value"]["sha256"] == digests[f"Cam{SERIAL}.mp4"]
    assert record["facts"]["video"]["value"]["sha256_status"] == "measured"
    assert recording["video_sha256"] == digests[f"Cam{SERIAL}.mp4"]
    assert record["files"]["frame_table"]["sha256"] == digests[f"Cam{SERIAL}_meta.csv"]
    assert record["files"]["keyframes"]["sha256"] == digests[f"Cam{SERIAL}_keyframe.csv"]
    assert {item["materialization"] for item in record["files"].values()} == {"hard_link"}
    assert record["frame_clock"]["source_kind"] == EXTERNAL_FRAME_TABLE_SOURCE_KIND
    assert record["acquisition_frame"] == {
        "ref": receipt.acquisition_frame_ref, "sha256": receipt.acquisition_frame_sha256,
    }

    # Every file in the store is read-only and is the store's alone now.
    for item in record["files"].values():
        info = (Path(recording["recording_dir"]) / item["relative_path"]).lstat()
        assert stat.S_IMODE(info.st_mode) & 0o222 == 0
        assert info.st_uid == os.geteuid() and info.st_nlink == 1
    assert verify_external_import(recording["zarr_path"])["receipt_sha256"] == receipt.receipt_sha256


def test_every_fact_the_producer_does_not_write_is_stored_as_missing(tmp_path) -> None:
    recording = _one(_run(tmp_path, _folder(tmp_path)))
    attrs = dict(_root(recording).attrs)
    record = attrs[RECORD_ATTR]

    for name in MISSING_FACTS:
        assert record["facts"][name]["origin"] == "missing", name
        assert record["facts"][name]["reason"] == "not_written_by_this_producer", name
    assert record["dish_geometry"] == {
        "origin": "missing", "reason": "not_written_by_this_producer",
    }
    # The keyframe file did not come with this folder: missing, with a reason.
    assert record["files"]["keyframes"] == {
        "origin": "missing", "reason": "not_in_the_delivered_folder",
    }
    assert record["facts"]["camera_serial"]["origin"] == "read_from_source_file"
    assert record["facts"]["frame_continuity"]["origin"] == "measured_by_palette"
    assert record["facts"]["recording_start"]["value"]["epoch_status"] == (
        "producer_passthrough_epoch_not_established"
    )
    assert record["recording_context"] == {
        "recording_type": "behavior", "recording_subtype": "free", "behavior_mode": "free",
        "origin": "external_route_default_not_declared",
    }
    assert record["delivery"]["dated_folder_name"] == "2026_11_11_18_05_57"
    # No default stands in for a missing fact on the root or in the manifest.
    for name in ("rig_id", "arena_id", "dish_design", "genotype", "dpf_at_acquisition",
                 "orange_session_id", "zebrobot_subject_reference", "data_origin"):
        assert name not in attrs and name not in _manifest(recording), name
    assert record["not_done_by_this_import"] == [
        "registry_row_and_registration", "dish_geometry",
        "any_behavior_run", "metazebrobot_lookup_or_usage_link",
    ]


def test_the_pixel_record_states_the_contract_the_range_tag_and_the_chroma(tmp_path) -> None:
    recording = _one(_run(tmp_path, _folder(tmp_path)))
    pixels = dict(_root(recording).attrs)[RECORD_ATTR]["pixels"]

    assert pixels["pixel_contract_name"] == "orange_rob_minimal_abgr_encoder_luma_uint8_v1"
    assert pixels["container_colour_range_tag"] == {
        "origin": "measured_by_palette", "value": "tv",
        "source": "video_container_metadata_not_a_decode",
    }
    chroma = pixels["chroma"]
    assert chroma["origin"] == "measured_by_palette"
    assert chroma["value"] == {
        "method": "stated_by_the_test", "frames_sampled": 3, "minimum": 128, "maximum": 128,
        "neutral_value": 128, "tolerance": 0, "planes_neutral": True,
    }
    assert "frames that were not sampled were not measured" in chroma["meaning"]


def test_two_cameras_in_one_folder_are_two_recordings_linked_by_the_delivery(tmp_path) -> None:
    folder = _folder(tmp_path, serials=(SERIAL, OTHER_SERIAL))
    document = _run(tmp_path, folder).to_json()
    recordings = {item["camera_serial"]: item for item in document["recordings"]}

    assert set(recordings) == {SERIAL, OTHER_SERIAL}
    # Each camera has its own minted session id; the delivery field links them.
    assert recordings[SERIAL]["session_uuid"] != recordings[OTHER_SERIAL]["session_uuid"]
    assert recordings[SERIAL]["recording_id"] != recordings[OTHER_SERIAL]["recording_id"]
    deliveries = [_manifest(item)[DELIVERY_ATTR] for item in recordings.values()]
    assert deliveries[0] == deliveries[1] == document[DELIVERY_ATTR]
    assert deliveries[0]["camera_ids"] == [SERIAL, OTHER_SERIAL]
    assert deliveries[0]["delivery_id"].startswith("external_delivery_")
    assert deliveries[0]["source_folder_name"] == folder.name
    assert list(folder.iterdir()) == []
    for serial, item in recordings.items():
        assert dict(_root(item).attrs)["camera_id"] == serial
        assert dict(_root(item).attrs)[RECORD_ATTR]["delivery"] == deliveries[0]


def test_the_camera_id_is_always_the_serial_in_the_file_name(tmp_path) -> None:
    """The entry point takes no camera id. The serial in the file name is the
    camera id everywhere it is written, and a frame table named for another
    serial than its video is refused."""

    import inspect

    assert "camera_id" not in inspect.signature(import_external).parameters
    recording = _one(_run(tmp_path, _folder(tmp_path)))
    root = _root(recording)
    assert dict(root.attrs)["camera_id"] == SERIAL
    assert _manifest(recording)["camera_id"] == SERIAL
    assert recording["session_id_minting"]["camera_serial"] == SERIAL
    assert resolve_acquisition_frame_clock(root).camera_id == SERIAL

    other = tmp_path / "other"
    other.mkdir()
    folder = _folder(other, name="mismatched")
    (folder / f"Cam{SERIAL}_meta.csv").rename(folder / f"Cam{OTHER_SERIAL}_meta.csv")
    error = _does_not_fit(other, folder, "frame_table_missing")
    assert "camera_file_without_video" in error.details["problem_codes"]


# ------------------------------------------------------------ replay, resume, concurrency


def test_importing_a_second_copy_gives_the_same_ids_and_changes_nothing(tmp_path) -> None:
    folder = _folder(tmp_path)
    copy = Path(shutil.copytree(folder, tmp_path / "a_second_copy"))
    first = _one(_run(tmp_path, folder))
    store = tmp_path / "recordings"
    before, copy_before = _tree(store), _source_state(copy)

    document = _run(tmp_path, copy, attempt="a2").to_json()

    assert document["status"] == "already_imported"
    (second,) = document["recordings"]
    assert second["state"] == "already_imported"
    for name in ("recording_id", "session_uuid", "receipt_sha256", "zarr_path", "video_sha256"):
        assert second[name] == first[name], name
    assert _tree(store) == before
    assert len(recording_import_receipt_paths(Path(first["zarr_path"]))) == 1
    # The copy is another file, not the store's: it is left where it lies.
    assert _source_state(copy) == copy_before
    assert second["source_names_retired"] == []
    assert second["source_names_left"] == [f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv"]
    assert second["files_checked_by"] == "size_and_modification_time"


def test_a_copy_whose_video_is_another_size_is_refused_on_replay(tmp_path) -> None:
    folder = _folder(tmp_path)
    copy = Path(shutil.copytree(folder, tmp_path / "a_second_copy"))
    (copy / f"Cam{SERIAL}.mp4").write_bytes(b"another video altogether")
    _run(tmp_path, folder)
    store = tmp_path / "recordings"
    before, copy_before = _tree(store), _source_state(copy)

    with pytest.raises(IntakeRefused) as caught:
        _run(tmp_path, copy, attempt="a2")
    assert caught.value.code == "external_source_differs_from_imported_recording"
    assert _tree(store) == before and _source_state(copy) == copy_before


def test_a_failed_import_leaves_the_source_as_it_was_and_a_retry_finishes(
    tmp_path, monkeypatch
) -> None:
    from fisheye.shared import acquisition_frame_clock as clock

    folder = _folder(tmp_path, keyframes=True)
    before = _source_state(folder)

    def broken(*_args, **_kwargs):
        raise RuntimeError("the store went away")

    with monkeypatch.context() as patch:
        patch.setattr(clock, "publish_acquisition_frame_clock", broken)
        with pytest.raises(RuntimeError, match="the store went away"):
            _run(tmp_path, folder)

    # Same names, same bytes, same modes: the source is as it was.
    assert _source_state(folder) == before
    store = tmp_path / "recordings"
    (partial,) = _recording_dirs(store)
    assert recording_import_receipt_paths(next((partial / "zarr").glob("*.zarr"))) == ()
    status = json.loads((tmp_path / "runs" / "a1" / STATUS_NAME).read_text())
    assert status["status"] == "failed" and status["error"] == "the store went away"

    recording = _one(_run(tmp_path, folder, attempt="a2"))
    assert recording["state"] == "imported"
    assert list(folder.iterdir()) == []
    assert verify_external_import(recording["zarr_path"])["recording_id"] == recording["recording_id"]


def test_a_retirement_that_did_not_start_is_finished_by_the_next_attempt(
    tmp_path, monkeypatch
) -> None:
    folder = _folder(tmp_path)
    names = sorted(path.name for path in folder.iterdir())

    def killed(*_args, **_kwargs):
        raise RuntimeError("killed before the first source name went")

    with monkeypatch.context() as patch:
        patch.setattr(organizer, "_retire_source_file", killed)
        with pytest.raises(RuntimeError, match="killed"):
            _run(tmp_path, folder)

    # The receipt is published and verified; the source names are still there.
    store = tmp_path / "recordings"
    (recording_dir,) = _recording_dirs(store)
    zarr_path = next((recording_dir / "zarr").glob("*.zarr"))
    assert len(recording_import_receipt_paths(zarr_path)) == 1
    assert sorted(path.name for path in folder.iterdir()) == names
    before = _tree(store)

    recording = _one(_run(tmp_path, folder, attempt="a2"))
    assert recording["state"] == "already_imported"
    # The names are the store's own files (the same inode), so they go now.
    assert recording["source_names_retired"] == [f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv"]
    assert list(folder.iterdir()) == [] and _tree(store) == before


def test_one_camera_failing_keeps_every_source_name_until_all_are_imported(
    tmp_path, monkeypatch
) -> None:
    from fisheye.shared import acquisition_frame_clock as clock

    folder = _folder(tmp_path, serials=(SERIAL, OTHER_SERIAL))
    names = sorted(path.name for path in folder.iterdir())
    publish, calls = clock.publish_acquisition_frame_clock, []

    def second_fails(root, source):
        calls.append(source.camera_id)
        if len(calls) == 2:
            raise RuntimeError("the second camera's clock was not written")
        return publish(root, source)

    with monkeypatch.context() as patch:
        patch.setattr(clock, "publish_acquisition_frame_clock", second_fails)
        with pytest.raises(RuntimeError, match="second camera"):
            _run(tmp_path, folder)

    # One camera is imported; no source name of either camera has gone.
    assert sorted(path.name for path in folder.iterdir()) == names
    receipts = [
        len(recording_import_receipt_paths(next((path / "zarr").glob("*.zarr"))))
        for path in _recording_dirs(tmp_path / "recordings")
    ]
    assert sorted(receipts) == [0, 1]

    document = _run(tmp_path, folder, attempt="a2").to_json()
    states = {item["camera_serial"]: item["state"] for item in document["recordings"]}
    assert states == {calls[0]: "already_imported", calls[1]: "imported"}
    assert list(folder.iterdir()) == []


def test_a_second_concurrent_attempt_is_held_and_leaves_no_new_file(tmp_path) -> None:
    folder = _folder(tmp_path)
    copy = Path(shutil.copytree(folder, tmp_path / "a_second_copy"))
    entered, release = threading.Event(), threading.Event()
    outcome: dict = {}

    def slow_chroma(path, probed):
        entered.set()
        assert release.wait(60)
        return _neutral(path, probed)

    def first() -> None:
        try:
            outcome["result"] = _run(tmp_path, folder, chroma=slow_chroma)
        except BaseException as exc:  # reported by the assertion below
            outcome["error"] = exc

    worker = threading.Thread(target=first)
    worker.start()
    try:
        assert entered.wait(60)
        before = _everything(tmp_path)
        with pytest.raises(IntakeHeld) as held:
            _run(tmp_path, copy, attempt="a2")
        assert _everything(tmp_path) == before
        assert held.value.holder["pid"] == os.getpid()
        assert held.value.lock_path.endswith(EXTERNAL_IMPORT_LOCK_KIND)
        assert not (tmp_path / "runs" / "a2").exists()
    finally:
        release.set()
        worker.join(120)
    assert "error" not in outcome, outcome.get("error")
    assert _one(outcome["result"])["state"] == "imported"


# ------------------------------------------------------------ the profile's rules, at the entry point


def _uneven_step(rows):
    for row in rows[20:]:
        row[1] += int(STEP_NS * 0.6)  # one step of 1.6 periods: neither doubled nor nominal
    return rows


def _equal_consecutive_camera_times(rows):
    rows[21][1] = rows[20][1]
    return rows


@pytest.mark.parametrize(
    "mutate, frames, problem",
    [
        pytest.param(_camera_drop, ROWS, "camera_timestamp_step_out_of_tolerance",
                     id="doubled_camera_step"),
        pytest.param(_uneven_step, ROWS, "camera_timestamp_step_out_of_tolerance",
                     id="uneven_camera_step"),
        pytest.param(_camera_at_25_per_second, ROWS, "camera_rate_differs_from_video_frame_rate",
                     id="camera_rate_differs_from_the_video"),
        pytest.param(_equal_consecutive_camera_times, ROWS, "camera_timestamp_not_increasing",
                     id="equal_consecutive_camera_timestamps"),
        pytest.param(_blank(2), ROWS, "system_timestamp_missing", id="timestamp_sys_blank"),
        pytest.param(_system_clock(lambda _i: -5), ROWS, "system_timestamp_negative",
                     id="timestamp_sys_negative"),
        pytest.param(_system_clock(lambda i: SYSTEM_T0 - i * STEP_NS), ROWS,
                     "system_timestamp_decreases", id="timestamp_sys_decreasing"),
        pytest.param(_date_like_system_clock, ROWS, "system_timestamp_is_a_date",
                     id="timestamp_sys_date_like"),
        pytest.param(_blank(3), ROWS, "frame_table_value_missing", id="ptp_offset_blank"),
        pytest.param(_text_in(3), ROWS, "frame_table_value_not_an_integer", id="ptp_offset_text"),
        pytest.param(_two_extra_values, ROWS, "frame_table_row_width_mismatch",
                     id="extra_values_in_a_row"),
        pytest.param(lambda rows: rows, ROWS + 1, "frame_count_mismatch",
                     id="row_count_differs_from_the_video"),
        pytest.param(_gap, ROWS - 1, "frame_id_gap", id="frame_id_gap"),
    ],
)
def test_a_frame_table_that_breaks_a_rule_of_the_profile_is_refused_at_import(
    tmp_path, mutate, frames, problem
) -> None:
    _does_not_fit(tmp_path, _folder(tmp_path, mutate(_rows())), problem, probe=_probe(frames))


def test_a_wrong_header_is_refused_at_import(tmp_path) -> None:
    folder = _folder(tmp_path, header="frame_id,timestamp,timestamp_sys")
    _does_not_fit(tmp_path, folder, "frame_table_header_mismatch")


def test_a_trailing_blank_line_is_refused_at_import(tmp_path) -> None:
    folder = _folder(tmp_path)
    table = folder / f"Cam{SERIAL}_meta.csv"
    table.write_bytes(table.read_bytes() + b"\n")
    _does_not_fit(tmp_path, folder, "frame_table_row_width_mismatch")


@pytest.mark.parametrize("linked", [".mp4", "_meta.csv", "_keyframe.csv"])
def test_a_camera_file_that_is_a_symbolic_link_is_refused_at_import(tmp_path, linked) -> None:
    folder = _folder(tmp_path, keyframes=True)
    name = f"Cam{SERIAL}{linked}"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (folder / name).rename(elsewhere / name)
    (folder / name).symlink_to(elsewhere / name)
    _does_not_fit(tmp_path, folder, "camera_file_is_a_symbolic_link")
    assert (elsewhere / name).exists()


@pytest.mark.parametrize(
    "name", [MARKER_NAME, CONTROL_DIR, "recording_session.json", "ptp_sync_summary.json"]
)
def test_a_folder_that_holds_a_sealed_recording_s_files_is_refused_at_import(tmp_path, name) -> None:
    folder = _folder(tmp_path)
    if name == CONTROL_DIR:
        (folder / name).mkdir()
    else:
        (folder / name).write_text("{}")
    error = _does_not_fit(tmp_path, folder, "belongs_on_the_sealed_route")
    assert name in json.dumps(error.details["problems"])


def test_the_external_route_refuses_a_sealed_delivery(tmp_path) -> None:
    session = Path(shutil.copytree(FIXTURES / "encoded_rolling", tmp_path / "staging" / "sealed"))
    before = _tree(session)
    error = _does_not_fit(tmp_path, session, "belongs_on_the_sealed_route")
    assert "no_camera_video" in error.details["problem_codes"]
    assert _tree(session) == before


def test_the_sealed_route_still_refuses_the_fixture(tmp_path) -> None:
    """Before the import, the sealed route finds no delivery in the folder and
    its organizer refuses it. After it, the sealed clock loader refuses the
    recording in the store."""

    staging = tmp_path / "staging"
    staging.mkdir()
    folder = _folder(staging)
    store = _store(tmp_path)

    found = discover(staging, store, registry=tmp_path / "no_registry.sqlite").to_json()
    assert found["targets"] == [] and found["refused_markers"] == []
    assert found["legacy_markers"] == []
    with pytest.raises(TransferSnapshotError):
        organizer.build_transfer_organization_plan(folder, destination_root=store)

    recording = _one(_run(tmp_path, folder))
    with pytest.raises(AcquisitionFrameClockError, match="producer profile"):
        load_acquisition_frame_clock_source(
            Path(recording["recording_dir"]),
            camera_id=SERIAL,
            video_path=Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}.mp4",
            expected_frame_count=ROWS,
        )


# ------------------------------------------------------------ what cannot be read is refused


@not_root
def test_a_frame_table_that_cannot_be_opened_is_refused_at_import(tmp_path) -> None:
    folder = _folder(tmp_path)
    table = folder / f"Cam{SERIAL}_meta.csv"
    table.chmod(0)
    try:
        _does_not_fit(tmp_path, folder, "frame_table_unreadable")
    finally:
        table.chmod(0o644)


def test_a_frame_table_that_cannot_be_decoded_is_refused_at_import(tmp_path) -> None:
    folder = _folder(tmp_path)
    table = folder / f"Cam{SERIAL}_meta.csv"
    table.write_bytes(table.read_bytes() + b"40,\xff\xfe,1,-480\n")
    _does_not_fit(tmp_path, folder, "frame_table_unreadable", probe=_probe(ROWS + 1))


def test_a_video_the_probe_cannot_read_is_refused_at_import(tmp_path) -> None:
    _does_not_fit(tmp_path, _folder(tmp_path), "video_unreadable", probe=lambda _path: {})


@not_root
def test_a_video_that_cannot_be_opened_is_refused_at_import(tmp_path) -> None:
    """The test's probe does not open the file; the checksum does, under the claim."""

    folder = _folder(tmp_path)
    video = folder / f"Cam{SERIAL}.mp4"
    video.chmod(0)
    try:
        error = _refused(tmp_path, folder, under_claim=True)
    finally:
        video.chmod(0o644)
    assert error.code == "external_source_unreadable"


@not_root
def test_a_folder_that_cannot_be_listed_is_refused_at_import(tmp_path) -> None:
    folder = _folder(tmp_path)
    store = _store(tmp_path)
    folder.chmod(0)
    try:
        with pytest.raises(IntakeRefused) as caught:
            _run(tmp_path, folder)
    finally:
        folder.chmod(0o755)
    assert caught.value.code in {"external_source_unreadable", "external_source_not_a_folder"}
    assert list(store.iterdir()) == []


def test_a_path_that_is_not_a_folder_is_refused_at_import(tmp_path) -> None:
    store = _store(tmp_path)
    with pytest.raises(IntakeRefused) as caught:
        _run(tmp_path, tmp_path / "no_such_folder")
    assert caught.value.code == "external_source_not_a_folder"
    assert list(store.iterdir()) == []


def test_a_file_that_changes_between_the_inspection_and_the_checksum_is_refused(tmp_path) -> None:
    """The video is rewritten after the inspection and the chroma measurement
    read it: the checksum would bind bytes nothing was measured on."""

    folder = _folder(tmp_path)
    video = folder / f"Cam{SERIAL}.mp4"

    def rewriting_chroma(path, probed):
        video.write_bytes(b"another video, written during the import")
        return _neutral(path, probed)

    store = _store(tmp_path)
    with pytest.raises(IntakeRefused) as caught:
        _run(tmp_path, folder, chroma=rewriting_chroma)
    assert caught.value.code == "external_source_changed_during_import"
    assert _recording_dirs(store) == []


# ------------------------------------------------------------ pixels


def test_a_video_with_colour_in_its_chroma_planes_is_refused(tmp_path) -> None:
    error = _refused(tmp_path, _folder(tmp_path), under_claim=True, chroma=_coloured)
    assert error.code == "external_video_chroma_not_neutral"
    assert error.details["chroma"]["minimum"] == 96 and error.details["chroma"]["maximum"] == 171
    assert error.details["chroma"]["planes_neutral"] is False
    assert "orange_rob_minimal_abgr_encoder_luma_uint8_v1" in str(error)


@pytest.mark.parametrize("low, high", [(127, 128), (128, 129)])
def test_one_chroma_sample_off_neutral_is_colour(tmp_path, low, high) -> None:
    def barely(_path, _probed):
        return {"method": "stated_by_the_test", "frames_sampled": 1, "minimum": low, "maximum": high}

    error = _refused(tmp_path, _folder(tmp_path), under_claim=True, chroma=barely)
    assert error.code == "external_video_chroma_not_neutral"


def test_a_chroma_measurement_that_measured_nothing_is_a_fault_not_a_pass(tmp_path) -> None:
    folder, store = _folder(tmp_path), _store(tmp_path)
    with pytest.raises(RuntimeError, match="no minimum, maximum and frame count"):
        _run(tmp_path, folder, chroma=lambda _path, _probed: {"frames_sampled": 0})
    assert _recording_dirs(store) == []


def test_the_default_chroma_measurement_reads_only_planar_420(tmp_path) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(VIDEO_BYTES)
    with pytest.raises(IntakeRefused) as caught:
        measure_chroma_planes(video, {"pix_fmt": "yuv444p", "width": 64, "height": 64})
    assert caught.value.code == "external_video_pixel_format_not_supported"


def test_a_missing_ffmpeg_is_a_fault_of_the_computer_not_a_refusal(tmp_path, monkeypatch) -> None:
    def no_ffmpeg(*_args, **_kwargs):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(subprocess, "run", no_ffmpeg)
    with pytest.raises(RuntimeError, match="ffmpeg is not installed"):
        measure_chroma_planes(
            tmp_path / "v.mp4",
            {"pix_fmt": "yuv420p", "width": 64, "height": 64, "duration_seconds": 1.0},
        )


GREY_SOURCE = "color=c=gray:s=64x64:r=30"
CARD_SOURCE = "testsrc=s=64x64:r=30"


def _encode(path: Path, source: str) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", source,
         "-frames:v", str(ROWS), "-pix_fmt", "yuv420p", "-c:v", "mpeg4", str(path)],
        check=True, capture_output=True, timeout=120,
    )


@needs_ffmpeg
def test_the_default_measurement_finds_a_grey_video_neutral_and_a_test_card_coloured(
    tmp_path,
) -> None:
    from fisheye.shared.import_video_metadata import probe_ffprobe_video_metadata

    grey, card = tmp_path / "grey.mp4", tmp_path / "card.mp4"
    _encode(grey, GREY_SOURCE)
    _encode(card, CARD_SOURCE)

    measured = measure_chroma_planes(grey, probe_ffprobe_video_metadata(grey))
    assert measured["method"] == CHROMA_METHOD and measured["pixel_format"] == "yuv420p"
    assert measured["frames_sampled"] == 3
    assert (measured["minimum"], measured["maximum"]) == (128, 128)
    assert [sample["at_fraction_of_duration"] for sample in measured["samples"]] == [0.0, 0.5, 0.95]

    coloured = measure_chroma_planes(card, probe_ffprobe_video_metadata(card))
    assert coloured["minimum"] < 128 < coloured["maximum"]


@needs_ffmpeg
def test_a_video_ffmpeg_cannot_decode_is_refused_by_the_default_measurement(tmp_path) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(VIDEO_BYTES)
    with pytest.raises(IntakeRefused) as caught:
        measure_chroma_planes(
            video, {"pix_fmt": "yuv420p", "width": 64, "height": 64, "duration_seconds": 1.0}
        )
    assert caught.value.code == "external_video_undecodable"


@needs_ffmpeg
def test_a_real_video_imports_with_the_default_probe_and_chroma_measurement(tmp_path) -> None:
    """The whole path with nothing supplied by the test: ffprobe reads the
    container, ffmpeg decodes the chroma planes."""

    folder = tmp_path / "real"
    folder.mkdir()
    _encode(folder / f"Cam{SERIAL}.mp4", GREY_SOURCE)
    _write_table(folder / f"Cam{SERIAL}_meta.csv", _rows())

    result = import_external(
        folder, PROFILE, store_root=_store(tmp_path), run_dir=tmp_path / "runs" / "real"
    )
    recording = _one(result)
    record = dict(_root(recording).attrs)[RECORD_ATTR]
    assert record["pixels"]["chroma"]["value"]["method"] == CHROMA_METHOD
    assert record["pixels"]["chroma"]["value"]["frames_sampled"] == 3
    assert record["pixels"]["chroma"]["value"]["planes_neutral"] is True
    assert record["facts"]["video"]["value"]["frame_count"] == ROWS
    assert dict(_root(recording).attrs)["source_video_metadata"]["total_frames"] == ROWS

    coloured = tmp_path / "coloured"
    coloured.mkdir()
    _encode(coloured / f"Cam{OTHER_SERIAL}.mp4", CARD_SOURCE)
    _write_table(coloured / f"Cam{OTHER_SERIAL}_meta.csv", _rows())
    with pytest.raises(IntakeRefused) as caught:
        import_external(
            coloured, PROFILE, store_root=_store(tmp_path), run_dir=tmp_path / "runs" / "coloured"
        )
    assert caught.value.code == "external_video_chroma_not_neutral"
    assert sorted(path.name for path in coloured.iterdir()) == [
        f"Cam{OTHER_SERIAL}.mp4", f"Cam{OTHER_SERIAL}_meta.csv",
    ]


def test_the_container_reading_the_inspection_judged_is_the_one_written(
    tmp_path, monkeypatch
) -> None:
    """The import hands the owner the container reading it inspected; the
    owner does not probe the container a second time."""

    from fisheye.shared import import_video_metadata as video_metadata
    from fisheye.utils import import_recording_analysis as importer

    def second_probe(_path):
        raise AssertionError("the container was probed a second time")

    monkeypatch.setattr(video_metadata, "_probe_ffprobe", second_probe)
    reading = {"width": 320, "height": 240, "total_frames": ROWS, "fps": 30.0,
               "codec": "hevc", "pix_fmt": "yuv420p", "video_color_range": "pc"}
    recording = _one(_run(tmp_path, _folder(tmp_path), probe=lambda _path: dict(reading)))
    attrs = dict(_root(recording).attrs)
    assert (attrs["width"], attrs["height"], attrs["video_color_range"]) == (320, 240, "pc")
    assert attrs["source_video_metadata"]["metadata_authority"]["field_sources"] == {
        "width": "ffprobe", "height": "ffprobe", "total_frames": "ffprobe", "fps": "ffprobe",
    }
    assert attrs[RECORD_ATTR]["pixels"]["container_colour_range_tag"]["value"] == "pc"

    # Without the reading the owner probes as before, and a clip collection
    # takes none.
    with pytest.raises(AssertionError, match="probed a second time"):
        video_metadata.probe_video_metadata(tmp_path / "v.mp4")
    assert video_metadata.probe_video_metadata(
        tmp_path / "v.mp4", container_metadata=reading
    )["total_frames"] == ROWS
    clipped = importer.RecordingAnalysisPlan(
        recording_dir=tmp_path, h5_path=None, cam_video=None, zarr_path=tmp_path / "a.zarr",
        recording_layout=importer.SOURCE_VIDEO_COLLECTION_LAYOUT,
    )
    with pytest.raises(ValueError, match="single source video only"):
        importer.apply_video_metadata(clipped, overwrite=False, container_metadata=reading)


# ------------------------------------------------------------ storage


def test_a_file_that_cannot_be_linked_is_copied_and_the_record_says_so(tmp_path, monkeypatch) -> None:
    folder = _folder(tmp_path)
    video_bytes = (folder / f"Cam{SERIAL}.mp4").read_bytes()
    link = os.link

    def another_filesystem(source, destination, **kwargs):
        if Path(source).parent == folder:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return link(source, destination, **kwargs)

    monkeypatch.setattr(os, "link", another_filesystem)
    recording = _one(_run(tmp_path, folder))

    files = dict(_root(recording).attrs)[RECORD_ATTR]["files"]
    assert files["video"]["materialization"] == "copy_across_filesystems"
    assert files["frame_table"]["materialization"] == "copy_across_filesystems"
    stored = Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}.mp4"
    assert stored.read_bytes() == video_bytes and stat.S_IMODE(stored.lstat().st_mode) & 0o222 == 0
    # The source goes only after the copy's checksum was verified in the store.
    assert list(folder.iterdir()) == []
    assert not list((Path(recording["recording_dir"]) / "cams").glob("*.intake-partial"))


def test_a_source_file_of_another_user_is_refused_not_linked(tmp_path, monkeypatch) -> None:
    folder = _folder(tmp_path)
    real = os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: real + 1)
    error = _refused(tmp_path, folder)
    assert error.code == "external_source_owned_by_another_user"
    assert error.details["files"] == [f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv"]


def test_the_store_root_is_named_and_must_be_a_scratch_recordings_folder(
    tmp_path, monkeypatch
) -> None:
    folder = _folder(tmp_path)

    def refused(store_root) -> str:
        with pytest.raises(IntakeRefused) as caught:
            import_external(folder, PROFILE, store_root=store_root, run_dir=tmp_path / "runs" / "x",
                            probe_video=_probe(), measure_chroma=_neutral)
        return caught.value.code

    assert refused(None) == "external_store_root_required"
    assert refused(tmp_path / "recordings") == "external_store_root_missing"  # never created
    plain = tmp_path / "somewhere"
    plain.mkdir()
    assert refused(plain) == "external_store_root_not_under_recordings"
    # The retired store is refused by its path, mounted here or not.
    assert refused("/nvme1/recordings") == "retired_destination_root"
    assert refused("/nvme1/recordings/not_a_folder_on_any_machine") == "retired_destination_root"
    link = tmp_path / "linked"
    link.symlink_to(_store(tmp_path))
    assert refused(link) == "external_store_root_is_a_link"
    assert refused(folder) == "external_store_root_not_under_recordings"

    # A folder inside the lab's store is not a store root. (The constant is
    # pointed at a folder under tmp_path: no test names the lab's real store.)
    lab = tmp_path / "lab" / "recordings"
    (lab / "inside").mkdir(parents=True)
    monkeypatch.setattr(delivery, "DEFAULT_DESTINATION_ROOT", lab)
    assert refused(lab / "inside") == "external_store_root_inside_the_lab_store"
    assert sorted(path.name for path in folder.iterdir()) == [
        f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv",
    ]
    assert list(lab.rglob("*")) == [lab / "inside"] and not (tmp_path / "runs").exists()


def test_the_lab_store_itself_takes_an_external_import(tmp_path, monkeypatch) -> None:
    """The first-import step: the store the sealed route writes to is a store
    root for this route too. The constant is pointed at a folder under
    tmp_path; no test names the lab's real store."""

    lab = tmp_path / "lab" / "recordings"
    lab.mkdir(parents=True)
    monkeypatch.setattr(delivery, "DEFAULT_DESTINATION_ROOT", lab)
    folder = _folder(tmp_path)
    result = import_external(
        folder, PROFILE, store_root=lab, run_dir=tmp_path / "runs" / "lab",
        probe_video=_probe(), measure_chroma=_neutral,
    )
    recording, document = _one(result), result.to_json()
    assert document["status"] == "imported" and document["store_root"] == str(lab)
    assert Path(recording["recording_dir"]).parent == lab
    assert list(folder.iterdir()) == []
    assert verify_external_import(recording["zarr_path"])["files_checked_by"] == "sha256"


def test_the_source_and_the_run_directory_must_lie_outside_the_store(tmp_path) -> None:
    store = _store(tmp_path)
    inside = _folder(store, name="delivered_into_the_store")
    with pytest.raises(IntakeRefused) as caught:
        _run(tmp_path, inside)
    assert caught.value.code == "external_source_inside_store"

    folder = _folder(tmp_path)
    for run_dir in (store / "run", folder / "run"):
        with pytest.raises(IntakeRefused, match="separate from the source and the store"):
            import_external(folder, PROFILE, store_root=store, run_dir=run_dir,
                            probe_video=_probe(), measure_chroma=_neutral)
    existing = tmp_path / "runs" / "taken"
    existing.mkdir(parents=True)
    with pytest.raises(IntakeRefused, match="already exists"):
        import_external(folder, PROFILE, store_root=store, run_dir=existing,
                        probe_video=_probe(), measure_chroma=_neutral)
    assert _recording_dirs(store) == [inside]


def test_a_checkout_with_uncommitted_changes_is_refused(tmp_path, monkeypatch) -> None:
    from fisheye.shared import run_provenance

    monkeypatch.setattr(
        run_provenance, "git_identity", lambda **_: {"git_sha": "a" * 40, "git_dirty": True}
    )
    error = _refused(tmp_path, _folder(tmp_path))
    assert error.code == "external_import_dirty_checkout"


# ------------------------------------------------------------ verification


def _imported(tmp_path: Path) -> dict:
    return _one(_run(tmp_path, _folder(tmp_path)))


def test_a_changed_record_no_longer_verifies(tmp_path) -> None:
    recording = _imported(tmp_path)
    root = zarr.open_group(recording["zarr_path"], mode="r+", use_consolidated=False)
    record = dict(root.attrs)[RECORD_ATTR]
    record["intake_class"] = INTAKE_CLASS_SEALED
    root.attrs[RECORD_ATTR] = record
    with pytest.raises(ExternalImportVerificationError, match="not the one the receipt binds"):
        verify_external_import(recording["zarr_path"])


def test_a_changed_class_on_the_root_no_longer_verifies(tmp_path) -> None:
    recording = _imported(tmp_path)
    root = zarr.open_group(recording["zarr_path"], mode="r+", use_consolidated=False)
    root.attrs["intake_class"] = INTAKE_CLASS_SEALED
    with pytest.raises(ExternalImportVerificationError, match="intake_class differs"):
        verify_external_import(recording["zarr_path"])


def test_a_store_file_that_became_writable_or_changed_no_longer_verifies(tmp_path) -> None:
    recording = _imported(tmp_path)
    table = Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}_meta.csv"
    table.chmod(0o644)
    with pytest.raises(ExternalImportVerificationError, match="not a read-only regular file"):
        verify_external_import(recording["zarr_path"])

    rows = _rows()
    rows[5][3] = -481  # the same size, another PTP offset
    _write_table(table, rows)
    table.chmod(0o444)
    with pytest.raises(ExternalImportVerificationError, match="another sha256 than recorded"):
        verify_external_import(recording["zarr_path"])
    with pytest.raises(ExternalImportVerificationError, match="modified after it was recorded"):
        verify_external_import(recording["zarr_path"], hash_files=False)


def test_a_store_recording_that_does_not_verify_refuses_the_replay(tmp_path) -> None:
    folder = _folder(tmp_path)
    copy = Path(shutil.copytree(folder, tmp_path / "a_second_copy"))
    recording = _one(_run(tmp_path, folder))
    (Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}.mp4").chmod(0o644)
    before = _source_state(copy)

    with pytest.raises(IntakeRefused) as caught:
        _run(tmp_path, copy, attempt="a2")
    assert caught.value.code == "external_store_recording_fails_verification"
    assert _source_state(copy) == before


def test_a_recording_without_the_external_receipt_does_not_verify(tmp_path) -> None:
    recording = _imported(tmp_path)
    Path(recording["receipt_path"]).unlink()
    with pytest.raises(ExternalImportVerificationError, match="0 import receipts"):
        verify_external_import(recording["zarr_path"])


# ------------------------------------------------------------ nothing is registered


def test_nothing_is_registered_and_no_registry_is_opened(tmp_path, monkeypatch) -> None:
    import sqlite3

    registry = Path(os.environ["PALETTE_REGISTRY_PATH"])
    existed = registry.exists()

    def no_database(*_args, **_kwargs):
        raise AssertionError("the external import opened a database")

    monkeypatch.setattr(sqlite3, "connect", no_database)
    document = _run(tmp_path, _folder(tmp_path)).to_json()
    assert document["registered"] is False
    assert "registry_row_and_registration" in document["not_done_by_this_import"]
    assert registry.exists() == existed
    assert not list(tmp_path.rglob("*.sqlite*"))


# ------------------------------------------------------------ the command line


def _main(capfd, monkeypatch, *argv: str, frames: int = ROWS, chroma=_neutral):
    monkeypatch.setattr(
        "fisheye.shared.import_video_metadata.probe_ffprobe_video_metadata", _probe(frames)
    )
    monkeypatch.setattr(external, "measure_chroma_planes", chroma)
    # The retired store is refused by every command that takes a default
    # destination: this one takes none.
    monkeypatch.setenv("PALETTE_RECORDINGS_ROOT", "/nvme1/recordings")
    code = intake_cli.main(list(argv))
    captured = capfd.readouterr()
    return code, (json.loads(captured.out) if captured.out else None), captured.err


def _argv(tmp_path: Path, folder: Path, attempt: str = "cli") -> list[str]:
    return ["import-external", str(folder), "--producer-profile", PROFILE,
            "--store-root", str(_store(tmp_path)), "--run-dir", str(tmp_path / "runs" / attempt)]


def test_cli_imports_and_exits_0(tmp_path, capfd, monkeypatch) -> None:
    code, document, _err = _main(capfd, monkeypatch, *_argv(tmp_path, _folder(tmp_path)))
    assert code == EXIT_DONE
    assert document["schema"] == RESULT_SCHEMA and document["status"] == "imported"
    assert len(_recording_dirs(tmp_path / "recordings")) == 1


def test_cli_refuses_a_folder_that_does_not_fit_with_exit_65_and_no_traceback(
    tmp_path, capfd, monkeypatch
) -> None:
    folder = _folder(tmp_path, _camera_drop(_rows()))
    code, document, err = _main(capfd, monkeypatch, *_argv(tmp_path, folder))
    assert code == EXIT_REFUSED
    assert document["error"] == "external_folder_does_not_fit_profile"
    assert document["problem_codes"] == ["camera_timestamp_step_out_of_tolerance"]
    assert document["problems"][0]["camera"] == SERIAL
    assert "Traceback" not in err and "refused:" in err
    assert _recording_dirs(tmp_path / "recordings") == []


@not_root
def test_cli_refuses_an_unreadable_frame_table_with_exit_65(tmp_path, capfd, monkeypatch) -> None:
    folder = _folder(tmp_path)
    table = folder / f"Cam{SERIAL}_meta.csv"
    table.chmod(0)
    try:
        code, document, err = _main(capfd, monkeypatch, *_argv(tmp_path, folder))
    finally:
        table.chmod(0o644)
    assert code == EXIT_REFUSED
    assert document["problem_codes"] == ["frame_table_unreadable"]
    assert "Traceback" not in err


@not_root
def test_cli_refuses_an_unreadable_video_and_an_unreadable_folder_with_exit_65(
    tmp_path, capfd, monkeypatch
) -> None:
    folder = _folder(tmp_path)
    video = folder / f"Cam{SERIAL}.mp4"
    video.chmod(0)
    try:
        code, document, err = _main(capfd, monkeypatch, *_argv(tmp_path, folder, "video"))
    finally:
        video.chmod(0o644)
    assert (code, document["error"]) == (EXIT_REFUSED, "external_source_unreadable")
    assert "Traceback" not in err

    folder.chmod(0)
    try:
        code, document, err = _main(capfd, monkeypatch, *_argv(tmp_path, folder, "folder"))
    finally:
        folder.chmod(0o755)
    assert code == EXIT_REFUSED and "Traceback" not in err
    assert document["error"] in {"external_source_unreadable", "external_source_not_a_folder"}


def test_cli_refuses_colour_and_an_unknown_profile_with_exit_65(tmp_path, capfd, monkeypatch) -> None:
    folder = _folder(tmp_path)
    code, document, err = _main(capfd, monkeypatch, *_argv(tmp_path, folder), chroma=_coloured)
    assert (code, document["error"]) == (EXIT_REFUSED, "external_video_chroma_not_neutral")
    assert "Traceback" not in err

    argv = _argv(tmp_path, folder, "unknown")
    argv[argv.index(PROFILE)] = "orange_other_v9"
    code, document, _err = _main(capfd, monkeypatch, *argv)
    assert (code, document["error"]) == (EXIT_REFUSED, "unknown_producer_profile")
    assert PROFILE in document["message"]


def test_cli_reports_a_held_recording_with_exit_75(tmp_path, capfd, monkeypatch) -> None:
    folder = _folder(tmp_path)
    table_sha256 = hashlib.sha256((folder / f"Cam{SERIAL}_meta.csv").read_bytes()).hexdigest()
    recording_id = recording_id_from_session_camera(
        session_uuid=minted_session_id(camera_serial=SERIAL, frame_table_sha256=table_sha256),
        camera_id=SERIAL,
    )
    lock_plan = {
        "destination_root": str(_store(tmp_path)),
        "snapshot_id": "sha256:" + recording_id.rsplit("_", 1)[-1],
    }
    with claim(lock_plan, kind=EXTERNAL_IMPORT_LOCK_KIND):
        before = _everything(tmp_path)
        code, document, _err = _main(capfd, monkeypatch, *_argv(tmp_path, folder))
        assert _everything(tmp_path) == before
    assert code == EXIT_HELD
    assert document["schema"] == "palette.intake.held.v1"
    assert document["holder"]["pid"] == os.getpid() and recording_id in document["error"]


@pytest.mark.parametrize("missing", ["--producer-profile", "--store-root", "--run-dir"])
def test_cli_has_no_default_profile_store_root_or_run_directory(tmp_path, capfd, missing) -> None:
    argv = _argv(tmp_path, tmp_path / "anything")
    index = argv.index(missing)
    del argv[index : index + 2]
    with pytest.raises(SystemExit) as usage:
        intake_cli.main(argv)
    assert usage.value.code == 2
    assert missing in capfd.readouterr().err


# ------------------------------------------------------------ who may call what


def _names_used(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    used |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    used |= {
        node.name for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            used |= {alias.name for alias in node.names}
    return used


def test_only_the_external_import_calls_the_external_owner_functions() -> None:
    """The session id mint is used by its owner module and by
    ``fisheye.intake.external_import`` only. The clock loader for a producer
    profile and the external receipt producer id have one more reader since
    rollout step 4b: the registry's import verifier
    (``registry/recording_identity_authority.py``), which rebuilds the clock
    source of an external recording from its frame table and tells an external
    receipt from a sealed one. That module publishes no clock and no receipt,
    so it is still true that no module but the importer can publish an
    external clock, mint an external identity or issue an external receipt."""

    owners = {
        "load_external_acquisition_frame_clock_source": "shared/acquisition_frame_clock.py",
        "minted_session_id": "shared/source_recording_identity.py",
        "EXTERNAL_RECORDING_IMPORT_PRODUCER_ID": "shared/recording_import_receipt.py",
    }
    package = REPO / "src" / "fisheye"
    importer = "intake/external_import.py"
    verifier = "registry/recording_identity_authority.py"
    users: dict[str, set[str]] = {name: set() for name in owners}
    for path in package.rglob("*.py"):
        used = _names_used(path)
        for name in owners:
            if name in used:
                users[name].add(path.relative_to(package).as_posix())
    assert users == {
        "load_external_acquisition_frame_clock_source": {
            owners["load_external_acquisition_frame_clock_source"], importer, verifier,
        },
        "minted_session_id": {owners["minted_session_id"], importer},
        "EXTERNAL_RECORDING_IMPORT_PRODUCER_ID": {
            owners["EXTERNAL_RECORDING_IMPORT_PRODUCER_ID"], importer, verifier,
        },
    }

    # The receipt publisher has the two importers as its only callers.
    publishers = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if "publish_recording_import_receipt" in _names_used(path)
    }
    assert publishers == {
        "shared/recording_import_receipt.py",
        "utils/import_recording_analysis.py",
        importer,
    }
    # The verifier reads; it names no publisher of a clock or a receipt.
    assert not {
        name for name in _names_used(package / verifier) if name.startswith("publish_")
    }


def test_only_the_intake_package_loads_the_external_import() -> None:
    package = REPO / "src" / "fisheye"
    importers = set()
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules = []
            if isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            if "fisheye.intake.external_import" in modules:
                importers.add(path.relative_to(package).as_posix())
    assert importers == {"intake/__init__.py", "intake/__main__.py"}

    # The same rule as an import contract, beside the repository's others.
    import tomllib

    contracts = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["importlinter"][
        "contracts"
    ]
    (contract,) = [item for item in contracts if item["id"] == "external-intake-import-owner"]
    assert contract["type"] == "forbidden"
    assert contract["forbidden_modules"] == ["fisheye.intake.external_import"]
    assert sorted(contract["ignore_imports"]) == [
        "fisheye.intake -> fisheye.intake.external_import",
        "fisheye.intake.__main__ -> fisheye.intake.external_import",
    ]


def test_the_external_import_reaches_no_registry_writer_and_no_subject_lookup() -> None:
    source = (REPO / "src" / "fisheye" / "intake" / "external_import.py").read_text()
    modules = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
    assert "sqlite3" not in modules
    assert not any(
        name.startswith(("fisheye.registry.db", "fisheye.intake.registration",
                         "fisheye.registry.shadow", "fisheye.shared.zebrobot"))
        for name in modules
    )
    # The one registry module it reads from is the identity collector, which
    # opens no database for these calls.
    assert {name for name in modules if name.startswith("fisheye.registry")} == {
        "fisheye.registry.recording_identity_authority"
    }


def test_the_intake_classes_are_the_two_the_design_names() -> None:
    assert (INTAKE_CLASS_SEALED, INTAKE_CLASS_EXTERNAL) == (
        "sealed_transfer_v2", "external_unsealed_v1",
    )
    assert INTAKE_CLASSES == (INTAKE_CLASS_SEALED, INTAKE_CLASS_EXTERNAL)


def test_the_sealed_route_loads_without_the_external_import() -> None:
    """Neither the package nor its command line loads the external importer or
    the modules only it needs: a fault there cannot stop the cron's commands."""

    code = (
        "import sys, fisheye.intake, fisheye.intake.__main__ as cli\n"
        "cli._parser()\n"
        "loaded = [m for m in ('fisheye.intake.external_import', 'fisheye.intake.external',\n"
        "                      'fisheye.shared.intake_class', 'zarr', 'cv2') if m in sys.modules]\n"
        "print(loaded)\n"
        "sys.exit(1 if loaded else 0)\n"
    )
    result = subprocess.run([str(REPO / "scripts/py"), "-c", code], capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_package_offers_the_import_on_first_use() -> None:
    import fisheye.intake as package

    assert package.import_external is external.import_external
    assert package.ExternalImportResult is external.ExternalImportResult
    assert {"import_external", "ExternalImportResult"} <= set(package.__all__)


# ------------------------------------------- review of #705 (2026-12-31)


def test_the_store_the_environment_names_for_the_sealed_route_is_the_lab_store_too(
    tmp_path, monkeypatch
) -> None:
    # The sealed route writes to $PALETTE_RECORDINGS_ROOT when it is set.
    folder = _folder(tmp_path)
    named = tmp_path / "named_by_the_environment" / "recordings"
    (named / "inside").mkdir(parents=True)
    monkeypatch.setenv("PALETTE_RECORDINGS_ROOT", str(named))
    with pytest.raises(IntakeRefused) as caught:
        import_external(folder, PROFILE, store_root=named / "inside",
                        run_dir=tmp_path / "runs" / "x",
                        probe_video=_probe(), measure_chroma=_neutral)
    assert caught.value.code == "external_store_root_inside_the_lab_store"
    assert list(named.rglob("*")) == [named / "inside"] and not (tmp_path / "runs").exists()
    # The named store itself is a store root.
    result = import_external(folder, PROFILE, store_root=named, run_dir=tmp_path / "runs" / "y",
                             probe_video=_probe(), measure_chroma=_neutral)
    assert result.to_json()["status"] == "imported"


@pytest.mark.parametrize("through", ["environment", "built_in"])
def test_a_lab_store_named_through_a_symbolic_link_is_still_the_lab_store(
    tmp_path, monkeypatch, through
) -> None:
    """The store root given to the import holds no link, so a lab root that is
    configured through one must be compared by where it leads."""

    folder = _folder(tmp_path)
    real = tmp_path / "real" / "recordings"
    (real / "inside").mkdir(parents=True)
    link = tmp_path / "configured_store"
    link.symlink_to(real)
    if through == "environment":
        monkeypatch.setenv("PALETTE_RECORDINGS_ROOT", str(link))
    else:
        monkeypatch.setattr(delivery, "DEFAULT_DESTINATION_ROOT", link)
    with pytest.raises(IntakeRefused) as caught:
        import_external(folder, PROFILE, store_root=real / "inside",
                        run_dir=tmp_path / "runs" / "x",
                        probe_video=_probe(), measure_chroma=_neutral)
    assert caught.value.code == "external_store_root_inside_the_lab_store"
    assert list(real.rglob("*")) == [real / "inside"] and not (tmp_path / "runs").exists()
    assert sorted(path.name for path in folder.iterdir()) == [
        f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv",
    ]


@pytest.mark.parametrize(
    "name", [f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv", f"Cam{SERIAL}_keyframe.csv"]
)
def test_a_source_file_with_another_hard_link_is_refused(tmp_path, name) -> None:
    folder = _folder(tmp_path, keyframes=True)
    os.link(folder / name, tmp_path / "another_name")
    refusal = _refused(tmp_path, folder)
    assert refusal.code == "external_source_has_another_hard_link"
    assert refusal.details == {"files": [name]}
    assert _recording_dirs(_store(tmp_path)) == []


def test_the_root_states_that_the_recording_context_is_the_route_default(tmp_path) -> None:
    recording = _one(_run(tmp_path, _folder(tmp_path)))
    attrs = dict(_root(recording).attrs)
    assert (attrs["recording_type"], attrs["recording_subtype"], attrs["behavior_mode"]) == (
        "behavior", "free", "free",
    )
    assert attrs["recording_context_origin"] == "external_route_default_not_declared"
    assert _manifest(recording)["recording_context_origin"] == attrs["recording_context_origin"]


def test_a_video_changed_through_its_source_name_during_the_import_gets_no_receipt(
    tmp_path, monkeypatch
) -> None:
    folder = _folder(tmp_path)
    source = folder / f"Cam{SERIAL}.mp4"
    build_record = external._record

    def record_then_change(*args, **kwargs):
        record = build_record(*args, **kwargs)
        # The source name is a hard link of the store's file by now.
        source.chmod(0o644)
        with source.open("ab") as handle:
            handle.write(b"x")
        return record

    monkeypatch.setattr(external, "_record", record_then_change)
    with pytest.raises(IntakeRefused) as caught:
        _run(tmp_path, folder)
    assert caught.value.code == "external_source_changed_during_import"
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    (zarr_path,) = (recording_dir / "zarr").glob("*_analysis.zarr")
    assert list(recording_import_receipt_paths(zarr_path)) == []
    assert source.exists()


def test_a_frame_table_replaced_after_the_first_inspection_is_named_as_another_file(
    tmp_path, monkeypatch
) -> None:
    folder = _folder(tmp_path)
    table = folder / f"Cam{SERIAL}_meta.csv"
    inspect = external._fitting_inspection
    calls = []

    def inspect_then_replace(*args, **kwargs):
        document = inspect(*args, **kwargs)
        calls.append(1)
        if len(calls) == 1:
            # Another table that fits the profile: every camera time one later.
            _write_table(table, [[row[0], row[1] + 1, *row[2:]] for row in _rows()])
        return document

    monkeypatch.setattr(external, "_fitting_inspection", inspect_then_replace)
    with pytest.raises(IntakeRefused, match="frame table is another file now") as caught:
        _run(tmp_path, folder)
    assert caught.value.code == "external_source_changed_during_import"
    assert len(calls) == 2 and _recording_dirs(_store(tmp_path)) == []


def test_a_store_frame_table_that_is_not_the_inspected_one_publishes_no_clock(
    tmp_path, monkeypatch
) -> None:
    folder = _folder(tmp_path)
    materialize = external._materialize

    def materialize_then_replace(folder_, camera, refs, restore):
        files = materialize(folder_, camera, refs, restore)
        stored = camera.recording_dir / files["frame_table"]["relative_path"]
        stored.chmod(0o644)
        stored.unlink()
        _write_table(stored, [[row[0], row[1] + 1, *row[2:]] for row in _rows()])
        stored.chmod(0o444)
        return files

    monkeypatch.setattr(external, "_materialize", materialize_then_replace)
    with pytest.raises(IntakeRefused, match="not the one that was inspected") as caught:
        _run(tmp_path, folder)
    assert caught.value.code == "external_source_changed_during_import"
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    (zarr_path,) = (recording_dir / "zarr").glob("*_analysis.zarr")
    analysis = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)["analysis"]
    assert "acquisition_frame_clock_runs" not in set(analysis.keys())
    assert list(recording_import_receipt_paths(zarr_path)) == []


def test_a_fresh_import_is_read_back_by_checksum_not_by_modification_time(
    tmp_path, monkeypatch
) -> None:
    folder = _folder(tmp_path)
    import_camera = external._import_camera

    def import_then_change(folder_, camera, *args, **kwargs):
        import_camera(folder_, camera, *args, **kwargs)
        # Same size, same modification time, another PTP offset.
        stored = camera.recording_dir / "cams" / f"Cam{SERIAL}_meta.csv"
        before = stored.lstat()
        rows = _rows()
        rows[5][3] = -481
        stored.chmod(0o644)
        _write_table(stored, rows)
        os.utime(stored, ns=(before.st_atime_ns, before.st_mtime_ns))
        stored.chmod(0o444)
        assert stored.lstat().st_size == before.st_size
        assert stored.lstat().st_mtime_ns == before.st_mtime_ns

    monkeypatch.setattr(external, "_import_camera", import_then_change)
    with pytest.raises(ExternalImportVerificationError, match="another sha256 than recorded"):
        _run(tmp_path, folder)
    # Nothing was retired: both source names are still in the folder.
    assert sorted(path.name for path in folder.iterdir()) == [
        f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv",
    ]


def test_a_store_file_that_stays_writable_is_refused_before_anything_is_recorded(
    tmp_path, monkeypatch
) -> None:
    folder = _folder(tmp_path)
    chmod = os.chmod

    def chmod_that_leaves_the_table_writable(path, mode, *args, **kwargs):
        if str(path).endswith("_meta.csv") and "recordings" in Path(path).parts:
            return None
        return chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(external.os, "chmod", chmod_that_leaves_the_table_writable)
    with pytest.raises(IntakeRefused) as caught:
        _run(tmp_path, folder)
    assert caught.value.code == "external_store_file_not_protected"
    monkeypatch.undo()
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    assert list((recording_dir / "zarr").glob("*_analysis.zarr")) == []
    assert (folder / f"Cam{SERIAL}.mp4").exists() and (folder / f"Cam{SERIAL}_meta.csv").exists()


def test_a_lock_lost_after_the_import_retires_no_source_name(tmp_path, monkeypatch) -> None:
    from contextlib import contextmanager

    folder = _folder(tmp_path)
    plan_retirement = external._plan_retirement
    planned = []

    def plan_and_note(*args, **kwargs):
        planned.append(1)
        return plan_retirement(*args, **kwargs)

    @contextmanager
    def claim_lost_once_retirement_is_planned(plan, *, kind):
        with claim(plan, kind=kind) as (verify, descriptor):

            def verify_or_lost() -> None:
                if planned:
                    raise RuntimeError("the intake lock is no longer this job's")
                verify()

            yield verify_or_lost, descriptor

    monkeypatch.setattr(external, "_plan_retirement", plan_and_note)
    monkeypatch.setattr(external, "claim", claim_lost_once_retirement_is_planned)
    with pytest.raises(RuntimeError, match="no longer this job's"):
        _run(tmp_path, folder)
    assert planned
    # Imported and verified in the store, but no source name was removed.
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    (zarr_path,) = (recording_dir / "zarr").glob("*_analysis.zarr")
    assert len(recording_import_receipt_paths(zarr_path)) == 1
    assert sorted(path.name for path in folder.iterdir()) == [
        f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv",
    ]


def test_a_root_whose_minting_block_is_not_the_manifest_s_no_longer_verifies(tmp_path) -> None:
    recording = _imported(tmp_path)
    root = zarr.open_group(recording["zarr_path"], mode="r+", use_consolidated=False)
    minting = dict(dict(root.attrs)["session_id_minting"])
    assert minting == _manifest(recording)["session_id_minting"]
    minting["frame_table_sha256"] = "0" * 64
    root.attrs["session_id_minting"] = minting
    with pytest.raises(ExternalImportVerificationError, match="session_uuid does not match"):
        verify_external_import(recording["zarr_path"])


def test_a_manifest_whose_minting_block_is_not_the_root_s_no_longer_verifies(tmp_path) -> None:
    recording = _imported(tmp_path)
    path = Path(recording["recording_dir"]) / "recording_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["session_id_minting"]["frame_table_sha256"] = "0" * 64
    path.chmod(0o644)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ExternalImportVerificationError, match="session_uuid does not match"):
        verify_external_import(recording["zarr_path"])

    # A manifest with no block at all, beside a root that has one.
    del manifest["session_id_minting"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(
        ExternalImportVerificationError, match="manifest/root session_id_minting conflict"
    ):
        verify_external_import(recording["zarr_path"])


def test_the_import_declares_its_frame_count_proof_and_the_record_names_it(tmp_path) -> None:
    from fisheye.shared.acquisition_frame_count_proof import (
        ACQUISITION_FRAME_COUNT_PROOF_ATTR,
        PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS,
    )

    recording = _imported(tmp_path)
    root = _root(recording)
    named = dict(root.attrs)[RECORD_ATTR]["frame_count_proof"]
    assert named == {
        "proof": PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS,
        "record_sha256": dict(root[named["node"]].attrs)[
            f"{ACQUISITION_FRAME_COUNT_PROOF_ATTR}_sha256"
        ],
        "attr": ACQUISITION_FRAME_COUNT_PROOF_ATTR,
        "node": f"analysis/acquisition_camera_frames/{SERIAL}",
    }
    proof = dict(root[named["node"]].attrs)[ACQUISITION_FRAME_COUNT_PROOF_ATTR]
    assert proof["decoded_count"] is False
    assert proof["container_frame_count"] == {"value": ROWS, "method": "ffprobe_stream_nb_frames"}
    assert proof["frame_table"]["row_count"] == ROWS == proof["source_total_frames"]
    # The consolidated view, which published readers use, carries it too.
    published = zarr.open_group(recording["zarr_path"], mode="r", use_consolidated=True)
    assert dict(published[named["node"]].attrs)[ACQUISITION_FRAME_COUNT_PROOF_ATTR] == proof


def test_a_frame_count_that_cannot_be_declared_is_refused_and_gets_no_receipt(
    tmp_path, monkeypatch
) -> None:
    from fisheye.shared import acquisition_frame_count_proof as proof_module

    def refuse(**_arguments):
        raise proof_module.AcquisitionFrameCountProofError("the counts are not one number")

    monkeypatch.setattr(proof_module, "acquisition_frame_count_proof_record", refuse)
    folder = _folder(tmp_path)
    before = _source_state(folder)
    with pytest.raises(IntakeRefused, match="the counts are not one number") as caught:
        _run(tmp_path, folder)
    assert caught.value.code == "external_frame_count_not_provable"
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    (zarr_path,) = (recording_dir / "zarr").glob("*_analysis.zarr")
    assert list(recording_import_receipt_paths(zarr_path)) == []
    assert RECORD_ATTR not in dict(
        zarr.open_group(str(zarr_path), mode="r", use_consolidated=False).attrs
    )
    after = _source_state(folder)
    assert sorted(after) == sorted(before)


# ------------------------------------------- recheck of #705 (R2, R3, R4)


def _refusal(tmp_path: Path, folder: Path, **options) -> IntakeRefused:
    """The refusal of an import over a store that may already hold something."""

    with pytest.raises(IntakeRefused) as caught:
        _run(tmp_path, folder, **options)
    return caught.value


def _interrupted_after_linking(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    """An attempt that stopped after the files were linked into the store and
    before the manifest: no receipt, and each source name is its store file."""

    folder = _folder(tmp_path)
    write_manifest = external._write_manifest

    def stop(*_args, **_kwargs):
        raise RuntimeError("stopped before the manifest")

    monkeypatch.setattr(external, "_write_manifest", stop)
    with pytest.raises(RuntimeError, match="stopped before the manifest"):
        _run(tmp_path, folder, attempt="interrupted")
    monkeypatch.setattr(external, "_write_manifest", write_manifest)
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    stored = recording_dir / "cams" / f"Cam{SERIAL}.mp4"
    source = folder / f"Cam{SERIAL}.mp4"
    assert stored.stat().st_ino == source.stat().st_ino and source.stat().st_nlink == 2
    return folder, stored


def test_an_interrupted_import_is_finished_by_the_next_attempt(tmp_path, monkeypatch) -> None:
    folder, _stored = _interrupted_after_linking(tmp_path, monkeypatch)
    recording = _one(_run(tmp_path, folder, attempt="a2"))
    assert recording["state"] == "imported" and list(folder.iterdir()) == []


def test_a_store_file_of_the_source_with_a_third_name_is_not_this_import_s_alone(
    tmp_path, monkeypatch
) -> None:
    folder, _stored = _interrupted_after_linking(tmp_path, monkeypatch)
    os.link(folder / f"Cam{SERIAL}.mp4", tmp_path / "a_third_name.mp4")
    refusal = _refusal(tmp_path, folder, attempt="a2")
    assert refusal.code == "external_source_has_another_hard_link"
    assert refusal.details == {"files": [f"Cam{SERIAL}.mp4"]}
    # Refused by the check before the lock: the attempt created nothing.
    assert not (tmp_path / "runs" / "a2").exists()


def test_a_store_file_that_is_another_file_does_not_excuse_a_second_name(
    tmp_path, monkeypatch
) -> None:
    """The store holds a file at the destination, but it is not the source's
    file; the source's second name is therefore a name outside the store."""

    folder, stored = _interrupted_after_linking(tmp_path, monkeypatch)
    source = folder / f"Cam{SERIAL}.mp4"
    content = stored.read_bytes()
    stored.unlink()
    stored.write_bytes(content)
    os.link(source, tmp_path / "a_name_outside_the_store.mp4")
    assert stored.stat().st_ino != source.stat().st_ino and source.stat().st_nlink == 2
    refusal = _refusal(tmp_path, folder, attempt="a2")
    assert refusal.code == "external_source_has_another_hard_link"
    assert not (tmp_path / "runs" / "a2").exists()


@pytest.mark.parametrize("copied", [False, True], ids=["linked", "copied"])
@pytest.mark.parametrize(
    "role, name", [("video", f"Cam{SERIAL}.mp4"), ("frame_table", f"Cam{SERIAL}_meta.csv")]
)
def test_a_name_made_after_the_check_and_before_the_receipt_is_refused(
    tmp_path, monkeypatch, role, name, copied
) -> None:
    folder = _folder(tmp_path)
    materialize = external._materialize
    link = os.link

    def another_filesystem(source, destination, **kwargs):
        if copied and Path(source).parent == folder:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return link(source, destination, **kwargs)

    def materialize_then_link(folder_, camera, refs, restore):
        files = materialize(folder_, camera, refs, restore)
        link(camera.recording_dir / files[role]["relative_path"], tmp_path / "a_late_name")
        return files

    monkeypatch.setattr(os, "link", another_filesystem)
    monkeypatch.setattr(external, "_materialize", materialize_then_link)
    refusal = _refusal(tmp_path, folder)
    assert refusal.code == "external_source_has_another_hard_link"
    assert refusal.details == {"files": [name]}
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    (zarr_path,) = (recording_dir / "zarr").glob("*_analysis.zarr")
    assert list(recording_import_receipt_paths(zarr_path)) == []
    assert (folder / f"Cam{SERIAL}.mp4").exists()


@pytest.mark.parametrize("change", ["content_and_mode_put_back", "mode_only"])
def test_the_read_back_before_the_receipt_checks_the_mode_and_the_checksum(
    tmp_path, monkeypatch, change
) -> None:
    folder = _folder(tmp_path)
    source = folder / f"Cam{SERIAL}.mp4"
    build_record = external._record

    def record_then_change(*args, **kwargs):
        record = build_record(*args, **kwargs)
        mode = stat.S_IMODE(source.stat().st_mode)
        source.chmod(0o644)
        if change == "content_and_mode_put_back":
            with source.open("r+b") as handle:
                handle.write(b"X")
            source.chmod(mode)
        return record

    monkeypatch.setattr(external, "_record", record_then_change)
    expected = (
        "no longer has the checksum" if change == "content_and_mode_put_back"
        else "became writable in the store"
    )
    with pytest.raises(IntakeRefused, match=expected) as caught:
        _run(tmp_path, folder)
    assert caught.value.code == "external_source_changed_during_import"
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    (zarr_path,) = (recording_dir / "zarr").glob("*_analysis.zarr")
    assert list(recording_import_receipt_paths(zarr_path)) == []


def test_a_replay_that_would_retire_a_source_name_reads_the_files_in_full_first(
    tmp_path, monkeypatch
) -> None:
    """A video changed through its source name after the read-back and before
    the receipt, with its modification time and mode put back. The first
    attempt publishes a receipt and then fails its last check. The next
    attempt must not take the store's word by size and time and empty the
    folder: it reads the files again and refuses."""

    folder = _folder(tmp_path)
    source = folder / f"Cam{SERIAL}.mp4"
    digest = external.canonical_json_sha256
    changed = []

    def change_then_digest(value):
        if not changed and isinstance(value, dict) and value.get("schema_id") == RECORD_SCHEMA:
            changed.append(1)
            before = source.stat()
            source.chmod(0o644)
            with source.open("r+b") as handle:
                handle.write(b"X")
            os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
            source.chmod(stat.S_IMODE(before.st_mode))
        return digest(value)

    monkeypatch.setattr(external, "canonical_json_sha256", change_then_digest)
    with pytest.raises(ExternalImportVerificationError, match="another sha256 than recorded"):
        _run(tmp_path, folder)
    monkeypatch.setattr(external, "canonical_json_sha256", digest)
    assert changed
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    (zarr_path,) = (recording_dir / "zarr").glob("*_analysis.zarr")
    assert len(recording_import_receipt_paths(zarr_path)) == 1
    names = sorted(path.name for path in folder.iterdir())
    assert names == [f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv"]

    refusal = _refusal(tmp_path, folder, attempt="a2")
    assert refusal.code == "external_store_recording_fails_verification"
    assert "another sha256 than recorded" in str(refusal)
    assert sorted(path.name for path in folder.iterdir()) == names


def test_the_built_in_lab_store_stays_the_lab_store_when_the_environment_names_another(
    tmp_path, monkeypatch
) -> None:
    folder = _folder(tmp_path)
    lab = tmp_path / "lab" / "recordings"
    (lab / "inside").mkdir(parents=True)
    named = tmp_path / "named_by_the_environment" / "recordings"
    (named / "inside").mkdir(parents=True)
    monkeypatch.setattr(delivery, "DEFAULT_DESTINATION_ROOT", lab)
    monkeypatch.setenv("PALETTE_RECORDINGS_ROOT", str(named))
    for store_root in (lab / "inside", named / "inside"):
        with pytest.raises(IntakeRefused) as caught:
            import_external(folder, PROFILE, store_root=store_root, run_dir=tmp_path / "runs" / "x",
                            probe_video=_probe(), measure_chroma=_neutral)
        assert caught.value.code == "external_store_root_inside_the_lab_store"


def test_no_module_outside_the_intake_package_names_the_external_importer() -> None:
    # The import-linter contract forbids importing the module
    # fisheye.intake.external_import; it does not see
    # ``from fisheye.intake import import_external``. This does.
    package = REPO / "src" / "fisheye"
    outside = sorted(
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if "intake" not in path.relative_to(package).parts[:1]
        and {"import_external", "ExternalImportResult"} & _names_used(path)
    )
    assert outside == []


# ------------------------------------------ after the receipt: names and replays


def _stopped_between_two_retirements(tmp_path: Path, monkeypatch) -> Path:
    """An attempt killed after it retired one source name and before the next."""

    from fisheye.utils import organize_transfer_recordings as organizer

    folder = _folder(tmp_path)
    retire = organizer._retire_source_file
    done = []

    def retire_one_then_stop(source, *args, **kwargs):
        if done:
            raise KeyboardInterrupt("killed between two retirements")
        retire(source, *args, **kwargs)
        done.append(source.name)

    monkeypatch.setattr(organizer, "_retire_source_file", retire_one_then_stop)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, folder, attempt="killed")
    monkeypatch.setattr(organizer, "_retire_source_file", retire)
    assert len(done) == 1 and not (folder / done[0]).exists()
    assert sorted(path.name for path in folder.iterdir()) != []
    return folder


def test_a_retirement_stopped_half_way_is_finished_by_the_next_attempt(
    tmp_path, monkeypatch
) -> None:
    """Found in review: the folder no longer fitted the profile, the re-run
    was refused, and store files kept a name outside the store."""

    folder = _stopped_between_two_retirements(tmp_path, monkeypatch)
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    left = sorted(path.name for path in folder.iterdir())
    assert any((recording_dir / "cams" / name).stat().st_nlink == 2 for name in left)

    result = _run(tmp_path, folder, attempt="a2")
    document = result.to_json()
    assert document["status"] == "already_imported"
    assert document["finished_interrupted_retirement"] is True
    recording = _one(result)
    assert recording["source_names_retired"] == left
    assert recording["files_checked_by"] == "sha256"
    assert list(folder.iterdir()) == []
    assert {path.stat().st_nlink for path in (recording_dir / "cams").iterdir()} == {1}
    verify_external_import(recording["zarr_path"], hash_files=True)
    # Nothing is left to finish: the empty folder is refused as before.
    assert _refusal(tmp_path, folder, attempt="a3").code == "external_folder_does_not_fit_profile"


def test_a_half_retired_folder_whose_store_recording_changed_is_not_emptied(
    tmp_path, monkeypatch
) -> None:
    folder = _stopped_between_two_retirements(tmp_path, monkeypatch)
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    left = sorted(path.name for path in folder.iterdir())
    table = recording_dir / "cams" / f"Cam{SERIAL}_meta.csv"
    before = table.lstat()
    table.chmod(0o644)
    data = bytearray(table.read_bytes())
    data[-2] ^= 0x01
    table.write_bytes(bytes(data))
    os.utime(table, ns=(before.st_atime_ns, before.st_mtime_ns))
    table.chmod(stat.S_IMODE(before.st_mode))

    refusal = _refusal(tmp_path, folder, attempt="a2")
    assert refusal.code == "external_store_recording_fails_verification"
    assert sorted(path.name for path in folder.iterdir()) == left


def test_a_leftover_name_that_is_not_the_recorded_source_name_is_not_retired(
    tmp_path, monkeypatch
) -> None:
    folder = _stopped_between_two_retirements(tmp_path, monkeypatch)
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    (left, *_others) = sorted(path for path in folder.iterdir())
    left.rename(folder / "renamed_by_hand.bin")
    refusal = _refusal(tmp_path, folder, attempt="a2")
    assert refusal.code == "external_source_has_another_hard_link"
    assert (folder / "renamed_by_hand.bin").exists()


def test_a_folder_that_does_not_fit_and_holds_no_store_file_is_refused_as_before(
    tmp_path,
) -> None:
    _run(tmp_path, _folder(tmp_path))
    other = tmp_path / "other"
    other.mkdir()
    (other / f"Cam{SERIAL}.mp4").write_bytes(b"not a recording")
    refusal = _refusal(tmp_path, other, attempt="a2")
    assert refusal.code == "external_folder_does_not_fit_profile"
    assert not (tmp_path / "runs" / "a2").exists()


@pytest.mark.parametrize("name", [f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv"])
def test_a_name_made_after_the_receipt_is_found_after_the_retirement(
    tmp_path, monkeypatch, name
) -> None:
    """The read-back before the receipt cannot see a hard link made after it.
    Every store file has one name once the source names are retired; a second
    one is reported, and the recording stays unregistrable until it is gone."""

    folder = _folder(tmp_path)
    publish = external.publish_recording_import_receipt

    def publish_then_link(zarr_path, receipt):
        publish(zarr_path, receipt)
        recording_dir = Path(zarr_path).parent.parent
        os.link(recording_dir / "cams" / name, tmp_path / "a_name_after_the_receipt")

    monkeypatch.setattr(external, "publish_recording_import_receipt", publish_then_link)
    refusal = _refusal(tmp_path, folder)
    assert refusal.code == "external_source_has_another_hard_link"
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    (zarr_path,) = (recording_dir / "zarr").glob("*_analysis.zarr")
    # The refusal says so itself: this exit 65 is of an imported recording.
    assert refusal.details == {
        "files": [f"cams/{name}"],
        "recording_imported": True,
        "recording_id": verify_external_import(zarr_path, hash_files=False)["recording_id"],
    }
    assert "IS imported" in str(refusal) and "then run register-external" in str(refusal)
    # The recording is imported and its source names are retired.
    assert list(folder.iterdir()) == []
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    assert (recording_dir / "cams" / name).stat().st_nlink == 2


def test_a_replay_reads_in_full_when_any_source_name_is_still_a_store_file(
    tmp_path, monkeypatch
) -> None:
    """Not the video's name alone: here the video's source name is another
    copy, and the frame table's is still the store's own file."""

    from fisheye.utils import organize_transfer_recordings as organizer

    folder = _folder(tmp_path)
    retire = organizer._retire_source_file

    def stop(*_args, **_kwargs):
        raise KeyboardInterrupt("killed before the first retirement")

    monkeypatch.setattr(organizer, "_retire_source_file", stop)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, folder, attempt="killed")
    monkeypatch.setattr(organizer, "_retire_source_file", retire)
    video = folder / f"Cam{SERIAL}.mp4"
    data = video.read_bytes()
    video.unlink()
    video.write_bytes(data)
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    assert video.stat().st_ino != (recording_dir / "cams" / video.name).stat().st_ino

    recording = _one(_run(tmp_path, folder, attempt="a2"))
    assert recording["state"] == "already_imported"
    assert recording["files_checked_by"] == "sha256"
    assert recording["source_names_left"] == [video.name]
    assert f"Cam{SERIAL}_meta.csv" in recording["source_names_retired"]


# ------------------------------------------------------------ the finishing step removes names


def _link_into(folder: Path, store_file: Path, name: str | None = None) -> Path:
    folder.mkdir(exist_ok=True)
    os.link(store_file, folder / (name or store_file.name))
    return folder / (name or store_file.name)


def test_a_folder_that_was_not_the_delivery_keeps_its_name_of_a_store_file(tmp_path) -> None:
    """Found in review: a second name kept on purpose in another folder was
    removed, because the finishing step never asked whether the folder was
    the delivered one."""

    recording = _one(_run(tmp_path, _folder(tmp_path)))
    stored = Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}.mp4"
    other = tmp_path / "kept_on_purpose"
    _link_into(other, stored)
    (other / "notes.txt").write_text("why this name exists\n")
    before = _source_state(other)

    refusal = _refusal(tmp_path, other, attempt="a2")
    assert refusal.code == "external_folder_is_not_the_delivered_folder"
    assert refusal.details == {
        "names": [f"Cam{SERIAL}.mp4"],
        "recording_ids": [recording["recording_id"]],
        "recorded_source_folder_names": ["2026_11_11_18_05_57"],
    }
    assert "Nothing was removed" in str(refusal)
    assert _source_state(other) == before and stored.stat().st_nlink == 2
    assert not (tmp_path / "runs" / "a2").exists()


def test_names_of_two_deliveries_in_one_folder_are_not_retired(tmp_path) -> None:
    """Both deliveries came in a folder of this name; the folder is still not
    the one folder of one delivery."""

    folders, stored = [], []
    for parent, serial in (("p1", SERIAL), ("p2", OTHER_SERIAL)):
        (tmp_path / parent).mkdir()
        folder = _folder(tmp_path / parent, serials=(serial,))
        recording = _one(_run(tmp_path, folder, attempt=parent))
        folders.append(folder)
        stored.append(Path(recording["recording_dir"]) / "cams" / f"Cam{serial}.mp4")
    assert folders[0].name == folders[1].name and list(folders[0].iterdir()) == []
    for store_file in stored:
        _link_into(folders[0], store_file)
    before = _source_state(folders[0])

    refusal = _refusal(tmp_path, folders[0], attempt="a3")
    assert refusal.code == "external_folder_is_not_the_delivered_folder"
    assert refusal.details["names"] == [f"Cam{SERIAL}.mp4", f"Cam{OTHER_SERIAL}.mp4"]
    assert refusal.details["recorded_source_folder_names"] == [folders[0].name]
    assert _source_state(folders[0]) == before
    assert [path.stat().st_nlink for path in stored] == [2, 2]


def test_a_delivered_folder_under_a_new_name_is_finished_once_it_has_its_name_back(
    tmp_path, monkeypatch
) -> None:
    folder = _stopped_between_two_retirements(tmp_path, monkeypatch)
    left = sorted(path.name for path in folder.iterdir())
    renamed = folder.rename(tmp_path / "renamed_by_hand")
    refusal = _refusal(tmp_path, renamed, attempt="a2")
    assert refusal.code == "external_folder_is_not_the_delivered_folder"
    assert sorted(path.name for path in renamed.iterdir()) == left
    recording = _one(_run(tmp_path, renamed.rename(folder), attempt="a3"))
    assert recording["source_names_retired"] == left and list(folder.iterdir()) == []


def _store_folder_without_a_receipt(store: Path) -> Path:
    name = f"external_session_{'0' * 64}_Cam{SERIAL}"
    (store / name / "cams").mkdir(parents=True)
    (store / name / "zarr" / f"{name}_analysis.zarr").mkdir(parents=True)
    stored = store / name / "cams" / f"Cam{SERIAL}.mp4"
    stored.write_bytes(b"a file of a folder that is no import")
    return stored


@pytest.mark.parametrize(
    "under_imports", [None, "junk.txt", f"{'0' * 64}.json"], ids=["none", "junk", "empty_receipt"]
)
def test_a_name_of_a_store_folder_without_a_receipt_is_not_a_leftover(
    tmp_path, under_imports
) -> None:
    """Found in review: anything under ``.imports`` of such a folder turned
    the refusal into a fault."""

    stored = _store_folder_without_a_receipt(_store(tmp_path))
    if under_imports is not None:
        imports = stored.parent.parent / "zarr" / f"{stored.parent.parent.name}_analysis.zarr" / ".imports"
        imports.mkdir()
        (imports / under_imports).write_text("{}")
    other = tmp_path / "other"
    _link_into(other, stored)
    refusal = _refusal(tmp_path, other, attempt="a2")
    assert refusal.code == "external_folder_does_not_fit_profile"
    assert (other / stored.name).stat().st_nlink == 2
    assert not (tmp_path / "runs" / "a2").exists()


def test_a_name_of_a_folder_without_a_receipt_does_not_stop_a_true_leftover(
    tmp_path, monkeypatch
) -> None:
    folder = _stopped_between_two_retirements(tmp_path, monkeypatch)
    left = sorted(path.name for path in folder.iterdir())
    stored = _store_folder_without_a_receipt(_store(tmp_path))
    imports = stored.parent.parent / "zarr" / f"{stored.parent.parent.name}_analysis.zarr" / ".imports"
    imports.mkdir()
    (imports / "junk.txt").write_text("{}")
    _link_into(folder, stored, "a_name_of_something_else.bin")

    result = _run(tmp_path, folder, attempt="a2")
    assert _one(result)["source_names_retired"] == left
    assert result.to_json()["names_left_in_source"] == ["a_name_of_something_else.bin"]
    assert stored.stat().st_nlink == 2


def test_only_external_recordings_are_searched_for_leftover_names(tmp_path) -> None:
    """The search is by folder name: a sealed recording's files are never
    candidates, whatever else is true of them."""

    store = _store(tmp_path)
    folder = tmp_path / "delivered"
    external_dir, sealed_dir = store / "external_session_x_Cam1", store / "20261111_lab_Cam1"
    for recording_dir in (external_dir, sealed_dir):
        (recording_dir / "cams").mkdir(parents=True)
        (recording_dir / "cams" / "video.mp4").write_bytes(recording_dir.name.encode())
        _link_into(folder, recording_dir / "cams" / "video.mp4", f"{recording_dir.name}.mp4")
    assert external._leftover_source_names(folder, store) == {
        external_dir: [(folder / f"{external_dir.name}.mp4", external_dir / "cams" / "video.mp4")]
    }


def _lock_plan_of(recording_dir: Path) -> dict[str, str]:
    (zarr_path,) = (recording_dir / "zarr").glob("*_analysis.zarr")
    recording_id = verify_external_import(zarr_path, hash_files=False)["recording_id"]
    return {
        "destination_root": str(recording_dir.parent),
        "snapshot_id": "sha256:" + recording_id.rsplit("_", 1)[-1],
    }


def test_a_half_retired_folder_is_not_finished_while_its_recording_is_held(
    tmp_path, monkeypatch
) -> None:
    folder = _stopped_between_two_retirements(tmp_path, monkeypatch)
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    left = sorted(path.name for path in folder.iterdir())
    with claim(_lock_plan_of(recording_dir), kind=EXTERNAL_IMPORT_LOCK_KIND):
        with pytest.raises(IntakeHeld):
            _run(tmp_path, folder, attempt="a2")
        assert sorted(path.name for path in folder.iterdir()) == left
        assert not (tmp_path / "runs" / "a2").exists()
    assert _one(_run(tmp_path, folder, attempt="a3"))["source_names_retired"] == left


def test_a_lock_lost_before_the_finishing_step_retires_no_name(tmp_path, monkeypatch) -> None:
    from contextlib import contextmanager

    folder = _stopped_between_two_retirements(tmp_path, monkeypatch)
    left = sorted(path.name for path in folder.iterdir())

    @contextmanager
    def claim_already_lost(plan, *, kind):
        with claim(plan, kind=kind) as (_verify, descriptor):

            def lost() -> None:
                raise RuntimeError("the intake lock is no longer this job's")

            yield lost, descriptor

    monkeypatch.setattr(external, "claim", claim_already_lost)
    with pytest.raises(RuntimeError, match="no longer this job's"):
        _run(tmp_path, folder, attempt="a2")
    assert sorted(path.name for path in folder.iterdir()) == left


def test_the_finishing_step_reports_a_store_file_that_still_has_another_name(
    tmp_path, monkeypatch
) -> None:
    folder = _stopped_between_two_retirements(tmp_path, monkeypatch)
    (recording_dir,) = _recording_dirs(_store(tmp_path))
    left = {path.name for path in folder.iterdir()}
    (retired,) = {f"Cam{SERIAL}.mp4", f"Cam{SERIAL}_meta.csv"} - left
    os.link(recording_dir / "cams" / retired, tmp_path / "a_name_elsewhere")

    refusal = _refusal(tmp_path, folder, attempt="a2")
    assert refusal.code == "external_source_has_another_hard_link"
    assert refusal.details["files"] == [f"cams/{retired}"]
    assert refusal.details["recording_imported"] is True
    # Its own leftover names are retired; the name elsewhere is not its to remove.
    assert list(folder.iterdir()) == [] and (tmp_path / "a_name_elsewhere").exists()
