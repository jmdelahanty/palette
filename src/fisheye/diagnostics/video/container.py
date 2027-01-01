from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

from .models import ContainerInfo, Finding
from .orange_sync import (
    OrangeCropSyncEvidence,
    assess_orange_crop_sync_evidence,
)

_HEVC_CODEC_ALIASES = {"hevc", "hvc1", "hev1"}
_H264_CODEC_ALIASES = {"h264", "avc1", "avc"}

CodecProbe = Callable[[Path], str]
StssScan = Callable[[Path], Tuple[bool, Optional[str]]]


@dataclass(frozen=True)
class _Atom:
    atom_type: bytes
    payload_offset: int
    payload_size: int


@dataclass(frozen=True)
class _SyncSampleInspection:
    semantics: str
    has_stss: Optional[bool]
    status: str
    error: Optional[str] = None


class _AtomLayoutError(ValueError):
    pass


def _normalize_codec_name(codec_name: Optional[str]) -> str:
    if codec_name is None:
        return "unknown"
    normalized = codec_name.strip().lower()
    if not normalized:
        return "unknown"
    if normalized in _HEVC_CODEC_ALIASES:
        return "hevc"
    if normalized in _H264_CODEC_ALIASES:
        return "h264"
    return normalized


def _probe_codec_name(video_path: Path) -> str:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,codec_tag_string",
                "-of",
                "json",
                str(video_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception:
        return "unknown"

    if result.returncode != 0 or not result.stdout:
        return "unknown"

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return "unknown"

    streams = payload.get("streams")
    if not isinstance(streams, list) or not streams:
        return "unknown"
    stream = streams[0]
    if not isinstance(stream, dict):
        return "unknown"

    codec_name = stream.get("codec_name")
    codec_tag = stream.get("codec_tag_string")
    return _normalize_codec_name(
        str(codec_name) if codec_name else (str(codec_tag) if codec_tag else None)
    )


def _read_atom_header(fh: Any, offset: int, region_end: int) -> Tuple[int, bytes, int]:
    if offset + 8 > region_end:
        raise _AtomLayoutError(f"truncated MP4 atom header at byte {offset}")

    fh.seek(offset)
    header = fh.read(8)
    if len(header) != 8:
        raise _AtomLayoutError(f"unreadable MP4 atom header at byte {offset}")

    atom_size_32 = int.from_bytes(header[:4], "big")
    atom_type = header[4:8]
    header_size = 8

    if atom_size_32 == 1:
        extended = fh.read(8)
        if len(extended) != 8:
            raise _AtomLayoutError(f"truncated extended MP4 atom at byte {offset}")
        atom_size = int.from_bytes(extended, "big")
        header_size = 16
    elif atom_size_32 == 0:
        atom_size = region_end - offset
    else:
        atom_size = atom_size_32

    if atom_size < header_size:
        raise _AtomLayoutError(f"invalid MP4 atom size at byte {offset}")
    if offset + atom_size > region_end:
        raise _AtomLayoutError(f"MP4 atom at byte {offset} exceeds its parent")

    return atom_size, atom_type, header_size


def _atoms(fh: Any, *, offset: int, size: int) -> list[_Atom]:
    region_end = offset + size
    atoms: list[_Atom] = []
    while offset < region_end:
        atom_size, atom_type, header_size = _read_atom_header(fh, offset, region_end)
        atoms.append(
            _Atom(
                atom_type=atom_type,
                payload_offset=offset + header_size,
                payload_size=atom_size - header_size,
            )
        )
        offset += atom_size
    return atoms


def _children(fh: Any, parent: _Atom, atom_type: bytes) -> list[_Atom]:
    return [
        atom
        for atom in _atoms(
            fh, offset=parent.payload_offset, size=parent.payload_size
        )
        if atom.atom_type == atom_type
    ]


def _one_child(fh: Any, parent: _Atom, atom_type: bytes) -> _Atom:
    matches = _children(fh, parent, atom_type)
    if len(matches) != 1:
        raise _AtomLayoutError(
            f"video track requires exactly one {atom_type.decode('ascii')} atom"
        )
    return matches[0]


def _handler_type(fh: Any, mdia: _Atom) -> bytes:
    hdlr = _one_child(fh, mdia, b"hdlr")
    if hdlr.payload_size < 12:
        raise _AtomLayoutError("hdlr atom is too small")
    fh.seek(hdlr.payload_offset + 8)
    value = fh.read(4)
    if len(value) != 4:
        raise _AtomLayoutError("hdlr atom is unreadable")
    return value


def _scan_video_track_sync_samples(video_path: Path) -> _SyncSampleInspection:
    try:
        file_size = video_path.stat().st_size
        if file_size <= 0:
            return _SyncSampleInspection(
                semantics="unreadable",
                has_stss=None,
                status="malformed_atom_layout",
                error="MP4 file is empty",
            )
        with video_path.open("rb") as fh:
            top_level = _atoms(fh, offset=0, size=file_size)
            moov_atoms = [atom for atom in top_level if atom.atom_type == b"moov"]
            if not moov_atoms:
                return _SyncSampleInspection(
                    semantics="unreadable",
                    has_stss=None,
                    status="missing_moov",
                    error="moov atom not found",
                )
            if len(moov_atoms) != 1:
                raise _AtomLayoutError("MP4 contains multiple moov atoms")
            moov = moov_atoms[0]
            for trak in _children(fh, moov, b"trak"):
                mdia = _one_child(fh, trak, b"mdia")
                if _handler_type(fh, mdia) != b"vide":
                    continue
                minf = _one_child(fh, mdia, b"minf")
                stbl = _one_child(fh, minf, b"stbl")
                has_stss = bool(_children(fh, stbl, b"stss"))
                return _SyncSampleInspection(
                    semantics=(
                        "indexed_sync_samples" if has_stss else "all_samples_sync"
                    ),
                    has_stss=has_stss,
                    status="ok",
                )
            return _SyncSampleInspection(
                semantics="unreadable",
                has_stss=None,
                status="video_track_missing",
                error="moov atom does not contain a video track",
            )
    except _AtomLayoutError as exc:
        return _SyncSampleInspection(
            semantics="unreadable",
            has_stss=None,
            status="malformed_atom_layout",
            error=str(exc),
        )
    except OSError as exc:
        return _SyncSampleInspection(
            semantics="unreadable",
            has_stss=None,
            status="unreadable",
            error=f"failed to inspect MP4 atoms ({exc})",
        )


@dataclass(frozen=True)
class VideoTrackSyncSamples:
    """The video track's sync samples in decode order, read from the MP4 index.

    ``sync_sample_pts[n]`` is the presentation time of the n-th sync sample in
    ``timescale`` units, which is how ffmpeg timestamps that sample's frame.

    ``video_track_sync_samples`` also fills the fields a reader needs to check
    that frame number and presentation time agree, from the same ``stts`` walk:

    * ``sync_sample_indices[n]``: the 0-based sample (frame) number of the n-th
      sync sample.
    * ``sample_count``: the number of samples the track's ``stts`` declares.
    * ``uniform_sample_delta``: ``d`` when the presentation time of every
      sample ``k`` is exactly ``k * d`` (constant frame duration from time 0,
      so the k-th frame in decode order is the frame at time ``k * d``);
      ``None`` when frame durations vary or the track has no samples.
    * ``edit_end_pts``: ``None`` when the track has no edit list. Otherwise
      the time, in ``timescale`` units, at which its one identity edit stops
      presenting: a sample at or after it is in the file but trimmed from the
      presentation. ``0`` when that time cannot be read, so that nothing is
      taken as presented. The sync-sample fields ignore it.
    """

    timescale: int
    sync_sample_pts: Tuple[int, ...]
    sync_sample_indices: Tuple[int, ...] = ()
    sample_count: int = 0
    uniform_sample_delta: Optional[int] = None
    edit_end_pts: Optional[int] = None


def _payload(fh: Any, atom: _Atom) -> bytes:
    fh.seek(atom.payload_offset)
    data = fh.read(atom.payload_size)
    if len(data) != atom.payload_size:
        raise _AtomLayoutError(f"{atom.atom_type.decode('ascii')} atom is unreadable")
    return data


def _table(data: bytes, entry_size: int, name: str) -> Tuple[int, bytes]:
    """Entry count and entry bytes of a full box holding one table."""

    if len(data) < 8:
        raise _AtomLayoutError(f"{name} atom is too small")
    count = int.from_bytes(data[4:8], "big")
    body = data[8:]
    if len(body) < count * entry_size:
        raise _AtomLayoutError(f"{name} atom holds fewer entries than it declares")
    return count, body


def _mdhd_timescale(data: bytes) -> int:
    version = data[0] if data else None
    offset = {0: 12, 1: 20}.get(version)
    if offset is None or len(data) < offset + 4:
        raise _AtomLayoutError("mdhd atom is unreadable")
    timescale = int.from_bytes(data[offset : offset + 4], "big")
    if timescale <= 0:
        raise _AtomLayoutError("mdhd timescale is not positive")
    return timescale


def _edit_list_is_identity(fh: Any, trak: _Atom) -> bool:
    """True when the track has no edit list, or one edit starting at media time 0 at rate 1."""

    edts = _children(fh, trak, b"edts")
    if not edts:
        return True
    if len(edts) != 1:
        return False
    elst = _children(fh, edts[0], b"elst")
    if len(elst) != 1:
        return False
    data = _payload(fh, elst[0])
    version = data[0] if data else None
    entry_size = {0: 12, 1: 20}.get(version)
    if entry_size is None:
        return False
    count, body = _table(data, entry_size, "elst")
    if count != 1:
        return False
    time_size = 4 if version == 0 else 8
    media_time = int.from_bytes(body[time_size : 2 * time_size], "big", signed=True)
    media_rate = body[2 * time_size : 2 * time_size + 4]
    return media_time == 0 and media_rate == b"\x00\x01\x00\x00"


def _identity_edit_end_pts(
    fh: Any, moov: _Atom, trak: _Atom, media_timescale: int
) -> Optional[int]:
    """Where the track's identity edit stops presenting, in media time.

    Call only after ``_edit_list_is_identity`` accepted the track. The edit's
    duration is in the movie timescale (``mvhd``); it is converted rounding up,
    so an integer sample time is before the result exactly when it is before
    the edit's end. Never raises: an end that cannot be read is ``0``.
    """

    edts = _children(fh, trak, b"edts")
    if not edts:
        return None
    try:
        data = _payload(fh, _children(fh, edts[0], b"elst")[0])
        time_size = 4 if data[0] == 0 else 8
        segment_duration = int.from_bytes(data[8 : 8 + time_size], "big")
        movie_timescale = _mdhd_timescale(_payload(fh, _one_child(fh, moov, b"mvhd")))
    except (_AtomLayoutError, IndexError, OSError):
        return 0
    return -(-segment_duration * int(media_timescale) // movie_timescale)


def video_track_sync_samples(video_path: Path) -> VideoTrackSyncSamples:
    """Presentation times of the video track's sync samples, from ``moov`` alone.

    Reads only atom headers and the ``moov`` tables, never sample data. Supports
    the plain layout Orange's recorder writes: one video track whose
    presentation time equals its decode time (no ``ctts``) and whose edit list
    is absent or an identity. Anything else raises ``ValueError``, as does a
    malformed file; a track without ``stss`` has every sample as a sync sample.
    """

    video_path = Path(video_path)
    try:
        with video_path.open("rb") as fh:
            top_level = _atoms(fh, offset=0, size=video_path.stat().st_size)
            moov_atoms = [atom for atom in top_level if atom.atom_type == b"moov"]
            if len(moov_atoms) != 1:
                raise _AtomLayoutError("MP4 needs exactly one moov atom")
            video_traks = []
            for trak in _children(fh, moov_atoms[0], b"trak"):
                mdia = _one_child(fh, trak, b"mdia")
                if _handler_type(fh, mdia) == b"vide":
                    video_traks.append((trak, mdia))
            if len(video_traks) != 1:
                raise _AtomLayoutError("MP4 needs exactly one video track")
            trak, mdia = video_traks[0]
            if not _edit_list_is_identity(fh, trak):
                raise _AtomLayoutError("video track has a non-identity edit list")
            timescale = _mdhd_timescale(_payload(fh, _one_child(fh, mdia, b"mdhd")))
            edit_end_pts = _identity_edit_end_pts(fh, moov_atoms[0], trak, timescale)
            stbl = _one_child(fh, _one_child(fh, mdia, b"minf"), b"stbl")
            if _children(fh, stbl, b"ctts"):
                raise _AtomLayoutError("video track has composition offsets (ctts)")
            run_count, runs = _table(_payload(fh, _one_child(fh, stbl, b"stts")), 8, "stts")
            stss = _children(fh, stbl, b"stss")
            if len(stss) > 1:
                raise _AtomLayoutError("video track has more than one stss atom")
            if stss:
                count, body = _table(_payload(fh, stss[0]), 4, "stss")
                sync = [int.from_bytes(body[4 * i : 4 * i + 4], "big") for i in range(count)]
                if any(b <= a for a, b in zip(sync, sync[1:])) or (sync and sync[0] < 1):
                    raise _AtomLayoutError("stss sample numbers are not strictly increasing from 1")
            else:
                sync = None
    except OSError as exc:
        raise ValueError(f"{video_path.name}: failed to read the MP4 index ({exc})") from exc
    except _AtomLayoutError as exc:
        raise ValueError(f"{video_path.name}: {exc}") from exc

    # Walk the stts runs once: decode time of sample k (1-based) is the sum of
    # the deltas before it, and presentation time equals it in this layout.
    pts: list[int] = []
    wanted = iter(sync) if sync is not None else None
    target = next(wanted, None) if wanted is not None else None
    first_sample, time = 1, 0
    first_delta: Optional[int] = None
    uniform = True
    for i in range(run_count):
        samples = int.from_bytes(runs[8 * i : 8 * i + 4], "big")
        delta = int.from_bytes(runs[8 * i + 4 : 8 * i + 8], "big")
        end = first_sample + samples
        if samples:
            if first_delta is None:
                first_delta = delta
            # Sample k of this run is at time + delta * k. That is its sample
            # number times the first delta only when the run starts on that
            # grid and, past its first sample, steps by the same delta.
            if time != (first_sample - 1) * first_delta or (
                samples > 1 and delta != first_delta
            ):
                uniform = False
        if wanted is None:
            pts.extend(time + delta * k for k in range(samples))
        else:
            while target is not None and target < end:
                pts.append(time + delta * (target - first_sample))
                target = next(wanted, None)
        first_sample, time = end, time + delta * samples
    if target is not None:
        raise ValueError(f"{video_path.name}: stss names sample {target}, beyond the track's samples")
    sample_count = first_sample - 1
    return VideoTrackSyncSamples(
        timescale=timescale,
        sync_sample_pts=tuple(pts),
        sync_sample_indices=(
            tuple(number - 1 for number in sync)
            if sync is not None
            else tuple(range(sample_count))
        ),
        sample_count=sample_count,
        uniform_sample_delta=(
            first_delta if uniform and first_delta is not None and first_delta > 0 else None
        ),
        edit_end_pts=edit_end_pts,
    )


def _discover_orange_crop_evidence(
    video_path: Path,
) -> Optional[OrangeCropSyncEvidence]:
    if not video_path.stem.endswith("_crop_external"):
        return None
    summary = video_path.with_name(f"{video_path.stem}_summary.json")
    keyframes = video_path.with_name(f"{video_path.stem}_keyframe.json")
    if not summary.exists() and not keyframes.exists():
        return None
    return OrangeCropSyncEvidence(summary_path=summary, keyframe_path=keyframes)


def evaluate_keyframe_flags(
    video_path: Path,
    *,
    codec_name: Optional[str] = None,
    codec_probe: Optional[CodecProbe] = None,
    stss_scan: Optional[StssScan] = None,
    orange_crop_evidence: Optional[OrangeCropSyncEvidence] = None,
) -> tuple[dict[str, Any], Optional[str]]:
    video_path = Path(video_path)
    if not video_path.exists() or not video_path.is_file():
        return (
            {
                "schema_id": "palette.video.sync_sample_assessment.v1",
                "codec": "unknown",
                "has_stss": None,
                "sync_sample_semantics": "unreadable",
                "sync_sample_proof": None,
                "container_inspection_status": "file_missing",
                "orange_evidence": None,
                "needs_fix": False,
                "message": f"Video file not found: {video_path}",
            },
            None,
        )

    normalized_codec = (
        _normalize_codec_name(codec_name)
        if codec_name is not None
        else _normalize_codec_name((codec_probe or _probe_codec_name)(video_path))
    )
    if stss_scan is None:
        inspection = _scan_video_track_sync_samples(video_path)
    else:
        has_stss, scan_error = stss_scan(video_path)
        inspection = _SyncSampleInspection(
            semantics=(
                "unreadable"
                if scan_error
                else ("indexed_sync_samples" if has_stss else "all_samples_sync")
            ),
            has_stss=None if scan_error else bool(has_stss),
            status="unreadable" if scan_error else "ok",
            error=scan_error,
        )

    evidence = orange_crop_evidence or _discover_orange_crop_evidence(video_path)
    orange_assessment = None
    if normalized_codec == "hevc" and evidence is not None:
        orange_assessment = assess_orange_crop_sync_evidence(
            evidence,
            all_samples_sync_declared=(
                inspection.semantics == "all_samples_sync"
            ),
        )
    proof = (
        orange_assessment.status
        if orange_assessment is not None
        else ("container_declared" if inspection.status == "ok" else None)
    )
    needs_fix = bool(
        normalized_codec == "hevc"
        and proof == "orange_idr_sidecar_contradiction"
    )

    if normalized_codec != "hevc":
        if normalized_codec == "unknown":
            message = "Codec unknown; HEVC keyframe flag check not applicable."
        else:
            message = f"Codec '{normalized_codec}' is not HEVC; keyframe-flag fix not required."
    elif inspection.semantics == "unreadable":
        message = f"HEVC MP4 sync-sample inspection failed: {inspection.error}."
    elif inspection.semantics == "indexed_sync_samples":
        message = "HEVC MP4 video track uses an stss sync-sample index."
    else:
        message = (
            "HEVC MP4 video track omits stss; ISO BMFF therefore declares "
            "every sample to be a sync sample."
        )
    if orange_assessment is not None:
        if orange_assessment.status == "orange_idr_sidecar_verified":
            message = f"{message} Orange GOP=1 IDR sidecar proof verified."
        elif orange_assessment.status == "orange_idr_sidecar_unavailable":
            message = f"{message} Independent Orange IDR proof is unavailable."
        elif orange_assessment.status == "orange_idr_sidecar_contradiction":
            message = (
                f"{message} Orange producer evidence contradicts the sync-sample "
                f"claim: {orange_assessment.error}."
            )

    return (
        {
            "schema_id": "palette.video.sync_sample_assessment.v1",
            "codec": normalized_codec,
            "has_stss": inspection.has_stss,
            "sync_sample_semantics": inspection.semantics,
            "sync_sample_proof": proof,
            "container_inspection_status": inspection.status,
            "orange_evidence": (
                orange_assessment.as_dict()
                if orange_assessment is not None
                else None
            ),
            "needs_fix": bool(needs_fix),
            "message": message,
        },
        inspection.error,
    )


def check_hevc_keyframe_flags(
    video_path: Path,
    *,
    codec_name: Optional[str] = None,
    orange_crop_evidence: Optional[OrangeCropSyncEvidence] = None,
) -> dict[str, Any]:
    payload, _ = evaluate_keyframe_flags(
        Path(video_path),
        codec_name=codec_name,
        orange_crop_evidence=orange_crop_evidence,
    )
    return payload


def inspect_container(
    video_path: Path | str,
    *,
    codec_hint: Optional[str] = None,
    orange_crop_evidence: Optional[OrangeCropSyncEvidence] = None,
) -> tuple[ContainerInfo, list[Finding]]:
    path = Path(video_path).expanduser()
    payload, scan_error = evaluate_keyframe_flags(
        path,
        codec_name=codec_hint,
        orange_crop_evidence=orange_crop_evidence,
    )
    info = ContainerInfo(
        status="pass",
        codec=str(payload.get("codec") or "") or None,
        has_stss=bool(payload.get("has_stss")) if payload.get("has_stss") is not None else None,
        sync_sample_semantics=payload.get("sync_sample_semantics"),
        sync_sample_proof=payload.get("sync_sample_proof"),
        container_inspection_status=str(
            payload.get("container_inspection_status") or ""
        )
        or None,
        orange_evidence=(
            dict(payload["orange_evidence"])
            if isinstance(payload.get("orange_evidence"), dict)
            else None
        ),
        needs_fix=bool(payload.get("needs_fix")) if payload.get("needs_fix") is not None else None,
        message=str(payload.get("message") or "") or None,
        scan_error=scan_error,
    )
    findings: list[Finding] = []

    if not path.exists() or not path.is_file():
        info.status = "fail"
        findings.append(
            Finding(
                severity="fail",
                code="video.file_missing",
                summary="Video file not found for container inspection.",
                details=info.message,
                component="container",
            )
        )
        return info, findings

    if info.codec == "hevc" and info.sync_sample_semantics == "unreadable":
        info.status = "error"
        findings.append(
            Finding(
                severity="error",
                code="video.container_inspection_error",
                summary="HEVC MP4 sync-sample semantics could not be inspected.",
                details=info.message,
                component="container",
            )
        )
    elif info.codec == "hevc" and (
        info.sync_sample_proof == "orange_idr_sidecar_contradiction"
    ):
        info.status = "fail"
        findings.append(
            Finding(
                severity="fail",
                code="video.orange_sync_evidence_contradiction",
                summary="Orange producer evidence contradicts MP4 sync-sample semantics.",
                details=info.message,
                component="container",
            )
        )

    return info, findings
