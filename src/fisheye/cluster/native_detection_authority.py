"""Resolve canonical acquisition authority for native detection workflows."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Protocol

import pyarrow.parquet as pq

from fisheye.cluster.native_detection import NativeDetectionAuthoritySpec
from fisheye.shared.clipped_video_collection import (
    SOURCE_VIDEO_COLLECTION_METADATA_SCHEMA_ID,
    verify_clipped_video_collection_live_files,
)
from fisheye.shared.pixel_frame_authority import (
    PixelFrameAuthorityError,
    parse_acquisition_camera_frame,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

EXTERNAL_CLIPPED_FRAME_DOMAIN_MODE = "external_clipped_recording_frame_index_v1"


class NativeDetectionTarget(Protocol):
    recording_id: str
    analysis_zarr: Path


@dataclass(frozen=True)
class NativeArchiveAuthority:
    recording_identity: str
    camera_serial: str
    n_frames: int
    source_width: int
    source_height: int
    frame: NativeDetectionAuthoritySpec
    pixel: NativeDetectionAuthoritySpec

    def to_json(self) -> dict[str, object]:
        return {
            "recording_identity": self.recording_identity,
            "camera_serial": self.camera_serial,
            "n_frames": self.n_frames,
            "source_width": self.source_width,
            "source_height": self.source_height,
            "source_frame_authority": {
                "record_ref": self.frame.record_ref,
                "record_sha256": self.frame.record_sha256,
            },
            "source_pixel_authority": {
                "record_ref": self.pixel.record_ref,
                "record_sha256": self.pixel.record_sha256,
            },
            "pixel_authority_basis": "acquisition_camera_frame.width_px_height_px",
        }


def _zarr_attrs(path: Path) -> Mapping[str, Any]:
    # Historical roots may carry unrelated NaN/Infinity values. The selected
    # acquisition record itself is validated through canonical_json_sha256.
    with (path / "zarr.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a Zarr JSON object at {path}.")
    attrs = payload.get("attributes")
    if not isinstance(attrs, Mapping):
        raise ValueError(f"Zarr node has no attributes mapping: {path}")
    return attrs


def load_native_archive_authority(
    target: NativeDetectionTarget,
) -> NativeArchiveAuthority:
    """Resolve the immutable acquisition record used for time and pixels."""

    return _load_native_archive_record(target)[0]


def _load_native_archive_record(
    target: NativeDetectionTarget,
) -> tuple[NativeArchiveAuthority, Mapping[str, Any]]:
    archive = target.analysis_zarr.expanduser().resolve()
    root_attrs = _zarr_attrs(archive)
    recording_identity = str(root_attrs.get("recording_id") or "").strip()
    if not recording_identity or recording_identity != target.recording_id:
        raise ValueError(
            "Target recording_id differs from the analysis archive identity: "
            f"target={target.recording_id!r}, archive={recording_identity!r}."
        )
    raw_attrs = _zarr_attrs(archive / "raw_video")
    status = raw_attrs.get("acquisition_authority_publication_status")
    if not isinstance(status, Mapping):
        raise ValueError("Analysis archive lacks acquisition publication status.")
    if status.get("status") != "published_canonical_v1":
        raise ValueError("Acquisition authority is not published canonical v1.")
    authority_path = str(status.get("authority_path") or "").strip().strip("/")
    expected_prefix = "analysis/acquisition_camera_frames/"
    if not authority_path.startswith(expected_prefix):
        raise ValueError("Acquisition authority path is not canonical.")
    camera_serial = authority_path.removeprefix(expected_prefix)
    if not camera_serial or "/" in camera_serial:
        raise ValueError("Acquisition authority camera serial is invalid.")
    authority_attrs = _zarr_attrs(archive / authority_path)
    record = authority_attrs.get("acquisition_camera_frame")
    if not isinstance(record, Mapping):
        raise ValueError("Canonical acquisition-camera record is missing.")
    digest = str(authority_attrs.get("acquisition_camera_frame_sha256") or "")
    if digest != canonical_json_sha256(record):
        raise ValueError("Acquisition-camera record digest is stale.")
    if record.get("recording_id") != recording_identity:
        raise ValueError("Acquisition-camera record has the wrong recording identity.")
    if str(record.get("camera_id") or "") != camera_serial:
        raise ValueError("Acquisition-camera record has the wrong camera serial.")
    n_frames = int(record.get("source_total_frames") or 0)
    width = int(record.get("width_px") or 0)
    height = int(record.get("height_px") or 0)
    if min(n_frames, width, height) <= 0:
        raise ValueError("Acquisition-camera record has invalid source dimensions.")
    if int(record.get("frame_count") or 0) != n_frames:
        raise ValueError("Acquisition-camera frame count disagrees with source extent.")
    pointer = NativeDetectionAuthoritySpec(
        record_ref=f"/{authority_path}@acquisition_camera_frame",
        record_sha256=digest,
    )
    authority = NativeArchiveAuthority(
        recording_identity=recording_identity,
        camera_serial=camera_serial,
        n_frames=n_frames,
        source_width=width,
        source_height=height,
        frame=pointer,
        pixel=pointer,
    )
    return authority, record


def validate_recording_frame_index(path: Path, *, n_frames: int) -> None:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"recording_frame_index.parquet not found: {resolved}")
    parquet = pq.ParquetFile(resolved)
    required = {
        "camera_serial",
        "clip_id",
        "clip_local_frame_index",
        "parent_frame_index",
    }
    missing = sorted(required - set(parquet.schema_arrow.names))
    if missing:
        raise ValueError(f"recording frame index is missing columns: {missing}")
    if parquet.metadata.num_rows != int(n_frames):
        raise ValueError(
            "recording frame index row count differs from acquisition authority: "
            f"{parquet.metadata.num_rows} != {n_frames}."
        )


def recording_frame_work_unit_intervals(
    path: Path, *, n_frames: int
) -> dict[tuple[int, str], tuple[int, int]]:
    """Return exact half-open acquisition-frame intervals for clipped work units."""

    validate_recording_frame_index(path, n_frames=n_frames)
    table = pq.read_table(
        path.expanduser().resolve(),
        columns=["clip_index", "clip_id", "parent_frame_index"],
    )
    rows = table.to_pydict()
    grouped: dict[tuple[int, str], list[int]] = {}
    for clip_index, clip_id, frame in zip(
        rows["clip_index"],
        rows["clip_id"],
        rows["parent_frame_index"],
        strict=True,
    ):
        grouped.setdefault((int(clip_index), str(clip_id)), []).append(int(frame))
    intervals: dict[tuple[int, str], tuple[int, int]] = {}
    observed: list[int] = []
    for key, frames in grouped.items():
        ordered = sorted(frames)
        start = ordered[0]
        stop = ordered[-1] + 1
        if ordered != list(range(start, stop)):
            raise ValueError(f"Recording work unit {key!r} is not frame-contiguous.")
        intervals[key] = (start, stop)
        observed.extend(ordered)
    if sorted(observed) != list(range(int(n_frames))):
        raise ValueError("Recording work-unit intervals do not cover every frame once.")
    return intervals


@dataclass(frozen=True)
class NativeClipCollectionMember:
    """One sealed clip and its half-open canonical recording-frame interval."""

    clip_id: str
    clip_index: int
    video_path: Path
    frame_count: int
    frame_start: int
    frame_stop: int

    def to_json(self) -> dict[str, object]:
        return {
            "clip_id": self.clip_id,
            "clip_index": self.clip_index,
            "video_path": str(self.video_path),
            "frame_count": self.frame_count,
            "frame_start": self.frame_start,
            "frame_stop": self.frame_stop,
        }


@dataclass(frozen=True)
class NativeClipCollectionAuthority:
    """Acquisition authority plus its sealed, live-verified clip collection."""

    archive: NativeArchiveAuthority
    recording_clip_index: Path
    recording_frame_index: Path
    recording_frame_index_sha256: str
    collection_sha256: str
    members: tuple[NativeClipCollectionMember, ...]

    def to_json(self) -> dict[str, object]:
        return {
            "frame_domain_mode": EXTERNAL_CLIPPED_FRAME_DOMAIN_MODE,
            "recording_clip_index": str(self.recording_clip_index),
            "recording_frame_index": str(self.recording_frame_index),
            "recording_frame_index_sha256": self.recording_frame_index_sha256,
            "collection_sha256": self.collection_sha256,
            "n_frames": self.archive.n_frames,
            "members": [member.to_json() for member in self.members],
        }


def load_native_clip_collection_authority(
    target: NativeDetectionTarget,
    *,
    recording_dir: Path,
) -> NativeClipCollectionAuthority:
    """Bind an external clipped source to its sealed acquisition frame domain.

    The acquisition-camera record digest seals the clipped collection and its
    recording-frame index digest. Live index files and member stat identities
    are reverified, then the frame index itself must place every sealed member
    on its declared canonical interval.
    """

    authority, raw_record = _load_native_archive_record(target)
    try:
        record = parse_acquisition_camera_frame(raw_record)
    except PixelFrameAuthorityError as exc:
        raise ValueError(f"Acquisition-camera record is invalid: {exc}") from exc
    metadata = record.source_video_metadata
    frame_domain = record.frame_domain
    if (
        metadata.get("schema_id") != SOURCE_VIDEO_COLLECTION_METADATA_SCHEMA_ID
        or frame_domain.get("mode") != EXTERNAL_CLIPPED_FRAME_DOMAIN_MODE
    ):
        raise ValueError(
            "Acquisition authority is not an external clipped-video collection: "
            f"frame_domain.mode={frame_domain.get('mode')!r}."
        )
    files = verify_clipped_video_collection_live_files(recording_dir, metadata)
    if files.collection_sha256 != frame_domain.get("collection_sha256"):
        raise ValueError("Clipped collection digest differs from the frame domain.")
    clip_index_path, frame_index_path, _manifest = files.index_paths
    intervals = recording_frame_work_unit_intervals(
        frame_index_path, n_frames=authority.n_frames
    )
    members: list[NativeClipCollectionMember] = []
    for raw, video_path in zip(
        metadata["collection"]["members"], files.member_paths, strict=True
    ):
        key = (int(raw["clip_index"]), str(raw["clip_id"]))
        declared = (
            int(raw["first_frame_index"]),
            int(raw["last_frame_index_inclusive"]) + 1,
        )
        if intervals.get(key) != declared:
            raise ValueError(
                f"Recording frame index maps clip {key!r} to {intervals.get(key)!r}; "
                f"the sealed collection declares {declared!r}."
            )
        members.append(
            NativeClipCollectionMember(
                clip_id=key[1],
                clip_index=key[0],
                video_path=video_path,
                frame_count=int(raw["frame_count"]),
                frame_start=declared[0],
                frame_stop=declared[1],
            )
        )
    if set(intervals) != {(item.clip_index, item.clip_id) for item in members}:
        raise ValueError("Recording frame index has clips absent from the collection.")
    return NativeClipCollectionAuthority(
        archive=authority,
        recording_clip_index=clip_index_path,
        recording_frame_index=frame_index_path,
        recording_frame_index_sha256=str(
            frame_domain["recording_frame_index_sha256"]
        ),
        collection_sha256=files.collection_sha256,
        members=tuple(members),
    )


__all__ = [
    "EXTERNAL_CLIPPED_FRAME_DOMAIN_MODE",
    "NativeArchiveAuthority",
    "NativeClipCollectionAuthority",
    "NativeClipCollectionMember",
    "load_native_archive_authority",
    "load_native_clip_collection_authority",
    "validate_recording_frame_index",
    "recording_frame_work_unit_intervals",
]
