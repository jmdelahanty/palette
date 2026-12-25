#!/usr/bin/env python3
"""Seal one training-store task per camera stream for the runner's chain.

The ``training_store`` chain (``workflows/chains/training_store.json``) builds
a recording's ``<recording>_training.zarr``: sampled base, registered detector
run, review run, and, once a person has accepted the boxes, crops. The runner
chooses nothing: this command decides everything for a stream and freezes it
in a sealed task under ``<campaign-dir>/tasks/``.

For each stream it reads the recording's analysis Zarr (read-only) for the
recording's folder, camera, full video, frame count, crop video and crop
metadata; chooses frames with the motion-weighted selector; and names every
run from ``--run-tag``. The store is always
``<recording>/zarr/<recording name>_training.zarr``: one store per recording,
beside the recording.

Two layouts of the analysis Zarr are recognised, and anything else is refused:

- ``clipped_video_collection`` (unified recordings, 2026-11-05 onward):
  ``source_video_metadata.collection`` lists the full video, and the crop
  ledger's ``source_media_members`` the crop video and its metadata. Each must
  be exactly one file.
- ``single_video`` (earlier recordings, for example 2026-08): no collection;
  ``source_video_metadata`` is ``palette.source_video_metadata.v2`` with
  layout ``single_video`` and a recording-relative locator, resolved by
  ``fisheye.shared.source_video_metadata``; the current crop ledger is a
  ``single_video_v1`` ledger, with no member table, naming its crop video and
  metadata inside the recording. Its row count is the crop video's frame
  count.

In both, the chain takes frame ``i`` of the full video to be acquisition frame
``i`` (``recording_frame_id - 1``), the numbering of the crop metadata and the
swim-bout runs. A ``single_video`` recording is sealed only when its analysis
Zarr declares exactly that, with the proof that the video decodes to exactly
that many frames:

- the acquisition frame domain
  ``analysis/acquisition_camera_frames/<camera>@acquisition_camera_frame``
  (verified by ``load_persisted_acquisition_camera_authority``) is
  ``external_video_sequential_frame_index_v1`` from frame 0, and its frame
  count equals ``source_video_metadata.total_frames`` and the crop ledger's
  row count;
- the detection run that ``detect_runs`` selects (or, for a canonical
  successor, the legacy run it names as its source) carries a digest-verified
  ``detection_acquisition_frame_mapping``: the decode-index-to-acquisition
  identity over the full video, bound to that frame-domain record, to this
  video's locator and fingerprint and to the same frame count, with an
  exact-count ``decode_domain_proof`` and that many frames processed.

The clipped-collection layout is sealed without this check, as before.

Frames chosen some other way are given with ``--frame-list`` (repeatable), for
one stream at a time. The lists are ``palette.sampled_training_frame_list``
documents of that camera's video. The store's frames are every frame named by
any of them, and the sealed frame list records each list's path and SHA-256.
The selector does not run. A list carries no recording identity, so the only
check that it belongs to this video is that its frames exist in it.

It writes only inside ``--campaign-dir``. An existing frame list or task is
kept if it is byte for byte what this command would write, and refused
otherwise: a changed decision needs a new campaign folder or run tag. A
recording that already has a training store, and no task of this campaign
that made it, is refused here and not after a wait in the cluster queue.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Optional, Sequence

from fisheye.flow.chain import seal_task
from fisheye.shared.coordinate_record import bind_persisted_coordinate_record
from fisheye.shared.acquisition_crop_stream_ledger import (
    ACQUISITION_CROP_LEDGER_RUNS_GROUP,
    ACQUISITION_CROP_SOURCE_PROFILE_SINGLE,
    validate_current_acquisition_crop_stream_ledger,
)
from fisheye.shared.observation_coordinate_publication import (
    DETECTION_ACQUISITION_MAPPING_ATTR,
    DETECTION_ACQUISITION_MAPPING_SCHEMA_ID,
    DETECTION_ACQUISITION_MAPPING_SCHEMA_VERSION,
    SUPPORTED_DETECTION_DECODE_DOMAIN_PROOFS,
)
from fisheye.shared.pixel_frame_authority import (
    ACQUISITION_CAMERA_FRAME_ATTR,
    load_persisted_acquisition_camera_authority,
)
from fisheye.shared.sampled_training_frame_list import (
    read_sampled_training_frame_list_document,
    sampled_training_frame_list_document,
    validate_sampled_training_frame_list,
)
from fisheye.shared.source_video_metadata import (
    SOURCE_VIDEO_LAYOUT_SINGLE,
    SOURCE_VIDEO_LOCATOR_RECORDING_RELATIVE,
    SOURCE_VIDEO_METADATA_SCHEMA_ID,
    resolve_source_video,
)
from fisheye.shared.zarr.canonical_detection_manifest import (
    CANONICAL_DETECTION_LEGACY_SOURCE_SCHEMA_ID,
)
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.shared.zarr_run_completion import (
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
    resolve_latest_complete_run_name,
)
from fisheye.training.motion_weighted_frame_selection import (
    MotionWeightedSelectionParameters,
)
from fisheye.utils.predict_training_detections import read_model_spec_document
from fisheye.utils.select_motion_weighted_training_frames import (
    build_motion_weighted_frame_list,
)

CHAIN_ID = "training_store"
DEFAULT_REFINE_CONFIG = "configs/fisheye/training_review_seed_refine.yaml"
_REPO_ROOT = Path(__file__).resolve().parents[3]
CROP_STREAM_PATH = "analysis/acquisition_video_streams/streams/crop"
SUPPLIED_FRAME_LISTS_METHOD_ID = "palette.supplied_frame_lists"
SUPPLIED_FRAME_LISTS_METHOD_VERSION = 1
_RUN_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_]{0,47}")
VIDEO_LAYOUT_COLLECTION = "clipped_video_collection"
VIDEO_LAYOUT_SINGLE = "single_video"
# The acquisition frame domain a single-video recording must declare, and the
# full-decode identity mapping that proves it (written by detect_yolo; checked
# by fisheye.shared.pixel_frame_authority and observation_coordinate_publication).
SEQUENTIAL_FRAME_DOMAIN = "external_video_sequential_frame_index_v1"
DECODE_IDENTITY_OPERATION = "full_untrimmed_video_decode_identity_to_acquisition_v1"
DECODE_IDENTITY_DIRECTION = "decode_frame_index_to_source_acquisition_frame_index"
DECODE_IDENTITY_PROOF = "exact_locator_and_stat_fingerprint_revalidated_after_full_decode"


def _one_member(members: Any, *, what: str) -> dict[str, Any]:
    if not isinstance(members, list) or len(members) != 1 or not isinstance(members[0], dict):
        count = len(members) if isinstance(members, list) else 0
        raise ValueError(
            f"{what} has {count} video members; this chain builds a store from "
            "a recording whose video is one file."
        )
    return members[0]


def _existing_file(path: Path, *, what: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    return path


def is_single_video_layout(video: Any) -> bool:
    """True when ``source_video_metadata`` is the earlier single-video layout.

    The stated criteria: no ``collection``; schema
    ``palette.source_video_metadata.v2``; layout ``single_video``; and a
    recording-relative locator. The crop ledger is checked separately.
    """

    if not isinstance(video, dict) or "collection" in video:
        return False
    locator = video.get("locator")
    return (
        video.get("schema_id") == SOURCE_VIDEO_METADATA_SCHEMA_ID
        and video.get("layout") == SOURCE_VIDEO_LAYOUT_SINGLE
        and isinstance(locator, dict)
        and locator.get("kind") == SOURCE_VIDEO_LOCATOR_RECORDING_RELATIVE
    )


def _inside(path: Any, recording_dir: Path, *, what: str) -> str:
    text = str(path or "")
    if not text or not Path(text).is_absolute():
        raise ValueError(f"The crop ledger names no absolute {what} path.")
    if not Path(text).resolve().is_relative_to(recording_dir.resolve()):
        raise ValueError(f"The crop ledger's {what} is outside the recording: {text}")
    return text


def _single_video_crop_member(
    ledger: Any, publication: Any, recording_dir: Path
) -> dict[str, Any]:
    """The crop video of a single-video recording, in a collection member's shape."""

    if publication.source_profile != ACQUISITION_CROP_SOURCE_PROFILE_SINGLE:
        raise ValueError(
            "The recording's full video is a single file, but its crop ledger is a "
            f"{publication.source_profile!r} ledger, not {ACQUISITION_CROP_SOURCE_PROFILE_SINGLE!r}."
        )
    attrs = dict(ledger.attrs)
    if "source_media_members" in attrs:
        raise ValueError(
            "The single-video crop ledger also lists video members; refusing to choose."
        )
    return {
        # The ledger has one row per crop-video frame (its publisher checks
        # the rows against the stream's frame count).
        "frame_count": int(publication.row_count),
        "crop_video": {
            "resolved_path": _inside(attrs.get("source_video_path"), recording_dir, what="crop video"),
        },
        "crop_metadata_path": _inside(
            attrs.get("source_metadata_path"), recording_dir, what="crop metadata"
        ),
    }


def _declared_frame_domain(
    root: Any, analysis_zarr: Path, *, camera_id: str, total_frames: int, ledger_rows: int | None
) -> Any:
    """The verified acquisition frame record, or a refusal naming what differs.

    ``ledger_rows`` is ``None`` for a recording with no crop stream
    (``fisheye.utils.seal_full_frame_training_store_tasks``).
    """

    path = f"analysis/acquisition_camera_frames/{camera_id}"
    try:
        node = root[path]
    except KeyError:
        node = None
    raw = dict(node.attrs).get(ACQUISITION_CAMERA_FRAME_ATTR) if node is not None else None
    domain = raw.get("frame_domain") if isinstance(raw, dict) else None
    if not isinstance(domain, dict):
        raise ValueError(
            f"{analysis_zarr} declares no acquisition frame domain ({path} has no "
            f"{ACQUISITION_CAMERA_FRAME_ATTR}); a single-video recording needs "
            f"{SEQUENTIAL_FRAME_DOMAIN}."
        )
    if domain.get("mode") != SEQUENTIAL_FRAME_DOMAIN:
        raise ValueError(
            f"{analysis_zarr} declares the acquisition frame domain {domain.get('mode')!r}, "
            f"not {SEQUENTIAL_FRAME_DOMAIN!r}."
        )
    if domain.get("first_frame_index") != 0:
        raise ValueError(
            f"{analysis_zarr}: its frame domain starts at frame "
            f"{domain.get('first_frame_index')!r}, not 0."
        )
    last = domain.get("last_frame_index_inclusive")
    declared = {
        "frame_count": raw.get("frame_count"),
        "source_total_frames": raw.get("source_total_frames"),
        "last_frame_index_inclusive + 1": last + 1 if type(last) is int else last,
    }
    counts = [("source_video_metadata.total_frames", total_frames)]
    if ledger_rows is not None:
        counts.append(("the crop ledger's row count", ledger_rows))
    for name, value in declared.items():
        for other, count in counts:
            if value != count:
                raise ValueError(
                    f"{analysis_zarr}: its frame domain declares {name} = {value}, "
                    f"but {other} is {count}."
                )
    try:
        _, frame = load_persisted_acquisition_camera_authority(root, expected_camera_id=camera_id)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{analysis_zarr}: its acquisition frame domain record does not verify: {exc}"
        ) from exc
    return frame


def _exact_count_proof(
    root: Any, analysis_zarr: Path, *, frame: Any, video: dict[str, Any], total_frames: int
) -> str:
    """Refuse unless the selected detection run proves the full decode is that domain.

    Returns the SHA-256 of the run's verified decode-identity mapping record.
    """

    missing = f"{analysis_zarr} has no exact-count proof of its frame domain"
    runs = root.get("detect_runs")
    selected = resolve_latest_complete_run_name(runs) if runs is not None else None
    if selected is None:
        raise ValueError(f"{missing}: detect_runs selects no complete detection run.")
    attrs = dict(runs[selected].attrs)
    evidence = attrs.get("source_evidence")
    if (
        DETECTION_ACQUISITION_MAPPING_ATTR not in attrs
        and isinstance(evidence, dict)
        and evidence.get("schema_id") == CANONICAL_DETECTION_LEGACY_SOURCE_SCHEMA_ID
    ):
        # A canonical successor carries its legacy source run's proof by reference.
        selected = str(evidence.get("source_run_id") or "")
        if selected not in runs:
            raise ValueError(f"{missing}: the selected run's source run {selected!r} is absent.")
        attrs = dict(runs[selected].attrs)
    where = f"detect_runs/{selected}"
    if str(attrs.get(RUN_COMPLETION_STATUS_ATTR) or "").lower() != RUN_STATUS_COMPLETE:
        raise ValueError(f"{missing}: {where} is not complete.")
    if DETECTION_ACQUISITION_MAPPING_ATTR not in attrs:
        raise ValueError(f"{missing}: {where} has no {DETECTION_ACQUISITION_MAPPING_ATTR}.")
    try:
        bound = bind_persisted_coordinate_record(
            runs[selected], attr_name=DETECTION_ACQUISITION_MAPPING_ATTR
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{missing}: {where} {DETECTION_ACQUISITION_MAPPING_ATTR} does not verify: {exc}") from exc
    mapping = bound.record
    proof = attrs.get("decode_domain_proof")
    if proof not in SUPPORTED_DETECTION_DECODE_DOMAIN_PROOFS:
        raise ValueError(
            f"{analysis_zarr}: {where} decode_domain_proof is {proof!r}, not an exact-count "
            f"proof ({', '.join(sorted(SUPPORTED_DETECTION_DECODE_DOMAIN_PROOFS))})."
        )
    timing = attrs.get("timing_summary")
    processed = timing.get("frames_processed") if isinstance(timing, dict) else None
    if processed != total_frames:
        raise ValueError(
            f"{analysis_zarr}: {where} decoded {processed} frames, but "
            f"source_video_metadata.total_frames is {total_frames}."
        )
    expected = {
        "schema_id": DETECTION_ACQUISITION_MAPPING_SCHEMA_ID,
        "schema_version": DETECTION_ACQUISITION_MAPPING_SCHEMA_VERSION,
        "operation": DECODE_IDENTITY_OPERATION,
        "direction": DECODE_IDENTITY_DIRECTION,
        "proof": DECODE_IDENTITY_PROOF,
        "source_total_frames": total_frames,
        "acquisition_camera_frame": {
            "record_ref": frame.record_ref,
            "record_sha256": frame.record_sha256,
        },
        "source_video_locator": video.get("locator"),
        "source_video_fingerprint": video.get("file_fingerprint"),
    }
    for name, value in expected.items():
        if mapping.get(name) != value:
            raise ValueError(
                f"{analysis_zarr}: {where} {DETECTION_ACQUISITION_MAPPING_ATTR}.{name} is "
                f"{mapping.get(name)!r}, expected {value!r}."
            )
    return str(bound.record_sha256)


def stream_facts(analysis_zarr: Path) -> dict[str, Any]:
    """What the recording's own Zarr says about one camera stream. Reads only."""

    root = open_zarr_group_direct(analysis_zarr, mode="r")
    attrs = dict(root.attrs)
    recording_dir = Path(str(attrs.get("recording_path") or "")).expanduser()
    camera_id = str(attrs.get("camera_id") or "")
    if not recording_dir.is_dir() or not camera_id:
        raise ValueError(f"{analysis_zarr} does not name its recording folder and camera.")
    if analysis_zarr.resolve().parent != (recording_dir / "zarr").resolve():
        raise ValueError(f"{analysis_zarr} is not in its recording's zarr folder.")
    video = attrs.get("source_video_metadata")
    if isinstance(video, dict) and isinstance(video.get("collection"), dict):
        layout = VIDEO_LAYOUT_COLLECTION
        full = _one_member(video["collection"].get("members"), what="The full-frame video")
    elif is_single_video_layout(video):
        layout = VIDEO_LAYOUT_SINGLE
        if str(video.get("camera_id") or camera_id) != camera_id:
            raise ValueError(f"{analysis_zarr}: its video metadata names another camera.")
        # The owning resolver refuses a locator that leaves the recording and
        # compatibility path attrs that name another file.
        resolve_source_video(root, zarr_path=analysis_zarr)
        full = {"relative_path": video["locator"]["relative_path"]}
    else:
        raise ValueError(
            f"{analysis_zarr} records no full-frame video collection, and is not a "
            f"{SOURCE_VIDEO_LAYOUT_SINGLE} recording ({SOURCE_VIDEO_METADATA_SCHEMA_ID} "
            "with a recording-relative locator)."
        )
    publication = validate_current_acquisition_crop_stream_ledger(root)
    ledger = root[CROP_STREAM_PATH][ACQUISITION_CROP_LEDGER_RUNS_GROUP][publication.run_name]
    if layout == VIDEO_LAYOUT_COLLECTION:
        crop = _one_member(ledger.attrs.get("source_media_members"), what="The crop video")
    else:
        crop = _single_video_crop_member(ledger, publication, recording_dir)
        frame = _declared_frame_domain(
            root, analysis_zarr, camera_id=camera_id,
            total_frames=int(video["total_frames"]), ledger_rows=int(crop["frame_count"]),
        )
        _exact_count_proof(
            root, analysis_zarr, frame=frame, video=video, total_frames=int(video["total_frames"])
        )
    if int(crop.get("frame_count", -1)) != int(video["total_frames"]):
        raise ValueError("The crop video and the full-frame video disagree on the frame count.")
    crop_video = _existing_file(Path(crop["crop_video"]["resolved_path"]), what="Crop video")
    return {
        "recording_name": recording_dir.name,
        "recording_dir": recording_dir,
        "camera_id": camera_id,
        "video_path": _existing_file(recording_dir / full["relative_path"], what="Full-frame video"),
        "source_frame_count": int(video["total_frames"]),
        "crop_video_path": crop_video,
        "crop_metadata_path": _existing_file(Path(crop["crop_metadata_path"]), what="Crop metadata"),
        # The recorder writes its encoder summary beside the crop video.
        "crop_summary_path": _existing_file(
            crop_video.with_name(f"{crop_video.stem}_summary.json"), what="Crop video summary"
        ),
        "ledger_record_sha256": publication.record_sha256,
        "video_layout": layout,
    }


def _write_once(path: Path, text: str, *, what: str) -> str:
    """Write ``text`` unless the file already holds exactly it; return its sha256."""

    data = text.encode("utf-8")
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(
                f"{what} already exists with different content: {path}. "
                "Use a new campaign folder or run tag."
            )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def build_supplied_frame_list(
    frame_lists: Sequence[Path], *, source_frame_count: int
) -> dict[str, Any]:
    """One frame list holding every frame named by any of ``frame_lists``.

    Each list must be a valid list for a video of ``source_frame_count``
    frames. The result is a version 2 document whose ``selection`` block names
    every list by path and SHA-256, in the order given, and keeps a list's own
    ``selection`` block when it has one.
    """

    if not frame_lists:
        raise ValueError("No frame list was given.")
    frames: set[int] = set()
    sources: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for given in frame_lists:
        path = Path(given).expanduser().resolve()
        if path in seen:
            raise ValueError(f"Frame list given twice: {path}")
        seen.add(path)
        if not path.is_file():
            raise FileNotFoundError(f"Frame list not found: {path}")
        document = read_sampled_training_frame_list_document(path)
        try:
            validate_sampled_training_frame_list(
                document.source_frame_indices,
                source_frame_count=source_frame_count,
                skip_tail_frames=0,
            )
        except ValueError as exc:
            raise ValueError(f"Frame list {path} does not fit this video: {exc}") from exc
        source: dict[str, Any] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "schema_version": document.schema_version,
            "frame_count": len(document.source_frame_indices),
        }
        if document.selection is not None:
            source["selection"] = document.selection
        sources.append(source)
        frames.update(document.source_frame_indices)
    return sampled_training_frame_list_document(
        sorted(frames),
        selection={
            "method_id": SUPPLIED_FRAME_LISTS_METHOD_ID,
            "method_version": SUPPLIED_FRAME_LISTS_METHOD_VERSION,
            "source_frame_count": int(source_frame_count),
            "sources": sources,
            "counts": {"selected": len(frames)},
        },
    )


def seal_stream(
    analysis_zarr: Path,
    *,
    campaign_dir: Path,
    detector_model_spec: Path,
    import_config: str,
    run_tag: str,
    refine_config: str = DEFAULT_REFINE_CONFIG,
    parameters: MotionWeightedSelectionParameters | None = None,
    frame_lists: Sequence[Path] | None = None,
) -> dict[str, Any]:
    if frame_lists is not None and parameters is not None:
        raise ValueError(
            "Give supplied frame lists or selector parameters, not both: "
            "the selector does not run when the frames are supplied."
        )
    facts = stream_facts(Path(analysis_zarr).expanduser().resolve())
    name = facts["recording_name"]
    store = facts["recording_dir"] / "zarr" / f"{name}_training.zarr"
    frame_list = campaign_dir / "frame_lists" / f"{name}.frames.json"
    task_path = campaign_dir / "tasks" / f"{name}.json"
    if store.exists() and not task_path.exists():
        raise FileExistsError(
            f"{name} already has a training store that no task of this campaign "
            f"made: {store}. This chain builds a recording's store from nothing; "
            "it does not add a base to an existing one."
        )
    if frame_lists is not None:
        document = build_supplied_frame_list(
            frame_lists, source_frame_count=facts["source_frame_count"]
        )
    else:
        document = build_motion_weighted_frame_list(
            facts["crop_metadata_path"],
            source_frame_count=facts["source_frame_count"],
            parameters=parameters,
        )
    frame_list_sha256 = _write_once(
        frame_list, json.dumps(document, sort_keys=True, allow_nan=False) + "\n", what="Frame list"
    )
    detect_run = f"detect_{run_tag}"
    refined_run = f"refined_detect_review_{run_tag}"
    crop_run = f"crop_acquisition_384_{run_tag}"
    task = seal_task(CHAIN_ID, name, {
        "recording_dir": str(facts["recording_dir"]),
        "camera_id": facts["camera_id"],
        "training_zarr": str(store),
        "video_path": str(facts["video_path"]),
        "source_frame_count": str(facts["source_frame_count"]),
        "import_config": import_config,
        "refine_config": refine_config,
        "frame_list": str(frame_list),
        "frame_list_sha256": frame_list_sha256,
        "detector_model_spec": str(detector_model_spec),
        "detect_artifact_run": f"detect_artifact_{run_tag}",
        "detect_run": detect_run,
        "detect_run_path": str(store / "detect_runs" / detect_run),
        "refined_run": refined_run,
        "refined_run_path": str(store / "refined_detect_runs" / refined_run),
        "crop_run": crop_run,
        "crop_run_path": str(store / "crop_runs" / crop_run),
        "crop_video_path": str(facts["crop_video_path"]),
        "crop_metadata_path": str(facts["crop_metadata_path"]),
        "crop_summary_path": str(facts["crop_summary_path"]),
    })
    _write_once(task_path, json.dumps(task, indent=2, sort_keys=True) + "\n", what="Task")
    result = {
        "recording": name,
        "task": str(task_path),
        "task_sha256": task["task_sha256"],
        "training_zarr": str(store),
        "frames": len(document["source_frame_indices"]),
        "video_layout": facts["video_layout"],
    }
    if frame_lists is not None:
        result["supplied_frame_lists"] = len(frame_lists)
    else:
        counts = document["selection"]["counts"]
        result["moving_frames"] = counts["moving_selected"]
        result["still_frames"] = counts["still_selected"]
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    defaults = MotionWeightedSelectionParameters()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--campaign-dir", type=Path, required=True,
                        help="Campaign folder; tasks/ and frame_lists/ are written inside it.")
    parser.add_argument("--analysis-zarr", type=Path, action="append", required=True,
                        help="A camera stream's analysis Zarr; repeat for each stream.")
    parser.add_argument("--detector-model-spec", type=Path, required=True,
                        help="Document from fisheye.utils.resolve_detection_model_spec.")
    parser.add_argument("--import-config", required=True,
                        help="Import config path as the job will see it (relative to the deployment).")
    parser.add_argument("--refine-config", default=DEFAULT_REFINE_CONFIG,
                        help=f"Review-seed config, relative to the deployment (default: {DEFAULT_REFINE_CONFIG}).")
    parser.add_argument("--run-tag", required=True, help="Suffix for every run name of this campaign.")
    parser.add_argument("--frame-list", type=Path, action="append",
                        help="A palette.sampled_training_frame_list document of this camera's video; "
                             "repeat to take every frame named by any of them. Replaces the frame "
                             "selector, and needs exactly one --analysis-zarr.")
    for field in fields(MotionWeightedSelectionParameters):
        default = getattr(defaults, field.name)
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(default), default=default,
                            help=f"frame selector; default {default}")
    args = parser.parse_args(argv)
    if not _RUN_TAG.fullmatch(args.run_tag):
        parser.error(f"--run-tag must match {_RUN_TAG.pattern}")
    if args.frame_list:
        if len(args.analysis_zarr) != 1:
            parser.error("--frame-list names frames of one camera's video; give exactly one --analysis-zarr")
        changed = [f"--{field.name.replace('_', '-')}" for field in fields(MotionWeightedSelectionParameters)
                   if getattr(args, field.name) != getattr(defaults, field.name)]
        if changed:
            parser.error(f"--frame-list replaces the frame selector; do not also give {', '.join(changed)}")
    # The jobs run from a deployment at this same commit, so a config missing
    # here is missing there.
    for option, value in (("--import-config", args.import_config), ("--refine-config", args.refine_config)):
        if not (_REPO_ROOT / value).is_file():
            parser.error(f"{option} {value} is not a file in this deployment ({_REPO_ROOT})")
    campaign_dir = args.campaign_dir.expanduser().resolve()
    spec_path = args.detector_model_spec.expanduser().resolve()
    # Refuses a spec whose model artifact is missing or changed.
    read_model_spec_document(spec_path)
    if args.frame_list:
        chosen: dict[str, Any] = {"frame_lists": list(args.frame_list)}
    else:
        chosen = {"parameters": MotionWeightedSelectionParameters(
            **{field.name: getattr(args, field.name) for field in fields(MotionWeightedSelectionParameters)}
        )}
    sealed = [
        seal_stream(path, campaign_dir=campaign_dir, detector_model_spec=spec_path,
                    import_config=args.import_config, refine_config=args.refine_config,
                    run_tag=args.run_tag, **chosen)
        for path in args.analysis_zarr
    ]
    json.dump({"chain_id": CHAIN_ID, "campaign_dir": str(campaign_dir), "sealed": sealed},
              sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
