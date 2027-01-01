#!/usr/bin/env python3
"""Seal a training-store task for a recording that has only a full-frame video.

The ``training_store`` chain builds a recording's ``<recording>_training.zarr``
from a recording with an acquisition crop video
(``fisheye.utils.seal_training_store_tasks``). This command seals for its
sibling, ``full_frame_training_store``
(``workflows/chains/full_frame_training_store.json``), for a recording with no
crop video: sampled base, a box run a person draws from scratch, and, once the
boxes are accepted, crops cut from the store's own full frames at a sealed
size. No detector runs.

It reads the recording's analysis Zarr (read-only) and refuses anything but
this:

- ``source_video_metadata`` is ``palette.source_video_metadata.v2`` with layout
  ``single_video`` and a recording-relative locator (the ``single_video`` shape
  of the other sealer);
- the recording has no acquisition crop stream. One that has is sealed with
  ``seal_training_store_tasks``, which takes its crops from the crop video;
- the acquisition frame domain is ``external_video_sequential_frame_index_v1``
  from frame 0 with ``source_video_metadata.total_frames`` frames, verified by
  ``load_persisted_acquisition_camera_authority``;
- something stands behind that frame count. If the analysis Zarr has
  ``detect_runs``, it is the selected detection run's full decode, exactly as
  the other sealer requires it. If it has none, it is the intake's declared
  proof (``fisheye.shared.acquisition_frame_count_proof``): the container's
  frame count equals the rows of the recording's frame table. That is not a
  decoded count, and the task records which of the two it was sealed on.

The declared proof is held against the recording's published frame clock,
which this command resolves on the analysis Zarr
(``resolve_acquisition_frame_clock(root, required=True)``). The proof's frame
table must have the clock's row count. For a clock built from an external
producer's frame table (source kind ``external_producer_frame_table_csv``) it
must also be the file the clock was built from, by SHA-256; a clock of
another kind that records its table's SHA-256 is held to it the same way. A
recording with a declared proof and no published clock is refused: the proof
cannot be cross-checked. The task records which cross-check was applied
(``frame_count_proof_clock_cross_check``).

The video is not hashed here. The declared proof carries the video's SHA-256
as the intake recorded it; this command copies it into the task
(``source_video_sha256_declared``) and does not read the video to verify it
(maintainer, 2026-12-25: "some of those videos will be very difficult to hash
because they are so long"). The task value says what the intake declared,
not what the file at ``video_path`` hashes to. For a recording sealed on its
detection run's full decode, both task values say that neither applies.

Frames are chosen in one of two ways, written as the same
``palette.sampled_training_frame_list`` document either way:

- ``--random-frames N --seed S``: N frames uniformly at random over the whole
  video (``fisheye.training.uniform_random_frame_selection``). The list
  records N and S, so it can be made again;
- ``--frame-list`` (repeatable): every frame named by the given lists, as in
  the other sealer.

It writes only inside ``--campaign-dir``, with the other sealer's rules: an
existing frame list or task is kept if it is byte for byte what this command
would write, and refused otherwise; a recording that already has a training
store no task of this campaign made is refused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Optional, Sequence

from fisheye.flow.chain import seal_task
from fisheye.shared.acquisition_frame_clock import resolve_acquisition_frame_clock
from fisheye.shared.acquisition_frame_count_proof import (
    AcquisitionFrameCountProofError,
    require_declared_frame_count_proof,
)
from fisheye.shared.source_video_metadata import (
    SOURCE_VIDEO_LAYOUT_SINGLE,
    SOURCE_VIDEO_METADATA_SCHEMA_ID,
    resolve_source_video,
)
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.training.uniform_random_frame_selection import build_uniform_random_frame_list
from fisheye.utils.seal_training_store_tasks import (
    CROP_STREAM_PATH,
    SEQUENTIAL_FRAME_DOMAIN,
    _RUN_TAG,
    _REPO_ROOT,
    _declared_frame_domain,
    _exact_count_proof,
    _existing_file,
    _write_once,
    build_supplied_frame_list,
    is_single_video_layout,
)

CHAIN_ID = "full_frame_training_store"
FRAME_COUNT_PROOF_DETECTION_RUN = "detection_run_full_decode_exact_count"
# Task values of a recording sealed on its detection run's full decode: no
# declared proof was read, so no clock cross-check was applied and no video
# checksum was declared.
NO_CLOCK_CROSS_CHECK_DETECTION_RUN = "not_applied_detection_run_full_decode"
NO_DECLARED_VIDEO_SHA256_DETECTION_RUN = "not_declared_detection_run_full_decode"
MIN_CROP_ROI_SIZE = 16


def _has_crop_stream(root: Any) -> bool:
    try:
        root[CROP_STREAM_PATH]
    except KeyError:
        return False
    return True


def _published_clock_facts(
    root: Any, analysis_zarr: Path, *, recording_name: str, camera_id: str
) -> dict[str, Any]:
    """What the declared proof is held against: the recording's published frame clock.

    The clock's row count, its record's ``source.kind`` and, when the record
    has one, the SHA-256 of the frame table it was built from
    (``clock_semantic_evidence.frame_table.sha256``). Refuses a recording
    whose clock is absent or does not resolve, naming the recording.
    """

    try:
        clock = resolve_acquisition_frame_clock(root, required=True)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(
            f"{analysis_zarr}: recording {recording_name} has no detection run, and a "
            "declared frame-count proof cannot be cross-checked: the recording has "
            f"no published acquisition frame clock that resolves ({exc})"
        ) from exc
    if clock.camera_id != camera_id:
        raise ValueError(
            f"{analysis_zarr}: recording {recording_name}'s published acquisition "
            f"frame clock is of camera {clock.camera_id!r}, not {camera_id!r}; a "
            "declared frame-count proof cannot be cross-checked against it."
        )
    facts: dict[str, Any] = {
        "clock_row_count": clock.row_count,
        "clock_source_kind": clock.record["source"]["kind"],
    }
    evidence = clock.record.get("clock_semantic_evidence")
    table = evidence.get("frame_table") if isinstance(evidence, Mapping) else None
    table_sha256 = table.get("sha256") if isinstance(table, Mapping) else None
    if table_sha256 is not None:
        # Passed whenever the clock records it. For the external kind the
        # reader refuses when it is absent.
        facts["clock_frame_table_sha256"] = table_sha256
    return facts


def stream_facts(analysis_zarr: Path) -> dict[str, Any]:
    """What a full-frame-only recording's own Zarr says about its video. Reads only."""

    root = open_zarr_group_direct(analysis_zarr, mode="r")
    attrs = dict(root.attrs)
    recording_dir = Path(str(attrs.get("recording_path") or "")).expanduser()
    camera_id = str(attrs.get("camera_id") or "")
    if not recording_dir.is_dir() or not camera_id:
        raise ValueError(f"{analysis_zarr} does not name its recording folder and camera.")
    if analysis_zarr.resolve().parent != (recording_dir / "zarr").resolve():
        raise ValueError(f"{analysis_zarr} is not in its recording's zarr folder.")
    video = attrs.get("source_video_metadata")
    if not is_single_video_layout(video):
        raise ValueError(
            f"{analysis_zarr} is not a {SOURCE_VIDEO_LAYOUT_SINGLE} recording "
            f"({SOURCE_VIDEO_METADATA_SCHEMA_ID} with a recording-relative locator); "
            "this chain builds a store from one full-frame video file."
        )
    if str(video.get("camera_id") or camera_id) != camera_id:
        raise ValueError(f"{analysis_zarr}: its video metadata names another camera.")
    if _has_crop_stream(root):
        raise ValueError(
            f"{analysis_zarr} has an acquisition crop stream ({CROP_STREAM_PATH}). "
            "Seal it with fisheye.utils.seal_training_store_tasks, which takes the "
            "crops from the crop video; this chain is for a recording that has "
            "only a full-frame video."
        )
    # The owning resolver refuses a locator that leaves the recording and
    # compatibility path attrs that name another file.
    resolve_source_video(root, zarr_path=analysis_zarr)
    total_frames = int(video["total_frames"])
    frame = _declared_frame_domain(
        root, analysis_zarr, camera_id=camera_id, total_frames=total_frames, ledger_rows=None
    )
    if root.get("detect_runs") is not None:
        # A recording with detection runs is held to the full-decode proof,
        # as in the other sealer; it is never sealed on the weaker one.
        proof = FRAME_COUNT_PROOF_DETECTION_RUN
        proof_sha256 = _exact_count_proof(
            root, analysis_zarr, frame=frame, video=video, total_frames=total_frames
        )
        clock_cross_check = NO_CLOCK_CROSS_CHECK_DETECTION_RUN
        video_sha256_declared = NO_DECLARED_VIDEO_SHA256_DETECTION_RUN
    else:
        node = root[f"analysis/acquisition_camera_frames/{camera_id}"]
        clock = _published_clock_facts(
            root, analysis_zarr, recording_name=recording_dir.name, camera_id=camera_id
        )
        try:
            declared = require_declared_frame_count_proof(
                node,
                recording_dir=recording_dir,
                frame_record_ref=frame.record_ref,
                frame_record_sha256=frame.record_sha256,
                video=video,
                total_frames=total_frames,
                **clock,
            )
        except (AcquisitionFrameCountProofError, TypeError) as exc:
            raise ValueError(
                f"{analysis_zarr} has nothing behind its frame count of "
                f"{total_frames} ({SEQUENTIAL_FRAME_DOMAIN}): it has no detection "
                f"run, and {exc}"
            ) from exc
        proof, proof_sha256 = declared["proof"], declared["record_sha256"]
        clock_cross_check = declared["clock_cross_check"]
        # Carried from the proof. The video is not read here, so this is what
        # the intake declared, not what the file hashes to.
        video_sha256_declared = declared["source_video_sha256"]
    return {
        "recording_name": recording_dir.name,
        "recording_dir": recording_dir,
        "camera_id": camera_id,
        "video_path": _existing_file(
            recording_dir / video["locator"]["relative_path"], what="Full-frame video"
        ),
        "source_frame_count": total_frames,
        "frame_count_proof": proof,
        "frame_count_proof_sha256": proof_sha256,
        "frame_count_proof_clock_cross_check": clock_cross_check,
        "source_video_sha256_declared": video_sha256_declared,
    }


def seal_stream(
    analysis_zarr: Path,
    *,
    campaign_dir: Path,
    import_config: str,
    run_tag: str,
    crop_roi_size: int,
    box_start_reason: str,
    random_frames: int | None = None,
    seed: int | None = None,
    frame_lists: Sequence[Path] | None = None,
) -> dict[str, Any]:
    if (frame_lists is None) == (random_frames is None):
        raise ValueError(
            "Choose the frames one way: a number of random frames with a seed, "
            "or supplied frame lists."
        )
    if random_frames is not None and seed is None:
        raise ValueError("Random frames need a seed, so the choice can be made again.")
    if frame_lists is not None and seed is not None:
        raise ValueError("A seed is for random frames; supplied frame lists take none.")
    if isinstance(crop_roi_size, bool) or not isinstance(crop_roi_size, int) or crop_roi_size < MIN_CROP_ROI_SIZE:
        raise ValueError(
            f"The crop size must be a whole number of at least {MIN_CROP_ROI_SIZE} pixels."
        )
    reason = str(box_start_reason or "").strip()
    if not reason:
        raise ValueError(
            "State why the boxes are drawn from scratch: who decided it, and when."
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
        document = build_uniform_random_frame_list(
            source_frame_count=facts["source_frame_count"],
            count=int(random_frames),
            seed=int(seed),
        )
    frame_list_sha256 = _write_once(
        frame_list, json.dumps(document, sort_keys=True, allow_nan=False) + "\n", what="Frame list"
    )
    refined_run = f"refined_detect_from_scratch_{run_tag}"
    crop_run = f"crop_full_frame_{crop_roi_size}_{run_tag}"
    task = seal_task(CHAIN_ID, name, {
        "recording_dir": str(facts["recording_dir"]),
        "camera_id": facts["camera_id"],
        "training_zarr": str(store),
        "video_path": str(facts["video_path"]),
        "source_frame_count": str(facts["source_frame_count"]),
        "frame_count_proof": facts["frame_count_proof"],
        "frame_count_proof_sha256": facts["frame_count_proof_sha256"],
        "frame_count_proof_clock_cross_check": facts["frame_count_proof_clock_cross_check"],
        "source_video_sha256_declared": facts["source_video_sha256_declared"],
        "import_config": import_config,
        "frame_list": str(frame_list),
        "frame_list_sha256": frame_list_sha256,
        "refined_run": refined_run,
        "refined_run_path": str(store / "refined_detect_runs" / refined_run),
        "box_start_reason": reason,
        "crop_run": crop_run,
        "crop_run_path": str(store / "crop_runs" / crop_run),
        "crop_roi_size": str(crop_roi_size),
    })
    _write_once(task_path, json.dumps(task, indent=2, sort_keys=True) + "\n", what="Task")
    result = {
        "recording": name,
        "task": str(task_path),
        "task_sha256": task["task_sha256"],
        "training_zarr": str(store),
        "frames": len(document["source_frame_indices"]),
        "frame_count_proof": facts["frame_count_proof"],
        "frame_count_proof_clock_cross_check": facts["frame_count_proof_clock_cross_check"],
        "crop_roi_size": crop_roi_size,
    }
    if frame_lists is not None:
        result["supplied_frame_lists"] = len(frame_lists)
    else:
        result["random_frames_seed"] = int(seed)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--campaign-dir", type=Path, required=True,
                        help="Campaign folder; tasks/ and frame_lists/ are written inside it.")
    parser.add_argument("--analysis-zarr", type=Path, required=True,
                        help="The recording's analysis Zarr. One recording per call: a seed and "
                             "a frame list belong to one video.")
    parser.add_argument("--import-config", required=True,
                        help="Import config path as the job will see it (relative to the deployment).")
    parser.add_argument("--run-tag", required=True, help="Suffix for every run name of this campaign.")
    parser.add_argument("--crop-size", type=int, required=True,
                        help="Side of the square crops cut from the full frames, in camera pixels.")
    parser.add_argument("--box-start-reason", required=True,
                        help="Why the boxes are drawn from scratch with no detector run: "
                             "who decided it, and when. Recorded on the box run.")
    parser.add_argument("--random-frames", type=int,
                        help="Take this many frames uniformly at random over the whole video. Needs --seed.")
    parser.add_argument("--seed", type=int, help="Seed of the random choice; recorded in the frame list.")
    parser.add_argument("--frame-list", type=Path, action="append",
                        help="A palette.sampled_training_frame_list document of this video; repeat "
                             "to take every frame named by any of them. Replaces --random-frames.")
    args = parser.parse_args(argv)
    if not _RUN_TAG.fullmatch(args.run_tag):
        parser.error(f"--run-tag must match {_RUN_TAG.pattern}")
    if (args.frame_list is None) == (args.random_frames is None):
        parser.error("choose the frames one way: --random-frames N --seed S, or --frame-list")
    if args.random_frames is not None and args.seed is None:
        parser.error("--random-frames needs --seed, so the choice can be made again")
    if args.frame_list is not None and args.seed is not None:
        parser.error("--seed is for --random-frames; do not give it with --frame-list")
    # The jobs run from a deployment at this same commit, so a config missing
    # here is missing there.
    if not (_REPO_ROOT / args.import_config).is_file():
        parser.error(f"--import-config {args.import_config} is not a file in this deployment ({_REPO_ROOT})")
    campaign_dir = args.campaign_dir.expanduser().resolve()
    sealed = seal_stream(
        args.analysis_zarr, campaign_dir=campaign_dir, import_config=args.import_config,
        run_tag=args.run_tag, crop_roi_size=args.crop_size,
        box_start_reason=args.box_start_reason, random_frames=args.random_frames,
        seed=args.seed, frame_lists=args.frame_list,
    )
    json.dump({"chain_id": CHAIN_ID, "campaign_dir": str(campaign_dir), "sealed": [sealed]},
              sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
