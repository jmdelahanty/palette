#!/usr/bin/env python3
"""Publish one node-local sampled training base without registry activation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from fisheye.training.training_base_publication import (
    publish_sampled_training_base,
)
from fisheye.utils.import_sampled_training_pynvvc import (
    DECODE_MODE_SEQUENTIAL,
    DECODE_MODES,
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--video-path", type=Path, required=True)
    parser.add_argument("--source-frame-count", type=int, required=True)
    frames = parser.add_mutually_exclusive_group(required=True)
    frames.add_argument(
        "--frame-step", type=int, help="Take every Nth frame of the video."
    )
    frames.add_argument(
        "--frame-list",
        type=Path,
        help=(
            "Take the frames named in this palette.sampled_training_frame_list "
            "JSON document (strictly increasing source frame indices)."
        ),
    )
    parser.add_argument("--skip-tail-frames", type=int, default=0)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--camera-id")
    parser.add_argument("--recording-dir", type=Path, required=True)
    parser.add_argument("--h5-path", type=Path)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--decode-mode",
        choices=DECODE_MODES,
        default=DECODE_MODE_SEQUENTIAL,
        help=(
            "How the selected frames are reached. sequential (default): decode "
            "from frame 0 through the last selected frame. exact_seek: decode "
            "each selected frame from its preceding keyframe; much faster for "
            "a sparse sample of a long video, stores the same pixels, and "
            "refuses a video it cannot prove frame numbers for (B-frames, "
            "variable frame rate, a selected frame more than 252 frames after "
            "its keyframe) and a decoder whose pictures do not report their "
            "own frame's time, instead of falling back."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = publish_sampled_training_base(
        destination=args.destination,
        scratch_root=args.scratch_root,
        video_path=args.video_path,
        source_frame_count=int(args.source_frame_count),
        frame_step=int(args.frame_step) if args.frame_step is not None else None,
        frame_list_path=args.frame_list,
        skip_tail_frames=int(args.skip_tail_frames),
        config_path=args.config,
        camera_id=str(args.camera_id) if args.camera_id is not None else None,
        recording_dir=args.recording_dir,
        h5_path=args.h5_path,
        gpu_id=int(args.gpu_id),
        require_cuda=True,
        decode_mode=str(args.decode_mode),
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
