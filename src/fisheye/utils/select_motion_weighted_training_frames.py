#!/usr/bin/env python3
"""Write a frame list that favours a moving fish, from acquisition crop metadata.

The list is a version 2 ``palette.sampled_training_frame_list`` document for
``publish_sampled_training_base --frame-list``. It records the method, its
parameters, the crop metadata it read and, for each chosen frame, whether the
fish was moving. Frames around a jump of the realtime detection are never
chosen; see ``fisheye.training.motion_weighted_frame_selection``.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np

from fisheye.shared.sampled_training_frame_list import (
    sampled_training_frame_list_document,
    validate_sampled_training_frame_list,
)
from fisheye.training.motion_weighted_frame_selection import (
    MotionWeightedSelectionParameters,
    motion_weighted_selection_block,
    select_motion_weighted_frames,
)
from fisheye.utils.export_acquisition_crop_pose_training_zarr import (
    load_crop_meta_table,
)


def build_motion_weighted_frame_list(
    crop_meta_path: str | Path,
    *,
    source_frame_count: int,
    parameters: MotionWeightedSelectionParameters | None = None,
) -> dict[str, Any]:
    """Read one camera's crop metadata and return the frame-list document."""

    crop_meta = Path(crop_meta_path).expanduser().resolve()
    raw = crop_meta.read_bytes()
    table = load_crop_meta_table(crop_meta)
    if table.detection_confidence is None:
        raise ValueError(f"Crop metadata {crop_meta} has no detection confidence.")
    detection = np.asarray(table.detection_xywh, dtype=np.float64)
    crop = np.asarray(table.crop_xywh, dtype=np.float64)
    centre = np.stack(
        [
            detection[:, 0] + detection[:, 2] / 2.0,
            detection[:, 1] + detection[:, 3] / 2.0,
        ],
        axis=1,
    )
    # The same rows the crop-video append tool accepts.
    with np.errstate(invalid="ignore"):
        usable = (
            np.asarray(table.has_detection, dtype=bool)
            & ~np.asarray(table.blank_frame, dtype=bool)
            & np.isfinite(crop).all(axis=1)
            & (crop[:, 2] > 0.0)
            & (crop[:, 3] > 0.0)
            & np.isfinite(detection).all(axis=1)
            & (detection[:, 2] >= 0.0)
            & (detection[:, 3] >= 0.0)
        )
    selection = select_motion_weighted_frames(
        frame_indices=table.frame_indices,
        has_usable_detection=usable,
        centre_xy=centre,
        detection_confidence=table.detection_confidence,
        parameters=parameters,
    )
    # Refuse here what the publisher would refuse later.
    validate_sampled_training_frame_list(
        list(selection.source_frame_indices),
        source_frame_count=int(source_frame_count),
        skip_tail_frames=0,
    )
    return sampled_training_frame_list_document(
        selection.source_frame_indices,
        selection=motion_weighted_selection_block(
            selection,
            source={
                "crop_meta_path": str(crop_meta),
                "crop_meta_sha256": hashlib.sha256(raw).hexdigest(),
                "crop_meta_row_count": int(table.frame_indices.shape[0]),
                "source_frame_count": int(source_frame_count),
            },
        ),
    )


def _write_new_file(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` in one step; refuse to replace a file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.link(temporary, path)  # fails if the list already exists
    finally:
        os.unlink(temporary)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    defaults = MotionWeightedSelectionParameters()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--crop-meta",
        type=Path,
        required=True,
        help="The camera's Cam<serial>_crop_meta.csv from the crop recorder.",
    )
    parser.add_argument(
        "--source-frame-count",
        type=int,
        required=True,
        help="Frames in the full-frame video the base will be built from.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Where to write the frame list. An existing file is not replaced.",
    )
    for field in fields(MotionWeightedSelectionParameters):
        default = getattr(defaults, field.name)
        parser.add_argument(
            f"--{field.name.replace('_', '-')}",
            type=type(default),
            default=default,
            help=f"default {default}",
        )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    parameters = MotionWeightedSelectionParameters(
        **{
            field.name: getattr(args, field.name)
            for field in fields(MotionWeightedSelectionParameters)
        }
    )
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Frame list already exists: {output}")
    document = build_motion_weighted_frame_list(
        args.crop_meta,
        source_frame_count=int(args.source_frame_count),
        parameters=parameters,
    )
    _write_new_file(
        output, json.dumps(document, sort_keys=True, allow_nan=False) + "\n"
    )
    selection = document["selection"]
    print(
        json.dumps(
            {
                "frame_list": str(output),
                "selected_frame_count": len(document["source_frame_indices"]),
                "counts": selection["counts"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
