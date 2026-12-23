#!/usr/bin/env python3
"""Add a recovered training frame base to a recovered training store.

For a recording whose video no longer exists and whose training data survives
only as ``<recording>_recovered_training.zarr``. The base holds the recovered
downsampled frames and nothing else: no camera frames, no camera frame
numbers, no pixel contract. Box tools work on it; tools that read camera
pixels refuse it. See ``fisheye.training.recovered_training_frame_base``.

The camera frame size is not recorded in recovered data, so it is stated here
(``--camera-frame-hw``) and checked against the store's pose crops.

Default is a dry run. ``--apply`` writes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from fisheye.training.recovered_training_frame_base import (
    TOOL_NAME,
    publish_recovered_training_frame_base,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("zarr_path", type=Path, help="A recovered training store.")
    parser.add_argument(
        "--camera-frame-hw", type=int, nargs=2, required=True, metavar=("HEIGHT", "WIDTH"),
        help="Camera frame size in pixels, for example 4512 4512.",
    )
    parser.add_argument("--apply", action="store_true", help="Write the base. Default is a dry run.")
    args = parser.parse_args(argv)
    result = publish_recovered_training_frame_base(
        args.zarr_path, camera_frame_hw=list(args.camera_frame_hw), apply=bool(args.apply)
    )
    json.dump({"tool": TOOL_NAME, **result}, sys.stdout, indent=2, sort_keys=True, allow_nan=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
