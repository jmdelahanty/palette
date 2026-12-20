#!/usr/bin/env python3
"""Resolve a registered detector model once and write it down for a job to use.

A cluster job must not open the Palette registry. This tool looks the model up
where the registry may be read (the workstation), with SQLite's read-only
mode, and writes a ``palette.training_detection_model_spec`` document: the
resolved model and the SHA-256 of its artifact as it is now.
``run_sampled_training_detection_canary --model-spec`` then runs the detector
from that document and refuses an artifact that no longer matches it.

The registry is only read. An existing output file is not replaced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from fisheye.shared.json_safety import write_json_atomic
from fisheye.utils.predict_training_detections import (
    model_spec_document,
    resolve_model_input_spec,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--registry", type=Path, required=True, help="Registry SQLite file; opened read-only.")
    parser.add_argument("--model-run-id", help="Registered training or export run id.")
    parser.add_argument("--model-path", type=Path, help="Registered model artifact path.")
    parser.add_argument("--model-set-id", help="Training set id filter.")
    parser.add_argument("--artifact-kind", choices=("training", "onnx", "tensorrt"), default="training")
    parser.add_argument("--output", type=Path, required=True, help="Where to write the model spec.")
    args = parser.parse_args(argv)
    if not (args.model_run_id or args.model_path or args.model_set_id):
        parser.error("name the model with --model-run-id, --model-path or --model-set-id")
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Model spec already exists: {output}")
    spec = resolve_model_input_spec(
        args.registry,
        model_run_id=args.model_run_id,
        model_path=args.model_path,
        set_id=args.model_set_id,
        artifact_kind=args.artifact_kind,
        read_only=True,
    )
    document = model_spec_document(spec)
    write_json_atomic(output, document, overwrite=False)
    json.dump({"model_spec": str(output), "run_id": spec.run_id, "set_id": spec.set_id,
               "artifact_path": spec.artifact_path, "artifact_sha256": document["artifact_sha256"]},
              sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
