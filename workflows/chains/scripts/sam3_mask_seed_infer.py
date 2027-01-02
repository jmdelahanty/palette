"""SAM 3 mask-seed inference: the ``infer`` step of the ``subject_mask_seed`` chain.

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md ("The stage").

This file runs under the pinned SAM 3 interpreter (Python 3.12, ``sam3`` and
torch), NOT under Palette's. It imports no Palette code and has no helper
module beside it: the chain runs it with ``PYTHONSAFEPATH=1`` and only its own
environment and the sealed ``sam3`` clone importable. It needs numpy and zarr
(both in that environment) at import time and imports torch and ``sam3`` only
when the real model is built, so Palette's tests can drive the non-model logic
with a fake predictor.

It never writes a store. It opens the training store read-only with
unconsolidated metadata, runs the recipe's text prompts on every crop of the
named crop run, and writes ONE job intermediate (an ``.npz``) holding, per
prompt, every detection above the score threshold (row, score, packed binary
mask, float16 probability) plus the crop run's ``source_row_signature`` rows
and row count. The file is written to a temporary name beside the destination
and linked into place, so the destination either does not exist or is
complete; an existing destination is refused. The Palette ``seed`` step reads
it (``fisheye.segmentation.promptable_mask_seed_intermediate``), which keeps
its own copy of the format constants; a Palette test runs this script's writer
against that reader so the two cannot drift silently.

usage:
  <sam3 python> workflows/chains/scripts/sam3_mask_seed_infer.py \\
      --store STORE.zarr --crop-run RUN \\
      --base-weights sam3.pt --base-weights-sha256 HEX \\
      --finetuned-state state.pt --finetuned-state-sha256 HEX \\
      --score-threshold 0.5 --prompt-recipe-id sam3_text_prompts_v1 \\
      --output /path/to/intermediate.npz

Exit codes: 0 written, 65 refused (bad input, digest mismatch, existing
destination), 1 failed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Mapping, Protocol, Sequence
import uuid

import numpy as np

# ---------------------------------------------------------------------------
# format constants: kept identical to
# fisheye.segmentation.promptable_mask_seed_intermediate (a Palette test
# checks both sides).

INTERMEDIATE_SCHEMA = "palette.promptable_mask_seed_intermediate.v1"
HEADER_KEY = "header_json"
SIGNATURE_KEY = "source_row_signature"
# prompt key -> text, per recipe. The prompt key names the array group.
PROMPT_RECIPES: dict[str, tuple[tuple[str, str], ...]] = {
    "sam3_text_prompts_v1": (
        ("fish", "fish"),
        ("eye", "eye"),
        ("swim_bladder", "swim bladder"),
    ),
    # The same prompts as sam3_text_prompts_v1; the difference (both eyes in
    # one channel, rostral and caudal swim bladder chambers) is in Palette's
    # seed step. This script keeps every detection above the threshold, with
    # no limit on the number per prompt, so two swim bladder instances on a
    # crop both reach the intermediate.
    "sam3_text_prompts_eyes_rostral_caudal_v1": (
        ("fish", "fish"),
        ("eye", "eye"),
        ("swim_bladder", "swim bladder"),
    ),
}
SCORE_RULE = "score_greater_than_threshold"
ARRAY_SUFFIXES = ("row", "score", "mask_packed", "prob", "empty_dropped")
READ_BLOCK_ROWS = 64

EXIT_DONE = 0
EXIT_FAILED = 1
EXIT_REFUSED = 65


class Refused(ValueError):
    """Deterministic refusal: fix the input, the task or the destination."""


class Predictor(Protocol):
    """One crop in, per prompt text: (probabilities (K,H,W), masks (K,H,W), scores (K,))."""

    def predict(
        self, image: np.ndarray, prompts: Sequence[str]
    ) -> Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]]: ...


def array_key(prompt_key: str, suffix: str) -> str:
    return f"{prompt_key}__{suffix}"


def payload_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """Digest of every array except the header, by sorted name."""

    digest = hashlib.sha256()
    for name in sorted(arrays):
        if name == HEADER_KEY:
            continue
        array = np.ascontiguousarray(arrays[name])
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(array.dtype.str.encode("ascii") + b"\0")
        digest.update(json.dumps([int(v) for v in array.shape]).encode("ascii") + b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: str, *, label: str) -> str:
    text = str(value)
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise Refused(f"{label} must be 64 lowercase hex characters")
    return text


def verify_file_digest(path: Path, expected: str, *, label: str) -> str:
    """Refuse a file whose sha256 is not the sealed one."""

    expected = _require_sha256(expected, label=f"{label} sha256")
    if not Path(path).is_file():
        raise Refused(f"{label} is not a file: {path}")
    actual = sha256_file(Path(path))
    if actual != expected:
        raise Refused(f"{label} {path} has sha256 {actual}; the task sealed {expected}")
    return actual


# ---------------------------------------------------------------------------
# reading the crops (read-only, unconsolidated)


def open_crop_run(store: Path, crop_run: str):
    import zarr

    if not (Path(store) / "zarr.json").is_file():
        raise Refused(f"not a zarr v3 store: {store}")
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    try:
        crop = root["crop_runs"][str(crop_run)]
    except KeyError as exc:
        raise Refused(f"crop run is absent: crop_runs/{crop_run}") from exc
    if "roi_images" not in crop:
        raise Refused(f"crop_runs/{crop_run} has no roi_images")
    images = crop["roi_images"]
    if len(images.shape) != 3 or np.dtype(images.dtype) != np.dtype(np.uint8):
        raise Refused(f"crop_runs/{crop_run}/roi_images must be (N,H,W) uint8")
    if SIGNATURE_KEY not in crop:
        raise Refused(f"crop_runs/{crop_run} has no {SIGNATURE_KEY}")
    signatures = np.asarray(crop[SIGNATURE_KEY][:])
    rows = int(images.shape[0])
    if signatures.dtype != np.uint8 or signatures.shape != (rows, 32):
        raise Refused(f"crop_runs/{crop_run}/{SIGNATURE_KEY} must be ({rows}, 32) uint8")
    return images, signatures


# ---------------------------------------------------------------------------
# running the prompts and packing the result


def collect_detections(
    images: Any,
    predictor: Predictor,
    *,
    recipe_id: str,
    score_threshold: float,
) -> dict[str, np.ndarray]:
    """Run every prompt on every crop; return the intermediate's arrays (no header)."""

    if recipe_id not in PROMPT_RECIPES:
        raise Refused(f"unknown prompt recipe {recipe_id!r}; known: {sorted(PROMPT_RECIPES)}")
    threshold = float(score_threshold)
    if not np.isfinite(threshold) or not 0.0 <= threshold < 1.0:
        raise Refused("score threshold must be in [0, 1)")
    recipe = PROMPT_RECIPES[recipe_id]
    rows, height, width = (int(v) for v in images.shape)
    collected: dict[str, dict[str, list]] = {
        key: {"row": [], "score": [], "mask": [], "prob": []} for key, _text in recipe
    }
    empty_dropped = {key: np.zeros((rows,), dtype=np.int32) for key, _text in recipe}
    texts = [text for _key, text in recipe]
    for start in range(0, rows, READ_BLOCK_ROWS):
        block = np.asarray(images[start:start + READ_BLOCK_ROWS])
        for offset in range(block.shape[0]):
            row = start + offset
            outputs = predictor.predict(block[offset], texts)
            for key, text in recipe:
                probs, masks, scores = outputs[text]
                probs = np.asarray(probs, dtype=np.float32).reshape(-1, height, width)
                masks = np.asarray(masks, dtype=bool).reshape(-1, height, width)
                scores = np.asarray(scores, dtype=np.float32).reshape(-1)
                if not (probs.shape[0] == masks.shape[0] == scores.shape[0]):
                    raise RuntimeError(f"model returned unequal counts for prompt {text!r}")
                if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(probs)):
                    raise RuntimeError(f"model returned non-finite values for prompt {text!r}")
                order = np.argsort(-scores, kind="stable")
                for index in order:
                    if not float(scores[index]) > threshold:
                        continue
                    if not masks[index].any():
                        empty_dropped[key][row] += 1
                        continue
                    target = collected[key]
                    target["row"].append(row)
                    target["score"].append(float(scores[index]))
                    target["mask"].append(np.packbits(masks[index], axis=-1))
                    target["prob"].append(np.clip(probs[index], 0.0, 1.0).astype(np.float16))
    packed_width = (width + 7) // 8
    arrays: dict[str, np.ndarray] = {}
    for key, _text in recipe:
        target = collected[key]
        count = len(target["row"])
        arrays[array_key(key, "row")] = np.asarray(target["row"], dtype=np.int32).reshape(count)
        arrays[array_key(key, "score")] = np.asarray(target["score"], dtype=np.float32).reshape(count)
        arrays[array_key(key, "mask_packed")] = (
            np.stack(target["mask"]).astype(np.uint8)
            if count else np.zeros((0, height, packed_width), dtype=np.uint8)
        )
        arrays[array_key(key, "prob")] = (
            np.stack(target["prob"]).astype(np.float16)
            if count else np.zeros((0, height, width), dtype=np.float16)
        )
        arrays[array_key(key, "empty_dropped")] = empty_dropped[key]
    return arrays


def build_header(
    arrays: Mapping[str, np.ndarray],
    *,
    store: Path,
    crop_run: str,
    rows: int,
    height: int,
    width: int,
    recipe_id: str,
    score_threshold: float,
    model: Mapping[str, Any],
) -> dict[str, Any]:
    script = Path(__file__)
    return {
        "schema": INTERMEDIATE_SCHEMA,
        "store_path": str(store),
        "crop_run": str(crop_run),
        "row_count": int(rows),
        "roi_height": int(height),
        "roi_width": int(width),
        "prompt_recipe_id": str(recipe_id),
        "prompts": [[key, text] for key, text in PROMPT_RECIPES[recipe_id]],
        "score_threshold": float(score_threshold),
        "score_rule": SCORE_RULE,
        "model": dict(model),
        "producer": {
            "script": script.name,
            "script_sha256": sha256_file(script) if script.is_file() else None,
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "payload_sha256": payload_sha256(arrays),
    }


def write_intermediate(output: Path, header: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
    """Write the ``.npz`` to a temporary sibling, then link it into place.

    ``os.link`` fails if the destination appeared meanwhile, so an existing
    destination is never replaced.
    """

    output = Path(output)
    if output.exists():
        raise Refused(f"destination exists: {output}")
    if not output.parent.is_dir():
        raise Refused(f"destination folder does not exist: {output.parent}")
    payload = dict(arrays)
    payload[HEADER_KEY] = np.frombuffer(
        json.dumps(dict(header), sort_keys=True, allow_nan=False).encode("utf-8"), dtype=np.uint8
    ).copy()
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **payload)
        with temporary.open("xb") as handle:
            handle.write(buffer.getbuffer())
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError as exc:
            raise Refused(f"destination exists: {output}") from exc
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def run(
    *,
    store: Path,
    crop_run: str,
    predictor: Predictor,
    recipe_id: str,
    score_threshold: float,
    output: Path,
    model: Mapping[str, Any],
) -> dict[str, Any]:
    """Everything except building the model: read, predict, pack, write."""

    if Path(output).exists():
        raise Refused(f"destination exists: {output}")
    images, signatures = open_crop_run(Path(store), crop_run)
    rows, height, width = (int(v) for v in images.shape)
    arrays = collect_detections(
        images, predictor, recipe_id=recipe_id, score_threshold=score_threshold
    )
    arrays[SIGNATURE_KEY] = np.ascontiguousarray(signatures, dtype=np.uint8)
    header = build_header(
        arrays, store=Path(store), crop_run=crop_run, rows=rows, height=height, width=width,
        recipe_id=recipe_id, score_threshold=score_threshold, model=model,
    )
    write_intermediate(Path(output), header, arrays)
    return header


# ---------------------------------------------------------------------------
# the real model (imported only here)


class Sam3Predictor:
    """SAM 3 image model with a fine-tuned state, text prompts only."""

    def __init__(self, *, base_weights: Path, finetuned_state: Path, score_threshold: float,
                 device: str = "cuda") -> None:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self._torch = torch
        self._device = device
        model = build_sam3_image_model(
            checkpoint_path=str(base_weights), load_from_HF=False, device=device,
            eval_mode=True, enable_segmentation=True, enable_inst_interactivity=False,
        )
        # The file's sha256 was checked against the sealed (registered) digest
        # before this load, which is why a full unpickle is acceptable here.
        state = torch.load(str(finetuned_state), map_location="cpu", weights_only=False)
        state = state.get("model", state) if isinstance(state, dict) else state
        if not isinstance(state, dict) or not state:
            raise Refused("fine-tuned state holds no state dict")
        result = model.load_state_dict(state, strict=False)
        model_keys = set(model.state_dict())
        matched = len(model_keys.intersection(state))
        if matched == 0:
            raise Refused("fine-tuned state matches no parameter of the SAM 3 model")
        self.load_report = {
            "state_keys": len(state),
            "matched_keys": matched,
            "missing_keys": len(result.missing_keys),
            "unexpected_keys": len(result.unexpected_keys),
        }
        if result.unexpected_keys:
            raise Refused(
                f"fine-tuned state has {len(result.unexpected_keys)} keys the model does not "
                f"have (first: {sorted(result.unexpected_keys)[:3]})"
            )
        model.eval()
        self._processor = Sam3Processor(model, device=device, confidence_threshold=float(score_threshold))

    def predict(self, image, prompts):
        from PIL import Image

        torch = self._torch
        rgb = Image.fromarray(np.repeat(np.asarray(image, dtype=np.uint8)[..., None], 3, axis=2))
        out = {}
        with torch.inference_mode(), torch.autocast(self._device.split(":")[0], dtype=torch.bfloat16):
            state = self._processor.set_image(rgb)
            for text in prompts:
                self._processor.reset_all_prompts(state)
                state = self._processor.set_text_prompt(text, state)
                scores = state["scores"].float().cpu().numpy().reshape(-1)
                if scores.size:
                    probs = state["masks_logits"][:, 0].float().cpu().numpy()
                    masks = state["masks"][:, 0].cpu().numpy().astype(bool)
                else:
                    height, width = np.asarray(image).shape
                    probs = np.zeros((0, height, width), dtype=np.float32)
                    masks = np.zeros((0, height, width), dtype=bool)
                out[text] = (probs, masks, scores)
        return out


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--crop-run", required=True)
    parser.add_argument("--base-weights", type=Path, required=True)
    parser.add_argument("--base-weights-sha256", required=True)
    parser.add_argument("--finetuned-state", type=Path, required=True)
    parser.add_argument("--finetuned-state-sha256", required=True)
    parser.add_argument("--score-threshold", type=float, required=True)
    parser.add_argument("--prompt-recipe-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.output.exists():
            raise Refused(f"destination exists: {args.output}")
        if args.prompt_recipe_id not in PROMPT_RECIPES:
            raise Refused(f"unknown prompt recipe {args.prompt_recipe_id!r}")
        base_sha = verify_file_digest(args.base_weights, args.base_weights_sha256,
                                      label="base weights")
        state_sha = verify_file_digest(args.finetuned_state, args.finetuned_state_sha256,
                                       label="fine-tuned state")
        predictor = Sam3Predictor(base_weights=args.base_weights,
                                  finetuned_state=args.finetuned_state,
                                  score_threshold=args.score_threshold, device=args.device)
        header = run(
            store=args.store, crop_run=args.crop_run, predictor=predictor,
            recipe_id=args.prompt_recipe_id, score_threshold=args.score_threshold,
            output=args.output,
            model={
                "base_weights_path": str(args.base_weights),
                "base_weights_sha256": base_sha,
                "finetuned_state_path": str(args.finetuned_state),
                "finetuned_state_sha256": state_sha,
                "load_report": predictor.load_report,
            },
        )
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps({"output": str(args.output), "row_count": header["row_count"],
                      "payload_sha256": header["payload_sha256"]}))
    return EXIT_DONE


if __name__ == "__main__":
    sys.exit(main())
