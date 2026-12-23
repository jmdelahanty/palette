"""The job intermediate between the ``infer`` and ``seed`` steps of mask seeding.

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md ("The stage").

``workflows/chains/scripts/sam3_mask_seed_infer.py`` runs a promptable model
under its own interpreter (it imports no Palette code) and writes one ``.npz``
per task: per prompt, every detection above the score threshold (crop row,
score, bit-packed binary mask, float16 probability), the crop run's
``source_row_signature`` rows and a JSON header with the row count and a
digest of every array. This module is Palette's reader for that file and the
only place Palette decides whether an intermediate belongs to a crop run.

The format constants are written twice, here and in the script, because the
script cannot import Palette. ``tests/unit/fisheye/test_promptable_mask_seed_intermediate.py``
runs the script's writer against this reader so the two cannot drift.

The intermediate is not a store and not a training artifact. It is removed by
the campaign's cleanup once ``seed`` has validated it.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping
import zipfile

import numpy as np

from .promptable_mask_prompt_recipes import PROMPT_RECIPE_DEFINITIONS

INTERMEDIATE_SCHEMA = "palette.promptable_mask_seed_intermediate.v1"
HEADER_KEY = "header_json"
SIGNATURE_KEY = "source_row_signature"
# Prompts per recipe, from the recipe definitions (the script keeps a copy).
PROMPT_RECIPES: dict[str, tuple[tuple[str, str], ...]] = {
    recipe_id: recipe.prompts for recipe_id, recipe in PROMPT_RECIPE_DEFINITIONS.items()
}
SCORE_RULE = "score_greater_than_threshold"
ARRAY_SUFFIXES = ("row", "score", "mask_packed", "prob", "empty_dropped")
_HEADER_FIELDS = (
    "schema", "store_path", "crop_run", "row_count", "roi_height", "roi_width",
    "prompt_recipe_id", "prompts", "score_threshold", "score_rule", "model",
    "producer", "created_at_utc", "payload_sha256",
)


class SeedIntermediateError(ValueError):
    """The intermediate is malformed or does not belong to the sealed crop run."""


def array_key(prompt_key: str, suffix: str) -> str:
    return f"{prompt_key}__{suffix}"


def payload_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """Digest of every array except the header, by sorted name (as the script writes it)."""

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


@dataclass(frozen=True)
class PromptDetections:
    """All detections of one prompt, sorted by row then by descending score."""

    prompt_key: str
    prompt_text: str
    rows: np.ndarray  # (K,) int32
    scores: np.ndarray  # (K,) float32
    masks_packed: np.ndarray  # (K, H, ceil(W/8)) uint8
    probabilities: np.ndarray  # (K, H, W) float16
    empty_dropped: np.ndarray  # (N,) int32

    def for_row(self, row: int) -> np.ndarray:
        return np.flatnonzero(self.rows == int(row))

    def mask(self, index: int, width: int) -> np.ndarray:
        return np.unpackbits(self.masks_packed[int(index)], axis=-1, count=int(width)).astype(bool)


@dataclass(frozen=True)
class SeedIntermediate:
    path: Path
    file_sha256: str
    header: Mapping[str, Any]
    source_row_signature: np.ndarray
    detections: Mapping[str, PromptDetections]

    @property
    def row_count(self) -> int:
        return int(self.header["row_count"])

    @property
    def roi_shape(self) -> tuple[int, int]:
        return int(self.header["roi_height"]), int(self.header["roi_width"])


def read_seed_intermediate(path: Path | str) -> SeedIntermediate:
    """Open and structurally check one intermediate (no crop run needed)."""

    path = Path(path)
    if not path.is_file():
        raise SeedIntermediateError(f"intermediate is absent: {path}")
    file_digest = sha256_file(path)
    try:
        with np.load(path, allow_pickle=False) as loaded:
            arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
        raise SeedIntermediateError(f"intermediate is not a readable .npz: {exc}") from exc
    if HEADER_KEY not in arrays:
        raise SeedIntermediateError("intermediate has no header")
    try:
        header = json.loads(arrays[HEADER_KEY].astype(np.uint8).tobytes().decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise SeedIntermediateError(f"intermediate header is not JSON: {exc}") from exc
    if not isinstance(header, dict) or header.get("schema") != INTERMEDIATE_SCHEMA:
        raise SeedIntermediateError(
            f"intermediate schema is {header.get('schema') if isinstance(header, dict) else None!r}, "
            f"not {INTERMEDIATE_SCHEMA!r}"
        )
    missing = [field for field in _HEADER_FIELDS if field not in header]
    if missing:
        raise SeedIntermediateError(f"intermediate header lacks {missing}")
    recipe_id = str(header["prompt_recipe_id"])
    recipe = PROMPT_RECIPES.get(recipe_id)
    if recipe is None:
        raise SeedIntermediateError(f"unknown prompt recipe {recipe_id!r}")
    if [list(item) for item in header["prompts"]] != [list(item) for item in recipe]:
        raise SeedIntermediateError(f"intermediate prompts differ from recipe {recipe_id!r}")
    if header["score_rule"] != SCORE_RULE:
        raise SeedIntermediateError(f"unknown score rule {header['score_rule']!r}")
    expected_names = {HEADER_KEY, SIGNATURE_KEY} | {
        array_key(key, suffix) for key, _text in recipe for suffix in ARRAY_SUFFIXES
    }
    if set(arrays) != expected_names:
        raise SeedIntermediateError(
            f"intermediate arrays differ from the format: missing "
            f"{sorted(expected_names - set(arrays))}, extra {sorted(set(arrays) - expected_names)}"
        )
    recorded = str(header["payload_sha256"])
    actual = payload_sha256(arrays)
    if actual != recorded:
        raise SeedIntermediateError(
            f"intermediate payload digest {actual} differs from its header's {recorded}"
        )
    try:
        rows = int(header["row_count"])
        height = int(header["roi_height"])
        width = int(header["roi_width"])
        threshold = float(header["score_threshold"])
    except (TypeError, ValueError) as exc:
        raise SeedIntermediateError(f"intermediate header has malformed numbers: {exc}") from exc
    if rows < 0 or height <= 0 or width <= 0:
        raise SeedIntermediateError("intermediate header has a non-positive shape")
    signature = arrays[SIGNATURE_KEY]
    if signature.dtype != np.uint8 or signature.shape != (rows, 32):
        raise SeedIntermediateError(f"{SIGNATURE_KEY} must be ({rows}, 32) uint8")
    packed_width = (width + 7) // 8
    detections: dict[str, PromptDetections] = {}
    for key, text in recipe:
        row = arrays[array_key(key, "row")]
        score = arrays[array_key(key, "score")]
        packed = arrays[array_key(key, "mask_packed")]
        prob = arrays[array_key(key, "prob")]
        dropped = arrays[array_key(key, "empty_dropped")]
        count = int(row.shape[0]) if row.ndim == 1 else -1
        shapes_ok = (
            row.dtype == np.int32 and row.ndim == 1
            and score.dtype == np.float32 and score.shape == (count,)
            and packed.dtype == np.uint8 and packed.shape == (count, height, packed_width)
            and prob.dtype == np.float16 and prob.shape == (count, height, width)
            and dropped.dtype == np.int32 and dropped.shape == (rows,)
        )
        if not shapes_ok:
            raise SeedIntermediateError(f"prompt {key!r} arrays have the wrong dtype or shape")
        if count and (row.min() < 0 or row.max() >= rows):
            raise SeedIntermediateError(f"prompt {key!r} names a row outside 0..{rows - 1}")
        if count and np.any(np.diff(row) < 0):
            raise SeedIntermediateError(f"prompt {key!r} rows are not sorted")
        if count and (not np.all(np.isfinite(score)) or np.any(score <= threshold)):
            raise SeedIntermediateError(f"prompt {key!r} holds a score not above the threshold")
        if np.any(dropped < 0):
            raise SeedIntermediateError(f"prompt {key!r} has a negative dropped count")
        detections[key] = PromptDetections(
            prompt_key=key, prompt_text=text, rows=row, scores=score,
            masks_packed=packed, probabilities=prob, empty_dropped=dropped,
        )
    return SeedIntermediate(
        path=path, file_sha256=file_digest, header=header,
        source_row_signature=signature, detections=detections,
    )


def check_seed_intermediate_against_crop_run(
    intermediate: SeedIntermediate, crop_group: Any, *, crop_run: str
) -> None:
    """Refuse an intermediate that was not made from exactly this crop run's rows."""

    if str(intermediate.header["crop_run"]) != str(crop_run):
        raise SeedIntermediateError(
            f"intermediate was made from crop run {intermediate.header['crop_run']!r}, "
            f"not {crop_run!r}"
        )
    if SIGNATURE_KEY not in crop_group or "roi_images" not in crop_group:
        raise SeedIntermediateError(f"crop_runs/{crop_run} lacks {SIGNATURE_KEY} or roi_images")
    images = crop_group["roi_images"]
    crop_rows = int(images.shape[0])
    if intermediate.row_count != crop_rows:
        raise SeedIntermediateError(
            f"intermediate has {intermediate.row_count} rows; crop_runs/{crop_run} has {crop_rows}"
        )
    if tuple(int(v) for v in images.shape[1:]) != intermediate.roi_shape:
        raise SeedIntermediateError(
            f"intermediate crop size {intermediate.roi_shape} differs from crop_runs/{crop_run} "
            f"{tuple(images.shape[1:])}"
        )
    crop_signature = np.asarray(crop_group[SIGNATURE_KEY][:])
    if crop_signature.dtype != np.uint8 or crop_signature.shape != (crop_rows, 32):
        raise SeedIntermediateError(f"crop_runs/{crop_run}/{SIGNATURE_KEY} is malformed")
    if not np.array_equal(crop_signature, intermediate.source_row_signature):
        first = int(np.flatnonzero(np.any(crop_signature != intermediate.source_row_signature, axis=1))[0])
        raise SeedIntermediateError(
            f"intermediate source_row_signature differs from crop_runs/{crop_run} at row {first}"
        )


__all__ = [
    "INTERMEDIATE_SCHEMA",
    "PROMPT_RECIPES",
    "PromptDetections",
    "SeedIntermediate",
    "SeedIntermediateError",
    "check_seed_intermediate_against_crop_run",
    "payload_sha256",
    "read_seed_intermediate",
    "sha256_file",
]
