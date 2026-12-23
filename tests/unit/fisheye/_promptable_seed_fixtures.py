"""Temporary training stores, a fake promptable model and the infer script, for seed tests.

The infer script runs under another interpreter in production and imports no
Palette code; tests load it from its file path (never as an importable
module) and drive its non-model logic with ``FakePredictor``.
"""

from __future__ import annotations

import functools
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import zarr

REPO = Path(__file__).resolve().parents[3]
INFER_SCRIPT = REPO / "workflows" / "chains" / "scripts" / "sam3_mask_seed_infer.py"
SIZE = 64
CROP_RUN = "crop_001"
RECIPE = "sam3_text_prompts_v1"
THRESHOLD = 0.5
OUTSIDE_MAX = 0.2
BASE_SHA = "b" * 64
WEIGHTS_SHA = "a" * 64
ENV_SHA = "e" * 64
MODEL_RUN_ID = "subject_masks_promptable_run_001"
# Image layout of every fish here: heading +x (bladder left of the eyes), so
# left_axis((1, 0)) = (0, -1): the anatomical left eye is the upper one.
BLADDER_XY = (20, 32)
EYE_UPPER_XY = (44, 26)
EYE_LOWER_XY = (44, 38)
BODY_XY = (30, 32)


@functools.lru_cache(maxsize=1)
def load_infer_script() -> ModuleType:
    name = "sam3_mask_seed_infer_under_test"
    spec = importlib.util.spec_from_file_location(name, INFER_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclass/typing resolution during exec
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def disk(center_xy, radius: float, size: int = SIZE) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size]
    return (xs - center_xy[0]) ** 2 + (ys - center_xy[1]) ** 2 <= radius**2


def make_store(path: Path, *, rows: int = 5, consolidated: bool = False, seed: int = 0) -> Path:
    root = zarr.open_group(str(path), mode="w", zarr_format=3, use_consolidated=False)
    crop = root.create_group("crop_runs").create_group(CROP_RUN)
    rng = np.random.default_rng(seed)
    crop.create_array("roi_images", data=rng.integers(0, 255, size=(rows, SIZE, SIZE), dtype=np.uint8))
    crop.create_array("frame_indices", data=np.arange(100, 100 + rows, dtype=np.int32))
    crop.create_array("frame_counts", data=np.ones((rows,), dtype=np.int32))
    crop.create_array("detection_indices", data=np.zeros((rows,), dtype=np.int32))
    crop.create_array("detection_source", data=np.zeros((rows,), dtype=np.int8))
    crop.create_array(
        "source_row_signature", data=rng.integers(0, 255, size=(rows, 32), dtype=np.uint8)
    )
    crop.attrs.update({
        "crop_storage_mode": "materialized",
        "crop_signature": {"signature_version": 2, "crop_revision": 1},
        "crop_revision": 1,
    })
    if consolidated:
        zarr.consolidate_metadata(str(path))
    return path


class FakePredictor:
    """Returns planned detections per row; rows beyond the plan get nothing."""

    def __init__(self, plan):
        self.plan = plan
        self.calls = 0

    def predict(self, image, prompts):
        row = self.calls
        self.calls += 1
        out = {}
        for text in prompts:
            entries = self.plan.get(row, {}).get(text, [])
            masks = np.stack([m for m, _s in entries]) if entries else np.zeros((0, SIZE, SIZE), bool)
            scores = np.asarray([s for _m, s in entries], dtype=np.float32)
            probs = masks.astype(np.float32) * 0.9 + 0.05
            out[text] = (probs, masks, scores)
        return out


def default_plan():
    body = disk(BODY_XY, 18)
    bladder = disk(BLADDER_XY, 4)
    upper = disk(EYE_UPPER_XY, 3)
    lower = disk(EYE_LOWER_XY, 3)
    empty = np.zeros((SIZE, SIZE), bool)
    return {
        # all four seeded; eyes given lower-first, so they must be swapped.
        0: {"fish": [(body, 0.9), (body, 0.3)], "eye": [(lower, 0.8), (upper, 0.7)],
            "swim bladder": [(bladder, 0.95), (empty, 0.9)]},
        # all four seeded; eyes given upper-first, so no swap.
        1: {"fish": [(body, 0.9)], "eye": [(upper, 0.8), (lower, 0.8)],
            "swim bladder": [(bladder, 0.9)]},
        # one eye, no bladder.
        2: {"fish": [(body, 0.9)], "eye": [(upper, 0.8)]},
        # too many of everything.
        3: {"fish": [(body, 0.9), (body, 0.8)], "eye": [(upper, 0.9), (lower, 0.8), (upper, 0.7)],
            "swim bladder": [(bladder, 0.9), (bladder, 0.8)]},
        # no bladder: the body is the heading reference.
        4: {"fish": [(body, 0.9)], "eye": [(lower, 0.8), (upper, 0.7)]},
    }


def write_intermediate(store: Path, output: Path, *, plan=None, rows_crop_run: str = CROP_RUN,
                       weights_sha: str = WEIGHTS_SHA, base_sha: str = BASE_SHA) -> dict:
    script = load_infer_script()
    return script.run(
        store=store, crop_run=rows_crop_run, predictor=FakePredictor(plan or default_plan()),
        recipe_id=RECIPE, score_threshold=THRESHOLD, output=output,
        model={
            "base_weights_path": "/models/sam3.pt", "base_weights_sha256": base_sha,
            "finetuned_state_path": "/models/state.pt", "finetuned_state_sha256": weights_sha,
            "load_report": {"matched_keys": 1},
        },
    )


def seed_kwargs(store: Path, intermediate: Path, **overrides) -> dict:
    kwargs = dict(
        crop_run=CROP_RUN, run_name="seed_001", intermediate_path=intermediate,
        model_run_id=MODEL_RUN_ID, weights_sha256=WEIGHTS_SHA, base_weights_sha256=BASE_SHA,
        environment_identity_sha256=ENV_SHA, model_status_at_seal="awaiting_promotion",
        prompt_recipe_id=RECIPE, score_threshold=THRESHOLD,
        part_outside_body_max_fraction=OUTSIDE_MAX,
    )
    kwargs.update(overrides)
    return kwargs
