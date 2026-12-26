"""Temporary training stores, a fake promptable model and the infer script, for seed tests.

The infer script runs under another interpreter in production and imports no
Palette code; tests load it from its file path (never as an importable
module) and drive its non-model logic with ``FakePredictor``.
"""

from __future__ import annotations

import copy
import functools
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import zarr

REPO = Path(__file__).resolve().parents[3]
INFER_SCRIPT = REPO / "workflows" / "chains" / "scripts" / "sam3_mask_seed_infer.py"
SIZE = 64
CROP_RUN = "crop_001"
PIXEL_CONTRACT = "orange_mono_pynvvc_luma_uint8_v1"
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
# The attributes of a real November 2026 acquisition crop run (lossless).
REAL_CROP_ATTRS = REPO / "tests" / "fixtures" / "nov_2026_acquisition_crop_run_attrs_v1" / "crop_run_attributes.json"
# What the sealing command seals for make_store's crop run: a declared
# contract and no compression record. The sealed record is the rule,
# normalised (status, kind, rule, qp); qp is null unless the kind is constant QP.
NOT_RECORDED_COMPRESSION_JSON = '{"kind":"unknown","qp":null,"rule":null,"status":"not_recorded"}'
LOSSLESS_COMPRESSION = {
    "status": "recorded", "kind": "lossless", "rule": "palette.orange_crop_lossless.v1", "qp": None,
}
LOSSLESS_COMPRESSION_JSON = (
    '{"kind":"lossless","qp":null,"rule":"palette.orange_crop_lossless.v1","status":"recorded"}'
)
# The reader's descriptive fields for a run recorded by acquisition_encoder_contract.
LOSSLESS_COMPRESSION_DETAIL = {
    "codec": "hevc", "profile_name": "external_crop_hevc_lossless_gop1", "tuning": "lossless",
    "qp": 0, "resolved_gop_length": 1,
}
NOT_RECORDED_COMPRESSION_DETAIL = {
    "codec": None, "profile_name": None, "tuning": None, "qp": None, "resolved_gop_length": None,
}
PUBLICATION_VALIDATED = "training_crop_materialization_binding_validated"
PUBLICATION_NOT_THIS_PROVIDER = "not_validated_not_acquisition_hybrid_provider"
# The frame axis and source frame size of a stamped acquisition crop run.
SOURCE_FRAMES = 200
SOURCE_HW = (512, 512)


def cqp_compression(qp: int) -> dict:
    return {"status": "recorded", "kind": "constant_qp", "rule": "palette.orange_crop_cqp_gop1.v1",
            "qp": qp}


def cqp_compression_json(qp: int) -> str:
    return json.dumps(cqp_compression(qp), sort_keys=True, separators=(",", ":"))


def cqp_compression_detail(qp: int) -> dict:
    return {"codec": "hevc", "profile_name": "external_crop_hevc_cqp_gop1", "tuning": "hq",
            "qp": qp, "resolved_gop_length": 1}


FALLBACK_ROW_REASON = "sampled_images_full_fallback"


def row_naming(rows: int, *, unnamed_rows=(), named_by: str = "declared_roi_pixel_contract",
               reason: str = FALLBACK_ROW_REASON) -> dict:
    """The row naming a crop run of ``rows`` rows seals, with ``unnamed_rows`` not named.

    The digest is computed by the function that hashes ``seed_valid``
    (``shared.subject_mask_seed_validity._array_sha256``), not by the code
    under test. ``make_store``'s crop run declares its contract, so its rows
    are all covered by the declaration (``named_by``).
    """

    from fisheye.shared.subject_mask_seed_validity import _array_sha256

    named = np.ones((rows,), dtype=bool)
    named[list(unnamed_rows)] = False
    unnamed = int(rows - named.sum())
    return {
        "row_count": rows, "named_row_count": int(named.sum()), "unnamed_row_count": unnamed,
        "unnamed_row_reasons": {reason: unnamed} if unnamed else {},
        "named_rows_sha256": _array_sha256(named), "named_by": named_by,
    }


def row_naming_json(rows: int, **kwargs) -> str:
    return json.dumps(row_naming(rows, **kwargs), sort_keys=True, separators=(",", ":"))


def _crop_run(store: Path, crop_run: str):
    return zarr.open_group(str(store), mode="r+", use_consolidated=False)["crop_runs"][crop_run]


def _put(crop, name: str, data: np.ndarray) -> None:
    """Store ``data`` as ``name``, replacing an array of another dtype or shape."""

    if name in crop:
        if crop[name].dtype == data.dtype and tuple(crop[name].shape) == tuple(data.shape):
            crop[name][:] = data
            return
        del crop[name]
    crop.create_array(name, data=data)


def bind_crop_run(store: Path, *, crop_run: str = CROP_RUN) -> None:
    """Stamp the binding the crop writer persists, computed from the run as it now is.

    For a test that edits an attribute the binding covers and means "a run
    published like this", not "a run changed after publication".
    """

    from fisheye.shared.zarr.training_crop_materialization import (
        TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE,
        build_training_crop_materialization_binding,
    )

    crop = _crop_run(store, crop_run)
    crop.attrs[TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE] = (
        build_training_crop_materialization_binding(crop))
    refresh_consolidated(store)


def refresh_consolidated(store: Path) -> None:
    """Re-consolidate a store root that carries consolidated metadata; leave another as it is."""

    if json.loads((Path(store) / "zarr.json").read_text()).get("consolidated_metadata") is not None:
        zarr.consolidate_metadata(str(store))


def mark_fallback_rows(store: Path, rows, *, crop_run: str = CROP_RUN, bind: bool = True) -> None:
    """Make ``rows`` of a stamped acquisition crop run full-frame fallback rows (code 1), the rest crop video.

    The per-row evidence is rewritten to agree with the codes, and the run is
    bound again, so the result is a run its writer could have published.
    ``bind=False`` leaves the persisted binding as it was: the crop run
    changed after it was published.
    """

    crop = _crop_run(store, crop_run)
    codes = np.zeros((crop["roi_images"].shape[0],), dtype=np.uint8)
    codes[list(rows)] = 1
    _write_row_evidence(crop, codes)
    if bind:
        bind_crop_run(store, crop_run=crop_run)


def _write_row_evidence(crop, codes: np.ndarray) -> None:
    """The per-row codes and the four evidence arrays, agreeing as the crop writer stores them.

    A crop-video row has fallback reason 0 and nonnegative crop-video lineage;
    a fallback row has reason 2 (``blank_crop_frame``) and lineage -1.
    """

    crop_video = codes == 0
    index = np.arange(codes.shape[0], dtype=np.int64)
    for name, data in (
        ("pixel_source_codes", codes),
        ("fallback_reason_codes", np.where(crop_video, 0, 2).astype(np.uint8)),
        ("source_crop_meta_row_indices", np.where(crop_video, index, -1)),
        ("source_crop_video_frame_indices", np.where(crop_video, index + 7, -1)),
        ("source_crop_local_frame_ids", np.where(crop_video, index + 100, -1)),
    ):
        _put(crop, name, data)


def _write_publication_arrays(crop) -> None:
    """Every array the acquisition-hybrid publication validator reads, for make_store's rows.

    ``frame_indices`` keeps make_store's values (one row per sampled frame)
    as the int64 the writer stores; boxes sit inside the crop window.
    """

    from fisheye.shared.zarr.detection_schema import derive_canonical_detection_geometry

    rows, height, width = (int(v) for v in crop["roi_images"].shape)
    frames = np.asarray(crop["frame_indices"][:], dtype=np.int64)
    index = np.arange(rows, dtype=np.int64)
    offsets = np.zeros(SOURCE_FRAMES + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.bincount(frames, minlength=SOURCE_FRAMES))
    bbox_norm = np.tile(np.asarray([[0.5, 0.5, 20 / SOURCE_HW[1], 20 / SOURCE_HW[0]]], dtype=np.float32),
                        (rows, 1))
    bbox_img, centers = derive_canonical_detection_geometry(
        bbox_norm, source_width=SOURCE_HW[1], source_height=SOURCE_HW[0])
    coordinates = np.floor(bbox_img[:, :2]).astype(np.int32) - 10
    sizes = np.tile(np.asarray([[width, height]], dtype=np.int32), (rows, 1))
    both = coordinates.astype(np.float32)
    for name, data in (
        ("frame_indices", frames),
        ("source_training_row_indices", frames),
        ("source_acquisition_frame_index", frames * 3),
        ("source_frame_indices", frames * 3),
        ("frame_row_offsets", offsets),
        ("instance_key", (index + 1).astype(np.uint64)),
        ("source_refined_row_ids", index),
        ("bbox_norm_coords", bbox_norm),
        ("bbox_img_xyxy", bbox_img),
        ("centers_img_xy", centers),
        ("roi_sizes_full", sizes),
        ("roi_coordinates_full", coordinates),
        ("source_crop_xywh", np.concatenate((both, sizes.astype(np.float32)), axis=1)),
        ("bbox_roi_xyxy", bbox_img - np.concatenate((both, both), axis=1)),
    ):
        _put(crop, name, data)


def stamp_acquisition_crop_attrs(store: Path, *, qp: int | None = None, crop_run: str = CROP_RUN) -> None:
    """Make the crop run a published acquisition-hybrid run with the real November attributes.

    Lossless as recorded, or constant QP ``qp`` under
    ``palette.orange_crop_cqp_gop1.v1`` (the edit the PR #646 tests make). The
    declared contract of ``make_store`` is removed: the contract of such a run
    is the authoritative one, with the compression beside it. The run gets
    every array the writer stores (every row from the crop video unless
    ``mark_fallback_rows`` already said otherwise) and the writer's binding,
    so it passes ``bind_training_crop_materialization``; the store root is
    marked a training store.
    """

    attrs = copy.deepcopy(json.loads(REAL_CROP_ATTRS.read_text(encoding="utf-8")))
    if qp is not None:
        attrs["source_pixels"] = "cqp_acquisition_crop_or_explicit_full_frame_fallback"
        attrs["acquisition_encoder_contract"]["crop_compression"] = {
            "rule": "palette.orange_crop_cqp_gop1.v1", "profile_name": "external_crop_hevc_cqp_gop1",
            "tuning": "hq", "qp": qp}
        attrs["acquisition_encoder_contract"]["encoder"].update(
            tuning="hq", rate_control_strategy="cqp", profile_name="external_crop_hevc_cqp_gop1", qp=qp)
    # Writing a root attribute drops the root's consolidated metadata.
    consolidated = json.loads((Path(store) / "zarr.json").read_text()).get("consolidated_metadata") is not None
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    root.attrs["zarr_purpose"] = "training"
    crop = root["crop_runs"][crop_run]
    rows, height, width = (int(v) for v in crop["roi_images"].shape)
    attrs.update({
        "source_images_shape": [SOURCE_FRAMES, *SOURCE_HW], "height": SOURCE_HW[0], "width": SOURCE_HW[1],
        "acquisition_crop_shape": [height, width],
    })
    kept = {key: crop.attrs[key] for key in ("crop_signature", "crop_revision")}
    crop.attrs.clear()
    crop.attrs.update({**attrs, **kept})
    if "pixel_source_codes" not in crop:
        _write_row_evidence(crop, np.zeros((rows,), dtype=np.uint8))
    _write_publication_arrays(crop)
    bind_crop_run(store, crop_run=crop_run)
    if consolidated:
        zarr.consolidate_metadata(str(store))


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
        # A declared contract and no compression record: the seed writer
        # refuses a crop run with no pixel contract at all.
        "roi_pixel_contract": {"name": PIXEL_CONTRACT},
    })
    if consolidated:
        zarr.consolidate_metadata(str(path))
    return path


def declare_pixel_contract(store: Path, crop_run: str) -> None:
    """Declare a pixel contract on a crop run whose provider names none.

    The training-store chain's full-frame crop provider declares no pixel
    contract; the sealing command refuses such a run and so does the seed
    writer. Tests that seed such a store directly declare one first.
    """

    crop = zarr.open_group(str(store), mode="r+", use_consolidated=False)["crop_runs"][crop_run]
    crop.attrs["roi_pixel_contract"] = {"name": PIXEL_CONTRACT}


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
