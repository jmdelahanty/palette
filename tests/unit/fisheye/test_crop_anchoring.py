"""Crop anchoring decides the keypoint editor's crop-only mode in one place.

Design: docs/design/2026-12-09-one-keypoint-labelling-workflow, section 1 and
PR 1 of section 8. Every existing run kind must open exactly as before:
ordinary crops with full-frame positions are anchored, recovered and native
v1 crop-only runs are unanchored. Malformed crops that are neither anchored
nor a valid crop-only contract are refused.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared.keypoint_review_state import (
    ANCHORED,
    UNANCHORED,
    crop_anchoring,
    crop_anchoring_gaps,
    declared_full_frame_dimensions,
)
from fisheye.tune import keypoint_review_backend as mod
from fisheye.tune.keypoint_failure_review import _resolve_full_frame_dimensions

from .mask_tail_apply_refresh_cases import reviewed_archive  # noqa: F401
from .test_keypoint_review_backend import _FakeArray, _build_fake_review_root


def _root(tmp_path: Path, **attrs: object) -> zarr.Group:
    root = zarr.open_group(str(tmp_path / "a.zarr"), mode="w", use_consolidated=False)
    root.attrs.update(attrs)
    return root


def _crop(root: zarr.Group, *, rows: int = 3, coords_shape=None, **attrs: object):
    crop = root.require_group("crop_runs").create_group("crop_1")
    crop.create_array("frame_indices", data=np.arange(rows, dtype=np.int64))
    if coords_shape is not None:
        crop.create_array("roi_coordinates_full", data=np.zeros(coords_shape, np.float32))
    crop.attrs.update(attrs)
    return crop


# --- crop_anchoring on real zarr groups ------------------------------------


def test_crop_with_positions_and_declared_size_is_anchored(tmp_path):
    root = _root(tmp_path, width=4512, height=4512)
    crop = _crop(root, coords_shape=(3, 2))
    assert crop_anchoring_gaps(root, crop) == ()
    assert crop_anchoring(root, crop) == ANCHORED


def test_images_full_declares_the_size(tmp_path):
    root = _root(tmp_path)
    root.require_group("raw_video").create_array(
        "images_full", data=np.zeros((1, 6, 8), np.uint8)
    )
    crop = _crop(root, coords_shape=(3, 2))
    assert declared_full_frame_dimensions(root) == (6, 8)
    assert crop_anchoring(root, crop) == ANCHORED


def test_crop_without_positions_is_unanchored(tmp_path):
    root = _root(tmp_path, width=10, height=10)
    crop = _crop(root)
    assert crop_anchoring(root, crop) == UNANCHORED
    assert crop_anchoring_gaps(root, crop) == ("missing roi_coordinates_full",)


@pytest.mark.parametrize("shape", [(2, 2), (3, 3), (3,), (3, 1, 1, 2)])
def test_positions_of_the_wrong_shape_are_unanchored(tmp_path, shape):
    root = _root(tmp_path, width=10, height=10)
    crop = _crop(root, coords_shape=shape)
    assert crop_anchoring(root, crop) == UNANCHORED
    assert "roi_coordinates_full shape" in crop_anchoring_gaps(root, crop)[0]


def test_training_sample_row_numbers_are_not_acquisition_frames(tmp_path):
    root = _root(tmp_path, width=10, height=10)
    crop = _crop(
        root, coords_shape=(3, 2), frame_index_domain="legacy_training_sample_row"
    )
    assert crop_anchoring(root, crop) == UNANCHORED


@pytest.mark.parametrize("attrs", [{}, {"width": 10}, {"height": 10}])
def test_archive_without_a_full_frame_size_is_unanchored(tmp_path, attrs):
    root = _root(tmp_path, **attrs)
    crop = _crop(root, coords_shape=(3, 2))
    assert declared_full_frame_dimensions(root) is None
    assert crop_anchoring_gaps(root, crop) == ("archive declares no full-frame size",)


def test_size_resolver_keeps_its_640_fallback(tmp_path):
    """The editor's normalisation size is unchanged, partial sizes included."""

    assert _resolve_full_frame_dimensions(_root(tmp_path)) == (640, 640)
    root = _root(tmp_path, height=24)
    assert _resolve_full_frame_dimensions(root) == (24, 640)
    root = _root(tmp_path, width=32)
    assert _resolve_full_frame_dimensions(root) == (640, 32)
    root = _root(tmp_path, width=32, height=24)
    assert _resolve_full_frame_dimensions(root) == (24, 32)


# --- the editor session ----------------------------------------------------


def _open(monkeypatch, root):
    monkeypatch.setattr(mod, "open_zarr_root", lambda *_a, **_k: root)
    return mod.resolve_review_session("in-memory", include_all=True)


def test_ordinary_anchored_run_opens_in_full_frame_mode(monkeypatch):
    root, _, _ = _build_fake_review_root(3)
    session = _open(monkeypatch, root)
    assert session.recovered_roi_only is False
    np.testing.assert_array_equal(session.norm_factor, [32.0, 24.0])


def test_run_without_positions_is_refused_with_the_old_message(monkeypatch):
    root, _, crop_parent = _build_fake_review_root(3)
    del crop_parent["crop_1"]["roi_coordinates_full"]
    with pytest.raises(RuntimeError, match="missing roi_coordinates_full"):
        _open(monkeypatch, root)


def test_malformed_positions_are_refused_not_opened_crop_only(monkeypatch):
    root, _, crop_parent = _build_fake_review_root(3)
    crop_parent["crop_1"]["roi_coordinates_full"] = _FakeArray(
        np.zeros((2, 2))
    )
    with pytest.raises(RuntimeError, match="not anchored: roi_coordinates_full shape"):
        _open(monkeypatch, root)


def test_archive_without_a_size_is_refused_instead_of_guessing_640(monkeypatch):
    root, _, _ = _build_fake_review_root(3)
    root.attrs.clear()
    del root["raw_video"]
    with pytest.raises(RuntimeError, match="declares no full-frame size"):
        _open(monkeypatch, root)


def test_crop_only_runs_stay_unanchored_and_crop_only(reviewed_archive):  # noqa: F811
    """Recovered and native v1 runs keep their crop-only editor mode."""

    path, root, result = reviewed_archive
    run = result["paths"]["pose_edit"].split("/")[1]
    session = mod.resolve_review_session(str(path), refined_run=run, include_all=True)
    assert crop_anchoring(root, session.crop) == UNANCHORED
    assert session.recovered_roi_only is True
    assert session.roi_coordinates_full is None
    assert np.isnan(session.norm_factor).all()
