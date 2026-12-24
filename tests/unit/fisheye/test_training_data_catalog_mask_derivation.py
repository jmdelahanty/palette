"""The catalogue and the standalone reader on mask-derived keypoint versions.

A collaborator's reader never passes through training export, so export's
refusal of a version whose masks were corrected later does not protect it.
The catalogue records Palette's own answer per version; the reader exposes
what the store itself records. Real generator and editor on ``tmp_path``.
"""

from __future__ import annotations

import csv
import importlib.util
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared.keypoint_origin import KEYPOINT_ORIGIN_CODES, MASK_DERIVED
from fisheye.training import native_mask_tail_review as native
from fisheye.training.mask_derivation_currency import MASK_DERIVED_SCHEMAS
from fisheye.training.mask_tail_keypoints import (
    CONTINUOUS_PIXEL_EDGE_POINTS,
    POINT_CONVENTION_KEY,
    RASTER_INDEX_POINTS,
)
from fisheye.tune import keypoint_review_backend as editor
from fisheye.utils import training_data_catalog as catalog
from tests.unit.fisheye.native_mask_head_fixtures import NAMED_EYE_LABELS, build_native_store

READER_PATH = Path(__file__).resolve().parents[3] / "docs" / "examples" / "palette_zarr_reader.py"
BODY = NAMED_EYE_LABELS.index("subject_body")
LEFT = NAMED_EYE_LABELS.index("eye_left")


def _reader():
    spec = importlib.util.spec_from_file_location("palette_zarr_reader", READER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _no_live_registry(tmp_path, monkeypatch):
    monkeypatch.setenv("PALETTE_REGISTRY_PATH", str(tmp_path / "absent" / "registry.sqlite"))
    monkeypatch.setenv("PALETTE_LABELING_STORE_PATH", str(tmp_path / "absent" / "labeling.sqlite"))


def _version(path, version, scratch, *, approve, **kwargs):
    result = native.generate_native_mask_review(
        archive=path, mask_run="masks", version=version, apply=True, scratch_root=scratch, **kwargs
    )
    run = result["paths"]["pose_edit"].split("/")[1]
    if approve:
        session = editor.resolve_review_session(str(path), refined_run=run, include_all=True)
        for row in range(3):
            points = np.asarray(session.kp_roi_arr[row]).copy()
            points[~np.isfinite(points).all(axis=1)] = [64, 60]
            editor.save_roi_correction(session, position=row, points=points)
        editor.apply_review_status(
            session, state="approved", method="manual", intended_use="training", reviewer="r"
        )
    return result, run


def _edit_mask(path, result, row, channel):
    mask = zarr.open_group(str(path), mode="a", use_consolidated=False)[result["paths"]["mask_edit"]]
    pixels = np.asarray(mask["masks_roi"][row, channel])
    pixels[0, 0] = 1 - pixels[0, 0]
    mask["masks_roi"][row, channel] = pixels


def _catalogue(tmp_path, recordings, *, resolve=True, name="out"):
    (tmp_path / "registries").mkdir(exist_ok=True)
    registry = tmp_path / "registries" / "registry.sqlite"
    if not registry.exists():
        conn = sqlite3.connect(registry)
        conn.execute("create table schema_version (version integer)")
        conn.execute("insert into schema_version values (87)")
        conn.commit()
        conn.close()
    out = tmp_path / name
    meta = catalog.build_catalog(
        out_dir=out, registry=registry, recordings_root=recordings,
        training_roots=(tmp_path / "no_training_sets",), resolve=resolve,
    )
    rows = {row["run"]: row for row in csv.DictReader((out / "runs.csv").open())}
    return meta, rows


@pytest.fixture
def store(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    recordings = tmp_path / "recordings"
    path = build_native_store(recordings / "rec1" / "zarr" / "rec1_training.zarr")
    old, old_run = _version(
        path, "v1", scratch, approve=True, keypoint_run="pose", point_convention=RASTER_INDEX_POINTS
    )
    new, new_run = _version(path, "v2", scratch, approve=False, keypoint_run="pose")
    return recordings, path, (old, old_run), (new, new_run)


def test_catalogue_records_whether_each_mask_derived_version_is_current(tmp_path, store):
    recordings, path, (old, old_run), (new, new_run) = store

    meta, rows = _catalogue(tmp_path, recordings)
    assert meta["schema"] == "palette.training_data_catalog.v3"
    assert meta["resolvers"]["mask_derivation"].endswith("check_mask_derivation")
    assert meta["counts"]["mask_derived_keypoint_versions"] == {"current": 2}
    for run, convention in ((old_run, RASTER_INDEX_POINTS), (new_run, CONTINUOUS_PIXEL_EDGE_POINTS)):
        assert rows[run]["run_schema_id"] in MASK_DERIVED_SCHEMAS
        assert rows[run]["mask_derivation_status"] == "current"
        assert rows[run]["mask_derivation_outdated_rows"] == "0"
        assert rows[run]["stored_point_convention"] == convention
    assert rows[old_run]["review_state"] == "approved" and rows[new_run]["review_state"] != "approved"
    # A keypoint run that is not mask-derived gets no answer, and neither does another family.
    assert rows["pose"]["mask_derivation_status"] == "" and rows["pose"]["stored_point_convention"] == ""
    assert rows["masks"]["mask_derivation_status"] == ""

    # A person corrects the body mask of row 2 after the approved version was derived from it.
    before = {name: np.asarray(arr[:]).copy() for name, arr in _group(path, old_run).arrays()}
    _edit_mask(path, old, 2, BODY)
    meta, rows = _catalogue(tmp_path, recordings, name="after")
    assert meta["counts"]["mask_derived_keypoint_versions"] == {"current": 1, "outdated": 1}
    assert rows[old_run]["mask_derivation_status"] == "outdated"
    assert rows[old_run]["mask_derivation_outdated_rows"] == "1"
    assert "corrected" in rows[old_run]["mask_derivation_reason"]
    assert rows[new_run]["mask_derivation_status"] == "current"
    # The store itself says nothing: the version is still approved and every row still usable.
    assert rows[old_run]["review_state"] == "approved"
    after = _group(path, old_run)
    assert all(np.array_equal(before[name], np.asarray(after[name][:]), equal_nan=name.startswith("keypoints")) for name in before)

    # An eye edit does not touch a version whose head points came from keypoints.
    _edit_mask(path, new, 1, LEFT)
    _, rows = _catalogue(tmp_path, recordings, name="eye")
    assert rows[new_run]["mask_derivation_status"] == "current"


def _group(path, run):
    return zarr.open_group(str(path), mode="r", use_consolidated=False)[f"refined_keypoints_runs/{run}"]


def test_catalogue_without_resolvers_leaves_the_answer_blank(tmp_path, store):
    recordings, _, (_, old_run), _ = store
    meta, rows = _catalogue(tmp_path, recordings, resolve=False)
    assert meta["resolvers"] is None
    assert meta["counts"]["mask_derived_keypoint_versions"] == {}
    assert rows[old_run]["run_schema_id"] in MASK_DERIVED_SCHEMAS
    assert rows[old_run]["mask_derivation_status"] == "" and rows[old_run]["stored_point_convention"] == ""


def test_a_failing_check_is_recorded_not_raised(tmp_path, store, monkeypatch):
    recordings, _, (_, old_run), (_, new_run) = store
    from fisheye.training import mask_derivation_currency as currency

    real = currency.check_mask_derivation

    def flaky(root, run, **kwargs):
        if run == old_run:
            raise OSError("stale file handle")
        return real(root, run, **kwargs)

    monkeypatch.setattr(currency, "check_mask_derivation", flaky)
    meta, rows = _catalogue(tmp_path, recordings)
    assert rows[old_run]["mask_derivation_status"] == "error"
    assert rows[old_run]["mask_derivation_reason"] == "OSError: stale file handle"
    assert rows[old_run]["stored_point_convention"] == RASTER_INDEX_POINTS
    assert rows[new_run]["mask_derivation_status"] == "current"
    assert meta["counts"]["mask_derived_keypoint_versions"] == {"current": 1, "error": 1}


def test_reader_constants_match_palette():
    reader = _reader()
    assert set(reader.MASK_DERIVED_SCHEMA_IDS) == set(MASK_DERIVED_SCHEMAS)
    assert POINT_CONVENTION_KEY == "stored_point_convention"
    assert (RASTER_INDEX_POINTS, CONTINUOUS_PIXEL_EDGE_POINTS) == ("raster_index", "continuous_pixel_edge")
    assert KEYPOINT_ORIGIN_CODES[MASK_DERIVED] == 2


def test_reader_label_run_on_mask_derived_versions(store):
    _, path, (old, old_run), (new, new_run) = store
    reader = _reader()

    approved = reader.LabelRun(str(path), f"refined_keypoints_runs/{old_run}")
    assert approved.mask_derived and approved.point_convention == "raster_index"
    assert approved.review_state == "approved"
    assert approved.usable_rows.tolist() == np.flatnonzero(approved.extra["usable_keypoints"]).tolist()
    assert len(approved.usable_rows) > 0
    marked = approved.raster_index_points()
    origin, names = approved.extra["keypoint_origin"], approved.keypoint_names
    code = approved.origin_codes["mask_derived"]
    assert marked.any()
    # Only tail landmarks and the snout tip, and only where nobody moved the point.
    assert {names[k] for k in np.flatnonzero(marked.any(axis=0))} <= set(reader.MASK_DERIVED_TAIL_AND_SNOUT)
    assert np.all(origin[marked] == code)
    head = [names.index(n) for n in ("swim_bladder", "eye_left", "eye_right")]
    assert not marked[:, head].any()
    tail = [k for k, n in enumerate(names) if n in reader.MASK_DERIVED_TAIL_AND_SNOUT]
    assert np.array_equal(marked[:, tail], origin[:, tail] == code)

    unreviewed = reader.LabelRun(str(path), f"refined_keypoints_runs/{new_run}")
    assert unreviewed.mask_derived and unreviewed.point_convention == "continuous_pixel_edge"
    assert unreviewed.usable_rows.size == 0  # not approved: none of its rows is a label
    assert not unreviewed.raster_index_points().any()

    plain = reader.LabelRun(str(path), "refined_keypoints_runs/pose")
    assert not plain.mask_derived and plain.point_convention is None
    assert not plain.raster_index_points().any()
    assert plain.usable_rows.size == 0  # approved, but it stores no usable_keypoints


def test_reader_refuses_to_guess_raster_points_without_origin(store, tmp_path):
    _, path, (_, old_run), _ = store
    reader = _reader()
    run = reader.LabelRun(str(path), f"refined_keypoints_runs/{old_run}")
    run.extra.pop("keypoint_origin")
    with pytest.raises(ValueError, match="cannot tell which points"):
        run.raster_index_points()
