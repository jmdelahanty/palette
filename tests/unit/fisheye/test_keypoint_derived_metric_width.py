"""A run's derived-metric arrays must have one column per metric of its skeleton.

On 2026-12-09 every ``pose_skel_traditional_v3`` run stored four derived metrics
(left over from its five-point seed) while its skeleton has ten. Opening such a
run for review rewrote its declared metric list to ten and kept the four-column
arrays; the first keypoint Apply then wrote its rows, stored four of ten values,
failed its own read-back check and left the run stuck mid-Apply.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.pose.metric_schema import (
    DERIVED_METRIC_ARRAY_NAMES,
    DerivedMetricStorageWidthError,
    compute_derived_metric_results,
    ensure_derived_metric_storage,
    metric_schema_from_package,
    plan_widened_derived_metrics,
)
from fisheye.utils import backfill_keypoint_derived_metrics as tool

LABELS = [
    "swim_bladder",
    "eye_left",
    "eye_right",
    "snout_tip",
    "tail_tip",
    "mid_tail",
    "right_pectoral_fin_insertion",
    "right_pectoral_fin_tip",
    "left_pectoral_fin_insertion",
    "left_pectoral_fin_tip",
]
RUN = "refined_keypoints_runs/v3_seed"
ROWS = 6
SEED_WIDTH = 4
DIAGONAL = float(np.hypot(64, 64))


def _keypoints() -> np.ndarray:
    rng = np.random.default_rng(4)
    points = rng.uniform(5, 60, size=(ROWS, 10, 2))
    # Rows 2-5 still have only the five seed landmarks.
    points[2:, 5:, :] = np.nan
    return points


def _schema():
    return metric_schema_from_package("traditional_v3")


def _seeded_store(tmp_path: Path, *, consolidated: bool = True) -> Path:
    """A training store as the five-point seed left it: four metric columns."""

    path = tmp_path / "rec_training.zarr"
    root = zarr.open_group(str(path), mode="w", use_consolidated=False)
    root.attrs["zarr_purpose"] = "training"
    crop = root.create_group("crop_runs/crop")
    crop.create_array("roi_images", data=np.zeros((ROWS, 64, 64), dtype=np.uint8))
    parent = root.create_group("refined_keypoints_runs")
    parent.attrs["latest"] = "v3_seed"
    run = parent.create_group("v3_seed")
    keypoints = _keypoints()
    run.create_array("keypoints_roi", data=keypoints, chunks=(ROWS, 10, 2))
    # The seed marked every row as not yet refined, and still stored its metrics.
    run.create_array("refined_success", data=np.asarray([True, True] + [False] * 4))
    seed = compute_derived_metric_results(
        keypoints, keypoint_labels=LABELS, schema=_schema(), roi_diagonal=DIAGONAL
    )
    run.create_array(
        "derived_metric_values", data=seed.values[:, :SEED_WIDTH].astype("f4")
    )
    run.create_array(
        "derived_metric_values_norm", data=seed.values_norm[:, :SEED_WIDTH].astype("f4")
    )
    run.create_array(
        "derived_metric_valid", data=seed.valid[:, :SEED_WIDTH].astype(bool)
    )
    run.attrs.update(
        skeleton_id="pose_skel_traditional_v3",
        pose_schema={
            "name": "traditional_v3",
            "skeleton_id": "pose_skel_traditional_v3",
        },
        keypoint_labels=LABELS,
        source_crop_run="crop",
        derived_metric_count=SEED_WIDTH,
        derived_metric_normalization={"mode": "roi_diagonal", "roi_diagonal": DIAGONAL},
    )
    if consolidated:
        # Production training stores carry consolidated metadata at the root.
        zarr.consolidate_metadata(str(path))
    return path


def _run(path: Path, mode: str = "r"):
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)[RUN]


def _stored(path: Path) -> dict[str, np.ndarray]:
    run = _run(path)
    return {name: np.asarray(run[name][:]) for name in DERIVED_METRIC_ARRAY_NAMES}


def _tree_digest(path: Path) -> str:
    digest = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(str(file.relative_to(path)).encode() + b"\0" + file.read_bytes())
    return digest.hexdigest()


def _widen(path: Path, *extra: str) -> int:
    return tool.main([str(path), "--zarr-use", "training", "--widen-existing", *extra])


# --- opening a run -----------------------------------------------------------


def test_storage_of_another_width_is_refused_before_anything_is_written(tmp_path):
    path = _seeded_store(tmp_path)
    run = _run(path, mode="a")
    before = dict(run.attrs)
    with pytest.raises(DerivedMetricStorageWidthError, match="has 10 metrics"):
        ensure_derived_metric_storage(
            run, schema=_schema(), row_count=ROWS, chunk_len=ROWS, roi_diagonal=DIAGONAL
        )
    # The old behaviour rewrote the declared metric list to ten here.
    assert dict(run.attrs) == before
    assert run.attrs["derived_metric_count"] == SEED_WIDTH
    assert _stored(path)["derived_metric_values"].shape == (ROWS, SEED_WIDTH)


def test_storage_of_the_right_width_opens_as_before(tmp_path):
    path = _seeded_store(tmp_path)
    assert _widen(path, "--apply", "--backup-dir", str(tmp_path / "backup")) == 0
    storage = ensure_derived_metric_storage(
        _run(path, mode="a"),
        schema=_schema(),
        row_count=ROWS,
        chunk_len=ROWS,
        roi_diagonal=DIAGONAL,
    )
    assert storage.values.shape == (ROWS, 10)
    assert _run(path).attrs["derived_metric_count"] == 10


# --- the widening plan ---------------------------------------------------------


def _plan(path: Path, **overrides):
    run = _run(path)
    arguments = dict(
        schema=_schema(),
        keypoints_roi=np.asarray(run["keypoints_roi"][:]),
        keypoint_labels=LABELS,
        roi_diagonal=DIAGONAL,
    )
    arguments.update(overrides)
    return plan_widened_derived_metrics(run, **arguments)


def test_plan_keeps_every_stored_value_and_computes_only_the_missing_columns(tmp_path):
    path = _seeded_store(tmp_path)
    stored = _stored(path)
    plan = _plan(path)
    assert (plan["stored_width"], plan["schema_width"], plan["rows"]) == (4, 10, ROWS)
    for name, key in zip(
        DERIVED_METRIC_ARRAY_NAMES, ("values", "values_norm", "valid")
    ):
        widened = plan[key]
        assert widened.shape == (ROWS, 10) and widened.dtype == stored[name].dtype
        # Bit for bit, including rows whose refined_success is false.
        assert widened[:, :SEED_WIDTH].tobytes() == stored[name].tobytes()
    # Only the two rows that have the new landmarks gain valid new metrics.
    assert plan["valid"][:2, SEED_WIDTH:].all()
    assert not plan["valid"][2:, SEED_WIDTH:].any()
    assert np.isnan(plan["values"][2:, SEED_WIDTH:]).all()
    assert plan["rows_with_a_new_valid_metric"] == 2
    expected = compute_derived_metric_results(
        _keypoints(), keypoint_labels=LABELS, schema=_schema(), roi_diagonal=DIAGONAL
    )
    np.testing.assert_allclose(plan["values"][:2], expected.values[:2], rtol=1e-6)


def test_plan_refuses_columns_that_are_not_the_schemas_first_metrics(tmp_path):
    path = _seeded_store(tmp_path)
    run = _run(path, mode="a")
    values = np.asarray(run["derived_metric_values"][:])
    values[3, 1] += 25.0
    run["derived_metric_values"][:] = values
    with pytest.raises(DerivedMetricStorageWidthError, match="not the first 4 metrics"):
        _plan(path)


def test_plan_refuses_to_drop_columns_and_ignores_matching_storage(tmp_path):
    path = _seeded_store(tmp_path)
    assert _widen(path, "--apply", "--backup-dir", str(tmp_path / "backup")) == 0
    assert _plan(path) is None

    class _Narrow:
        schema_name = "narrow"
        metrics = _schema().metrics[:3]

    with pytest.raises(DerivedMetricStorageWidthError, match="nothing is dropped"):
        plan_widened_derived_metrics(
            _run(path),
            schema=_Narrow(),  # type: ignore[arg-type]
            keypoints_roi=_keypoints(),
            keypoint_labels=LABELS,
            roi_diagonal=DIAGONAL,
        )


# --- the tool ------------------------------------------------------------------


def test_dry_run_changes_nothing_and_apply_needs_a_backup_dir(tmp_path, capsys):
    path = _seeded_store(tmp_path)
    before = _tree_digest(path)
    assert _widen(path) == 0
    out = capsys.readouterr().out
    assert "4 -> 10 columns, 6 rows, 2 rows gain a valid new metric" in out
    assert "Dry run widened=1" in out
    assert _tree_digest(path) == before
    with pytest.raises(SystemExit):
        _widen(path, "--apply")
    with pytest.raises(SystemExit):
        _widen(path, "--overwrite-existing")
    assert _tree_digest(path) == before
    # The default scope skips training stores; say so in the counts, not silently.
    assert tool.main([str(path), "--widen-existing"]) == 0
    assert "filtered_zarr_use=1" in capsys.readouterr().out


@pytest.mark.parametrize("consolidated", [True, False])
def test_apply_widens_in_place_and_stays_visible_to_unconsolidated_readers(
    tmp_path, capsys, consolidated
):
    path = _seeded_store(tmp_path, consolidated=consolidated)
    stored = _stored(path)
    backup = tmp_path / "backup"
    assert _widen(path, "--apply", "--backup-dir", str(backup)) == 0
    assert "Applied widened=1" in capsys.readouterr().out

    # The labeling app reads the store unconsolidated: it must see ten columns.
    widened = _stored(path)
    for name in DERIVED_METRIC_ARRAY_NAMES:
        assert widened[name].shape == (ROWS, 10)
        assert widened[name][:, :SEED_WIDTH].tobytes() == stored[name].tobytes()
    assert widened["derived_metric_valid"][:2].all()
    assert not widened["derived_metric_valid"][2:, SEED_WIDTH:].any()
    run = _run(path)
    assert run.attrs["derived_metric_count"] == 10
    assert len(run.attrs["derived_metric_labels"]) == 10
    # Editing through a consolidated view used to leave the run group with its
    # own consolidated metadata that hid the new arrays.
    run_meta = json.loads((path / RUN / "zarr.json").read_text())
    assert not run_meta.get("consolidated_metadata")
    np.testing.assert_array_equal(np.asarray(run["keypoints_roi"][:]), _keypoints())

    # The backup holds the arrays exactly as they were.
    for name in DERIVED_METRIC_ARRAY_NAMES:
        saved = zarr.open_array(str(backup / path.name / "v3_seed" / name), mode="r")
        assert np.asarray(saved[:]).tobytes() == stored[name].tobytes()

    # Running again finds nothing to do and leaves the backup alone.
    digest = _tree_digest(path)
    assert _widen(path, "--apply", "--backup-dir", str(backup)) == 0
    assert "widened=0 width_ok=1" in capsys.readouterr().out
    assert _tree_digest(path) == digest


def test_run_option_selects_one_run_and_an_unknown_run_is_not_touched(tmp_path, capsys):
    path = _seeded_store(tmp_path)
    before = _tree_digest(path)
    assert (
        _widen(
            path, "--run", "no_such_run", "--apply", "--backup-dir", str(tmp_path / "b")
        )
        == 0
    )
    assert "missing_refined=1" in capsys.readouterr().out
    assert _tree_digest(path) == before
    assert _widen(path, "--run", "v3_seed") == 0
    assert "Dry run widened=1" in capsys.readouterr().out
