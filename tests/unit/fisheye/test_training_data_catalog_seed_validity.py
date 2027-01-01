"""The catalogue and the standalone reader on mask runs made from a promptable-model seed.

Review is per component per run, so an approved component of a seeded run
covers rows the model left empty and nobody drew. Training export handles
that (#631); a collaborator's reader never passes through export, so the
catalogue records Palette's own answer and the reader exposes what the store
records. Real seed layout, real ``prepare_refined_subject_run`` and review.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared.subject_mask_seed_validity import refined_run_row_validity
from fisheye.utils import training_data_catalog as catalog
from tests.unit.fisheye import test_native_mask_tail_chain_store as seed_fx
from tests.unit.fisheye.native_mask_head_fixtures import build_native_store

EDIT_RUN, SEED_LABELS, SEED_RUN = seed_fx.EDIT_RUN, seed_fx.SEED_LABELS, seed_fx.SEED_RUN
_draw, _seeded_and_approved = seed_fx._draw, seed_fx._seeded_and_approved
# Fixtures of the seeded chain store, made visible to pytest in this module.
chain_store = seed_fx.chain_store
no_registry = seed_fx.no_registry
_node_scratch_outside_tmp = seed_fx._node_scratch_outside_tmp

READER_PATH = Path(__file__).resolve().parents[3] / "docs" / "examples" / "palette_zarr_reader.py"
EYE = SEED_LABELS.index("eye_left")
SEED_PATH = f"subject_mask_runs/{SEED_RUN}"
EDIT_PATH = f"refined_subject_masks_runs/{EDIT_RUN}"


def _reader():
    spec = importlib.util.spec_from_file_location("palette_zarr_reader", READER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _catalogue(tmp_path, stores, name, *, resolve=True):
    recordings = tmp_path / f"recordings_{name}"
    for index, store in enumerate(stores):
        folder = recordings / f"rec{index}" / "zarr"
        folder.mkdir(parents=True)
        (folder / f"rec{index}_training.zarr").symlink_to(store, target_is_directory=True)
    (tmp_path / "registries").mkdir(exist_ok=True)
    registry = tmp_path / "registries" / "registry.sqlite"
    if not registry.exists():
        conn = sqlite3.connect(registry)
        conn.execute("create table schema_version (version integer)")
        conn.execute("insert into schema_version values (87)")
        conn.commit()
        conn.close()
    out = tmp_path / f"out_{name}"
    meta = catalog.build_catalog(
        out_dir=out, registry=registry, recordings_root=recordings,
        training_roots=(tmp_path / "no_training_sets",), resolve=resolve,
    )
    rows = {(row["recording_dir"], row["run_path"]): row for row in csv.DictReader((out / "runs.csv").open())}
    return meta, rows


def _rows(store):
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    return int(root[EDIT_PATH]["masks_roi"].shape[0])


def test_catalogue_records_which_rows_of_a_seeded_run_are_labels(tmp_path, chain_store):
    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    plain = build_native_store(tmp_path / "plain.zarr")
    n = _rows(chain_store)

    meta, rows = _catalogue(tmp_path, [chain_store, plain], "seeded")
    assert meta["schema"] == "palette.training_data_catalog.v5"
    assert meta["resolvers"]["mask_seed_validity"].endswith("training_row_validity")
    seed, edit = rows[("rec0", SEED_PATH)], rows[("rec0", EDIT_PATH)]
    full = {name: n for name in SEED_LABELS}
    for row in (seed, edit):
        assert row["mask_seed_validity_status"] == "from_a_seed"
        assert json.loads(row["mask_seed_label_rows"]) == {**full, "eye_left": n - 1}
    # Every component is approved, including the row nobody drew: approval alone says nothing about it.
    assert json.loads(edit["component_review_states"]) == {name: "approved" for name in SEED_LABELS}
    # A mask run that never came from a seed is not restricted.
    other = rows[("rec1", "refined_subject_masks_runs/masks")]
    assert other["mask_seed_validity_status"] == "not_from_a_seed" and other["mask_seed_label_rows"] == ""
    assert set(json.loads(other["component_review_states"]).values()) == {"approved"}
    assert meta["counts"]["mask_runs_by_seed_validity"] == {"from_a_seed": 2, "not_from_a_seed": 1}
    # Keypoint and crop runs get no answer.
    assert all(
        row["mask_seed_validity_status"] == "" for (_, path), row in rows.items() if "mask" not in path
    )

    # A person draws and applies the missing eye: the editable run's row becomes a label, the seed's does not.
    _draw(chain_store, 1, "eye_left")
    _, rows = _catalogue(tmp_path, [chain_store], "drawn")
    assert json.loads(rows[("rec0", EDIT_PATH)]["mask_seed_label_rows"]) == full
    assert json.loads(rows[("rec0", SEED_PATH)]["mask_seed_label_rows"]) == {**full, "eye_left": n - 1}


def test_a_seed_derived_run_that_lost_its_validity_is_refused_in_the_catalogue(tmp_path, chain_store):
    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    root = zarr.open_group(str(chain_store), mode="r+", use_consolidated=False)
    del root[EDIT_PATH].attrs["seed_validity"]
    meta, rows = _catalogue(tmp_path, [chain_store], "lost")
    edit = rows[("rec0", EDIT_PATH)]
    assert edit["mask_seed_validity_status"] == "refused"
    assert edit["mask_seed_validity_reason"].startswith("SeedValidityError: ")
    assert edit["mask_seed_label_rows"] == ""
    assert rows[("rec0", SEED_PATH)]["mask_seed_validity_status"] == "from_a_seed"
    assert meta["counts"]["mask_runs_by_seed_validity"] == {"from_a_seed": 1, "refused": 1}

    _, rows = _catalogue(tmp_path, [chain_store], "unresolved", resolve=False)
    edit = rows[("rec0", EDIT_PATH)]
    assert edit["mask_seed_validity_status"] == "" and edit["component_review_states"] != ""


def test_reader_label_valid_follows_palettes_rule(tmp_path, chain_store):
    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    reader = _reader()
    n = _rows(chain_store)

    edit = reader.read_masks(str(chain_store), EDIT_PATH, slice(0, n))
    assert edit["channel_names"] == list(SEED_LABELS)
    assert edit["component_review_states"] == {name: "approved" for name in SEED_LABELS}
    expected = np.ones((n, len(SEED_LABELS)), dtype=bool)
    expected[1, EYE] = False
    assert np.array_equal(edit["label_valid"], expected)
    assert np.array_equal(edit["label_valid"], refined_run_row_validity(str(chain_store), EDIT_RUN))
    assert not edit["masks"][1, EYE].any()  # empty, and not a label: unknown, not absent

    seed = reader.read_masks(str(chain_store), SEED_PATH, np.array([1, 0]))
    assert np.array_equal(seed["label_valid"], expected[[1, 0]]) and "edit_applied" not in seed

    _draw(chain_store, 1, "eye_left")
    edit = reader.read_masks(str(chain_store), EDIT_PATH, slice(0, n))
    assert edit["label_valid"].all() and not edit["seed_valid"][1, EYE] and edit["edit_applied"][1, EYE]
    assert np.array_equal(edit["label_valid"], refined_run_row_validity(str(chain_store), EDIT_RUN))
    # The seed run itself still says the model found nothing there.
    assert not reader.read_masks(str(chain_store), SEED_PATH, slice(0, n))["label_valid"][1, EYE]

    plain = build_native_store(tmp_path / "plain.zarr")
    other = reader.read_masks(str(plain), "refined_subject_masks_runs/masks", slice(0, 2))
    assert other["label_valid"] is None and set(other["component_review_states"].values()) == {"approved"}


@pytest.mark.parametrize("damage", ["record", "edit_applied", "components"])
def test_reader_refuses_a_seeded_run_it_cannot_read_safely(chain_store, damage):
    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    root = zarr.open_group(str(chain_store), mode="r+", use_consolidated=False)
    edit = root[EDIT_PATH]
    if damage == "record":
        del edit.attrs["seed_validity"]
    elif damage == "edit_applied":
        del edit["edit_applied"]
    else:
        record = dict(edit.attrs["seed_validity"])
        record["components"] = list(reversed(record["components"]))
        edit.attrs["seed_validity"] = record
    with pytest.raises(ValueError, match="seed"):
        _reader().read_masks(str(chain_store), EDIT_PATH, slice(0, 2))


def test_a_never_seeded_run_with_rows_excluded_for_their_crop_pixels_stays_not_from_a_seed(tmp_path):
    """Review of PR #714 (S4a): the exclusion is not seed validity.

    Row validity returns an array for such a run (every row but the excluded
    ones), which the catalogue read as "from a seed" with label row counts.
    The run is not from a seed; the rows that are not labels are said beside
    that, in the reason column.
    """

    from tests.unit.fisheye import _promptable_seed_fixtures as fx
    from tests.unit.fisheye.test_export_subject_mask_seed_validity import _editable
    from tests.unit.fisheye.test_row_validity_excludes_unnamed_crop_rows import _hybrid_seeded
    from tests.unit.fisheye.test_subject_mask_marked_absent import _unseeded_editable
    from tests.unit.fisheye.test_subject_mask_seed_row_naming import ROWS, UNNAMED

    (tmp_path / "hybrid").mkdir()
    store = _hybrid_seeded(tmp_path / "hybrid")   # a v4 seed on a crop run with fallback rows [1, 3]
    _editable(store)                              # refined_seed_001, made from the seed
    _unseeded_editable(store)                     # older_001 and refined_older: never seeded
    meta, rows = _catalogue(tmp_path, [store], "excluded")
    # This change adds no column and no status value, so it does not bump the
    # catalogue schema: the schema is whatever the catalogue module declares
    # (v5 since the ruler cross-check of PR #710).
    from fisheye.utils.training_data_catalog import CATALOG_SCHEMA

    assert meta["schema"] == CATALOG_SCHEMA
    said = (f"rows_excluded_for_unnamed_crop_pixels: {len(UNNAMED)} of {ROWS} rows {UNNAMED} are not labels: "
            f"their crop pixels have no named format (crop run {fx.CROP_RUN}, rule "
            "palette.crop_rows_unnamed_in_a_run_named_by_row.v1; sampled_images_full_fallback: 2)")
    for path in ("subject_mask_runs/older_001", "refined_subject_masks_runs/refined_older"):
        row = rows[("rec0", path)]
        assert row["mask_seed_validity_status"] == "not_from_a_seed", path
        assert row["mask_seed_label_rows"] == "", path
        assert row["mask_seed_validity_reason"] == said, path
    # A seeded run on the same crop run is from a seed; its label rows already leave those rows out.
    for path in ("subject_mask_runs/seed_001", "refined_subject_masks_runs/refined_seed_001"):
        row = rows[("rec0", path)]
        assert row["mask_seed_validity_status"] == "from_a_seed", path
        assert max(json.loads(row["mask_seed_label_rows"]).values()) <= ROWS - len(UNNAMED), path
        assert row["mask_seed_validity_reason"] == said, path
    assert meta["counts"]["mask_runs_by_seed_validity"] == {"from_a_seed": 2, "not_from_a_seed": 2}
