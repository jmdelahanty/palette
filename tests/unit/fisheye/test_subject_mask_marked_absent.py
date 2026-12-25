"""The explicit "this part is absent" mark on an editable subject-mask run.

Design: docs/design/2026-12-24-mask-absent-mark/README.md. ``edit_applied``
means "the mask differs from the seed", so an applied empty mask on an empty
seed row leaves ``seed_valid | edit_applied`` false. ``marked_absent`` is the
third term. The seed, the editable run, the Apply writers, the approvals,
the assembly and the export all run through the real Palette functions.

In the fixture store the seed left ``eye_left`` empty on row 2 and
``swim_bladder`` empty on row 3 (``seed_valid`` false there).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import zarr

from fisheye.shared import subject_mask_seed_validity as sv
from fisheye.shared.training_selection_digest import training_selection_digest
from fisheye.tune import refined_subject_mask_review as review
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye.test_export_subject_mask_seed_validity import (
    LABELS,
    _approve_all,
    _editable,
    _export,
    _export_valid,
    _seed_valid,
    _seeded_store,
)

RUN = "refined_seed_001"
EYE_L, EYE_R, BLADDER = 1, 2, 3
AUTHORITY = review.DERIVED_UPDATE_POLICY_AUTHORITY_ONLY
REFRESH = review.DERIVED_UPDATE_POLICY_REFRESH


def _open(store, mode="r"):
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)


def _run(store, mode="r"):
    return _open(store, mode)[f"refined_subject_masks_runs/{RUN}"]


def _apply(store, component, rows, *, masks=None, marked_absent="omit", policy=AUTHORITY, components=None):
    """Apply ``rows`` of ``component`` through ``_apply_refined_subject_roi_rows``.

    ``masks`` maps a row to the component's new mask; other rows, and other
    components, keep the pixels they have.
    """

    root = _open(store, "r+")
    source, refined = review.prepare_refined_subject_run(root, subject_run="seed_001", refined_run=RUN)
    column = LABELS.index(component)
    batch = np.stack([np.asarray(refined.group["masks_roi"][int(row)], dtype=np.uint8) for row in rows], axis=0)
    for offset, row in enumerate(rows):
        if masks is not None and row in masks:
            batch[offset, column] = np.asarray(masks[row], dtype=np.uint8)
    kwargs = {} if isinstance(marked_absent, str) else {"marked_absent": marked_absent}
    return review._apply_refined_subject_roi_rows(
        source=source, refined=refined, roi_indices=list(rows), edited_masks_batch=batch,
        component_names=components or (component,), update_mode="browser_session_apply",
        update_method="pytest_apply", derived_update_policy=policy, **kwargs,
    )


def _state(store) -> dict:
    group = _run(store)
    return {
        "masks": np.asarray(group["masks_roi"][:]).tobytes(),
        "edit_applied": np.asarray(group["edit_applied"][:]).tobytes(),
        "marked": np.asarray(group[sv.MARKED_ABSENT_ARRAY][:]).tobytes() if sv.MARKED_ABSENT_ARRAY in group else None,
        "contract": json.dumps(group.attrs.get(sv.MARKED_ABSENT_CONTRACT_ATTR), sort_keys=True),
        "updated_at_utc": group.attrs.get("updated_at_utc"),
    }


def _validity(store) -> np.ndarray:
    return sv.refined_run_row_validity(store, RUN)


@pytest.fixture
def store(tmp_path):
    path = _seeded_store(tmp_path)
    _editable(path)
    seed_valid = _seed_valid(path)
    assert not seed_valid[2, EYE_L] and not seed_valid[3, BLADDER] and seed_valid[0, EYE_L]
    return path


DISK = fx.disk(fx.EYE_LOWER_XY, 3).astype(np.uint8)
EMPTY = np.zeros_like(DISK)


# --- the array: made by the first true mark, never by anything else ----------------


def test_the_names_are_the_contracts():
    assert sv.MARKED_ABSENT_ARRAY == "marked_absent"
    assert sv.MARKED_ABSENT_COMPONENTS == (
        "eye_left", "eye_right", "swim_bladder", "eyes_both", "swim_bladder_rostral", "swim_bladder_caudal")
    assert sv.MARKED_ABSENT_CONTRACT_ATTR == "marked_absent_contract"
    assert sv.MARKED_ABSENT_SCHEMA == "palette.refined_subject_mask_marked_absent.v1"
    # The recorded rule of every existing seeded store is not renamed.
    assert sv.EXPORT_RULE == "supervised_where_seed_valid_or_edit_applied"


@pytest.mark.parametrize("policy", [AUTHORITY, REFRESH])
def test_the_array_is_created_only_by_the_first_true_mark(store, policy):
    _apply(store, "eye_left", [0, 2], policy=policy)  # no flags
    _apply(store, "eye_left", [0, 2], marked_absent=[False, False], policy=policy)
    assert sv.MARKED_ABSENT_ARRAY not in _run(store)
    assert sv.MARKED_ABSENT_CONTRACT_ATTR not in _run(store).attrs

    _apply(store, "eye_left", [0, 2], marked_absent=[False, True], policy=policy)
    group = _run(store)
    marked, edits = group[sv.MARKED_ABSENT_ARRAY], group["edit_applied"]
    assert marked.dtype == np.dtype(bool) and marked.shape == edits.shape == (5, len(LABELS))
    assert marked.chunks == edits.chunks and bool(marked.fill_value) is False
    expected = np.zeros((5, len(LABELS)), dtype=bool)
    expected[2, EYE_L] = True
    assert np.array_equal(np.asarray(marked[:]), expected)
    assert not np.asarray(edits[:])[2, EYE_L]  # an empty mask on an empty seed is still "not edited"
    contract = group.attrs[sv.MARKED_ABSENT_CONTRACT_ATTR]
    assert contract["schema"] == sv.MARKED_ABSENT_SCHEMA and contract["array"] == "marked_absent"
    assert contract["components"] == LABELS and contract["rule"] == sv.MARKED_ABSENT_RULE
    # A subject_v1_lr run records its own markable parts, as before the new schema's names were added.
    assert contract["markable_components"] == ["eye_left", "eye_right", "swim_bladder"]
    # The seed validity record of the run is untouched.
    assert group.attrs["seed_validity"]["export_rule"] == "supervised_where_seed_valid_or_edit_applied"


@pytest.mark.parametrize("policy", [AUTHORITY, REFRESH])
def test_a_mark_makes_an_empty_seed_row_valid(store, policy):
    assert not _validity(store)[2, EYE_L]
    _apply(store, "eye_left", [2], marked_absent=[True], policy=policy)
    valid = _validity(store)
    assert valid[2, EYE_L]
    expected = _seed_valid(store).copy()
    expected[2, EYE_L] = True
    assert np.array_equal(valid, expected)  # and nothing else changed


@pytest.mark.parametrize("policy", [AUTHORITY, REFRESH])
def test_a_writer_given_no_flags_clears_the_rows_it_rewrites_and_never_creates(store, policy):
    _apply(store, "eye_left", [2], marked_absent=[True])
    _apply(store, "swim_bladder", [3], marked_absent=[True])
    # Another row and another component are rewritten: the marks stay.
    _apply(store, "eye_left", [0], policy=policy)
    _apply(store, "eye_right", [2], policy=policy)
    assert sv.marked_absent_cells(_run(store), None, "eye_left", [2]) == [True]
    # The marked row is rewritten (restored to its seed) with no flag: the mark goes, the row is invalid again.
    _apply(store, "eye_left", [2], policy=policy)
    assert sv.marked_absent_cells(_run(store), None, "eye_left", [2]) == [False]
    assert sv.marked_absent_cells(_run(store), None, "swim_bladder", [3]) == [True]
    assert not _validity(store)[2, EYE_L] and _validity(store)[3, BLADDER]


@pytest.mark.parametrize("policy", [AUTHORITY, REFRESH])
def test_drawing_over_a_marked_row_clears_the_mark_and_makes_it_valid_by_the_edit(store, policy):
    _apply(store, "eye_left", [2], marked_absent=[True])
    _apply(store, "eye_left", [2], masks={2: DISK}, policy=policy)
    terms = sv.refined_run_row_validity_terms(_run(store), None, ["eye_left"])
    assert not terms.marked_absent[2, 0] and terms.edit_applied[2, 0] and terms.valid[2, 0]
    assert np.asarray(_run(store)["masks_roi"][2, EYE_L]).any()


@pytest.mark.parametrize("policy", [AUTHORITY, REFRESH])
def test_a_mark_holds_the_row_like_a_drawing_and_releases_it_when_cleared(store, policy):
    """``manual_override`` is what keeps the source auto-sync from overwriting a row."""

    def held(row):
        return bool(np.asarray(_run(store)["components/eye_left/manual_override"][row]))

    _apply(store, "eye_left", [0, 2], policy=policy)  # creates the component state; pixels equal the seed
    assert not held(0) and not held(2)
    _apply(store, "eye_left", [0, 2], marked_absent=[False, True], policy=policy)
    assert held(2) and not held(0)
    assert not np.asarray(_run(store)["edit_applied"][2, EYE_L])  # still "equals the seed"
    _apply(store, "eye_left", [2], policy=policy)  # the mark is cleared, the row equals its seed again
    assert not held(2)


def test_the_single_row_writeback_clears_the_mark_of_the_row_it_draws(store):
    _apply(store, "swim_bladder", [3], marked_absent=[True])
    summary = review.write_refined_subject_mask_edit(
        store, refined_run=RUN, component_name="swim_bladder", roi_index=3,
        mask=fx.disk(fx.BLADDER_XY, 4).astype(np.uint8),
    )
    assert summary["status"] == "updated"
    terms = sv.refined_run_row_validity_terms(store, RUN, ["swim_bladder"])
    assert not terms.marked_absent[3, 0] and terms.edit_applied[3, 0] and terms.valid[3, 0]


def test_the_single_row_writeback_refuses_a_malformed_stored_array_before_it_writes(store):
    """Review of PR #666: this writer wrote the pixel and ``edit_applied`` and then raised."""

    group = _run(store, "r+")
    group.create_array(sv.MARKED_ABSENT_ARRAY, data=np.zeros((5, len(LABELS)), dtype=np.uint8))
    before = _state(store)
    with pytest.raises(sv.MarkedAbsentError, match="bool"):
        review.write_refined_subject_mask_edit(
            store, refined_run=RUN, component_name="eye_left", roi_index=2, mask=DISK,
        )
    assert _state(store) == before


def test_a_metadata_sync_that_rewrites_unchanged_pixels_keeps_the_mark(store):
    _apply(store, "eye_left", [2], marked_absent=[True])
    review.sync_refined_subject_mask_metadata(store, refined_run=RUN, component_name="eye_left", roi_indices=[0, 2])
    assert sv.marked_absent_cells(store, RUN, "eye_left", [0, 2]) == [False, True]
    assert _validity(store)[2, EYE_L]


def test_the_batch_metadata_recompute_keeps_the_marks(store):
    """``refine_subject_masks`` rewrites stored pixels unchanged (review of PR #666, M1)."""

    from fisheye.refinement import refine_subject_masks as refine

    _apply(store, "eye_left", [2], marked_absent=[True])
    before = np.asarray(_run(store)["masks_roi"][:]).copy()
    summary = refine.refine_subject_masks(
        store, refined_run=RUN, components=("eye_left", "swim_bladder"), roi_indices=[0, 2, 3],
        chunk_size=2, scheduler="single-threaded",
    )
    assert summary["status"] == "updated"
    assert sv.marked_absent_cells(store, RUN, "eye_left", [0, 2, 3]) == [False, True, False]
    assert _validity(store)[2, EYE_L]
    assert bool(np.asarray(_run(store)["components/eye_left/manual_override"][2]))
    assert np.array_equal(np.asarray(_run(store)["masks_roi"][:]), before)


def test_a_forced_source_sync_does_not_overwrite_a_marked_row_without_an_override(store):
    """An assembled run carries the mark but not ``manual_override`` (review of PR #666, S1)."""

    _apply(store, "eye_left", [0, 2], marked_absent=[False, True])
    group = _run(store, "r+")
    group["components/eye_left/manual_override"][2] = False  # as on a run that carried only the mark
    result = review.check_refined_subject_source_updates(
        store, refined_run=RUN, component_name="eye_left", roi_indices=[0, 2], force_source_changed=True,
    )
    assert sv.marked_absent_cells(store, RUN, "eye_left", [2]) == [True]
    assert _validity(store)[2, EYE_L]
    assert 2 not in [int(row) for row in result.get("auto_synced_rows", [])]


@pytest.mark.parametrize("policy", [AUTHORITY, REFRESH])
def test_a_malformed_stored_array_is_refused_before_any_pixel_is_written(store, policy):
    """Review of PR #666, S2."""

    group = _run(store, "r+")
    group.create_array(sv.MARKED_ABSENT_ARRAY, data=np.zeros((5, len(LABELS)), dtype=np.uint8))
    before = _state(store)
    with pytest.raises(sv.MarkedAbsentError, match="bool"):
        _apply(store, "eye_left", [2], masks={2: DISK}, policy=policy)
    with pytest.raises(sv.MarkedAbsentError, match="bool"):
        _apply(store, "eye_left", [2], marked_absent=[True], policy=policy)
    assert _state(store) == before


@pytest.mark.parametrize("flags", [["false"], ("yes",), [2], [None], [0.0], [1]])
def test_only_real_booleans_are_flags(store, flags):
    """JSON reaches the writer through the editor (review of PR #666, S3)."""

    before = _state(store)
    with pytest.raises(sv.MarkedAbsentError, match="real booleans"):
        _apply(store, "eye_left", [2], marked_absent=flags)
    assert _state(store) == before
    _apply(store, "eye_left", [2], marked_absent=[np.True_])
    assert sv.marked_absent_cells(store, RUN, "eye_left", [2]) == [True]


# --- refusals: nothing is written ----------------------------------------------------


@pytest.mark.parametrize("policy", [AUTHORITY, REFRESH])
@pytest.mark.parametrize("premarked", [False, True])
def test_a_refused_mark_writes_nothing(store, policy, premarked):
    if premarked:
        _apply(store, "swim_bladder", [3], marked_absent=[True])
    before = _state(store)

    # A true flag on a row whose mask in the batch has pixels (row 0 is seeded; row 2 is drawn in this batch).
    with pytest.raises(sv.MarkedAbsentError, match="not empty"):
        _apply(store, "eye_left", [0], marked_absent=[True], policy=policy)
    with pytest.raises(sv.MarkedAbsentError, match="not empty"):
        _apply(store, "eye_left", [1, 2], masks={1: EMPTY, 2: DISK}, marked_absent=[False, True], policy=policy)
    # The body cannot be marked, even where its mask is empty.
    with pytest.raises(sv.MarkedAbsentError, match="cannot be marked absent"):
        _apply(store, "subject_body", [2], masks={2: EMPTY}, marked_absent=[True], policy=policy)
    # One flag per row.
    with pytest.raises(sv.MarkedAbsentError, match="1 flags for 2 rows"):
        _apply(store, "eye_left", [1, 2], masks={1: EMPTY}, marked_absent=[True], policy=policy)
    with pytest.raises(sv.MarkedAbsentError, match="3 flags for 2 rows"):
        _apply(store, "eye_left", [1, 2], masks={1: EMPTY}, marked_absent=[False, False, False], policy=policy)
    # Flags are for one component per call.
    with pytest.raises(sv.MarkedAbsentError, match="exactly one component"):
        _apply(store, "eye_left", [2], marked_absent=[True], policy=policy,
               components=("eye_left", "eye_right"))
    with pytest.raises(sv.MarkedAbsentError, match="exactly one component"):
        _apply(store, "eye_left", [2], masks={2: DISK}, marked_absent=[False], policy=policy,
               components=("eye_left", "eye_right"))

    assert _state(store) == before
    assert isinstance(sv.MarkedAbsentError("x"), sv.SeedValidityError) and issubclass(sv.MarkedAbsentError, ValueError)


def test_a_false_flag_for_the_body_is_not_a_mark_and_is_accepted(store):
    _apply(store, "subject_body", [2], marked_absent=[False])
    assert sv.MARKED_ABSENT_ARRAY not in _run(store)


def test_both_row_writers_refuse_before_their_first_pixel_write(store):
    """The writers called directly (as ``refine_subject_masks`` calls one) check before writing."""

    root = _open(store, "r+")
    source, refined = review.prepare_refined_subject_run(root, subject_run="seed_001", refined_run=RUN)
    batch = np.asarray(refined.group["masks_roi"][2:3], dtype=np.uint8)
    batch[0, EYE_L] = DISK
    before = _state(store)
    with pytest.raises(sv.MarkedAbsentError, match="not empty"):
        review._write_refined_subject_component_authority_rows(
            component_sources={name: source for name in refined.component_names}, refined=refined,
            component_name="eye_left", roi_indices=(2,), edited_masks_batch=batch,
            row_update_reason="pytest", marked_absent=[True],
        )
    updates = review._compute_refined_subject_component_apply_rows(
        source=source, refined=refined, component_name="eye_left", roi_indices=(2,), edited_masks_batch=batch,
    )
    with pytest.raises(sv.MarkedAbsentError, match="not empty"):
        review._write_refined_subject_component_apply_rows(
            refined=refined, component_name="eye_left", roi_indices=(2,), edited_masks_batch=batch,
            component_updates=updates, row_update_reason="pytest", marked_absent=[True],
        )
    assert _state(store) == before

    # And both set the mark when it is allowed.
    batch[0, EYE_L] = 0
    review._write_refined_subject_component_authority_rows(
        component_sources={name: source for name in refined.component_names}, refined=refined,
        component_name="eye_left", roi_indices=(2,), edited_masks_batch=batch,
        row_update_reason="pytest", marked_absent=[True],
    )
    assert sv.marked_absent_cells(refined.group, None, "eye_left", [2]) == [True]
    batch3 = np.asarray(refined.group["masks_roi"][3:4], dtype=np.uint8)
    updates = review._compute_refined_subject_component_apply_rows(
        source=source, refined=refined, component_name="swim_bladder", roi_indices=(3,),
        edited_masks_batch=batch3,
    )
    review._write_refined_subject_component_apply_rows(
        refined=refined, component_name="swim_bladder", roi_indices=(3,), edited_masks_batch=batch3,
        component_updates=updates, row_update_reason="pytest", marked_absent=[True],
    )
    assert sv.marked_absent_cells(refined.group, None, "swim_bladder", [3]) == [True]


def test_the_write_helper_itself(store):
    group = _run(store, "r+")
    masks = np.zeros((2, 64, 64), dtype=np.uint8)
    assert sv.write_marked_absent(group, component_name="eye_left", rows=[1, 2]) is False
    assert sv.write_marked_absent(group, component_name="eye_left", rows=[1, 2], masks=masks,
                                  flags=[False, False]) is False
    assert sv.MARKED_ABSENT_ARRAY not in group
    for bad, message in (
        (dict(component_name="subject_body", rows=[1, 2], masks=masks, flags=[True, False]), "cannot be marked"),
        (dict(component_name="eye_left", rows=[1, 2], masks=masks, flags=[True]), "1 flags for 2 rows"),
        (dict(component_name="eye_left", rows=[1, 2], masks=masks + 1, flags=[False, True]), "not empty"),
        (dict(component_name="eye_left", rows=[1, 2], flags=[False, True]), "need the masks"),
        (dict(component_name="eye_left", rows=[1, 2], masks=masks, flags="ab"), "one bool per row"),
        (dict(component_name="eyes_union", rows=[1, 2], masks=masks, flags=[False, False]), "no component"),
        (dict(component_name="eye_left", rows=[1, 99], masks=masks, flags=[False, True]), "rows outside"),
    ):
        with pytest.raises(sv.MarkedAbsentError, match=message):
            sv.write_marked_absent(group, **bad)
    assert sv.MARKED_ABSENT_ARRAY not in _run(store) or not np.asarray(_run(store)["marked_absent"][:]).any()
    assert sv.write_marked_absent(group, component_name="eye_left", rows=[1, 2], masks=masks,
                                  flags=[False, True]) is True
    assert sv.write_marked_absent(group, component_name="eye_left", rows=[1, 2], masks=masks,
                                  flags=[False, True]) is False  # nothing to change
    assert sv.write_marked_absent(group, component_name="eye_left", rows=[2]) is True  # cleared
    assert sv.MARKED_ABSENT_ARRAY in group and not np.asarray(group["marked_absent"][:]).any()


# --- readers ---------------------------------------------------------------------------


def test_cells_and_terms_with_and_without_the_array(store):
    group = _run(store)
    root = _open(store)
    seed_valid = _seed_valid(store)
    for args in ((group, None), (root, RUN), (store, RUN), (str(store), RUN)):
        assert sv.marked_absent_cells(*args, "eye_left", [0, 2, 4]) == [False, False, False]
        assert sv.marked_absent_cells(*args, "eye_left") == [False] * 5
        terms = sv.refined_run_row_validity_terms(*args, ["eye_left"])
        assert terms.seed_valid.shape == terms.edit_applied.shape == terms.marked_absent.shape == (5, 1)
        assert terms.valid.dtype == np.dtype(bool) and not terms.marked_absent.any()
        assert np.array_equal(terms.seed_valid[:, 0], seed_valid[:, EYE_L])
        assert np.array_equal(terms.valid, sv.refined_run_row_validity(*args, ["eye_left"]))
    with pytest.raises(sv.MarkedAbsentError, match="no component"):
        sv.marked_absent_cells(group, None, "eyes_union", [0])
    with pytest.raises(sv.MarkedAbsentError, match="rows outside"):
        sv.marked_absent_cells(group, None, "eye_left", [5])

    _apply(store, "eye_left", [2], marked_absent=[True])
    _apply(store, "swim_bladder", [2], masks={2: fx.disk(fx.BLADDER_XY, 4).astype(np.uint8)})
    group = _run(store)
    cells = sv.marked_absent_cells(group, None, "eye_left", [2, 0, 2])
    assert cells == [True, False, True] and all(type(cell) is bool for cell in cells)
    assert sv.marked_absent_cells(store, RUN, "eye_right", [2]) == [False]
    terms = sv.refined_run_row_validity_terms(group, None, ["swim_bladder", "eye_left"])
    assert terms.marked_absent[:, 1].tolist() == [False, False, True, False, False]
    assert not terms.marked_absent[:, 0].any() and terms.edit_applied[2, 0] and not terms.edit_applied[2, 1]
    assert np.array_equal(terms.valid, terms.seed_valid | terms.edit_applied | terms.marked_absent)
    whole = sv.refined_run_row_validity_terms(group, None)
    assert whole.valid.shape == (5, len(LABELS))
    assert np.array_equal(whole.valid, sv.refined_run_row_validity(group))
    assert np.array_equal(
        whole.valid,
        sv.training_row_validity(group, stage_group="refined_subject_masks_runs", mask_labels=LABELS,
                                 rows=5, label="run"),
    )


def _unseeded_editable(store) -> None:
    """An editable run of a subject run that is not a seed: it carries no seed validity."""

    from tests.unit.fisheye.test_assemble_refined_subject_masks_seed_validity import _NOT_SEED_ATTRS

    root = _open(store, "r+")
    seed = root["subject_mask_runs/seed_001"]
    older = root["subject_mask_runs"].create_group("older_001")
    for name in ("masks_roi", "mask_probs_roi", "available_channels", "detection_source",
                 "frame_indices", "frame_counts", "detection_indices", "source_crop_row_ids"):
        if name in seed:
            older.create_array(name, data=np.asarray(seed[name][:]))
    older.attrs.update({k: v for k, v in seed.attrs.items() if k not in _NOT_SEED_ATTRS
                        and not k.startswith("palette_run")})
    older.attrs["method"] = "older_subject_masks_v0"
    review.prepare_refined_subject_run(root, subject_run="older_001", refined_run="refined_older")


def test_a_run_without_seed_validity_is_unrestricted_with_or_without_marks(store, tmp_path):
    _unseeded_editable(store)
    assert sv.refined_run_row_validity(store, "refined_older") is None
    assert sv.refined_run_row_validity_terms(store, "refined_older", ["eye_left"]) is None
    root = _open(store, "r+")
    source, refined = review.prepare_refined_subject_run(root, subject_run="older_001", refined_run="refined_older")
    batch = np.asarray(refined.group["masks_roi"][2:3], dtype=np.uint8)
    assert not batch[0, EYE_L].any()
    review._apply_refined_subject_roi_rows(
        source=source, refined=refined, roi_indices=[2], edited_masks_batch=batch,
        component_names=("eye_left",), marked_absent=[True],
    )
    assert sv.marked_absent_cells(store, "refined_older", "eye_left", [2]) == [True]
    assert sv.refined_run_row_validity(store, "refined_older") is None
    assert sv.refined_run_row_validity_terms(store, "refined_older") is None
    _approve_all(store, "refined_older")
    valid = _export_valid(store, tmp_path / "out.zarr", run="refined_older")
    assert valid.all()  # exactly what it exports without the mark
    assert "seed_validity" not in _open(tmp_path / "out.zarr").attrs["training_export"]

    # The non-empty refusal still applies to it.
    _open(store, "r+")["refined_subject_masks_runs/refined_older/masks_roi"][2, EYE_L] = DISK
    with pytest.raises(ValueError, match="marked absent on rows whose mask is not empty"):
        _export(store, tmp_path / "bad.zarr", source_stage_group="refined_subject_masks_runs",
                subject_run="refined_older", subject_label_schema="subject_v1_lr")


def test_a_stored_mark_on_the_body_is_refused_by_every_reader(store):
    _apply(store, "eye_left", [2], marked_absent=[True])
    _run(store, "r+")["marked_absent"][4, 0] = True  # nothing in Palette writes this
    with pytest.raises(sv.MarkedAbsentError, match="only"):
        sv.refined_run_row_validity(store, RUN)
    with pytest.raises(sv.MarkedAbsentError, match="only"):
        sv.marked_absent_cells(store, RUN, "eye_left", [2])


# --- export ----------------------------------------------------------------------------


def test_a_marked_row_is_exported_supervised_and_empty(store, tmp_path):
    _apply(store, "eye_left", [2], marked_absent=[True])
    _apply(store, "swim_bladder", [3], marked_absent=[True])
    _approve_all(store)
    target_valid = _export_valid(store, tmp_path / "out.zarr")
    expected = _seed_valid(store).copy()
    expected[2, EYE_L] = expected[3, BLADDER] = True
    assert np.array_equal(target_valid, expected)
    out = _open(tmp_path / "out.zarr")
    masks = np.asarray(out["subject_mask_runs/export_run/masks_roi"][:])
    assert not masks[2, EYE_L].any() and not masks[3, BLADDER].any()
    codes = np.asarray(out["source_index/supervision_mode_codes"][:])
    assert codes[2, EYE_L] != 0 and codes[3, BLADDER] != 0
    (record,) = out.attrs["training_export"]["seed_validity"]
    assert record["rule"] == sv.MARKED_ABSENT_RULE
    assert record["marked_absent_rows_by_channel"] == {
        "subject_body": 0, "eye_left": 1, "eye_right": 0, "swim_bladder": 1}
    assert record["unsupervised_rows_by_channel"] == {
        label: int((~expected[:, index]).sum()) for index, label in enumerate(LABELS)}


def test_a_run_without_a_true_mark_exports_and_records_exactly_as_before(store, tmp_path):
    _approve_all(store)
    _export_valid(store, tmp_path / "plain.zarr")
    plain = _open(tmp_path / "plain.zarr")
    # A mark set and withdrawn leaves the array, all false.
    _apply(store, "eye_left", [2], marked_absent=[True])
    _apply(store, "eye_left", [2], marked_absent=[False])
    assert sv.MARKED_ABSENT_ARRAY in _run(store)
    _approve_all(store)
    target_valid = _export_valid(store, tmp_path / "cleared.zarr")
    cleared = _open(tmp_path / "cleared.zarr")
    assert np.array_equal(target_valid, _seed_valid(store))
    assert cleared.attrs["training_export"]["seed_validity"] == plain.attrs["training_export"]["seed_validity"]
    assert plain.attrs["training_export"]["seed_validity"][0]["rule"] == "supervised_where_seed_valid_or_edit_applied"
    for name in ("subject_mask_runs/export_run/masks_roi", "subject_mask_runs/export_run/target_valid_channels",
                 "source_index/supervision_mode_codes", "source_index/label_origin_codes"):
        assert np.array_equal(np.asarray(plain[name][:]), np.asarray(cleared[name][:]))


def test_a_marked_cell_with_pixels_refuses_the_export(store, tmp_path):
    _apply(store, "eye_left", [2], marked_absent=[True])
    _approve_all(store)
    _run(store, "r+")["masks_roi"][2, EYE_L] = DISK  # behind the writers' backs
    out = tmp_path / "out.zarr"
    with pytest.raises(ValueError, match=r"'eye_left' is marked absent on rows whose mask is not empty \(\[2\]\)"):
        _export(store, out, source_stage_group="refined_subject_masks_runs", subject_run=RUN,
                subject_label_schema="subject_v1_lr")
    assert not out.exists()  # refused before anything was written


@pytest.mark.parametrize("left, right, union_valid, union_pixels", [
    (None, None, False, False),          # the seed left both eyes empty and nobody said anything
    ("absent", None, False, False),      # one eye absent, the other never reviewed: the union is not known
    ("absent", "drawn", True, True),     # one eye absent, the other drawn: the union is the other eye
    ("absent", "absent", True, False),   # both absent: the union is absent
])
def test_the_eyes_union_is_absent_only_when_both_eyes_are(store, tmp_path, left, right, union_valid, union_pixels):
    """The U-Net preparation trains ``subject_v1_union``; its only projection is the export's."""

    row = 2
    assert not _seed_valid(store)[row, EYE_L] and not _seed_valid(store)[row, EYE_R]
    for component, state in (("eye_left", left), ("eye_right", right)):
        if state == "absent":
            _apply(store, component, [row], marked_absent=[True])
        elif state == "drawn":
            _apply(store, component, [row], masks={row: DISK})
    _approve_all(store)
    target_valid = _export_valid(store, tmp_path / "out.zarr", schema="subject_v1_union")
    union = ["subject_body", "eyes_union", "swim_bladder"].index("eyes_union")
    masks = np.asarray(_open(tmp_path / "out.zarr")["subject_mask_runs/export_run/masks_roi"][:])
    assert bool(target_valid[row, union]) is union_valid
    assert bool(masks[row, union].any()) is union_pixels
    if right == "drawn":
        assert np.array_equal(masks[row, union], DISK)


# --- the selection digest ----------------------------------------------------------------


def _digest(store, rows=(0, 1, 2, 3, 4)) -> dict:
    return training_selection_digest(
        store, dataset_id="rec_seed", runs=[{"refined_run": RUN, "rows": list(rows)}],
        target_label_schema_id="subject_v1_lr",
    )


def test_the_selection_digest_covers_the_marks_and_is_unchanged_without_them(store):
    before = _digest(store)
    names = before["coverage"]["runs"][0]["arrays"]
    assert "marked_absent" not in names and before["file_count"] == 7

    _apply(store, "eye_left", [2], marked_absent=[True])
    marked = _digest(store)
    assert marked["tree_sha256"] != before["tree_sha256"]
    assert marked["coverage"]["runs"][0]["arrays"] == [*names[:-1], "marked_absent", names[-1]]
    assert marked["file_count"] == 8
    # A selection that holds no marked row is digested exactly as before the mark existed.
    assert _digest(store, rows=(0, 1))["tree_sha256"] != marked["tree_sha256"]
    updated_at = _run(store).attrs["updated_at_utc"]

    _apply(store, "swim_bladder", [3], marked_absent=[True])
    both = _digest(store)
    assert both["tree_sha256"] not in (before["tree_sha256"], marked["tree_sha256"])

    # Every mark withdrawn: the array stays, all false, and the digest is the one from before any mark.
    _apply(store, "eye_left", [2], marked_absent=[False])
    _apply(store, "swim_bladder", [3])
    assert sv.MARKED_ABSENT_ARRAY in _run(store) and updated_at
    after = _digest(store)
    assert after["tree_sha256"] == before["tree_sha256"] and after["coverage"] == before["coverage"]
    assert (after["file_count"], after["byte_count"]) == (before["file_count"], before["byte_count"])


def test_a_mark_changed_behind_the_export_changes_the_digest(store):
    _apply(store, "eye_left", [2], marked_absent=[True])
    first = _digest(store)
    _run(store, "r+")["marked_absent"][3, BLADDER] = True
    assert _digest(store)["tree_sha256"] != first["tree_sha256"]
    _run(store, "r+")["marked_absent"][3, BLADDER] = False
    assert _digest(store)["tree_sha256"] == first["tree_sha256"]


# --- assembly ----------------------------------------------------------------------------


def test_assembly_carries_the_marks_and_the_marked_row_stays_valid(store, tmp_path):
    from fisheye.refinement.assemble_refined_subject_masks import assemble_refined_subject_masks
    from tests.unit.fisheye.test_assemble_refined_subject_masks_seed_validity import _older_reviewed_body_run

    _apply(store, "eye_left", [2], marked_absent=[True])
    _apply(store, "swim_bladder", [3], marked_absent=[True])
    _approve_all(store)
    _older_reviewed_body_run(store)
    kwargs = dict(body_refined_run="refined_older", eye_refined_run=RUN, swim_refined_run=RUN,
                  refined_run="assembled_001", promote_source_review=True)
    dry = assemble_refined_subject_masks(store, dry_run=True, **kwargs)
    assert dry["marked_absent_carried"] == {"eye_left": 1, "swim_bladder": 1}
    summary = assemble_refined_subject_masks(store, **kwargs)
    assert summary["marked_absent_carried"] == {"eye_left": 1, "swim_bladder": 1}
    assert summary["seed_validity_carried"]["eye_left"]["carried_rule"] == "seed_valid_or_edit_applied"

    group = _open(store)["refined_subject_masks_runs/assembled_001"]
    marked = np.asarray(group["marked_absent"][:])
    expected_marks = np.zeros((5, len(LABELS)), dtype=bool)
    expected_marks[2, EYE_L] = expected_marks[3, BLADDER] = True
    assert np.array_equal(marked, expected_marks)
    assert group.attrs[sv.MARKED_ABSENT_CONTRACT_ATTR]["schema"] == sv.MARKED_ABSENT_SCHEMA
    # The marks are carried as marks, not folded into the carried seed validity.
    terms = sv.refined_run_row_validity_terms(group, None)
    assert not terms.seed_valid[2, EYE_L] and not terms.seed_valid[3, BLADDER]
    assert terms.valid[2, EYE_L] and terms.valid[3, BLADDER]

    expected = _seed_valid(store).copy()
    expected[:, 0] = True  # the body came from a run that is not a seed
    expected[2, EYE_L] = expected[3, BLADDER] = True
    target_valid = _export_valid(store, tmp_path / "out.zarr", run="assembled_001")
    assert np.array_equal(target_valid, expected)
    masks = np.asarray(_open(tmp_path / "out.zarr")["subject_mask_runs/export_run/masks_roi"][:])
    assert not masks[2, EYE_L].any() and not masks[3, BLADDER].any()


def test_assembly_of_sources_without_marks_writes_no_array(store):
    from fisheye.refinement.assemble_refined_subject_masks import assemble_refined_subject_masks
    from tests.unit.fisheye.test_assemble_refined_subject_masks_seed_validity import _older_reviewed_body_run

    _apply(store, "eye_left", [2], marked_absent=[True])
    _apply(store, "eye_left", [2])  # withdrawn: the source holds the array, all false
    _approve_all(store)
    _older_reviewed_body_run(store)
    summary = assemble_refined_subject_masks(
        store, body_refined_run="refined_older", eye_refined_run=RUN, swim_refined_run=RUN,
        refined_run="assembled_001", promote_source_review=True)
    assert "marked_absent_carried" not in summary
    group = _open(store)["refined_subject_masks_runs/assembled_001"]
    assert sv.MARKED_ABSENT_ARRAY not in group and sv.MARKED_ABSENT_CONTRACT_ATTR not in group.attrs
    assert not sv.refined_run_row_validity(group)[2, EYE_L]


def test_assembly_refuses_a_marked_source_cell_with_pixels(store):
    from fisheye.refinement.assemble_refined_subject_masks import assemble_refined_subject_masks
    from tests.unit.fisheye.test_assemble_refined_subject_masks_seed_validity import _older_reviewed_body_run

    _apply(store, "eye_left", [2], marked_absent=[True])
    _approve_all(store)
    _older_reviewed_body_run(store)
    _run(store, "r+")["masks_roi"][2, EYE_L] = DISK
    with pytest.raises(ValueError, match="cannot assemble: .*not empty"):
        assemble_refined_subject_masks(
            store, body_refined_run="refined_older", eye_refined_run=RUN, swim_refined_run=RUN,
            refined_run="assembled_001", promote_source_review=True)
    assert "assembled_001" not in _open(store)["refined_subject_masks_runs"]


# --- re-seeding: a mark is a person's work ---------------------------------------------------


def test_the_seed_sealing_inventory_counts_a_marked_component_as_touched(store):
    from fisheye.utils.seal_subject_mask_seed_tasks import refined_component_inventory

    before = refined_component_inventory(store)
    assert all(item["status"] == "pending_untouched" and "marked_absent_rows" not in item for item in before)
    _apply(store, "eye_left", [2], marked_absent=[True])
    after = {item["component"]: item for item in refined_component_inventory(store)}
    assert after["eye_left"]["status"] == "pending_with_edits"
    assert after["eye_left"]["edited_rows"] == 0 and after["eye_left"]["marked_absent_rows"] == 1
    assert after["eye_right"]["status"] == "pending_untouched" and after["eye_right"]["marked_absent_rows"] == 0
