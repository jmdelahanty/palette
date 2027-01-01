"""Row validity excludes rows whose crop pixels have no named format.

Design: docs/design/2026-12-24-seed-crop-compression/README.md ("Row validity
excludes rows without named crop pixels"). Validity was ``seed_valid |
edit_applied | marked_absent``, so a mask drawn on an unnamed row after its
part was approved made the row valid for export (review of PR #695, S1).
``training_row_validity`` now ANDs that with "the crop run does not exclude
this row", read from the mask run's crop run only
(``crop_consumer.crop_run_rows_excluded_for_unnamed_pixels``).

The first block pins what the functions returned before the rule, captured on
the unmodified module at e280b7c00: on a crop run that excludes no row the
results are exactly those.
"""

from __future__ import annotations

import numpy as np
import pytest
import zarr

from fisheye.segmentation.subject_mask_seed_validation import (
    SEED_METHOD,
    rows_without_named_crop_pixels,
    seed_rows_without_named_crop_pixels,
)
from fisheye.shared import subject_mask_seed_validity as sv
from fisheye.shared.zarr.crop_consumer import (
    CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE,
    crop_run_rows_excluded_for_unnamed_pixels,
)
from fisheye.tune import refined_subject_mask_review as review
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye.test_assemble_refined_subject_masks_seed_validity import (
    _assemble,
    _older_reviewed_body_run,
)
from tests.unit.fisheye.test_export_subject_mask_seed_validity import (
    LABELS,
    _approve_all,
    _editable,
    _export,
    _export_valid,
    _seeded_store,
)
from tests.unit.fisheye.test_export_subject_mask_training_zarr import (
    _write_refined_subject_source,
    _write_source_subject_zarr,
)
from tests.unit.fisheye.test_subject_mask_marked_absent import _apply, _unseeded_editable
from tests.unit.fisheye.test_subject_mask_seed_row_naming import (  # noqa: F401  (fixtures)
    NAMED,
    ROWS,
    UNNAMED,
    _hybrid_store,
    _seed,
    _sealed,
    chain_store_with_unnamed_rows,
    world,
)

RUN = "refined_seed_001"
BODY, EYE_L, EYE_R, BLADDER = 0, 1, 2, 3
SUFFIX = "crop_rows_with_unnamed_pixels_excluded"
V3 = "promptable_subject_mask_seed_v3"


def _matrix(rows) -> np.ndarray:
    return np.asarray(rows, dtype=bool)


# Captured on the unmodified module (e280b7c00), on the fixture store of
# test_export_subject_mask_seed_validity (a declared pixel contract, no named row).
SEED = _matrix([[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
EDITED = _matrix([[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1], [0, 0, 0, 0], [1, 0, 0, 0]])
ASSEMBLED = _matrix([[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1], [1, 0, 0, 0], [1, 0, 0, 0]])
MARKED = _matrix([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 1], [0, 0, 0, 0], [1, 0, 0, 0]])
TERMS_EDIT = _matrix([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]])
TERMS_MARK = _matrix([[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])


def _open(store, mode="r"):
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)


def _valid(store, stage, run, rows=ROWS):
    group = _open(store)[stage][run]
    return sv.training_row_validity(
        group, stage_group=stage, mask_labels=list(group.attrs["mask_labels"]), rows=rows, label=f"{stage}/{run}")


def _detail(store, stage, run, rows=ROWS):
    group = _open(store)[stage][run]
    return sv.training_row_validity_detail(
        group, stage_group=stage, mask_labels=list(group.attrs["mask_labels"]), rows=rows, label=f"{stage}/{run}")


def _same(result, expected) -> None:
    assert result is not None and result.dtype == np.dtype(bool) and result.shape == expected.shape
    assert result.tobytes() == expected.tobytes()


def _draw(store, row, component="subject_body", center=fx.BODY_XY, revision=0):
    mask = fx.disk(center, 4).astype(np.uint8)
    summary = review.write_refined_subject_mask_edit(
        store, refined_run=RUN, component_name=component, roi_index=row, mask=mask,
        expected_row_revision=revision,
    )
    assert summary["ok"] is True
    return mask


# --- preservation: a crop run that excludes no row changes nothing ------------------


def test_the_rule_names_are_fixed() -> None:
    assert sv.UNNAMED_CROP_ROWS_EXCLUDED_RULE == SUFFIX
    assert sv.SEED_METHOD_NAMED_BY_ROW == SEED_METHOD == "promptable_subject_mask_seed_v4"
    # Captured before the rule: the strings a reader records without excluded rows.
    assert sv.validity_export_rule(None) == "supervised_where_seed_valid_or_edit_applied" == sv.EXPORT_RULE
    assert sv.validity_export_rule(np.ones((1, 1), bool)) == (
        "supervised_where_seed_valid_or_edit_applied_or_marked_absent") == sv.MARKED_ABSENT_RULE


def test_the_existing_fixtures_return_exactly_what_they_returned(tmp_path) -> None:
    store = _seeded_store(tmp_path)
    _editable(store)
    _same(_valid(store, "subject_mask_runs", "seed_001"), SEED)
    _same(_valid(store, "refined_subject_masks_runs", RUN), SEED)
    _same(sv.refined_run_row_validity(store, RUN), SEED)
    _same(sv.refined_run_row_validity(store, RUN, ["swim_bladder", "eye_left"]), SEED[:, [BLADDER, EYE_L]])

    drawn = fx.disk(fx.BLADDER_XY, 4).astype(np.uint8)
    review.write_refined_subject_mask_edit(
        store, refined_run=RUN, component_name="swim_bladder", roi_index=2, mask=drawn, expected_row_revision=0)
    _same(sv.refined_run_row_validity(store, RUN), EDITED)

    _approve_all(store)
    _older_reviewed_body_run(store)
    assert _valid(store, "subject_mask_runs", "older_001") is None
    assert sv.refined_run_row_validity(store, "refined_older") is None
    assert sv.refined_run_row_validity_terms(store, "refined_older") is None
    _assemble(store)
    _same(sv.refined_run_row_validity(store, "assembled_001"), ASSEMBLED)

    _apply(store, "eye_left", [2], marked_absent=[True])
    _same(sv.refined_run_row_validity(store, RUN), MARKED)
    terms = sv.refined_run_row_validity_terms(store, RUN)
    _same(terms.seed_valid, SEED)
    _same(terms.edit_applied, TERMS_EDIT)
    _same(terms.marked_absent, TERMS_MARK)
    _same(terms.valid, MARKED)

    # Nothing is excluded on any of these runs, and their detail says so.
    for stage, run in (("subject_mask_runs", "seed_001"), ("refined_subject_masks_runs", RUN),
                       ("refined_subject_masks_runs", "refined_older"),
                       ("refined_subject_masks_runs", "assembled_001")):
        detail = _detail(store, stage, run)
        assert detail.valid is detail.written  # the written object itself, None included
        exclusion = detail.exclusion
        assert exclusion.resolved and exclusion.crop_run == fx.CROP_RUN and exclusion.not_resolved_reason is None
        assert exclusion.excluded_row_count == 0 and not exclusion.excluded_rows.any()
        assert exclusion.excluded_rows.shape == (ROWS,) and exclusion.record() == {}
        assert detail.export_rule(None) == sv.EXPORT_RULE
        assert detail.export_rule(MARKED) == sv.MARKED_ABSENT_RULE
        assert sv.validity_export_rule(None, exclusion) == sv.EXPORT_RULE
        assert sv.validity_export_rule(None, exclusion, seed_validity=False) == sv.EXPORT_RULE


def test_a_reviewed_run_that_was_never_seeded_is_still_unrestricted(tmp_path) -> None:
    source = tmp_path / "source.zarr"
    _write_source_subject_zarr(source, dataset_id="ds_b", session_uuid="ds_b",
                               include_body=True, include_swim_bladder=True)
    _write_refined_subject_source(source)
    root = _open(source)
    for stage, run in (("subject_mask_runs", "subject_masks_001"),
                       ("refined_subject_masks_runs", "refined_subject_masks_001")):
        group = root[stage][run]
        rows = int(group["masks_roi"].shape[0])
        assert _valid(source, stage, run, rows=rows) is None
        exclusion = _detail(source, stage, run, rows=rows).exclusion
        assert exclusion.resolved and exclusion.excluded_row_count == 0


@pytest.mark.parametrize("contract", ["declared", "none"])
def test_a_crop_run_with_no_named_row_excludes_nothing(tmp_path, contract) -> None:
    """The trap: ANDing with the reader's ``named_rows`` would empty every older store."""

    store = _seeded_store(tmp_path)
    _editable(store)
    _unseeded_editable(store)
    if contract == "none":
        crop = _open(store, "r+")["crop_runs"][fx.CROP_RUN]
        attrs = dict(crop.attrs)
        attrs.pop("roi_pixel_contract")
        crop.attrs.clear()
        crop.attrs.update(attrs)
    crop = _open(store)["crop_runs"][fx.CROP_RUN]
    from fisheye.shared.zarr.crop_consumer import crop_run_row_pixel_sources

    by_row = crop_run_row_pixel_sources(crop, run_id=fx.CROP_RUN)
    if contract == "none":
        # No row is named, so "named rows" would leave nothing to train on.
        assert by_row["named_row_count"] == 0 and by_row["unnamed_row_count"] == ROWS
    assert not crop_run_rows_excluded_for_unnamed_pixels(crop, run_id=fx.CROP_RUN)["excluded_rows"].any()
    _same(_valid(store, "subject_mask_runs", "seed_001"), SEED)
    _same(sv.refined_run_row_validity(store, RUN), SEED)
    assert _valid(store, "subject_mask_runs", "older_001") is None
    assert sv.refined_run_row_validity(store, "refined_older") is None


# --- the S1 case, end to end ----------------------------------------------------------


def test_a_mask_drawn_on_an_unnamed_row_after_approval_is_never_valid(world) -> None:
    store = chain_store_with_unnamed_rows(world)
    root = _open(store)
    # The two sources of "rows without named crop pixels" agree on a v4-seeded store.
    crop = root["crop_runs"][fx.CROP_RUN]
    from_crop = crop_run_rows_excluded_for_unnamed_pixels(crop, run_id=fx.CROP_RUN)
    assert [int(row) for row in np.flatnonzero(from_crop["excluded_rows"])] == UNNAMED
    assert rows_without_named_crop_pixels(root, RUN) == UNNAMED
    assert seed_rows_without_named_crop_pixels(root, "seed_001") == UNNAMED
    exclusion = sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN)
    assert [int(row) for row in np.flatnonzero(exclusion.excluded_rows)] == UNNAMED
    assert exclusion.excluded_rows.shape == (ROWS,) and exclusion.excluded_rows.dtype == np.dtype(bool)

    before = sv.refined_run_row_validity(store, RUN)
    seed_valid = np.asarray(root[f"refined_subject_masks_runs/{RUN}/seed_valid"][:])
    assert not before[UNNAMED].any()
    _same(before, seed_valid)  # the seed already wrote those rows not valid

    _approve_all(store)  # the part is approved, then somebody writes to an unnamed row
    _draw(store, UNNAMED[0])
    assert bool(_open(store)[f"refined_subject_masks_runs/{RUN}/edit_applied"][UNNAMED[0], BODY])
    _apply(store, "eye_left", [UNNAMED[1]], marked_absent=[True])
    assert sv.marked_absent_cells(store, RUN, "eye_left", [UNNAMED[1]]) == [True]

    after = sv.refined_run_row_validity(store, RUN)
    assert not after[UNNAMED].any()
    _same(after, before)  # the named rows did not change either
    _same(sv.refined_run_row_validity(store, RUN, ["subject_body"]), before[:, [BODY]])
    _same(_valid(store, "refined_subject_masks_runs", RUN), before)

    # The terms say what was written: the approval refusal still sees the drawn cells.
    terms = sv.refined_run_row_validity_terms(store, RUN)
    assert bool(terms.valid[UNNAMED[0], BODY]) and bool(terms.edit_applied[UNNAMED[0], BODY])
    assert bool(terms.valid[UNNAMED[1], EYE_L]) and bool(terms.marked_absent[UNNAMED[1], EYE_L])
    _same(terms.seed_valid, seed_valid)
    _same(terms.valid[NAMED], before[NAMED])

    detail = _detail(store, "refined_subject_masks_runs", RUN)
    _same(detail.valid, before)
    _same(detail.written, terms.valid)
    exclusion = detail.exclusion
    assert exclusion.resolved and exclusion.excluded_row_count == len(UNNAMED)
    assert exclusion.excluded_row_reasons == {fx.FALLBACK_ROW_REASON: len(UNNAMED)}
    assert exclusion.record() == {
        "rule": CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE, "crop_run": fx.CROP_RUN,
        "excluded_row_count": len(UNNAMED), "excluded_row_reasons": {fx.FALLBACK_ROW_REASON: len(UNNAMED)},
    }
    marked = sv.marked_absent_matrix(
        _open(store)[f"refined_subject_masks_runs/{RUN}"], stage_group="refined_subject_masks_runs",
        mask_labels=LABELS, rows=ROWS, label=RUN)
    assert detail.export_rule(None) == f"{sv.EXPORT_RULE}+{SUFFIX}"
    assert detail.export_rule(marked) == f"{sv.MARKED_ABSENT_RULE}+{SUFFIX}"
    assert sv.validity_export_rule(None, exclusion, seed_validity=False) == SUFFIX

    # The seed run itself: its unnamed rows were already not valid, and stay so.
    seed_detail = _detail(store, "subject_mask_runs", "seed_001")
    _same(seed_detail.valid, seed_valid)
    assert seed_detail.exclusion.excluded_row_count == len(UNNAMED)


def _hybrid_seeded(tmp_path):
    """A v4 seed on a hybrid crop run with fallback rows ``UNNAMED``, ready for the export."""

    store = _hybrid_store(tmp_path / "rec_training.zarr")
    _seed(store, tmp_path, **_sealed())
    root = _open(store, "r+")
    root.attrs.update({"dataset_id": "rec_seed", "session_uuid": "rec_seed"})
    if "bbox_norm_coords" not in root["crop_runs"][fx.CROP_RUN]:
        root["crop_runs"][fx.CROP_RUN].create_array("bbox_norm_coords", data=np.zeros((ROWS, 4), dtype=np.float32))
    return store


def test_the_export_does_not_supervise_a_drawn_unnamed_row(tmp_path) -> None:
    store = _hybrid_seeded(tmp_path)
    _editable(store)
    _approve_all(store)
    _draw(store, UNNAMED[0])
    _draw(store, NAMED[1], component="swim_bladder", center=fx.BLADDER_XY)  # a named row a person drew
    seed_valid = np.asarray(_open(store)["subject_mask_runs/seed_001/seed_valid"][:])
    assert not seed_valid[NAMED[1], BLADDER]

    target_valid = _export_valid(store, tmp_path / "out.zarr")
    expected = seed_valid.copy()
    expected[NAMED[1], BLADDER] = True
    assert not expected[UNNAMED].any()
    # The export leaves the unnamed rows out altogether (the export owner's change): the rows it
    # holds are the named ones, with the validity that was written on them.
    out = _open(tmp_path / "out.zarr")
    assert np.asarray(out["source_index/source_roi_idx"][:]).tolist() == NAMED
    _same(target_valid, expected[NAMED])
    (record,) = out.attrs["training_export"]["seed_validity"]
    # No exported row is excluded, so the rule of the exported rows carries no suffix; the rows
    # left out are recorded once, in the export's own record.
    assert record["rule"] == sv.EXPORT_RULE
    assert "rows_excluded_for_unnamed_crop_pixels" not in record
    (left_out,) = out.attrs["training_export"]["rows_left_out_for_unnamed_pixels"]
    assert left_out == {
        "source_index": 0, "source_crop_run": fx.CROP_RUN, "rule": CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE,
        "crop_row_count": ROWS, "excluded_row_count": len(UNNAMED),
        "excluded_row_reasons": {fx.FALLBACK_ROW_REASON: len(UNNAMED)}, "excluded_rows": UNNAMED,
        "left_out_row_count": len(UNNAMED), "left_out_rows": UNNAMED,
    }
    assert record["unsupervised_rows_by_channel"]["subject_body"] == int((~expected[NAMED][:, BODY]).sum())


def test_an_export_without_excluded_rows_records_what_it_recorded(tmp_path) -> None:
    store = _seeded_store(tmp_path)
    _editable(store)
    _approve_all(store)
    _same(_export_valid(store, tmp_path / "out.zarr"), SEED)
    (record,) = _open(tmp_path / "out.zarr").attrs["training_export"]["seed_validity"]
    assert set(record) == {"source_index", "source_stage_group", "source_run", "rule",
                           "unsupervised_rows_by_channel"}
    assert record["rule"] == sv.EXPORT_RULE


# --- a run that was never seeded, on a crop run with fallback rows --------------------


def test_an_unseeded_reviewed_run_on_a_crop_run_with_fallback_rows_loses_those_rows(tmp_path) -> None:
    store = _hybrid_seeded(tmp_path)
    _unseeded_editable(store)  # subject_mask_runs/older_001 and refined_older: no seed validity
    older = _open(store)["refined_subject_masks_runs/refined_older"]
    assert "seed_valid" not in older and older.attrs.get("seed_validity") is None
    expected = np.ones((ROWS, len(LABELS)), dtype=bool)
    expected[UNNAMED] = False
    for stage, run in (("subject_mask_runs", "older_001"), ("refined_subject_masks_runs", "refined_older")):
        detail = _detail(store, stage, run)
        assert detail.written is None  # what it returned before the rule
        _same(detail.valid, expected)
        assert detail.export_rule(None) == SUFFIX
    _same(sv.refined_run_row_validity(store, "refined_older"), expected)
    _same(sv.refined_run_row_validity(store, "refined_older", ["eye_right"]), expected[:, [EYE_R]])
    # Terms are what was written: this run carries none.
    assert sv.refined_run_row_validity_terms(store, "refined_older") is None

    _approve_all(store, "refined_older")
    # The export leaves those rows out; the rows it holds are unrestricted, as for any run that
    # was never seeded, so it carries no seed-validity record.
    _same(_export_valid(store, tmp_path / "out.zarr", run="refined_older"), expected[NAMED])
    training_export = _open(tmp_path / "out.zarr").attrs["training_export"]
    assert "seed_validity" not in training_export
    (left_out,) = training_export["rows_left_out_for_unnamed_pixels"]
    assert left_out["excluded_row_count"] == len(UNNAMED) and left_out["left_out_rows"] == UNNAMED


def test_rows_are_matched_through_source_crop_row_ids(tmp_path) -> None:
    store = _hybrid_seeded(tmp_path)
    _unseeded_editable(store)
    root = _open(store, "r+")
    older = root["subject_mask_runs/older_001"]
    assert np.array_equal(np.asarray(older["source_crop_row_ids"][:]), np.arange(ROWS))
    older["source_crop_row_ids"][:] = np.arange(ROWS)[::-1].copy()
    expected = np.ones((ROWS, len(LABELS)), dtype=bool)
    expected[[ROWS - 1 - row for row in UNNAMED]] = False
    _same(_valid(store, "subject_mask_runs", "older_001"), expected)
    # Ids that are not rows of the crop run: matched row for row (same row count).
    older["source_crop_row_ids"][:] = np.full((ROWS,), -1)
    expected = np.ones((ROWS, len(LABELS)), dtype=bool)
    expected[UNNAMED] = False
    _same(_valid(store, "subject_mask_runs", "older_001"), expected)


# --- the crop run cannot be resolved ----------------------------------------------------


def _strip_crop_run(store, stage, run, value=None) -> None:
    group = _open(store, "r+")[stage][run]
    attrs = dict(group.attrs)
    attrs.pop("source_crop_run", None)
    if value is not None:
        attrs["source_crop_run"] = value
    group.attrs.clear()
    group.attrs.update(attrs)


def _make_v3(store) -> None:
    """Give the seed and its editable run the shape of a v3 seed (the method names only)."""

    root = _open(store, "r+")
    root["subject_mask_runs/seed_001"].attrs["method"] = V3
    editable = root[f"refined_subject_masks_runs/{RUN}"]
    record = dict(editable.attrs["seed_validity"])
    assert record["source_method"] == SEED_METHOD
    record["source_method"] = V3
    editable.attrs["seed_validity"] = record
    if editable.attrs.get("source_subject_mask_method") == SEED_METHOD:
        editable.attrs["source_subject_mask_method"] = V3
    # The component provenance names the seed method too (and is read for assembled runs).
    renamed = 0
    for run in (root["subject_mask_runs/seed_001"], editable):
        for name in LABELS:
            provenance = run["components"][name]["provenance"]
            payload = dict(provenance.attrs)
            for record in (payload, payload.get("upstream_component_provenance") or {}):
                if record.get("source_method") == SEED_METHOD:
                    record["source_method"] = V3
                    renamed += 1
            provenance.attrs.update(payload)
    assert renamed


@pytest.mark.parametrize("value, why", [(None, "no source_crop_run attribute"),
                                        ("crop_gone", "crop_runs/crop_gone is absent")])
def test_a_v4_seed_and_its_editable_run_refuse_when_the_crop_run_cannot_be_resolved(tmp_path, value, why) -> None:
    store = _seeded_store(tmp_path)
    _editable(store)
    for stage, run in (("subject_mask_runs", "seed_001"), ("refined_subject_masks_runs", RUN)):
        assert _open(store)[stage][run].attrs["source_crop_run"] == fx.CROP_RUN
        _strip_crop_run(store, stage, run, value)
        with pytest.raises(sv.SeedValidityError, match=why):
            _valid(store, stage, run)
    with pytest.raises(sv.SeedValidityError, match="crop run cannot be resolved"):
        sv.refined_run_row_validity(store, RUN)
    with pytest.raises(sv.SeedValidityError, match=why):
        sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN)
    # The terms read no crop run: what was written is still readable.
    _same(sv.refined_run_row_validity_terms(store, RUN).valid, SEED)


def test_a_v4_run_group_that_is_not_under_its_store_root_refuses(tmp_path) -> None:
    store = _seeded_store(tmp_path)
    _editable(store)
    # The run's own directory opened as a store: the root cannot be found from the group.
    alone = zarr.open_group(str(store / "refined_subject_masks_runs" / RUN), mode="r", use_consolidated=False)
    assert alone.path == ""
    with pytest.raises(sv.SeedValidityError, match="store root cannot be found"):
        sv.refined_run_row_validity(alone, None)

    class Fake:  # a group that is no Zarr group at all
        def __init__(self, group):
            self.attrs, self._group = dict(group.attrs), group

        def __contains__(self, name):
            return name in self._group

        def __getitem__(self, name):
            return self._group[name]

        def get(self, name, default=None):
            return self._group.get(name, default)

    with pytest.raises(sv.SeedValidityError, match="not a group of a Zarr store"):
        sv.training_row_validity(
            Fake(alone), stage_group="refined_subject_masks_runs", mask_labels=LABELS, rows=ROWS, label="fake")


@pytest.mark.parametrize("value", [None, "crop_gone"])
def test_other_runs_keep_their_result_when_the_crop_run_cannot_be_resolved(tmp_path, value) -> None:
    store = _seeded_store(tmp_path)
    _editable(store)
    _unseeded_editable(store)
    _make_v3(store)
    for stage, run in (("subject_mask_runs", "seed_001"), ("refined_subject_masks_runs", RUN),
                       ("subject_mask_runs", "older_001"), ("refined_subject_masks_runs", "refined_older")):
        _strip_crop_run(store, stage, run, value)
    _same(_valid(store, "subject_mask_runs", "seed_001"), SEED)
    _same(sv.refined_run_row_validity(store, RUN), SEED)
    assert _valid(store, "subject_mask_runs", "older_001") is None
    assert sv.refined_run_row_validity(store, "refined_older") is None
    exclusion = sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, RUN)
    assert not exclusion.resolved and exclusion.excluded_row_count == 0 and not exclusion.excluded_rows.any()
    assert exclusion.not_resolved_reason and exclusion.record() == {}
    assert sv.validity_export_rule(None, exclusion) == sv.EXPORT_RULE


def test_an_unseeded_run_opened_on_its_own_keeps_its_result(tmp_path) -> None:
    store = _hybrid_seeded(tmp_path)
    _unseeded_editable(store)
    alone = zarr.open_group(str(store / "refined_subject_masks_runs" / "refined_older"), mode="r",
                            use_consolidated=False)
    assert sv.refined_run_row_validity(alone, None) is None  # not resolved, not from a v4 seed
    assert sv.refined_run_row_validity(store, "refined_older") is not None  # resolved: rows excluded


def test_a_v3_shaped_seed_on_a_crop_run_with_fallback_rows_still_loses_them(tmp_path) -> None:
    """The refusal depends on the method; the exclusion never does."""

    store = _hybrid_seeded(tmp_path)
    _editable(store)
    _make_v3(store)
    _draw(store, UNNAMED[0])
    assert not sv.refined_run_row_validity(store, RUN)[UNNAMED].any()
    assert bool(sv.refined_run_row_validity_terms(store, RUN).valid[UNNAMED[0], BODY])


def test_a_hybrid_crop_run_the_reader_refuses_stops_every_mask_run_on_it(tmp_path) -> None:
    """The reader's refusal of an acquisition-hybrid crop run (maintainer decision 2026-12-31).

    Such a crop run can hold rows cut from the full frame, and while the
    reader refuses it they cannot be told from the others. A run from a v4
    seed is refused with its own message, as when its crop run cannot be
    resolved; any other mask run on it is refused too. (Between 2026-12-25
    and the decision a run that is not from a v4 seed kept its result, "not
    judged"; that now holds only for crop runs that cannot be named by row,
    see test_export_leaves_out_rows_without_named_pixels.py.)
    """

    store = _hybrid_seeded(tmp_path)
    _editable(store)
    _unseeded_editable(store)
    crop = _open(store, "r+")["crop_runs"][fx.CROP_RUN]
    del crop["pixel_source_codes"]
    crop.create_array("pixel_source_codes", data=np.zeros((ROWS - 1,), dtype=np.uint8))
    with pytest.raises(ValueError, match="per-row arrays differ in length") as from_helper:
        crop_run_rows_excluded_for_unnamed_pixels(_open(store)["crop_runs"][fx.CROP_RUN], run_id=fx.CROP_RUN)
    # The v4 editable run: refused, naming the run and carrying the reader's text.
    with pytest.raises(sv.SeedValidityError, match="per-row arrays differ in length") as raised:
        sv.refined_run_row_validity(store, RUN)
    assert RUN in str(raised.value) and str(from_helper.value) in str(raised.value)
    assert "cannot be judged" in str(raised.value) and raised.value.__cause__ is not None
    assert type(raised.value.__cause__) is type(from_helper.value)
    assert "comes from a promptable_subject_mask_seed_v4 mask seed" in str(raised.value)
    # A run that is not from a v4 seed, on the same hybrid crop run: refused as well.
    for refuse in (
        lambda: sv.refined_run_row_validity(store, "refined_older"),
        lambda: sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, "refined_older"),
    ):
        with pytest.raises(sv.SeedValidityError, match="cannot be judged") as raised:
            refuse()
        message = str(raised.value)
        assert message.startswith(
            f"refined_subject_masks_runs/refined_older: the pixel naming of its crop run crop_runs/{fx.CROP_RUN} "
            f"cannot be judged ({from_helper.value}). ")
        assert "can hold rows cut from the full frame" in message and "must be repaired" in message
        assert "promptable_subject_mask_seed_v4" not in message
        assert type(raised.value.__cause__) is type(from_helper.value)


def _outside_the_family():
    """Errors the crop helper can pass on that are not the reader's refusal of the run's declared state."""

    from fisheye.shared.zarr.training_crop_materialization import TrainingCropMaterializationError

    return {
        "materialization error": TrainingCropMaterializationError("crop pixels are not bound to crop geometry"),
        "plain value error": ValueError("a value error that is not a refusal of the run"),
    }


@pytest.mark.parametrize("kind", ["materialization error", "plain value error"])
def test_an_error_outside_the_readers_refusals_is_never_turned_into_not_judged(tmp_path, monkeypatch, kind) -> None:
    """The catch is for ``CropRunDeclaredStateRefusal`` alone, so that it cannot widen unnoticed.

    Raised from inside the helper (by the reader it calls), any other error
    comes out of row validity and of the merged mask export as it is: the
    same type and message, for a run that is not from a v4 seed (never "not
    judged", never exported) and for a run that is (never a
    ``SeedValidityError``, which is for the reader's refusals).
    """

    from fisheye.shared.zarr import crop_consumer
    from fisheye.shared.zarr.crop_consumer import CropRunDeclaredStateRefusal

    error = _outside_the_family()[kind]
    assert not isinstance(error, CropRunDeclaredStateRefusal) and not isinstance(error, sv.SeedValidityError)
    store = _hybrid_seeded(tmp_path)
    _editable(store)            # refined_seed_001: made from a v4 seed
    _unseeded_editable(store)   # refined_older: not from a seed
    _approve_all(store)
    _approve_all(store, "refined_older")
    asked: list[str] = []

    def refusing_reader(crop_group, *, run_id, reads=None):
        asked.append(str(run_id))
        raise error

    monkeypatch.setattr(crop_consumer, "crop_run_row_pixel_sources", refusing_reader)
    for run in ("refined_older", RUN):
        group = _open(store)[f"refined_subject_masks_runs/{run}"]
        kwargs = dict(stage_group="refined_subject_masks_runs", mask_labels=LABELS, rows=ROWS, label=run)
        for call in (
            lambda: sv.refined_run_row_validity(store, run),
            lambda: sv.refined_run_rows_excluded_for_unnamed_crop_pixels(store, run),
            lambda: sv.training_row_validity_detail(group, **kwargs),
            lambda: sv.rows_excluded_for_unnamed_crop_pixels(group, **kwargs),
        ):
            with pytest.raises(type(error)) as raised:
                call()
            # The very error the reader raised: not wrapped, not converted, nothing returned in its place.
            assert raised.value is error, (kind, run)
            assert type(raised.value) is type(error) and str(raised.value) == str(error)
        # The merged mask export fails with it too, and writes no set that says "not judged".
        out = tmp_path / f"out_{run}.zarr"
        with pytest.raises(type(error)) as raised:
            _export(store, out, source_stage_group="refined_subject_masks_runs", subject_run=run,
                    subject_label_schema="subject_v1_lr")
        assert raised.value is error and not isinstance(raised.value, sv.SeedValidityError), (kind, run)
        assert not (out / "zarr.json").exists() or "training_export" not in dict(_open(out).attrs)
    assert asked and set(asked) == {fx.CROP_RUN}  # the error came from inside the helper's one read


def test_the_store_the_caller_opened_is_not_changed_by_the_read(tmp_path) -> None:
    store = _hybrid_seeded(tmp_path)
    _editable(store)
    root = _open(store, "r+")
    group = root[f"refined_subject_masks_runs/{RUN}"]
    assert not sv.refined_run_row_validity(group, None)[UNNAMED].any()
    assert group.store_path.store.read_only is False
    group.attrs["still_writable"] = True  # the caller's handle still writes


# --- the keypoint-from-masks plan records the exclusion -------------------------------


def test_the_native_mask_tail_supervision_leaves_the_rows_out_and_records_it(tmp_path) -> None:
    from fisheye.training import native_mask_tail_review as native

    store = _hybrid_seeded(tmp_path)
    _editable(store)
    _unseeded_editable(store)
    _draw(store, UNNAMED[0])
    root = _open(store)
    expected_record = {
        "rule": CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE, "crop_run": fx.CROP_RUN,
        "excluded_row_count": len(UNNAMED), "excluded_row_reasons": {fx.FALLBACK_ROW_REASON: len(UNNAMED)},
    }

    seeded = root[f"refined_subject_masks_runs/{RUN}"]
    with pytest.raises(ValueError, match="Partially supervised mask rows are not accepted"):
        native._mask_supervision(seeded, LABELS, ROWS)
    supervised, record = native._mask_supervision(seeded, LABELS, ROWS, keep_partial=True)
    assert not supervised[UNNAMED].any() and supervised[NAMED[0]].all()
    assert record["rule"] == f"{native.SEED_SUPERVISION_RULE}+{SUFFIX}"
    assert record["rows_excluded_for_unnamed_crop_pixels"] == expected_record
    assert set(record) == {"rule", "seed_validity", "seed_valid_sha256", "edit_applied_sha256",
                           "rows_excluded_for_unnamed_crop_pixels"}

    # A run without seed validity: before the rule it had no record and every row.
    older = root["refined_subject_masks_runs/refined_older"]
    supervised, record = native._mask_supervision(older, LABELS, ROWS, keep_partial=True)
    assert not supervised[UNNAMED].any() and supervised[NAMED].all()
    assert record == {"rule": SUFFIX, "rows_excluded_for_unnamed_crop_pixels": expected_record}


def test_the_native_mask_tail_supervision_without_excluded_rows_is_what_it_was(tmp_path) -> None:
    from fisheye.training import native_mask_tail_review as native

    store = _seeded_store(tmp_path)
    _editable(store)
    _unseeded_editable(store)
    root = _open(store)
    supervised, record = native._mask_supervision(
        root[f"refined_subject_masks_runs/{RUN}"], LABELS, ROWS, keep_partial=True)
    _same(supervised, SEED)
    assert set(record) == {"rule", "seed_validity", "seed_valid_sha256", "edit_applied_sha256"}
    assert record["rule"] == native.SEED_SUPERVISION_RULE == sv.EXPORT_RULE
    supervised, record = native._mask_supervision(
        root["refined_subject_masks_runs/refined_older"], LABELS, ROWS)
    assert supervised.all() and record is None


# --- a copy of rows into another store carries the exclusion with it -------------------


def test_a_copy_of_rows_carries_the_exclusion_as_not_valid(tmp_path) -> None:
    """The copy's own crop run names no row, so the exclusion must travel in ``seed_valid``."""

    store = _hybrid_seeded(tmp_path)
    _editable(store)
    _unseeded_editable(store)
    _draw(store, UNNAMED[0])
    root = _open(store)
    picked = [UNNAMED[0], NAMED[0], UNNAMED[1]]
    for run, name in ((RUN, "seeded"), ("refined_older", "unseeded")):
        dest = zarr.open_group(str(tmp_path / f"{name}.zarr"), mode="w", zarr_format=3).create_group("copy")
        carried = sv.copy_seed_validity(
            root[f"refined_subject_masks_runs/{run}"], source_stage="refined_subject_masks_runs",
            source_labels=LABELS, rows=picked, components=LABELS, dest_group=dest, label=run)
        assert not carried[[0, 2]].any() and carried[1].all()
        assert np.array_equal(np.asarray(dest["seed_valid"][:]), carried)

    # Without excluded rows a source that is not from a seed still writes nothing.
    plain = _seeded_store(tmp_path / "plain")
    _unseeded_editable(plain)
    dest = zarr.open_group(str(tmp_path / "none.zarr"), mode="w", zarr_format=3).create_group("copy")
    assert sv.copy_seed_validity(
        _open(plain)["refined_subject_masks_runs/refined_older"], source_stage="refined_subject_masks_runs",
        source_labels=LABELS, rows=[0, 1], components=LABELS, dest_group=dest, label="older") is None
    assert "seed_valid" not in dest and "seed_validity_contract" not in dest.attrs


# --- the read log (PR #671): what the exclusion reads is in the export's source record --


def _traced_export(tmp_path, monkeypatch, store, **options):
    """Export ``store`` under PR #671's guard tracer; return its source record and the guard's two reports."""

    from fisheye.shared import training_export_source_digest as sd
    from tests.unit.fisheye import test_export_subject_mask_source_run_digests as guard

    out = tmp_path / "traced_out.zarr"
    with monkeypatch.context() as patched:
        access = guard._SourceAccess(patched)
        _export(store, out, source_stage_group="refined_subject_masks_runs", subject_label_schema="subject_v1_lr",
                **options)
    (source,) = _open(out).attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY]["sources"]
    read, missing = access.of(source["store_path"])
    run = source["label_runs"][0]["path"]
    undeciding = {f"{run}/mask_bitpacked", f"{run}/mask_rle"}  # dense masks were read (the guard's own rule)
    arrays = guard._unrecorded_access(source, read, missing - undeciding)
    attributes = guard._unrecorded_attribute_access(source, *access.attributes_of(source["store_path"]))
    return out, source, arrays, attributes


def test_the_exports_source_record_holds_what_the_exclusion_read_of_a_crop_run_named_by_row(
    tmp_path, monkeypatch,
) -> None:
    from tests.unit.fisheye import test_export_subject_mask_source_run_digests as guard

    store = _hybrid_seeded(tmp_path)
    _editable(store)
    _approve_all(store)
    _draw(store, UNNAMED[0])
    out, source, arrays, attributes = _traced_export(tmp_path, monkeypatch, store, subject_run=RUN)
    # PR #671's guard, on a store whose crop run excludes rows: nothing read behind the record's back.
    assert arrays == {"read_but_not_recorded": [], "recorded_but_not_seen_read": [],
                      "looked_for_missing_and_not_recorded": [], "recorded_absent_but_not_seen_looked_for": []}
    assert attributes == {"asked_for_but_not_recorded": [], "recorded_but_not_seen_asked_for": [],
                          "read_whole_and_not_expected": []}
    crop = f"crop_runs/{fx.CROP_RUN}"
    run = f"refined_subject_masks_runs/{RUN}"
    paths = [entry["path"] for entry in source["labels"]["arrays"]]
    # The crop run's per-row arrays the helper read to name rows, and the mask run's row ids.
    assert f"{crop}/pixel_source_codes" in paths and f"{run}/source_crop_row_ids" in paths
    noted = {(entry["path"], entry["name"]) for entry in source["labels"]["attributes"]}
    assert (crop, "source_pixels") in noted or (crop, "roi_pixel_provider") in noted
    assert guard._statuses(out) == ["unchanged"]
    # The crop run's row evidence changes: the check says the source changed.
    codes = _open(store, "r+")[crop]["pixel_source_codes"]
    assert int(codes[NAMED[0]]) == 0
    codes[NAMED[0]] = 1  # one more fallback row
    assert guard._statuses(out) != ["unchanged"]


def test_the_export_takes_the_exclusion_from_the_crop_run_whose_pixels_it_exports(tmp_path, monkeypatch) -> None:
    """Named or not, the export's crop run is the one read; ``source_crop_run`` is not read again for it."""

    from tests.unit.fisheye import test_export_subject_mask_source_run_digests as guard

    store = _hybrid_seeded(tmp_path)
    _editable(store)
    _approve_all(store)
    _, source, arrays, attributes = _traced_export(
        tmp_path, monkeypatch, store, subject_run=RUN, crop_run=fx.CROP_RUN)
    assert not any(arrays.values()) and not any(attributes.values())
    assert guard._attribute(source["labels"], f"refined_subject_masks_runs/{RUN}", "source_crop_run") is None
    (record,) = _open(tmp_path / "traced_out.zarr").attrs["training_export"]["rows_left_out_for_unnamed_pixels"]
    assert record["excluded_row_count"] == len(UNNAMED) and record["source_crop_run"] == fx.CROP_RUN


def test_a_given_crop_group_is_read_in_place_of_source_crop_run(tmp_path) -> None:
    store = _hybrid_seeded(tmp_path)
    _editable(store)
    _strip_crop_run(store, "refined_subject_masks_runs", RUN)
    root = _open(store)
    group = root[f"refined_subject_masks_runs/{RUN}"]
    kwargs = dict(stage_group="refined_subject_masks_runs", mask_labels=LABELS, rows=ROWS, label=RUN)
    with pytest.raises(sv.SeedValidityError, match="no source_crop_run attribute"):
        sv.rows_excluded_for_unnamed_crop_pixels(group, **kwargs)
    exclusion = sv.rows_excluded_for_unnamed_crop_pixels(
        group, crop_group=root["crop_runs"][fx.CROP_RUN], crop_run=fx.CROP_RUN, **kwargs)
    assert [int(row) for row in np.flatnonzero(exclusion.excluded_rows)] == UNNAMED


def test_reads_change_no_result_and_note_the_runs_own_reads(tmp_path) -> None:
    from fisheye.shared.training_export_source_digest import SourceReadLog

    store = _hybrid_seeded(tmp_path)
    _editable(store)
    group = _open(store)[f"refined_subject_masks_runs/{RUN}"]
    kwargs = dict(stage_group="refined_subject_masks_runs", mask_labels=LABELS, rows=ROWS, label=RUN)
    plain = sv.training_row_validity_detail(group, **kwargs)
    log = SourceReadLog()
    run_path = f"refined_subject_masks_runs/{RUN}"
    noted = sv.training_row_validity_detail(
        group, reads=log.view(prefix=run_path), store_reads=log.view(), **kwargs)
    _same(noted.valid, plain.valid)
    _same(noted.written, plain.written)
    _same(noted.exclusion.excluded_rows, plain.exclusion.excluded_rows)
    assert noted.exclusion.record() == plain.exclusion.record()
    arrays = log.arrays()
    assert {f"{run_path}/seed_valid", f"{run_path}/edit_applied", f"{run_path}/source_crop_row_ids",
            f"crop_runs/{fx.CROP_RUN}/pixel_source_codes"} <= set(arrays)
    names = {(entry["path"], entry["name"]) for entry in log.attributes("labels")}
    assert (run_path, "source_crop_run") in names
    assert any(path == f"crop_runs/{fx.CROP_RUN}" for path, _name in names)
    # The written validity alone, for a caller that applies the exclusion itself.
    _same(sv.training_row_validity(group, exclude_unnamed_crop_rows=False, **kwargs), plain.written)
    _same(sv.training_row_validity(group, **kwargs), plain.valid)
