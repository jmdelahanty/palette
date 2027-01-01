"""The ``subject_v1_eyes_rostral_caudal`` mask schema on the store side.

Design: docs/design/2026-12-24-mask-schema-eyes-rostral-caudal/README.md.

Adult Danionella masks: body, both eyes in one channel (``eyes_both``), and
the rostral and caudal swim-bladder chambers. The source run here is written
by hand in the shape a mask seed has (no model); everything after it is the
real code: the editable-run writer, the row Apply, the contract validator, the
finalizer's component resolution, the QC metric/tag code and the labeling
selection planner.

The "as before" tests pin what the v1 schemas and the partial runs got on
origin/main 1ab00cfa3, captured before this schema was added.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.refinement import finalize_subject_masks as finalizer
from fisheye.shared.subject_mask_seed_validity import check_editable_run_seed_validity
from fisheye.shared.zarr.subject_mask_schema import (
    REFINED_SUBJECT_MASK_COMPONENT_SCHEMAS,
    SUBJECT_MASK_COMPONENT_SCHEMAS,
    SUBJECT_V1_EYES_ROSTRAL_CAUDAL_COMPONENT_SCHEMA,
    SUBJECT_V1_LR_COMPONENT_SCHEMA,
    refined_subject_mask_component_schema_for_labels,
    resolve_subject_mask_component_schema,
)
from fisheye.shared.zarr_run_completion import mark_run_complete, mark_run_started
from fisheye.tune import refined_subject_mask_review as review
from fisheye.utils import prepare_refined_subject_mask_run as prepare_mod
from fisheye.utils.validate_refined_subject_mask_contract import (
    validate_refined_subject_mask_contract,
)
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye.test_refined_subject_mask_review import _build_subject_review_root

SCHEMA_ID = "subject_v1_eyes_rostral_caudal"
LABELS = ("subject_body", "eyes_both", "swim_bladder_rostral", "swim_bladder_caudal")
LR_LABELS = ("subject_body", "eye_left", "eye_right", "swim_bladder")
SEED, EDITABLE = "seed_erc_001", "refined_erc_001"
ROWS = 5
# Row 2: the seed found no caudal chamber.
EMPTY_CAUDAL_ROW = 2


def _seed_masks() -> np.ndarray:
    masks = np.zeros((ROWS, len(LABELS), fx.SIZE, fx.SIZE), dtype=np.uint8)
    masks[:, 0] = fx.disk(fx.BODY_XY, 18)
    masks[:, 1] = fx.disk(fx.EYE_UPPER_XY, 3) | fx.disk(fx.EYE_LOWER_XY, 3)
    masks[:, 2] = fx.disk((26, 32), 3)
    masks[:, 3] = fx.disk((16, 32), 4)
    masks[EMPTY_CAUDAL_ROW, 3] = 0
    return masks


def _store(tmp_path: Path, *, labels=LABELS, schema_id: str = SCHEMA_ID) -> Path:
    """A training store with one seed-shaped source run of the new schema."""

    store = fx.make_store(tmp_path / "rec_training.zarr", rows=ROWS)
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    root.attrs.update({"zarr_purpose": "training", "recording_id": "rec"})
    parent = root.create_group("subject_mask_runs")
    run = parent.create_group(SEED)
    mark_run_started(run, run_name=SEED, stage="subject_mask_runs")
    masks = _seed_masks()
    seed_valid = np.ones((ROWS, len(labels)), dtype=bool)
    seed_valid[EMPTY_CAUDAL_ROW, 3] = False
    run.attrs.update({
        "method": "promptable_subject_mask_seed_fixture",
        "run_semantics": "promptable_subject_mask_seed",
        "label_schema_id": schema_id,
        "mask_labels": list(labels),
        "output_semantics": "multilabel",
        "source_crop_run": fx.CROP_RUN,
        "source_crop_storage_mode": "materialized",
        "seed_validity_contract": {"array": "seed_valid"},
        "seed_payload_sha256": "c" * 64,
        "created_at_utc": "2026-12-24T00:00:00+00:00",
    })
    run.create_array("masks_roi", data=masks)
    run.create_array("available_channels", data=np.ones((len(labels),), dtype=bool))
    run.create_array("seed_valid", data=seed_valid)
    run.create_array("source_crop_row_ids", data=np.arange(ROWS, dtype=np.int64))
    run.create_array("frame_indices", data=np.arange(100, 100 + ROWS, dtype=np.int32))
    run.create_array("frame_counts", data=np.ones((ROWS,), dtype=np.int32))
    run.create_array("detection_indices", data=np.zeros((ROWS,), dtype=np.int32))
    run.create_array("detection_source", data=np.zeros((ROWS,), dtype=np.int8))
    metrics = run.create_group("metrics")
    metrics.create_array("mask_present", data=masks.any(axis=(2, 3)))
    metrics.create_array("area_px", data=masks.sum(axis=(2, 3)).astype(np.float32))
    mark_run_complete(
        run, parent_group=parent, run_name=SEED,
        allow_missing_run_provenance=True,
        missing_run_provenance_reason="hand-written test fixture",
    )
    return store


def _open(store: Path, mode: str = "r+") -> zarr.Group:
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)


def _editable(store: Path, components=None):
    return review.prepare_refined_subject_run(
        _open(store), subject_run=SEED, refined_run=EDITABLE, components=components
    )


def _issues(summary) -> list[tuple[str, str]]:
    return sorted((issue["code"], issue["message"]) for issue in summary["errors"])


# --- the registry ------------------------------------------------------------


def test_the_schema_is_registered_with_its_exact_names() -> None:
    schema = SUBJECT_V1_EYES_ROSTRAL_CAUDAL_COMPONENT_SCHEMA
    assert schema.schema_id == SCHEMA_ID and schema.schema_version == 1
    assert schema.labels == LABELS and schema.required_labels == LABELS
    assert schema.optional_labels == ()
    assert SUBJECT_MASK_COMPONENT_SCHEMAS[SCHEMA_ID] is schema
    assert sorted(SUBJECT_MASK_COMPONENT_SCHEMAS) == [
        "subject_v1_eyes_rostral_caudal", "subject_v1_lr", "subject_v1_union",
    ]
    assert resolve_subject_mask_component_schema(schema_id=SCHEMA_ID, labels=LABELS) is schema
    assert resolve_subject_mask_component_schema(schema_id=None, labels=LABELS) is schema
    with pytest.raises(ValueError, match="do not match"):
        resolve_subject_mask_component_schema(
            schema_id=SCHEMA_ID,
            labels=("subject_body", "eyes_union", "swim_bladder_rostral", "swim_bladder_caudal"),
        )
    with pytest.raises(ValueError, match="do not match"):
        resolve_subject_mask_component_schema(schema_id="subject_v1_lr", labels=LABELS)


def test_only_lr_and_the_new_schema_are_refined_targets() -> None:
    assert [schema.schema_id for schema in REFINED_SUBJECT_MASK_COMPONENT_SCHEMAS] == [
        "subject_v1_lr", SCHEMA_ID,
    ]
    assert refined_subject_mask_component_schema_for_labels(LABELS).schema_id == SCHEMA_ID
    assert refined_subject_mask_component_schema_for_labels(LR_LABELS) is SUBJECT_V1_LR_COMPONENT_SCHEMA
    # subject_v1_union is a raw/model schema, never a refined target.
    assert refined_subject_mask_component_schema_for_labels(
        ("subject_body", "eyes_union", "swim_bladder")) is None


# --- label_schema_id of an editable run -----------------------------------------

# Captured on origin/main 1ab00cfa3.
SCHEMA_IDS_AS_BEFORE = {
    LR_LABELS: "subject_v1_lr",
    ("subject_body",): "refined_subject_v1_body",
    ("swim_bladder",): "refined_subject_v1_swim_bladder",
    ("subject_body", "swim_bladder"): "refined_subject_v1_body_swim",
    ("subject_body", "eyes_union", "swim_bladder"): "refined_subject_v1_custom",
    ("subject_body", "eye_left", "eye_right"): "refined_subject_v1_custom",
    ("eye_left", "eye_right", "subject_body", "swim_bladder"): "refined_subject_v1_custom",
}


@pytest.mark.parametrize("labels", sorted(SCHEMA_IDS_AS_BEFORE))
def test_existing_label_sets_keep_their_schema_id(labels) -> None:
    assert review._infer_refined_label_schema_id(labels) == SCHEMA_IDS_AS_BEFORE[labels]


def test_the_new_label_tuple_gets_the_new_schema_id() -> None:
    assert review._infer_refined_label_schema_id(LABELS) == SCHEMA_ID
    # Order and completeness are part of the schema.
    assert review._infer_refined_label_schema_id(LABELS[::-1]) == "refined_subject_v1_custom"
    assert review._infer_refined_label_schema_id(LABELS[:3]) == "refined_subject_v1_custom"


# --- aliases -------------------------------------------------------------------


@pytest.mark.parametrize("raw, expected", [
    ("swim_bladder_rostral", "swim_bladder_rostral"),
    ("swim-bladder-rostral", "swim_bladder_rostral"),
    ("rostral_swim_bladder", "swim_bladder_rostral"),
    ("Rostral-Swim-Bladder", "swim_bladder_rostral"),
    ("swim_bladder_caudal", "swim_bladder_caudal"),
    ("swim-bladder-caudal", "swim_bladder_caudal"),
    ("caudal_swim_bladder", "swim_bladder_caudal"),
    ("caudal-swim-bladder", "swim_bladder_caudal"),
    ("eyes_both", "eyes_both"),
    ("eyes-both", "eyes_both"),
    ("both_eyes", "eyes_both"),
    ("both-eyes", "eyes_both"),
    # Unchanged: the v1 names keep their meaning.
    ("swim_bladder", "swim_bladder"),
    ("swim-bladder", "swim_bladder"),
    ("swimbladder", "swim_bladder"),
    ("eye", "eyes_union"),
    ("eyes", "eyes_union"),
    ("eyes_union", "eyes_union"),
    ("eye-union", "eyes_union"),
    ("left_eye", "eye_left"),
    ("right-eye", "eye_right"),
    ("body", "subject_body"),
])
def test_component_aliases(raw, expected) -> None:
    assert review._normalize_component_name(raw) == expected


def test_the_new_components_have_their_own_colours() -> None:
    colours = review.COMPONENT_COLORS
    new = [colours[name] for name in LABELS[1:]]
    assert len(set(new)) == 3
    assert not set(new) & {colours[name] for name in (*LR_LABELS, "eyes_union")}
    assert colours["swim_bladder"] == (255, 220, 0) and colours["eyes_union"] == (255, 0, 255)


# --- the editable run ----------------------------------------------------------


def test_an_editable_run_of_the_new_schema_is_created_and_validates(tmp_path) -> None:
    store = _store(tmp_path)
    source, refined = _editable(store)
    assert source.mask_labels == LABELS
    assert refined.component_names == LABELS
    run = refined.group
    assert run.attrs["label_schema_id"] == SCHEMA_ID
    assert list(run.attrs["mask_labels"]) == list(LABELS)
    assert np.asarray(run["available_channels"][:]).tolist() == [True] * 4
    np.testing.assert_array_equal(np.asarray(run["masks_roi"][:]), _seed_masks())
    assert sorted(run["components"].group_keys()) == sorted(LABELS)
    assert set(run.attrs["component_review_statuses"]) == set(LABELS)
    # No left/right pair: no eye geometry and no eye-pair relation are written.
    assert "relations" not in run and "eye_geometry_schema_id" not in run.attrs
    assert "geometry" not in run["components/eyes_both"]
    # The seed's validity is carried, including the empty caudal chamber.
    seed_valid = np.asarray(run["seed_valid"][:])
    assert seed_valid[:, 3].tolist() == [True, True, False, True, True]
    record = check_editable_run_seed_validity(_open(store, "r"), editable_run=EDITABLE, seed_run=SEED)
    assert record["components"] == list(LABELS)

    summary = validate_refined_subject_mask_contract(store, run_name=EDITABLE)
    assert summary["valid"] is True, summary["errors"]
    assert summary["label_schema_id"] == SCHEMA_ID
    assert summary["required_components"] == list(LABELS)
    assert summary["required_components_basis"] == "named_refined_component_schema"
    assert summary["available_components"] == list(LABELS)


def test_the_chain_command_makes_the_same_run(tmp_path) -> None:
    store = _store(tmp_path)
    summary = prepare_mod.prepare_refined_subject_mask_run(
        store, subject_run=SEED, refined_run=EDITABLE)
    assert summary["components"] == list(LABELS) and summary["rows"] == ROWS
    assert validate_refined_subject_mask_contract(store, run_name=EDITABLE)["valid"] is True


@pytest.mark.parametrize("policy", review.DERIVED_UPDATE_POLICIES)
def test_each_component_of_the_new_schema_can_be_edited(tmp_path, policy) -> None:
    store = _store(tmp_path)
    source, refined = _editable(store)
    run = refined.group
    for index, component in enumerate(LABELS):
        edited = np.asarray(run["masks_roi"][1:2], dtype=np.uint8).copy()
        before = edited.copy()
        edited[0, index] = fx.disk((40 + index, 20), 2 + index).astype(np.uint8)
        # Paint another channel too: only the requested component may be written.
        edited[0, (index + 1) % 4, 0:2, 0:2] = 1
        rows = review._apply_refined_subject_roi_rows(
            source=source, refined=refined, roi_indices=[1], edited_masks_batch=edited,
            component_names=(component,), derived_update_policy=policy,
        )
        assert rows == (1,)
        saved = np.asarray(run["masks_roi"][1], dtype=np.uint8)
        np.testing.assert_array_equal(saved[index], edited[0, index])
        for other in range(4):
            if other != index:
                np.testing.assert_array_equal(saved[other], before[0, other])
        assert bool(run["edit_applied"][1, index]) is True
    assert np.asarray(run["edit_applied"][:]).sum() == 4
    summary = validate_refined_subject_mask_contract(store, run_name=EDITABLE)
    assert summary["valid"] is True, summary["errors"]


def test_drawing_the_missing_caudal_chamber_marks_it_edited(tmp_path) -> None:
    store = _store(tmp_path)
    source, refined = _editable(store)
    run = refined.group
    edited = np.asarray(run["masks_roi"][EMPTY_CAUDAL_ROW:EMPTY_CAUDAL_ROW + 1], dtype=np.uint8).copy()
    edited[0, 3] = fx.disk((16, 32), 4).astype(np.uint8)
    review._apply_refined_subject_roi_rows(
        source=source, refined=refined, roi_indices=[EMPTY_CAUDAL_ROW],
        edited_masks_batch=edited, component_names=("caudal_swim_bladder",),
    )
    assert bool(run["edit_applied"][EMPTY_CAUDAL_ROW, 3]) is True
    assert bool(run["seed_valid"][EMPTY_CAUDAL_ROW, 3]) is False  # the seed's own record is untouched


# --- the absent mark on the new parts (PR #666's mark, the user's decision of 2026-12-24) ---


def test_the_three_new_parts_can_be_marked_absent_and_the_body_cannot(tmp_path) -> None:
    from fisheye.shared import subject_mask_seed_validity as sv

    store = _store(tmp_path)
    source, refined = _editable(store)
    run = refined.group
    row = EMPTY_CAUDAL_ROW
    assert not sv.refined_run_row_validity(run)[row, 3]  # empty seed, nobody drew: not a label

    def apply(component, flags, masks=None):
        edited = np.asarray(run["masks_roi"][row:row + 1], dtype=np.uint8).copy()
        if masks is not None:
            edited[0, LABELS.index(component)] = masks
        return review._apply_refined_subject_roi_rows(
            source=source, refined=refined, roi_indices=[row], edited_masks_batch=edited,
            component_names=(component,), marked_absent=flags,
        )

    # The caudal chamber the seed left empty: marked absent, it becomes a label.
    apply("swim_bladder_caudal", [True])
    assert sv.marked_absent_cells(run, None, "swim_bladder_caudal", [row]) == [True]
    assert sv.refined_run_row_validity(run)[row, 3]
    assert run.attrs[sv.MARKED_ABSENT_CONTRACT_ATTR]["markable_components"] == [
        "eyes_both", "swim_bladder_rostral", "swim_bladder_caudal"]
    # Rostral chamber and both eyes: a mark needs the empty mask.
    for component in ("swim_bladder_rostral", "eyes_both"):
        with pytest.raises(sv.MarkedAbsentError, match="not empty"):
            apply(component, [True])
        apply(component, [True], masks=np.zeros((fx.SIZE, fx.SIZE), dtype=np.uint8))
        assert sv.marked_absent_cells(run, None, component, [row]) == [True]
    # The body cannot be marked, here as on a v1 run.
    with pytest.raises(sv.MarkedAbsentError, match="cannot be marked absent"):
        apply("subject_body", [True], masks=np.zeros((fx.SIZE, fx.SIZE), dtype=np.uint8))
    assert np.asarray(run["masks_roi"][row, 0]).any()
    # Drawing the chamber clears its mark.
    apply("swim_bladder_caudal", None, masks=fx.disk((16, 32), 4).astype(np.uint8))
    assert sv.marked_absent_cells(run, None, "swim_bladder_caudal", [row]) == [False]
    assert sv.refined_run_row_validity(run)[row, 3]  # valid by the edit now


# --- a v1 name on the new schema is refused, never mapped to a chamber -----------


@pytest.mark.parametrize("requested, missing", [
    (("subject_body", "swim_bladder"), "swim_bladder"),
    (("swim-bladder",), "swim_bladder"),
    (("eyes",), "eyes_union"),
    (("subject_body", "eye_left", "eye_right"), "eye_left"),
])
def test_a_v1_component_is_refused_when_making_the_editable_run(tmp_path, requested, missing) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError, match=f"'{missing}'.* not in subject_mask_runs/{SEED}"):
        _editable(store, components=requested)
    assert "refined_subject_masks_runs" not in _open(store, "r") or EDITABLE not in _open(
        store, "r")["refined_subject_masks_runs"]


def test_a_subset_of_the_new_components_is_still_allowed(tmp_path) -> None:
    store = _store(tmp_path)
    _source, refined = _editable(store, components=("both-eyes", "rostral_swim_bladder"))
    assert refined.component_names == ("eyes_both", "swim_bladder_rostral")
    assert refined.group.attrs["label_schema_id"] == "refined_subject_v1_custom"


def test_bare_swim_bladder_is_refused_on_an_existing_run_of_the_new_schema(tmp_path) -> None:
    store = _store(tmp_path)
    source, refined = _editable(store)
    edited = np.asarray(refined.group["masks_roi"][0:1], dtype=np.uint8)
    for name in ("swim_bladder", "eyes", "eye_left"):
        with pytest.raises(ValueError, match="not available in refined_subject_masks_runs"):
            review._apply_refined_subject_roi_rows(
                source=source, refined=refined, roi_indices=[0],
                edited_masks_batch=edited, component_names=(name,),
            )
    with pytest.raises(RuntimeError, match="Component 'swim_bladder' not available"):
        review._resolve_refined_subject_apply_context(
            store, refined_run=EDITABLE, component_name="swim_bladder")
    assert not np.asarray(refined.group["edit_applied"][:]).any()


def test_v1_sources_still_seed_an_absent_component_as_an_empty_channel(tmp_path) -> None:
    """As before: on a v1 source an unavailable/absent component gives an empty editable channel."""

    root = _build_subject_review_root(zarr_path=tmp_path / "lr.zarr")
    _source, refined = review.prepare_refined_subject_run(
        root, subject_run="subject_masks_001", refined_run="r1",
        components=("subject_body", "swim_bladder", "eyes_union"),
    )
    assert refined.component_names == ("subject_body", "swim_bladder", "eyes_union")
    assert np.count_nonzero(np.asarray(refined.group["masks_roi"][:, 1:])) == 0


# --- the contract validator -----------------------------------------------------


def test_the_validator_fails_when_a_required_component_is_unavailable(tmp_path) -> None:
    store = _store(tmp_path)
    _editable(store)
    run = _open(store)[f"refined_subject_masks_runs/{EDITABLE}"]
    available = np.asarray(run["available_channels"][:])
    available[3] = False
    run["available_channels"][:] = available
    summary = validate_refined_subject_mask_contract(store, run_name=EDITABLE)
    assert summary["valid"] is False
    assert _issues(summary) == [(
        "component_unavailable",
        "Required component 'swim_bladder_caudal' is present in mask_labels but not available.",
    )]


def test_the_validator_fails_when_a_required_component_is_missing(tmp_path) -> None:
    store = _store(tmp_path)
    _editable(store, components=LABELS[:3])  # no caudal chamber
    run = _open(store)[f"refined_subject_masks_runs/{EDITABLE}"]
    assert run.attrs["label_schema_id"] == "refined_subject_v1_custom"
    run.attrs["label_schema_id"] = SCHEMA_ID  # claims the schema without all its components
    summary = validate_refined_subject_mask_contract(store, run_name=EDITABLE)
    assert summary["valid"] is False
    assert summary["required_components"] == list(LABELS)
    assert [code for code, _ in _issues(summary)] == [
        "label_schema_mismatch", "missing_component_label", "missing_component_review_status",
    ]
    assert "'swim_bladder_caudal'" in _issues(summary)[1][1]


def test_the_validator_fails_when_the_labels_are_not_the_schemas(tmp_path) -> None:
    store = _store(tmp_path)
    _editable(store)
    run = _open(store)[f"refined_subject_masks_runs/{EDITABLE}"]
    reordered = [LABELS[0], LABELS[1], LABELS[3], LABELS[2]]
    run.attrs["mask_labels"] = reordered
    summary = validate_refined_subject_mask_contract(store, run_name=EDITABLE)
    assert summary["valid"] is False
    assert "label_schema_mismatch" in [code for code, _ in _issues(summary)]


def test_new_labels_without_the_schema_id_are_held_to_the_lr_default(tmp_path) -> None:
    """Only a run that declares the schema is validated by it."""

    store = _store(tmp_path)
    _editable(store)
    run = _open(store)[f"refined_subject_masks_runs/{EDITABLE}"]
    run.attrs["label_schema_id"] = "refined_subject_v1_custom"
    summary = validate_refined_subject_mask_contract(store, run_name=EDITABLE)
    assert summary["valid"] is False
    assert summary["required_components"] == list(LR_LABELS)
    assert summary["required_components_basis"] == "fixed_subject_v1_lr_default"


def test_a_caller_can_still_name_the_required_components(tmp_path) -> None:
    store = _store(tmp_path)
    _editable(store)
    summary = validate_refined_subject_mask_contract(
        store, run_name=EDITABLE, required_components=("subject_body",))
    assert summary["valid"] is True and summary["required_components_basis"] == "caller_override"
    summary = validate_refined_subject_mask_contract(
        store, run_name=EDITABLE, required_components=LR_LABELS)
    assert summary["valid"] is False


def _missing(*names: str) -> list[tuple[str, str]]:
    return sorted(
        [("missing_component_label", f"Required component {name!r} is absent from mask_labels.")
         for name in names]
        + [("missing_component_review_status",
            f"Missing component_review_statuses entry for {name!r}.") for name in names]
    )


# Captured on origin/main 1ab00cfa3: (components asked for, all four source
# channels available, schema id, valid, errors).
VALIDATION_AS_BEFORE = {
    "lr": (None, True, "subject_v1_lr", True, []),
    "body_swim": (("subject_body", "swim_bladder"), False, "refined_subject_v1_body_swim",
                  False, _missing("eye_left", "eye_right")),
    "body": (("subject_body",), False, "refined_subject_v1_body",
             False, _missing("eye_left", "eye_right", "swim_bladder")),
    "available_three": (None, False, "refined_subject_v1_custom", False, _missing("swim_bladder")),
}


@pytest.mark.parametrize("case", sorted(VALIDATION_AS_BEFORE))
def test_v1_and_partial_runs_validate_exactly_as_before(tmp_path, case) -> None:
    components, all_available, schema_id, valid, errors = VALIDATION_AS_BEFORE[case]
    path = tmp_path / "v1.zarr"
    root = _build_subject_review_root(zarr_path=path)
    if all_available:
        root["subject_mask_runs/subject_masks_001/available_channels"][:] = np.ones((4,), dtype=bool)
    _source, refined = review.prepare_refined_subject_run(
        root, subject_run="subject_masks_001", refined_run="r1", components=components)
    assert refined.group.attrs["label_schema_id"] == schema_id
    summary = validate_refined_subject_mask_contract(path, run_name="r1")
    assert summary["valid"] is valid
    assert _issues(summary) == errors
    assert summary["warnings"] == []
    assert summary["required_components"] == list(LR_LABELS)
    assert summary["required_components_basis"] == "fixed_subject_v1_lr_default"


# --- the finalizer ---------------------------------------------------------------


def test_the_finalizer_refuses_a_source_run_of_the_new_schema(tmp_path) -> None:
    store = _store(tmp_path)
    root = _open(store)
    source = review._load_source_subject_mask_run(root, SEED)
    for components in (None, ("subject_body",), ("eyes_both",)):
        with pytest.raises(ValueError, match="subject_v1_eyes_rostral_caudal.*supports only the v1"):
            finalizer._requested_output_components(source, components)
    with pytest.raises(ValueError, match="supports only the v1 schemas"):
        finalizer.finalize_subject_mask_run(root, subject_run=SEED, refined_run="finalized_001")
    assert "refined_subject_masks_runs" not in root or "finalized_001" not in root[
        "refined_subject_masks_runs"]


@pytest.mark.parametrize("dry_run", [True, False])
def test_assembly_refuses_the_new_components_and_writes_nothing(tmp_path, dry_run) -> None:
    """Review of PR #680: assembly kept ``subject_body`` and dropped the other three, without an error."""

    from fisheye.refinement.assemble_refined_subject_masks import assemble_refined_subject_masks

    store = _store(tmp_path)
    _editable(store)
    sources = {name: EDITABLE for name in LABELS}
    with pytest.raises(ValueError, match="writes only .*cannot assemble .*eyes_both"):
        assemble_refined_subject_masks(
            store, refined_component_runs=sources, refined_run="assembled_001",
            allow_unapproved_components=True, dry_run=dry_run,
        )
    # One new name beside the body is refused too.
    with pytest.raises(ValueError, match="cannot assemble .*swim_bladder_caudal"):
        assemble_refined_subject_masks(
            store, refined_component_runs={"subject_body": EDITABLE, "swim_bladder_caudal": EDITABLE},
            refined_run="assembled_001", allow_unapproved_components=True, dry_run=dry_run,
        )
    assert "assembled_001" not in _open(store)["refined_subject_masks_runs"]
    # The body alone of such a run is refused too (review of PR #704): it gave a
    # body-only run and moved ``latest``.
    with pytest.raises(ValueError, match="cannot assemble source run .*subject_v1_eyes_rostral_caudal"):
        assemble_refined_subject_masks(
            store, refined_component_runs={"subject_body": EDITABLE}, refined_run="assembled_body",
            allow_unapproved_components=True, dry_run=dry_run,
        )
    assert "assembled_body" not in _open(store)["refined_subject_masks_runs"]


def _tree(store: Path) -> dict[str, bytes]:
    """Every file of the store with its bytes."""

    return {str(path.relative_to(store)): path.read_bytes() for path in sorted(store.rglob("*")) if path.is_file()}


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("route", [
    "body_refined_run", "eye_refined_run", "swim_refined_run", "subject_run", "body_run", "eye_run",
    "swim_run", "refined_component_runs",
])
def test_assembly_refuses_a_source_run_of_the_new_schema_by_every_route(tmp_path, route, dry_run) -> None:
    """Review of PR #704: ``--body-refined-run`` on such a run wrote a body-only run and moved ``latest``."""

    from fisheye.refinement.assemble_refined_subject_masks import assemble_refined_subject_masks

    store = _store(tmp_path)
    _editable(store)
    assert _open(store, "r")["refined_subject_masks_runs"].attrs["latest"] == EDITABLE
    before = _tree(store)
    source = {"refined_component_runs": {"subject_body": EDITABLE}}.get(
        route, EDITABLE if "refined" in route else SEED)
    with pytest.raises(ValueError, match="cannot assemble source run .* of label schema "
                                         "'subject_v1_eyes_rostral_caudal'.*Nothing was written"):
        assemble_refined_subject_masks(
            store, refined_run="assembled_body", allow_unapproved_components=True, dry_run=dry_run,
            **{route: source})
    # Nothing was written and ``latest`` did not move.
    assert _tree(store) == before
    parent = _open(store, "r")["refined_subject_masks_runs"]
    assert parent.attrs["latest"] == EDITABLE and sorted(parent.group_keys()) == [EDITABLE]


def test_assembly_refuses_the_new_labels_under_another_schema_id_and_on_the_command_line(tmp_path) -> None:
    from fisheye.refinement import assemble_refined_subject_masks as assembly

    store = _store(tmp_path)
    _editable(store)
    before = _tree(store)
    for extra in ([], ["--dry-run"]):
        with pytest.raises(ValueError, match="cannot assemble source run"):
            assembly.main([str(store), "--body-refined-run", EDITABLE, "--refined-run", "assembled_body",
                           "--allow-unapproved-components", *extra])
    assert _tree(store) == before
    # A run that carries the new labels without declaring the schema id is refused by its labels.
    run = _open(store)[f"refined_subject_masks_runs/{EDITABLE}"]
    run.attrs["label_schema_id"] = "refined_subject_v1_custom"
    before = _tree(store)
    with pytest.raises(ValueError, match="cannot assemble source run .*eyes_both"):
        assembly.assemble_refined_subject_masks(
            store, body_refined_run=EDITABLE, refined_run="assembled_body", allow_unapproved_components=True)
    assert _tree(store) == before


def test_the_finalizer_refuses_new_component_names_under_another_schema_id(tmp_path) -> None:
    store = _store(tmp_path, schema_id="something_else")
    source = review._load_source_subject_mask_run(_open(store), SEED)
    with pytest.raises(ValueError, match="supports only the v1 schemas"):
        finalizer._requested_output_components(source, None)


def test_the_finalizer_still_resolves_v1_sources_as_before(tmp_path) -> None:
    root = _build_subject_review_root(zarr_path=tmp_path / "lr.zarr")
    subject = root["subject_mask_runs/subject_masks_001"]
    subject.attrs["mask_labels"] = ["subject_body", "eyes_union", "swim_bladder", "unused"]
    subject.attrs["label_schema_id"] = "subject_v1_union"
    subject["available_channels"][:] = np.asarray([True, True, True, False])
    source = review._load_source_subject_mask_run(root, "subject_masks_001")
    assert finalizer._requested_output_components(source, None) == LR_LABELS
    assert finalizer._requested_output_components(source, ("eyes_union",)) == ("eye_left", "eye_right")


# --- QC policy -------------------------------------------------------------------

# Captured on origin/main 1ab00cfa3; the labeling Apply refuses a run whose
# stored qc_policy differs from the current one, so these must not change.
QC_POLICY_AS_BEFORE = {
    "subject_body": (8.0, 1, 0, 0.9, 0.2),
    "eye_left": (4.0, 1, 0, 0.9, 0.2),
    "eye_right": (4.0, 1, 0, 0.9, 0.2),
    "swim_bladder": (4.0, 1, 0, 0.95, 0.2),
    "eyes_union": (1.0, 1, 0, 0.9, None),
    "some_unknown_component": (1.0, 1, 0, 0.9, None),
}
QC_POLICY_NEW = {
    "eyes_both": (4.0, 2, 0, 0.45, 0.2),
    "swim_bladder_rostral": (4.0, 1, 0, 0.95, 0.2),
    "swim_bladder_caudal": (4.0, 1, 0, 0.95, 0.2),
}
_QC_FIELDS = ("min_area_px", "max_component_count", "max_hole_count",
              "min_largest_component_fraction", "min_solidity")


@pytest.mark.parametrize("name", sorted({**QC_POLICY_AS_BEFORE, **QC_POLICY_NEW}))
def test_component_qc_policy_values(name) -> None:
    expected = {**QC_POLICY_AS_BEFORE, **QC_POLICY_NEW}[name]
    payload = finalizer._component_metric_qc_policy_payload(name)
    assert payload == {"component_name": name, **dict(zip(_QC_FIELDS, expected))}
    assert asdict(finalizer._component_metric_qc_policy(name)) == payload


def test_the_number_of_pieces_each_new_component_may_have() -> None:
    pieces = [finalizer._component_metric_qc_policy(name).max_component_count for name in LABELS[1:]]
    assert pieces == [2, 1, 1]
    assert finalizer._component_metric_qc_policy("eyes_union").max_component_count == 1


def _qc_tags(component: str, mask: np.ndarray) -> set[str]:
    payload = finalizer._compute_mask_local_metric_payload(
        component_name=component, masks=np.asarray(mask, dtype=np.uint8)[None],
        metric_level=finalizer.EDITABLE_REVIEW_METRIC_LEVEL,
    )
    return set(str(payload.reason_labels[0]).split("|"))


_PIECE_TAGS = {"needs_review_metric_multiple_components", "needs_review_metric_fragmented_component"}


def test_two_eyes_in_eyes_both_pass_the_piece_gates_and_three_blobs_do_not() -> None:
    equal = fx.disk((44, 26), 3) | fx.disk((44, 38), 3)
    # Radii 5 and 3.5: areas about 2:1.
    unequal = fx.disk((40, 20), 5) | fx.disk((40, 40), 3.5)
    ratio = fx.disk((40, 20), 5).sum() / fx.disk((40, 40), 3.5).sum()
    assert 1.8 < ratio < 2.3
    assert _qc_tags("eyes_both", equal) == {"clean"}
    assert _qc_tags("eyes_both", unequal) == {"clean"}
    three = equal | fx.disk((20, 32), 3)
    assert _PIECE_TAGS <= _qc_tags("eyes_both", three)
    # One eye alone is not flagged by these gates either (it is a valid partial view).
    assert not _PIECE_TAGS & _qc_tags("eyes_both", fx.disk((44, 26), 3))
    # The v1 union name keeps its one-piece gate.
    assert _PIECE_TAGS <= _qc_tags("eyes_union", equal)


@pytest.mark.parametrize("component", ["swim_bladder_rostral", "swim_bladder_caudal", "swim_bladder"])
def test_a_chamber_is_one_piece(component) -> None:
    assert _qc_tags(component, fx.disk((20, 32), 4)) == {"clean"}
    two = fx.disk((20, 32), 4) | fx.disk((40, 32), 4)
    assert _PIECE_TAGS <= _qc_tags(component, two)


# --- labeling task planning (read-only; the labeling store is never opened) ------


@pytest.mark.parametrize("component", ["swim_bladder_rostral", "swim_bladder_caudal", "eyes_both"])
def test_mask_tasks_can_be_planned_for_a_new_component(tmp_path, component, capsys) -> None:
    from fisheye.labeling.selection import __main__ as cli
    from fisheye.labeling.web_manifests import _parse_task_manifest

    store = _store(tmp_path)
    _editable(store)
    record_path, tasks_path = tmp_path / "selection.json", tmp_path / "tasks.json"
    assert cli.main([
        "plan-masks", "--source", str(store), "--subject-run", SEED, "--component", component,
        "--count", "4", "--no-swim-bouts", "--refined-run", EDITABLE, "--assignees", "labeler-a",
        "--priority", "50", "--output", str(record_path), "--tasks-output", str(tasks_path),
        "--split-empty-seed",
    ]) == 0
    record = json.loads(record_path.read_text())
    tasks = json.loads(tasks_path.read_text())["tasks"]
    assert record["component"] == component
    assert {task["component_name"] for task in tasks} == {component}
    assert {task["workflow_kind"] for task in tasks} == {"subject_mask_component"}
    assert all(task["scope"]["refined_run"] == EDITABLE for task in tasks)
    assert len(_parse_task_manifest(str(tasks_path))) == len(tasks)
    selected = sorted(row for task in tasks for row in task["scope"]["target_roi_indices"])
    if component == "swim_bladder_caudal" and EMPTY_CAUDAL_ROW in selected:
        draw = [task for task in tasks if task["task_id"].endswith("-missing")]
        assert len(draw) == 1 and draw[0]["scope"]["target_roi_indices"] == [EMPTY_CAUDAL_ROW]
    else:
        assert len(tasks) == 1


@pytest.mark.parametrize("component", ["swim_bladder", "eyes_union", "eye_left"])
def test_mask_task_planning_refuses_a_v1_component_on_the_new_schema(tmp_path, component) -> None:
    from fisheye.labeling.selection.mask_plan import MaskSelectionPolicy, plan_mask_selection
    from fisheye.labeling.selection.mask_source import open_mask_selection_source

    store = _store(tmp_path)
    source = open_mask_selection_source(store, SEED)
    assert source.labels == LABELS
    with pytest.raises(ValueError, match=f"Component '{component}' is not in this mask run"):
        plan_mask_selection(
            source, MaskSelectionPolicy(component=component, count=3, full_bouts=0, use_swim_bouts=False))


def test_one_eye_plus_a_stray_piece_is_not_told_apart_from_two_eyes() -> None:
    """Known limit, pinned as current behaviour: the policy has no per-piece minimum area.

    A stray piece beside one eye is a second piece; with two pieces allowed and
    the largest piece well over the 0.45 floor, no piece tag is raised.
    """

    eye = fx.disk((44, 26), 5)  # 81 px
    stray_3x3 = np.zeros_like(eye)
    stray_3x3[40:43, 20:23] = True  # 9 px, about 11% of the eye
    stray_tenth = np.zeros_like(eye)
    stray_tenth[40:42, 20:24] = True  # 8 px, about 10% of the eye
    assert int(eye.sum()) == 81
    for stray in (stray_3x3, stray_tenth):
        assert _qc_tags("eyes_both", eye | stray) == {"clean"}
    # The same mask under the one-piece v1 names is tagged for its second piece.
    assert "needs_review_metric_multiple_components" in _qc_tags("eye_left", eye | stray_3x3)
    assert "needs_review_metric_multiple_components" in _qc_tags("eyes_union", eye | stray_3x3)


# --- later steps of the flow: what they do with the new schema today -------------


@pytest.mark.parametrize("kwargs", [
    {"source_stage_group": "refined_subject_masks_runs", "subject_run": EDITABLE},
    {"source_stage_group": "refined_subject_masks_runs", "subject_run": EDITABLE,
     "subject_label_schema": "subject_v1_lr"},
    {"subject_run": SEED},
])
def test_the_training_export_refuses_the_new_schema_until_it_has_a_projection(tmp_path, kwargs) -> None:
    from fisheye.utils.export_subject_mask_training_zarr import (
        export_merged_subject_mask_training_zarr,
    )

    store = _store(tmp_path)
    root = _open(store)
    root.attrs.update({"dataset_id": "rec", "session_uuid": "rec"})
    root["crop_runs"][fx.CROP_RUN].create_array(
        "bbox_norm_coords", data=np.zeros((ROWS, 4), dtype=np.float32))
    _editable(store)
    out = tmp_path / "out.zarr"
    with pytest.raises(ValueError, match="Unsupported subject-mask source schema 'subject_v1_eyes_rostral_caudal'"):
        export_merged_subject_mask_training_zarr(
            store, out, run_name="export_run", overwrite=True, **kwargs)


def test_the_labeling_apply_qc_runs_on_the_new_schema(tmp_path, monkeypatch) -> None:
    """Read-only use of the labeling Apply QC: metrics and tags for all four, contours for the body only."""

    from fisheye.labeling.web_subject_mask_apply_qc import (
        LOCAL_STAGING_ENV,
        refresh_subject_mask_apply_qc_locked,
    )
    from fisheye.shared.detect_reason_codec import read_reason_labels

    monkeypatch.setenv(LOCAL_STAGING_ENV, "0")
    store = _store(tmp_path)
    _editable(store)
    root = _open(store)
    run = root[f"refined_subject_masks_runs/{EDITABLE}"]
    run.attrs["edit_revision"] = 1
    with review._refined_subject_write_lock(store, refined_run=EDITABLE):
        result = refresh_subject_mask_apply_qc_locked(
            root=root, refined_run=EDITABLE, expected_edit_revision=1)
    assert result["qc_execution"] == "in_place"
    run = _open(store, "r")[f"refined_subject_masks_runs/{EDITABLE}"]
    for name in LABELS:
        assert dict(run[f"components/{name}/metrics"].attrs["qc_policy"]) == (
            finalizer._component_metric_qc_policy_payload(name))
    reasons = {name: list(read_reason_labels(run[f"components/{name}"])) for name in LABELS}
    for name in ("subject_body", "eyes_both", "swim_bladder_rostral"):
        assert not any("needs_review_metric" in str(label) for label in reasons[name]), name
    flagged = [row for row, label in enumerate(reasons["swim_bladder_caudal"])
               if "needs_review_metric" in str(label)]
    assert flagged == [EMPTY_CAUDAL_ROW]
    assert "needs_review_metric_empty_mask" in str(reasons["swim_bladder_caudal"][EMPTY_CAUDAL_ROW])
    # Contours are refreshed only for the names the labeling QC lists.
    assert "contours" in run["components/subject_body"]
    for name in LABELS[1:]:
        assert "contours" not in run[f"components/{name}"]
    np.testing.assert_array_equal(np.asarray(run["masks_roi"][:]), _seed_masks())
    assert validate_refined_subject_mask_contract(store, run_name=EDITABLE)["valid"] is True
