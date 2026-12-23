"""Assembly carries a mask seed's per-row validity; an empty seed never becomes a trained absent.

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md ("Re-seeding masks
that have not been reviewed", "An empty seed must never become a trained
absent"). The seed, its editable run, the review approvals, the assembly and
the export all run through the real Palette functions. Only the "older"
reviewed body run is made by copying the seed run's masks into a run that is
not a seed (no seed method, no seed validity), as a run reviewed before seeds
existed would be.
"""

from __future__ import annotations

import numpy as np
import pytest
import zarr

from fisheye.refinement.assemble_refined_subject_masks import assemble_refined_subject_masks
from fisheye.shared.subject_mask_seed_validity import training_row_validity
from fisheye.tune import refined_subject_mask_review as review
from tests.unit.fisheye.test_export_subject_mask_seed_validity import (
    LABELS,
    _approve_all,
    _editable,
    _export_valid,
    _seed_valid,
    _seeded_store,
)

_NOT_SEED_ATTRS = ("method", "run_semantics", "seed_validity_contract", "seed_model_binding",
                   "seed_payload_sha256", "seed_intermediate", "model_info")


def _older_reviewed_body_run(store) -> None:
    """A subject run that is not a seed, and its approved editable run ``refined_older``."""

    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    seed = root["subject_mask_runs/seed_001"]
    older = root["subject_mask_runs"].create_group("older_001")
    for name in ("masks_roi", "mask_probs_roi", "available_channels", "detection_source",
                 "frame_indices", "frame_counts", "detection_indices", "source_crop_row_ids"):
        if name in seed:
            older.create_array(name, data=np.asarray(seed[name][:]))
    older.attrs.update({k: v for k, v in seed.attrs.items() if k not in _NOT_SEED_ATTRS
                        and not k.startswith("palette_run")})
    older.attrs["method"] = "older_subject_masks_v0"
    review.prepare_refined_subject_run(root, subject_run="older_001", refined_run="refined_older",
                                       components=["subject_body"])
    _approve_all(store, "refined_older")


def _assemble(store, **kwargs) -> dict:
    return assemble_refined_subject_masks(
        store, body_refined_run="refined_older", eye_refined_run="refined_seed_001",
        swim_refined_run="refined_seed_001", refined_run="assembled_001",
        promote_source_review=True, **kwargs,
    )


def test_the_reviewers_reproduction_exports_empty_seed_rows_as_not_valid(tmp_path):
    store = _seeded_store(tmp_path)
    _editable(store)
    _approve_all(store)
    _older_reviewed_body_run(store)
    seed_valid = _seed_valid(store)
    assert not seed_valid[:, 1:].all()  # some eye and bladder seeds are empty

    summary = _assemble(store)
    target_valid = _export_valid(store, tmp_path / "out.zarr", run="assembled_001")
    expected = seed_valid.copy()
    expected[:, 0] = True  # the body came from a run that is not a seed
    assert np.array_equal(target_valid, expected)
    assert summary["seed_validity_carried"]["subject_body"]["carried_rule"] == (
        "unrestricted_source_not_from_a_seed")
    assert summary["seed_validity_carried"]["eye_left"]["carried_rule"] == "seed_valid_or_edit_applied"
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    record = root["refined_subject_masks_runs/assembled_001"].attrs["seed_validity"]
    assert record["source_stage"] == "assembly"
    assert record["components"] == LABELS


def test_an_applied_edit_in_the_source_stays_supervised_after_assembly(tmp_path):
    from tests.unit.fisheye import _promptable_seed_fixtures as fx

    store = _seeded_store(tmp_path)
    _editable(store)
    seed_valid = _seed_valid(store)
    assert not seed_valid[2, 3]
    summary = review.write_refined_subject_mask_edit(
        store, refined_run="refined_seed_001", component_name="swim_bladder",
        roi_index=2, mask=fx.disk(fx.BLADDER_XY, 4).astype(np.uint8), expected_row_revision=0,
    )
    assert summary["ok"] is True
    _approve_all(store)
    _older_reviewed_body_run(store)
    _assemble(store)
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    # Assembly resets edit_applied; the edit is carried in seed_valid instead.
    assert not np.asarray(root["refined_subject_masks_runs/assembled_001/edit_applied"][:]).any()
    target_valid = _export_valid(store, tmp_path / "out.zarr", run="assembled_001")
    assert bool(target_valid[2, 3])


def test_a_seed_derived_source_without_its_validity_is_refused(tmp_path):
    store = _seeded_store(tmp_path)
    refined = _editable(store)
    del refined.group["seed_valid"]
    del refined.group.attrs["seed_validity"]
    _approve_all(store)
    _older_reviewed_body_run(store)
    with pytest.raises(ValueError, match="carries no seed validity"):
        _assemble(store)
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert "assembled_001" not in root["refined_subject_masks_runs"]


def test_an_old_assembly_from_a_seed_without_carried_validity_is_refused_by_the_export(tmp_path):
    """A run assembled before the carry names the seed only in its upstream provenance."""

    store = _seeded_store(tmp_path)
    _editable(store)
    _approve_all(store)
    _older_reviewed_body_run(store)
    _assemble(store)
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    run = root["refined_subject_masks_runs/assembled_001"]
    if "seed_valid" in run:
        del run["seed_valid"]
        del run.attrs["seed_validity"]
    provenance = run["components/eye_left/provenance"].attrs
    assert not str(provenance["source_method"]).startswith("promptable_subject_mask_seed_")
    with pytest.raises(ValueError, match="carries no seed validity"):
        training_row_validity(run, stage_group="refined_subject_masks_runs", mask_labels=LABELS,
                              rows=int(run["masks_roi"].shape[0]), label="assembled_001")


def test_an_assembly_with_no_seed_source_writes_no_seed_validity(tmp_path):
    store = _seeded_store(tmp_path)
    _older_reviewed_body_run(store)
    summary = assemble_refined_subject_masks(
        store, body_refined_run="refined_older", refined_run="assembled_plain",
        promote_source_review=True,
    )
    assert "seed_validity_carried" not in summary
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    run = root["refined_subject_masks_runs/assembled_plain"]
    assert "seed_valid" not in run and "seed_validity" not in run.attrs


def test_an_assembled_run_carries_seed_validity_in_exactly_the_editable_run_form(tmp_path):
    """Any reader that recognises a seeded run by the seed_valid array or the seed_validity
    attr (as the editable run's) sees an assembled run as seeded, consistently."""

    from fisheye.shared import subject_mask_seed_validity as validity

    store = _seeded_store(tmp_path)
    _editable(store)
    _approve_all(store)
    _older_reviewed_body_run(store)
    _assemble(store)
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    run = root["refined_subject_masks_runs/assembled_001"]
    labels = list(run.attrs["mask_labels"])
    carried = np.asarray(run["seed_valid"][:])
    record = run.attrs["seed_validity"]
    assert record["schema"] == validity.EDITABLE_SEED_VALIDITY_SCHEMA
    assert record["array"] == "seed_valid"
    assert record["components"] == labels
    assert record["seed_valid_sha256"] == validity._array_sha256(carried)
    assert carried.dtype == bool and carried.shape == (int(run["masks_roi"].shape[0]), len(labels))
    assert carried[:, labels.index("subject_body")].all()  # not from a seed: every row
    # The shared function a generator calls with only a store path, a run name and components.
    by_path = validity.refined_run_row_validity(store, "assembled_001", ["eye_left", "subject_body"])
    assert np.array_equal(by_path, carried[:, [labels.index("eye_left"), labels.index("subject_body")]])
    assert np.array_equal(validity.refined_run_row_validity(root, "assembled_001"), carried)
    assert validity.refined_run_row_validity(store, "refined_older") is None


# --- sources whose payload names an upstream run (review finding N1) -----------------


def _merged_run(store) -> str:
    """A run made by the real merge_subject_mask_runs; its component provenance names older_001."""

    from fisheye.utils.merge_subject_mask_runs import merge_subject_mask_runs

    _older_reviewed_body_run(store)
    merge_subject_mask_runs(store, body_run="older_001", eye_run="older_001", run_name="merged_001", apply=True)
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert root["subject_mask_runs/merged_001/components/eye_left/provenance"].attrs["source_run"] == "older_001"
    return "merged_001"


def _backfilled_run(store) -> str:
    """A run made by the real backfill_subject_mask_runs from a legacy eye-mask run.

    The legacy eye_masks_runs input is hand-built (no current writer makes
    one); its masks are the seed's eye channels. The backfilled run's eye
    provenance names eye_masks_runs/eye_masks_legacy.
    """

    from fisheye.utils.backfill_subject_mask_runs import backfill_subject_mask_run

    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    seed = root["subject_mask_runs/seed_001"]
    eyes = root.require_group("eye_masks_runs").create_group("eye_masks_legacy")
    eyes.attrs.update(source_crop_run=seed.attrs["source_crop_run"], eye_labels=["eye_left", "eye_right"],
                      probabilities_encoding="linear_uint8_0_255", method="legacy_eye_unet")
    masks = np.asarray(seed["masks_roi"][:, 1:3])
    eyes.create_array("masks_roi", data=masks)
    eyes.create_array("mask_probs_roi", data=(masks * 255).astype(np.uint8))
    eyes.create_array("detection_source", data=np.asarray(seed["detection_source"][:]))
    backfill_subject_mask_run(store, source_stage="eye_masks_runs", source_run="eye_masks_legacy",
                              run_name="backfilled_001", label_schema="subject_v1_lr", apply=True)
    run = zarr.open_group(str(store), mode="r", use_consolidated=False)["subject_mask_runs/backfilled_001"]
    assert run["components/eye_left/provenance"].attrs["source_run"] == "eye_masks_legacy"
    return "backfilled_001"


@pytest.mark.parametrize("option", ["subject_run", "body_run", "eye_run"])
def test_a_merged_run_assembles_from_every_source_option(tmp_path, option):
    from fisheye.shared.subject_mask_seed_validity import refined_run_row_validity

    store = _seeded_store(tmp_path)
    merged = _merged_run(store)
    summary = assemble_refined_subject_masks(store, **{option: merged}, refined_run="from_merged")
    assert summary["component_names"]
    # No component came from a seed: no restriction, so every row stays supervised.
    assert "seed_validity_carried" not in summary
    assert refined_run_row_validity(store, "from_merged") is None


@pytest.mark.parametrize("option", ["subject_run", "eye_run"])
def test_a_backfilled_run_assembles_from_the_source_options_it_supports(tmp_path, option):
    """A backfilled eye run has no available body, so body_run does not apply to it."""

    from fisheye.shared.subject_mask_seed_validity import refined_run_row_validity

    store = _seeded_store(tmp_path)
    backfilled = _backfilled_run(store)
    summary = assemble_refined_subject_masks(store, **{option: backfilled}, refined_run="from_backfill")
    assert {"eye_left", "eye_right"} <= set(summary["component_names"])
    assert refined_run_row_validity(store, "from_backfill") is None


def test_a_merged_body_beside_seeded_eyes_is_supervised_on_every_body_row(tmp_path):
    store = _seeded_store(tmp_path)
    _editable(store)
    _approve_all(store)
    merged = _merged_run(store)
    assemble_refined_subject_masks(
        store, body_run=merged, eye_refined_run="refined_seed_001", swim_refined_run="refined_seed_001",
        refined_run="mixed_001", promote_source_review=True,
    )
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    run = root["refined_subject_masks_runs/mixed_001"]
    labels = list(run.attrs["mask_labels"])
    carried = np.asarray(run["seed_valid"][:])
    assert carried[:, labels.index("subject_body")].all()
    seed_valid = _seed_valid(store)
    assert np.array_equal(carried[:, labels.index("eye_left")], seed_valid[:, 1])
    assert run.attrs["seed_validity"]["component_sources"]["subject_body"]["source_run"] == merged
