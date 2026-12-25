"""The native mask tail's seed supervision uses the shared seed rule (merge of #631 and #642).

``_mask_supervision`` takes the rows x components validity, and the refusal
of a seeded run with missing or inconsistent validity, from
``fisheye.shared.subject_mask_seed_validity.refined_run_row_validity``. The
binding record it writes, and its result for runs without seed validity,
must be byte-identical to #642's own rule (pinned here against a verbatim
copy of that rule as it was on main at 196446b1e).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import zarr

from fisheye.refinement.assemble_refined_subject_masks import assemble_refined_subject_masks
from fisheye.training import native_mask_tail_review as native
from fisheye.tune import refined_subject_mask_review as review_mod
from tests.unit.fisheye import test_training_store_chain as chain_fx
from tests.unit.fisheye.native_mask_head_fixtures import build_native_store
from tests.unit.fisheye.test_native_mask_tail_chain_store import (  # noqa: F401  (fixtures)
    EDIT_RUN,
    SEED_LABELS,
    SEED_RUN,
    _draw,
    _generate,
    _seeded_and_approved,
    chain_store,
    scratch,
)
from tests.unit.fisheye.test_training_store_chain import (  # noqa: F401  (fixtures)
    _node_scratch_outside_tmp,
    no_registry,
)


# --- #642's rule, verbatim from main at 196446b1e, as the oracle ----------------------

_SEED_METHOD_PREFIX = "promptable_subject_mask_seed_"


def _main_bool_matrix_sha256(values):
    data = np.ascontiguousarray(np.asarray(values, dtype=bool))
    digest = hashlib.sha256()
    digest.update(repr(tuple(int(v) for v in data.shape)).encode("ascii") + b"\0")
    digest.update(data.tobytes(order="C"))
    return digest.hexdigest()


def _main_mask_supervision(mask, labels, n):
    attrs = mask.attrs
    seed_derived = (
        "seed_valid" in mask
        or "seed_validity" in attrs
        or str(attrs.get("source_subject_mask_method") or "").startswith(_SEED_METHOD_PREFIX)
        or str(attrs.get("method") or "").startswith(_SEED_METHOD_PREFIX)
    )
    if not seed_derived:
        target_valid = np.ones((n, len(labels)), bool)
        if "target_valid_channels" in mask:
            target_valid = np.asarray(mask["target_valid_channels"][:], dtype=bool)
            if target_valid.shape != (n, len(labels)) or not target_valid.all():
                raise ValueError("Partially supervised mask rows are not accepted")
        return target_valid, None
    record = attrs.get("seed_validity")
    seed_valid = np.asarray(mask["seed_valid"][:], dtype=bool)
    edited = np.asarray(mask["edit_applied"][:], dtype=bool)
    assert record.get("seed_valid_sha256") == _main_bool_matrix_sha256(seed_valid)
    supervised = seed_valid | edited
    assert supervised.all()
    return supervised, {
        "rule": "supervised_where_seed_valid_or_edit_applied",
        "seed_validity": dict(record),
        "seed_valid_sha256": _main_bool_matrix_sha256(seed_valid),
        "edit_applied_sha256": _main_bool_matrix_sha256(edited),
    }


def _both(group):
    labels = list(group.attrs["mask_labels"])
    n = int(group["masks_roi"].shape[0])
    new, new_record = native._mask_supervision(group, labels, n)
    old, old_record = _main_mask_supervision(group, labels, n)
    return (new, new_record), (old, old_record)


def _canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def test_the_binding_of_a_seeded_run_is_byte_identical_to_642s(chain_store, scratch):
    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    _draw(chain_store, 1, "eye_left")
    group = zarr.open_group(str(chain_store), mode="r", use_consolidated=False)[
        f"refined_subject_masks_runs/{EDIT_RUN}"]
    (new, new_record), (old, old_record) = _both(group)
    np.testing.assert_array_equal(new, old)
    assert _canonical(new_record) == _canonical(old_record)
    # And through the public caller.
    plan = _generate(chain_store, scratch)
    assert _canonical(plan["source_bindings"]["mask_supervision"]) == _canonical(old_record)


@pytest.mark.parametrize("with_target_valid", [False, True])
def test_a_run_without_seed_validity_is_unchanged(tmp_path, with_target_valid):
    store = build_native_store(tmp_path / "native.zarr", with_pose=False)
    group = zarr.open_group(str(store), mode="r+", use_consolidated=False)["refined_subject_masks_runs/masks"]
    if with_target_valid:
        n, c = int(group["masks_roi"].shape[0]), len(group.attrs["mask_labels"])
        group.create_array("target_valid_channels", data=np.ones((n, c), dtype=bool))
    (new, new_record), (old, old_record) = _both(group)
    np.testing.assert_array_equal(new, old)
    assert new_record is None and old_record is None


def _older_body_run(store) -> str:
    """A subject run that is not a seed (the seed's masks, no seed attrs) and its approved editable run."""

    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    seed = root[f"subject_mask_runs/{SEED_RUN}"]
    older = root["subject_mask_runs"].create_group("older_body")
    for name in ("masks_roi", "mask_probs_roi", "available_channels", "detection_source",
                 "frame_indices", "frame_counts", "detection_indices", "source_crop_row_ids",
                 "source_acquisition_frame_index", "source_refined_row_ids", "instance_key"):
        if name in seed:
            older.create_array(name, data=np.asarray(seed[name][:]))
    skip = {"method", "run_semantics", "seed_validity_contract", "seed_payload_sha256"}
    older.attrs.update({k: v for k, v in seed.attrs.items() if k not in skip and not k.startswith("palette_run")})
    older.attrs["method"] = "older_subject_masks_v0"
    review_mod.prepare_refined_subject_run(root, subject_run="older_body", refined_run="older_body_review",
                                           components=["subject_body"])
    parent = root["refined_subject_masks_runs"]
    review_mod.apply_component_review_status(
        parent, "older_body_review", parent["older_body_review"], component_name="subject_body",
        state="approved", method="manual", intended_use="training", reviewer="reviewer", notes=None,
        zarr_path=str(store),
    )
    return "older_body_review"


def test_an_assembled_seeded_run_with_its_validity_stripped_is_refused(chain_store, scratch):
    """642's own recognition (array, record or method) accepted this as ordinary masks."""

    _seeded_and_approved(chain_store)
    body = _older_body_run(chain_store)
    assemble_refined_subject_masks(
        chain_store, body_refined_run=body, eye_refined_run=EDIT_RUN, swim_refined_run=EDIT_RUN,
        refined_run="assembled_review", promote_source_review=True,
    )
    root = zarr.open_group(str(chain_store), mode="r+", use_consolidated=False)
    run = root["refined_subject_masks_runs/assembled_review"]
    assert list(run.attrs["mask_labels"]) == list(SEED_LABELS)
    del run["seed_valid"]
    del run.attrs["seed_validity"]
    # Nothing 642's rule looks at still names a seed:
    assert "seed_valid" not in run and "seed_validity" not in run.attrs
    for key in ("method", "source_subject_mask_method"):
        assert not str(run.attrs.get(key) or "").startswith(_SEED_METHOD_PREFIX)
    _main_mask_supervision(run, list(SEED_LABELS), int(run["masks_roi"].shape[0]))  # 642: ordinary masks
    from fisheye.training.native_mask_tail_review import generate_native_mask_review

    with pytest.raises(ValueError, match="made from a mask seed but carries no valid seed validity"):
        generate_native_mask_review(archive=chain_store, mask_run="assembled_review", version="v1",
                                    scratch_root=scratch, head_source="masks")


def test_a_part_marked_absent_is_supervised_and_the_binding_records_the_marks(chain_store, scratch):
    """The absent mark (docs/design/2026-12-24-mask-absent-mark) reaches the native tail through the shared rule."""

    from fisheye.shared import subject_mask_seed_validity as sv

    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    group = zarr.open_group(str(chain_store), mode="r+", use_consolidated=False)[
        f"refined_subject_masks_runs/{EDIT_RUN}"]
    labels = list(group.attrs["mask_labels"])
    n = int(group["masks_roi"].shape[0])
    with pytest.raises(ValueError, match="Partially supervised mask rows are not accepted"):
        native._mask_supervision(group, labels, n)
    mask = np.asarray(group["masks_roi"][1, labels.index("eye_left")])
    assert not mask.any()
    sv.write_marked_absent(group, component_name="eye_left", rows=[1], masks=mask[np.newaxis], flags=[True])

    supervised, record = native._mask_supervision(group, labels, n)
    assert supervised.all()
    assert record["rule"] == sv.MARKED_ABSENT_RULE
    assert record["marked_absent_sha256"] == _main_bool_matrix_sha256(np.asarray(group["marked_absent"][:]))
    # Without the marks the record is 642's, key for key.
    old_keys = {"rule", "seed_validity", "seed_valid_sha256", "edit_applied_sha256"}
    assert set(record) == old_keys | {"marked_absent_sha256"}

    # A mark withdrawn leaves the array, all false: the record is 642's again and the row is unsupervised.
    sv.write_marked_absent(group, component_name="eye_left", rows=[1])
    _draw(chain_store, 1, "eye_left")
    (new, new_record), (old, old_record) = _both(group)
    np.testing.assert_array_equal(new, old)
    assert _canonical(new_record) == _canonical(old_record)
