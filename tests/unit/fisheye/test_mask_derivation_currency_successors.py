"""After a mask-Apply successor, the old version is outdated and the successor current.

Runs the real publisher (``regenerate_training_tail_version``) for every
successor format (v1, v2, v3) on recovered and native archives, and a real
HTTP mask Apply.
"""

import numpy as np
import pytest
import zarr

from fisheye.training.mask_derivation_currency import (
    CURRENT,
    OUTDATED,
    check_mask_derivation,
)
from fisheye.training.reviewed_keypoint_selection import (
    ReviewedKeypointSelectionError,
    build_reviewed_run_selection,
    select_reviewed_keypoint_run,
)
from fisheye.tune import keypoint_review_backend as editor
from tests.unit.fisheye.mask_tail_apply_refresh_cases import (  # noqa: F401
    refresh,
    reviewed_archive,
    successor_format,
)


def _root(path):
    return zarr.open_group(str(path), mode="r", use_consolidated=False)


def _approve(path, run):
    session = editor.resolve_review_session(str(path), refined_run=run, include_all=True)
    editor.apply_review_status(
        session, state="approved", method="manual", intended_use="training", reviewer="r"
    )


def _set_review_state(path, run, state):
    session = editor.resolve_review_session(str(path), refined_run=run, include_all=True)
    editor.apply_review_status(
        session, state=state, method="manual", intended_use="training", reviewer="r"
    )


def _selected(path):
    root = _root(path)
    chosen, _ = select_reviewed_keypoint_run(
        root, skeleton_id="pose_skel_head_tail11_fins_v2", zarr_path=path
    )
    return build_reviewed_run_selection(root, zarr_path=path, run=chosen)["run"]["refined_run"]


def test_successor_is_current_and_the_old_version_outdated(reviewed_archive, successor_format):
    path, root, initial = reviewed_archive
    old = initial["paths"]["pose_edit"].split("/")[1]
    # The fixture applied a body edit to row 1 of the old version's masks.
    before = check_mask_derivation(_root(path), old)
    assert before.status == OUTDATED
    assert [(r.roi_idx, r.channels) for r in before.outdated_rows] == [(1, ("subject_body",))]
    _approve(path, old)
    with pytest.raises(ReviewedKeypointSelectionError, match=f"{old}.*is outdated"):
        _selected(path)

    result = refresh(reviewed_archive)
    new = result["paths"]["pose_edit"].split("/")[1]
    assert check_mask_derivation(_root(path), old).status == OUTDATED
    after = check_mask_derivation(_root(path), new)
    assert after.status == CURRENT
    proof = result["source_bindings"]["mask_apply_refresh"]
    assert after.compared_runs == (result["paths"]["mask_edit"], proof["source_mask_run"])
    # The successor is exported once approved and the old one is not.
    _set_review_state(path, old, "needs_review")
    _approve(path, new)
    assert _selected(path) == new

    # A later derivation-channel edit on the run the successor was taken from
    # makes the successor outdated too; an edit to another channel does not.
    mask = zarr.open_group(str(path), mode="a", use_consolidated=False)[initial["paths"]["mask_edit"]]
    labels = list(mask.attrs["mask_labels"])
    eyes = np.asarray(mask["masks_roi"][0, labels.index("eyes_union")])
    eyes[0, 0] = 1
    mask["masks_roi"][0, labels.index("eyes_union")] = eyes
    assert check_mask_derivation(_root(path), new).status == CURRENT
    swim = np.asarray(mask["masks_roi"][0, labels.index("swim_bladder")])
    swim[0, 0] = 1
    mask["masks_roi"][0, labels.index("swim_bladder")] = swim
    later = check_mask_derivation(_root(path), new)
    assert later.status == OUTDATED
    assert [(r.roi_idx, r.channels, r.against_runs) for r in later.outdated_rows] == [
        (0, ("swim_bladder",), (proof["source_mask_run"],))
    ]


def test_geometry_upgrade_rows_copied_from_earlier_masks_are_outdated(reviewed_archive):
    from fisheye.shared.detect_reason_codec import read_reason_labels, write_reason_columns
    from fisheye.training.mask_tail_apply_refresh import upgrade_training_tail_geometry_version

    path, root, initial = reviewed_archive
    old = root[initial["paths"]["pose_edit"]]
    reasons = read_reason_labels(old)
    reasons[1] = str(reasons[1]) + "|tail_derivation_failed:snout_extension_too_long"
    write_reason_columns(old, reasons, chunk_size=2, overwrite=True)
    # Row 0 is not a target; its masks change, but the upgrade copies its
    # labels from the earlier seed unchanged.
    root[initial["paths"]["mask_edit"]]["masks_roi"][0, 0, 1, 1] = 1
    result = upgrade_training_tail_geometry_version(
        archive=path,
        refined_mask_run=initial["paths"]["mask_edit"].split("/")[1],
        refined_keypoint_run=initial["paths"]["pose_edit"].split("/")[1],
        upgrade_id="explicit-upgrade",
        expected_mask_revision=1,
        target_rows=[1],
    )
    kept = result["source_bindings"]["mask_apply_refresh"]["geometry_upgrade"]["non_target_mask_changed_rows"]
    assert list(kept) == ["0"]
    check = check_mask_derivation(_root(path), result["paths"]["pose_edit"].split("/")[1])
    assert check.status == OUTDATED
    assert [(r.roi_idx, r.channels) for r in check.outdated_rows] == [(0, ("subject_body",))]
