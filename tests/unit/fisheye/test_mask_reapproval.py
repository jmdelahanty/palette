"""Re-approving an outdated mask-derived version against its corrected masks.

Real generator, editor, mask edits, status writers, selection and export
discovery on ``tmp_path`` stores (fixtures from the currency tests).
"""

import hashlib
import json
import re

import numpy as np
import pytest
import zarr

from fisheye.shared.keypoint_review_state import (
    MASK_REAPPROVAL_KEY,
    KeypointReviewStateError,
    write_keypoint_mask_reapproval,
    write_keypoint_review_status,
)
from fisheye.training import mask_derivation_currency as currency
from fisheye.training.mask_derivation_currency import (
    CURRENT,
    NOT_APPLICABLE,
    OUTDATED,
    ROW_PIXEL_DIGEST_RULE,
    UNVERIFIABLE,
    MaskReapprovalError,
    OutdatedMaskDerivationError,
    check_mask_derivation,
    mask_derivation_row_digests,
    reapprove_mask_derived_rows,
    refusal_message,
    require_current_mask_derivation,
)
from fisheye.training.reviewed_keypoint_selection import ReviewedKeypointSelectionError
from fisheye.tune import keypoint_review_backend as editor
from fisheye.utils import set_keypoint_review_status
from fisheye.utils.export_keypoint_training_zarr import _discover_merge_sources
from tests.unit.fisheye.mask_tail_apply_refresh_cases import (  # noqa: F401
    refresh,
    reviewed_archive,
)
from tests.unit.fisheye.native_mask_head_fixtures import NAMED_EYE_LABELS, build_native_store
from tests.unit.fisheye.test_mask_derivation_currency import (  # noqa: F401
    BODY,
    LEFT,
    MAIN_SELECTION_SHA256,
    RIGHT,
    SWIM,
    _approved_version,
    _manifest,
    _root,
    _selection,
    _selection_digest,
    keypoint_version,
    mask_version,
    scratch,
)

STATUS = "keypoint_review_status"


def _paint(path, run_path, row, channel, y, x):
    """Flip one pixel of one channel of one row of an editable mask run."""
    masks = _root(path, "a")[run_path]["masks_roi"]
    current = np.asarray(masks[row, channel])
    current[y, x] = 1 - current[y, x]
    masks[row, channel] = current


def _status(path, run):
    return dict(_root(path)[f"refined_keypoints_runs/{run}"].attrs[STATUS])


def _served(path, run, rows=None):
    root = _root(path)
    if rows is None:
        rows = [row.roi_idx for row in check_mask_derivation(root, run).outdated_rows]
    return mask_derivation_row_digests(root, run, rows)


def _reapprove(path, run, served=None, reviewer="second-reviewer"):
    served = _served(path, run) if served is None else served
    return reapprove_mask_derived_rows(
        _root(path, "a"), run, reviewer=reviewer, served_digests=served
    )


def _set_state(path, run, state):
    session = editor.resolve_review_session(str(path), refined_run=run, include_all=True)
    editor.apply_review_status(
        session, state=state, method="manual", intended_use="training", reviewer="r"
    )


def _discover(path, run):
    manifest = _manifest(path, keypoint_run="absent", annotation_run=run)
    try:
        _discover_merge_sources(manifest, expected_input_format="gray", row_gate_policy="raw_success")
    except OutdatedMaskDerivationError:
        raise
    except ValueError:
        # A later, unrelated check may stop this minimal manifest; the mask
        # derivation check has already passed.
        pass


def test_reapproving_every_outdated_row_makes_the_version_exportable(keypoint_version):
    path, result, run = keypoint_version
    edit = result["paths"]["mask_edit"]
    _paint(path, edit, 2, BODY, 5, 5)
    _paint(path, edit, 0, SWIM, 7, 9)
    before = _status(path, run)
    with pytest.raises(OutdatedMaskDerivationError):
        _discover(path, run)

    record = _reapprove(path, run)
    print(json.dumps(record, indent=2))
    assert record["schema_id"] == "palette.keypoint_review.mask_reapproval"
    assert record["schema_version"] == 1
    assert record["digest_rule"] == ROW_PIXEL_DIGEST_RULE
    assert record["head_source"] == "keypoints"
    assert record["channels"] == ["subject_body", "swim_bladder"]
    assert record["sealed_mask_run"] == result["paths"]["mask"]
    assert [row["roi_idx"] for row in record["rows"]] == [0, 2]
    assert all(list(row["runs"]) == [edit] for row in record["rows"])
    assert all(row["reapproved_by"] == "second-reviewer" for row in record["rows"])
    assert record["rows"][0]["reapproved_at_utc"] == record["rows"][1]["reapproved_at_utc"]
    assert "reapproved_by" not in record and "reapproved_at_utc" not in record
    after = _status(path, run)
    assert {k: v for k, v in after.items() if k != MASK_REAPPROVAL_KEY} == before
    assert after[MASK_REAPPROVAL_KEY] == record

    check = require_current_mask_derivation(_root(path), run)
    assert check.status == CURRENT and check.exportable
    assert check.reason == "current; 2 row(s) re-approved against corrected masks"
    assert check.outdated_rows == ()
    assert [(r.roi_idx, r.channels) for r in check.reapproved_rows] == [
        (0, ("swim_bladder",)), (2, ("subject_body",))
    ]
    data = check.as_dict()
    assert data["reapproved_row_count"] == 2 and data["outdated_row_count"] == 0
    # Both export callers accept it. The selection carries the record in its
    # review status and is otherwise the same as for an unedited version.
    selection = _selection(path)
    assert selection["run"]["review_status"].pop(MASK_REAPPROVAL_KEY) == record
    assert _selection_digest(path, selection) == MAIN_SELECTION_SHA256
    _discover(path, run)


def test_rows_served_must_be_exactly_the_outdated_rows(keypoint_version):
    path, result, run = keypoint_version
    edit = result["paths"]["mask_edit"]
    _paint(path, edit, 2, BODY, 5, 5)
    _paint(path, edit, 0, BODY, 5, 5)
    served = _served(path, run)
    with pytest.raises(MaskReapprovalError, match=r"not re-approved: \[0\]; not outdated: \[\]"):
        _reapprove(path, run, {2: served[2]})
    extra = {**served, **_served(path, run, [1])}
    with pytest.raises(MaskReapprovalError, match=r"not re-approved: \[\]; not outdated: \[1\]"):
        _reapprove(path, run, extra)
    with pytest.raises(MaskReapprovalError, match=r"rows \[2\] do not name exactly"):
        _reapprove(path, run, {0: served[0], 2: {**served[2], "refined_subject_masks_runs/x": "0" * 64}})
    # JSON object keys (strings) are accepted as row indices.
    assert MASK_REAPPROVAL_KEY not in _status(path, run)
    _reapprove(path, run, {str(k): v for k, v in served.items()})
    assert check_mask_derivation(_root(path), run).status == CURRENT


def test_a_served_digest_that_no_longer_matches_is_refused(keypoint_version):
    path, result, run = keypoint_version
    edit = result["paths"]["mask_edit"]
    _paint(path, edit, 2, BODY, 5, 5)
    _paint(path, edit, 1, BODY, 5, 5)
    served = _served(path, run)
    # The masks change after the reviewer was shown them.
    _paint(path, edit, 2, BODY, 6, 6)
    with pytest.raises(MaskReapprovalError, match=r"masks of rows \[2\] changed after"):
        _reapprove(path, run, served)
    with pytest.raises(MaskReapprovalError, match=r"masks of rows \[1, 2\] changed after"):
        _reapprove(path, run, {row: {edit: "0" * 64} for row in (1, 2)})
    assert MASK_REAPPROVAL_KEY not in _status(path, run)
    _reapprove(path, run)
    assert check_mask_derivation(_root(path), run).status == CURRENT


def test_a_later_edit_refuses_only_the_edited_row(keypoint_version):
    path, result, run = keypoint_version
    edit = result["paths"]["mask_edit"]
    _paint(path, edit, 2, BODY, 5, 5)
    _paint(path, edit, 0, SWIM, 7, 9)
    _reapprove(path, run)
    # A re-approved row edited again is outdated again; the other stays accepted.
    _paint(path, edit, 2, BODY, 6, 6)
    check = check_mask_derivation(_root(path), run)
    assert check.status == OUTDATED
    assert [r.roi_idx for r in check.outdated_rows] == [2]
    assert [r.roi_idx for r in check.reapproved_rows] == [0]
    message = refusal_message(check)
    assert "in 1 row(s): roi 2 (frame 23: subject_body)" in message
    assert "1 other row(s) were re-approved against the corrected masks" in message
    with pytest.raises(ReviewedKeypointSelectionError, match="roi 2"):
        _selection(path)
    with pytest.raises(OutdatedMaskDerivationError, match="roi 2"):
        _discover(path, run)
    # Re-approving that row keeps the earlier row's entry unchanged.
    first = _status(path, run)[MASK_REAPPROVAL_KEY]
    second = _reapprove(path, run, reviewer="third-reviewer")
    assert [row["roi_idx"] for row in second["rows"]] == [0, 2]
    assert second["rows"][0] == first["rows"][0]
    assert second["rows"][1] != first["rows"][1]
    assert second["rows"][1]["reapproved_by"] == "third-reviewer"
    assert check_mask_derivation(_root(path), run).status == CURRENT


def test_a_second_reviewer_leaves_the_first_reviewers_rows_unchanged(keypoint_version):
    path, result, run = keypoint_version
    edit = result["paths"]["mask_edit"]
    _paint(path, edit, 0, BODY, 5, 5)
    _paint(path, edit, 2, SWIM, 7, 9)
    _reapprove(path, run, reviewer="first-reviewer")
    first_bytes = json.dumps(_status(path, run)[MASK_REAPPROVAL_KEY]["rows"], sort_keys=True).encode()
    # Row 1 is corrected later; a second reviewer re-approves it.
    _paint(path, edit, 1, BODY, 3, 3)
    check = check_mask_derivation(_root(path), run)
    assert [r.roi_idx for r in check.outdated_rows] == [1]
    assert [r.roi_idx for r in check.reapproved_rows] == [0, 2]
    record = _reapprove(path, run, reviewer="second-reviewer")
    print(json.dumps(record, indent=2))
    assert [(r["roi_idx"], r["reapproved_by"]) for r in record["rows"]] == [
        (0, "first-reviewer"), (1, "second-reviewer"), (2, "first-reviewer")
    ]
    kept = [r for r in record["rows"] if r["roi_idx"] != 1]
    assert json.dumps(kept, sort_keys=True).encode() == first_bytes
    stored = _status(path, run)[MASK_REAPPROVAL_KEY]
    assert stored == record
    assert json.dumps([r for r in stored["rows"] if r["roi_idx"] != 1], sort_keys=True).encode() == first_bytes
    # Export accepts both reviewers' rows, through both callers.
    check = require_current_mask_derivation(_root(path), run)
    assert check.reason == "current; 3 row(s) re-approved against corrected masks"
    assert [r.roi_idx for r in check.reapproved_rows] == [0, 1, 2]
    _selection(path)
    _discover(path, run)

    # A first-reviewer row corrected again is not carried: it is outdated and
    # is recorded under whoever re-approves it now.
    _paint(path, edit, 2, SWIM, 8, 9)
    check = check_mask_derivation(_root(path), run)
    assert [r.roi_idx for r in check.outdated_rows] == [2]
    assert [r.roi_idx for r in check.reapproved_rows] == [0, 1]
    with pytest.raises(MaskReapprovalError, match=r"not re-approved: \[2\]"):
        _reapprove(path, run, {}, reviewer="third-reviewer")
    third = _reapprove(path, run, reviewer="third-reviewer")
    by_row = {r["roi_idx"]: r for r in third["rows"]}
    assert by_row[2]["reapproved_by"] == "third-reviewer"
    assert by_row[2]["runs"] != {r["roi_idx"]: r for r in record["rows"]}[2]["runs"]
    assert by_row[2]["reapproved_at_utc"] > by_row[0]["reapproved_at_utc"]
    assert [by_row[0], by_row[1]] == [r for r in record["rows"] if r["roi_idx"] in (0, 1)]
    assert require_current_mask_derivation(_root(path), run).status == CURRENT


def test_an_edit_to_a_row_never_outdated_refuses_only_that_row(keypoint_version):
    path, result, run = keypoint_version
    edit = result["paths"]["mask_edit"]
    _paint(path, edit, 2, BODY, 5, 5)
    _reapprove(path, run)
    _paint(path, edit, 1, SWIM, 3, 3)
    check = check_mask_derivation(_root(path), run)
    assert check.status == OUTDATED
    assert [(r.roi_idx, r.channels) for r in check.outdated_rows] == [(1, ("swim_bladder",))]
    assert [r.roi_idx for r in check.reapproved_rows] == [2]
    # Re-approval now covers row 1 only and carries row 2.
    with pytest.raises(MaskReapprovalError, match=r"not outdated: \[2\]"):
        _reapprove(path, run, _served(path, run, [1, 2]))
    record = _reapprove(path, run)
    assert [row["roi_idx"] for row in record["rows"]] == [1, 2]
    check = check_mask_derivation(_root(path), run)
    assert check.status == CURRENT and len(check.reapproved_rows) == 2


def test_restored_pixels_need_no_reapproval_and_a_current_version_cannot_be_reapproved(keypoint_version):
    path, result, run = keypoint_version
    with pytest.raises(MaskReapprovalError, match="it is current"):
        _reapprove(path, run, {})
    edit = result["paths"]["mask_edit"]
    _paint(path, edit, 2, BODY, 5, 5)
    _reapprove(path, run)
    _paint(path, edit, 2, BODY, 5, 5)  # restored: the record now changes nothing
    check = check_mask_derivation(_root(path), run)
    assert check.status == CURRENT and check.reason == "derivation channels unchanged"
    assert check.reapproved_rows == ()


def _tamper(path, run, **changes):
    attrs = _root(path, "a")[f"refined_keypoints_runs/{run}"].attrs
    status = dict(attrs[STATUS])
    status[MASK_REAPPROVAL_KEY] = {**status[MASK_REAPPROVAL_KEY], **changes}
    write_keypoint_review_status(attrs, status)


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"schema_version": 2}, r"unknown schema \('palette.keypoint_review.mask_reapproval' version 2\)"),
        ({"schema_version": True}, "unknown schema"),
        ({"schema_id": "other"}, "unknown schema"),
        ({"digest_rule": "palette.mask_derivation_row_pixels.v2"}, "unknown digest rule"),
        ({"rows": []}, "malformed: rows is not a non-empty list"),
        ({"reapproved_by": "r"}, r"malformed: fields differ \(missing \[\], unexpected \['reapproved_by'\]\)"),
    ],
    ids=["version", "bool-version", "schema-id", "digest-rule", "no-rows", "record-level-reviewer"],
)
def test_an_unknown_or_malformed_record_is_unverifiable(keypoint_version, changes, reason):
    path, result, run = keypoint_version
    _paint(path, result["paths"]["mask_edit"], 2, BODY, 5, 5)
    _reapprove(path, run)
    _tamper(path, run, **changes)
    check = check_mask_derivation(_root(path), run)
    assert check.status == UNVERIFIABLE and not check.exportable
    assert check.reason.startswith("the mask re-approval record")
    assert re.search(reason, check.reason)
    with pytest.raises(ReviewedKeypointSelectionError, match="cannot be checked"):
        _selection(path)
    with pytest.raises(OutdatedMaskDerivationError, match="cannot be checked"):
        _discover(path, run)
    # It blocks re-approval too, until an ordinary status write drops it.
    with pytest.raises(MaskReapprovalError, match="unverifiable"):
        _reapprove(path, run, _served(path, run, [2]))
    # On a version whose rows are all unchanged, a record changes nothing.
    _paint(path, result["paths"]["mask_edit"], 2, BODY, 5, 5)
    assert check_mask_derivation(_root(path), run).status == CURRENT


def test_a_record_for_another_derivation_accepts_no_rows(keypoint_version):
    path, result, run = keypoint_version
    _paint(path, result["paths"]["mask_edit"], 2, BODY, 5, 5)
    _reapprove(path, run)
    _tamper(path, run, channels=["subject_body", "swim_bladder", "eye_left", "eye_right"])
    check = check_mask_derivation(_root(path), run)
    assert check.status == OUTDATED and [r.roi_idx for r in check.outdated_rows] == [2]
    assert "made for another derivation" in check.reason
    _tamper(path, run, channels=["subject_body", "swim_bladder"], sealed_mask_run="subject_mask_runs/x")
    assert check_mask_derivation(_root(path), run).status == OUTDATED


def test_writer_refuses_unless_approved_and_validates_the_record(keypoint_version):
    path, result, run = keypoint_version
    _paint(path, result["paths"]["mask_edit"], 2, BODY, 5, 5)
    served = _served(path, run)
    _set_state(path, run, "needs_review")
    with pytest.raises(MaskReapprovalError, match="review state is 'needs_review', not 'approved'"):
        _reapprove(path, run, served)
    assert MASK_REAPPROVAL_KEY not in _status(path, run)
    _set_state(path, run, "approved")
    record = _reapprove(path, run, served)

    attrs = {STATUS: {"state": "approved", "reviewer": "r", "notes": "kept"}}
    stored = write_keypoint_mask_reapproval(attrs, record)
    assert stored == {"state": "approved", "reviewer": "r", "notes": "kept", MASK_REAPPROVAL_KEY: record}
    for state in ("pending", "rejected", None):
        with pytest.raises(KeypointReviewStateError, match="keeps an existing approval"):
            write_keypoint_mask_reapproval({STATUS: {"state": state}}, record)
    with pytest.raises(KeypointReviewStateError, match="keeps an existing approval"):
        write_keypoint_mask_reapproval({}, record)
    row = record["rows"][0]
    bad = [
        {k: v for k, v in record.items() if k != "head_source"},
        {**record, "extra": 1},
        # Record-level attribution is an unknown key: attribution is per row.
        {**record, "reapproved_by": "r"},
        {**record, "reapproved_at_utc": row["reapproved_at_utc"]},
        {**record, "rows": [{**row, "roi_idx": True}]},
        {**record, "rows": [{**row, "runs": {"r": "abc"}}]},
        {**record, "rows": record["rows"] * 2},
        {**record, "rows": [{k: v for k, v in row.items() if k != "reapproved_by"}]},
        {**record, "rows": [{k: v for k, v in row.items() if k != "reapproved_at_utc"}]},
        {**record, "rows": [{**row, "reapproved_by": " "}]},
        {**record, "rows": [{**row, "reapproved_at_utc": "2026-12-23T10:00:00+05:00"}]},
        {**record, "rows": [{**row, "reapproved_at_utc": "2026-12-23T10:00:00"}]},
        {**record, "rows": [{**row, "reapproved_at_utc": "yesterday"}]},
        {**record, "channels": ["subject_body", "subject_body"]},
        {**record, "sealed_mask_run": "refined_subject_masks_runs/x"},
    ]
    for malformed in bad:
        with pytest.raises(KeypointReviewStateError, match="Malformed mask re-approval record"):
            write_keypoint_mask_reapproval(
                {STATUS: {"state": "approved"}}, malformed
            )


def test_ordinary_status_writes_drop_the_reapproval(keypoint_version):
    path, result, run = keypoint_version
    _paint(path, result["paths"]["mask_edit"], 2, BODY, 5, 5)
    _reapprove(path, run)
    assert check_mask_derivation(_root(path), run).status == CURRENT
    # The labeling backend's review-status path, even approving again.
    _set_state(path, run, "approved")
    assert MASK_REAPPROVAL_KEY not in _status(path, run)
    assert check_mask_derivation(_root(path), run).status == OUTDATED
    with pytest.raises(ReviewedKeypointSelectionError, match="is outdated"):
        _selection(path)
    # The command-line status setter.
    _reapprove(path, run)
    assert check_mask_derivation(_root(path), run).status == CURRENT
    set_keypoint_review_status.main(
        [str(path), "--refined-run", run, "--state", "approved", "--no-latest"]
    )
    assert _status(path, run)["state"] == "approved"
    assert MASK_REAPPROVAL_KEY not in _status(path, run)
    with pytest.raises(OutdatedMaskDerivationError, match="is outdated"):
        _discover(path, run)


def test_eye_edits_matter_only_for_a_mask_head_version(keypoint_version, mask_version):
    path, result, run = keypoint_version
    _paint(path, result["paths"]["mask_edit"], 1, LEFT, 26, 58)
    assert check_mask_derivation(_root(path), run).status == CURRENT
    with pytest.raises(MaskReapprovalError, match="it is current"):
        _reapprove(path, run, _served(path, run, [1]))

    mpath, mresult, mrun = mask_version
    _paint(mpath, mresult["paths"]["mask_edit"], 1, LEFT, 26, 58)
    _paint(mpath, mresult["paths"]["mask_edit"], 0, RIGHT, 26, 70)
    record = _reapprove(mpath, mrun)
    assert record["head_source"] == "masks"
    assert record["channels"] == ["subject_body", "swim_bladder", "eye_left", "eye_right"]
    check = require_current_mask_derivation(_root(mpath), mrun)
    assert [(r.roi_idx, r.channels) for r in check.reapproved_rows] == [
        (0, ("eye_right",)), (1, ("eye_left",))
    ]
    _selection(mpath)


def test_a_version_taken_from_another_editable_run_compares_both(tmp_path, scratch):
    path = build_native_store(tmp_path / "masks.zarr", with_pose=False)
    first, first_run = _approved_version(path, "m1", scratch, head_source="masks")
    source = first["paths"]["mask_edit"]
    second, run = _approved_version(
        path, "m2", scratch, head_source="masks", refined_mask_run=source.split("/")[1]
    )
    own = second["paths"]["mask_edit"]
    assert check_mask_derivation(_root(path), run).compared_runs == (own, source)
    _paint(path, source, 0, LEFT, 26, 58)
    check = check_mask_derivation(_root(path), run)
    assert check.status == OUTDATED
    assert [(r.roi_idx, r.against_runs) for r in check.outdated_rows] == [(0, (source,))]
    served = _served(path, run)
    assert list(served[0]) == [own, source]
    record = _reapprove(path, run, served)
    assert list(record["rows"][0]["runs"]) == [own, source]
    assert require_current_mask_derivation(_root(path), run).status == CURRENT
    # An edit to the same row in the version's own run refuses it again.
    _paint(path, own, 0, BODY, 5, 5)
    check = check_mask_derivation(_root(path), run)
    assert check.status == OUTDATED and [r.roi_idx for r in check.outdated_rows] == [0]
    assert check.outdated_rows[0].against_runs == tuple(sorted((own, source)))


def test_a_mask_apply_successor_is_reapproved_against_both_runs(reviewed_archive):
    path, root, initial = reviewed_archive
    result = refresh(reviewed_archive)
    run = result["paths"]["pose_edit"].split("/")[1]
    _set_state(path, run, "approved")
    source = result["source_bindings"]["mask_apply_refresh"]["source_mask_run"]
    mask = zarr.open_group(str(path), mode="a", use_consolidated=False)[source]
    swim = list(mask.attrs["mask_labels"]).index("swim_bladder")
    _paint(path, source, 0, swim, 1, 1)
    check = check_mask_derivation(_root(path), run)
    assert check.status == OUTDATED and len(check.compared_runs) == 2
    record = _reapprove(path, run)
    assert set(record["rows"][0]["runs"]) == set(check.compared_runs)
    assert check_mask_derivation(_root(path), run).status == CURRENT


def test_runs_that_are_not_mask_derived_are_unaffected(keypoint_version):
    path, result, run = keypoint_version
    root = _root(path)
    for name in ("pose", "missing_run"):
        assert check_mask_derivation(root, name).status == NOT_APPLICABLE
        with pytest.raises(MaskReapprovalError, match="not_applicable"):
            mask_derivation_row_digests(root, name, [0])
        with pytest.raises(MaskReapprovalError, match="not_applicable"):
            reapprove_mask_derived_rows(_root(path, "a"), name, reviewer="r", served_digests={})
    with pytest.raises(MaskReapprovalError, match="outside the version's 3 rows"):
        mask_derivation_row_digests(root, run, [3])
    with pytest.raises(MaskReapprovalError, match="not a row index"):
        mask_derivation_row_digests(root, run, ["1"])
    assert mask_derivation_row_digests(root, run, []) == {}


def test_versions_without_a_record_answer_exactly_as_before(keypoint_version):
    """Main's answer on the existing fixtures, plus the two empty fields."""
    path, result, run = keypoint_version
    sealed, edit = result["paths"]["mask"], result["paths"]["mask_edit"]
    common = {
        "run": run, "head_source": "keypoints", "channels": ["subject_body", "swim_bladder"],
        "sealed_mask_run": sealed, "compared_runs": [edit],
    }
    assert check_mask_derivation(_root(path), run).as_dict() == {
        "status": "current", "reason": "derivation channels unchanged", **common,
        "changed_channels": [], "outdated_row_count": 0, "outdated_rows": [],
        "reapproved_row_count": 0, "reapproved_rows": [],
    }
    _paint(path, edit, 2, BODY, 0, 0)
    check = check_mask_derivation(_root(path), run)
    assert check.as_dict() == {
        "status": "outdated", "reason": "masks the labels were derived from have since been corrected",
        **common, "changed_channels": ["subject_body"], "outdated_row_count": 1,
        "outdated_rows": [{
            "roi_idx": 2, "frame_indices": 23, "source_crop_row_ids": 2,
            "source_training_crop_row_ids": 1, "channels": ["subject_body"],
            "against_runs": [edit],
        }],
        "reapproved_row_count": 0, "reapproved_rows": [],
    }
    assert refusal_message(check) == (
        f"Refined keypoint run {run!r} is outdated: its labels were derived from masks that "
        "have since been corrected (subject_body) in 1 row(s): roi 2 (frame 23: subject_body). "
        f"Compared {sealed} with {edit}. Remake the version from the corrected masks (a mask "
        "Apply in the labeling web app publishes a successor through "
        "fisheye.training.mask_tail_apply_refresh; otherwise run "
        "fisheye.training.native_mask_tail_review or fisheye.training.recover_merged_subject_masks "
        "with --refined-mask-run), approve its labels again against the corrected masks (this is "
        "done in the labeling web app), or give this run another review state."
    )


def test_the_digest_binds_rule_channels_and_shape():
    pixels = np.zeros((2, 4, 4), np.uint8)
    digest = currency._row_pixel_digest(pixels, ("subject_body", "swim_bladder"))
    header = json.dumps(
        {"channels": ["subject_body", "swim_bladder"], "dtype": "uint8",
         "rule": ROW_PIXEL_DIGEST_RULE, "shape": [2, 4, 4]},
        sort_keys=True, separators=(",", ":"),
    )
    assert digest == hashlib.sha256(header.encode() + b"\n" + pixels.tobytes()).hexdigest()
    assert digest != currency._row_pixel_digest(pixels, ("subject_body", "eye_left"))
    assert digest != currency._row_pixel_digest(np.zeros((2, 2, 8), np.uint8), ("subject_body", "swim_bladder"))
    assert digest == currency._row_pixel_digest(pixels.astype(bool), ("subject_body", "swim_bladder"))
    with pytest.raises(MaskReapprovalError, match="not uint8 values"):
        currency._row_pixel_digest(pixels.astype(np.int16) - 1, ("subject_body", "swim_bladder"))


class _CountingMasks:
    """A masks_roi stand-in that records each read."""

    def __init__(self, values, chunk_rows):
        self.values, self.chunks, self.reads = values, (chunk_rows,) + values.shape[1:], []
        outer = self

        class _O:
            def __getitem__(self, key):
                outer.reads.append(key)
                rows, channels = key
                return outer.values[rows][:, channels]

        self.oindex = _O()


@pytest.mark.parametrize("chunk_rows", [1, 4])
def test_digests_read_only_chunks_holding_requested_rows(chunk_rows):
    labels = ("eye_left", "subject_body", "swim_bladder")
    values = np.random.default_rng(0).integers(0, 2, (10, 3, 4, 4), dtype=np.uint8)
    masks = _CountingMasks(values, chunk_rows)
    digests = currency._read_row_digests(masks, labels, ("subject_body", "swim_bladder"), [9, 1, 2])
    expected_reads = (
        [(slice(1, 2), [1, 2]), (slice(2, 3), [1, 2]), (slice(9, 10), [1, 2])]
        if chunk_rows == 1
        else [(slice(1, 3), [1, 2]), (slice(9, 10), [1, 2])]
    )
    assert masks.reads == expected_reads
    for row in (1, 2, 9):
        assert digests[row] == currency._row_pixel_digest(values[row, 1:], ("subject_body", "swim_bladder"))
