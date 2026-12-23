"""Training export refuses a mask-derived keypoint version whose masks were corrected.

Real generator, editor, selection and export discovery on ``tmp_path`` stores.
"""

import json
import hashlib
import shutil
import time

import numpy as np
import pytest
import zarr

from fisheye.training import native_mask_tail_review as native
from fisheye.training.mask_derivation_currency import (
    CURRENT,
    NOT_APPLICABLE,
    OUTDATED,
    UNVERIFIABLE,
    OutdatedMaskDerivationError,
    check_mask_derivation,
    derivation_head_source,
    require_current_mask_derivation,
)
from fisheye.training.reviewed_keypoint_selection import (
    ReviewedKeypointSelectionError,
    build_reviewed_run_selection,
    select_reviewed_keypoint_run,
)
from fisheye.tune import keypoint_review_backend as editor
from fisheye.utils.export_keypoint_training_zarr import _discover_merge_sources
from tests.unit.fisheye.native_mask_head_fixtures import (
    NAMED_EYE_LABELS,
    build_native_store,
)

BODY, SWIM, LEFT, RIGHT = (NAMED_EYE_LABELS.index(n) for n in (
    "subject_body", "swim_bladder", "eye_left", "eye_right"))
# build_reviewed_run_selection output for the approved keypoint-sourced
# version below, computed on unmodified main (33ecd3c41 + #632, ff63b168c)
# with the archive path and review timestamps normalized.
MAIN_SELECTION_SHA256 = "e753723f026ae6b18d6a901eef1e261a34dcf78089c2ea633c3b348029bbdb19"


@pytest.fixture
def scratch(tmp_path):
    path = tmp_path / "scratch"
    path.mkdir()
    return path


def _approved_version(path, version, scratch, **kwargs):
    result = native.generate_native_mask_review(
        archive=path, mask_run="masks", version=version, apply=True,
        scratch_root=scratch, **kwargs,
    )
    run = result["paths"]["pose_edit"].split("/")[1]
    session = editor.resolve_review_session(str(path), refined_run=run, include_all=True)
    for row in range(3):
        points = np.asarray(session.kp_roi_arr[row]).copy()
        points[~np.isfinite(points).all(axis=1)] = [64, 60]
        editor.save_roi_correction(session, position=row, points=points)
    editor.apply_review_status(
        session, state="approved", method="manual", intended_use="training", reviewer="r"
    )
    return result, run


@pytest.fixture
def keypoint_version(tmp_path, scratch):
    path = build_native_store(tmp_path / "native.zarr")
    # The historical recipe, so selection can be compared with main's output.
    result, run = _approved_version(
        path, "v1", scratch, keypoint_run="pose", point_convention="raster_index"
    )
    return path, result, run


@pytest.fixture
def mask_version(tmp_path, scratch):
    path = build_native_store(tmp_path / "mask_head.zarr", with_pose=False)
    result, run = _approved_version(path, "m1", scratch, head_source="masks")
    return path, result, run


def _root(path, mode="r"):
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _edit(path, result, row, channel, value=1):
    mask = _root(path, "a")[result["paths"]["mask_edit"]]
    current = np.asarray(mask["masks_roi"][row, channel])
    current[0, 0] = value if current[0, 0] != value else 1 - value
    mask["masks_roi"][row, channel] = current


def _selection(path):
    root = _root(path)
    chosen, _ = select_reviewed_keypoint_run(
        root, skeleton_id="pose_skel_head_tail11_fins_v2", zarr_path=path
    )
    return build_reviewed_run_selection(root, zarr_path=path, run=chosen)


def _selection_digest(path, selection):
    selection["run"]["review_status"] = {
        k: v for k, v in selection["run"]["review_status"].items()
        if not k.startswith("timestamp")
    }
    text = json.dumps(selection, sort_keys=True, default=str).replace(str(path), "<archive>")
    return hashlib.sha256(text.encode()).hexdigest()


def test_untouched_versions_are_current_and_selection_is_unchanged(keypoint_version, mask_version):
    path, result, run = keypoint_version
    check = check_mask_derivation(_root(path), run)
    assert check.status == CURRENT and check.exportable
    assert check.channels == ("subject_body", "swim_bladder")
    assert check.compared_runs == (result["paths"]["mask_edit"],)
    assert check.sealed_mask_run == result["paths"]["mask"]
    assert _selection_digest(path, _selection(path)) == MAIN_SELECTION_SHA256
    mpath, mresult, mrun = mask_version
    mcheck = require_current_mask_derivation(_root(mpath), mrun)
    assert mcheck.status == CURRENT
    assert mcheck.head_source == "masks"
    assert mcheck.channels == ("subject_body", "swim_bladder", "eye_left", "eye_right")


@pytest.mark.parametrize("channel", [BODY, SWIM], ids=["body", "swim_bladder"])
def test_derivation_channel_edit_is_refused_with_rows_named(keypoint_version, channel):
    path, result, run = keypoint_version
    _edit(path, result, 2, channel)
    check = check_mask_derivation(_root(path), run)
    name = NAMED_EYE_LABELS[channel]
    assert check.status == OUTDATED and not check.exportable
    assert [row.roi_idx for row in check.outdated_rows] == [2]
    row = check.outdated_rows[0]
    assert row.channels == (name,)
    assert row.identity["frame_indices"] == 23
    assert row.identity["source_training_crop_row_ids"] == 1
    assert row.against_runs == (result["paths"]["mask_edit"],)
    assert check.changed_channels == (name,)
    with pytest.raises(OutdatedMaskDerivationError) as refused:
        require_current_mask_derivation(_root(path), run)
    message = str(refused.value)
    assert run in message and "1 row(s)" in message and f"roi 2 (frame 23: {name})" in message
    assert "Remake the version from the corrected masks" in message
    assert "another review state" in message
    with pytest.raises(ReviewedKeypointSelectionError, match="is outdated"):
        _selection(path)


def test_eye_edit_affects_only_a_mask_sourced_version(keypoint_version, mask_version):
    path, result, run = keypoint_version
    _edit(path, result, 1, LEFT)
    _edit(path, result, 0, RIGHT)
    assert check_mask_derivation(_root(path), run).status == CURRENT
    assert _selection_digest(path, _selection(path)) == MAIN_SELECTION_SHA256
    mpath, mresult, mrun = mask_version
    _edit(mpath, mresult, 1, LEFT)
    check = check_mask_derivation(_root(mpath), mrun)
    assert check.status == OUTDATED
    assert [(r.roi_idx, r.channels) for r in check.outdated_rows] == [(1, ("eye_left",))]
    with pytest.raises(ReviewedKeypointSelectionError, match="eye_left"):
        _selection(mpath)


def test_restoring_the_pixels_makes_the_version_current_again(keypoint_version):
    path, result, run = keypoint_version
    _edit(path, result, 0, BODY)
    assert check_mask_derivation(_root(path), run).status == OUTDATED
    _edit(path, result, 0, BODY)
    assert check_mask_derivation(_root(path), run).status == CURRENT


def test_runs_that_are_not_mask_derived_are_not_applicable(keypoint_version):
    path, result, run = keypoint_version
    root = _root(path)
    for name in ("pose", "missing_run"):
        assert check_mask_derivation(root, name).status == NOT_APPLICABLE
    assert require_current_mask_derivation(root, root["refined_keypoints_runs/pose"]).status == NOT_APPLICABLE
    assert derivation_head_source({}) == "keypoints"
    assert derivation_head_source({"head_source": "masks"}) == "masks"


def test_missing_sealed_pixels_or_editable_run_is_refused_as_unverifiable(keypoint_version):
    path, result, run = keypoint_version
    edit = path / result["paths"]["mask_edit"]
    moved = path.parent / "moved_away"
    shutil.move(str(edit), str(moved))
    check = check_mask_derivation(_root(path), run)
    assert check.status == UNVERIFIABLE and "found 0" in check.reason
    shutil.copytree(str(moved), str(path / "refined_subject_masks_runs" / "copy_a"))
    shutil.copytree(str(moved), str(path / "refined_subject_masks_runs" / "copy_b"))
    check = check_mask_derivation(_root(path), run)
    assert check.status == UNVERIFIABLE and "found 2" in check.reason
    for name in ("copy_a", "copy_b"):
        shutil.rmtree(path / "refined_subject_masks_runs" / name)
    shutil.move(str(moved), str(edit))
    assert check_mask_derivation(_root(path), run).status == CURRENT
    shutil.rmtree(path / result["paths"]["mask"])
    check = check_mask_derivation(_root(path), run)
    assert check.status == UNVERIFIABLE and "sealed derivation masks are missing" in check.reason
    with pytest.raises(OutdatedMaskDerivationError, match="cannot be checked"):
        require_current_mask_derivation(_root(path), run)
    with pytest.raises(ReviewedKeypointSelectionError, match="cannot be checked"):
        _selection(path)


def _manifest(path, *, keypoint_run, annotation_run=None):
    dataset = {
        "name": "native", "dataset_id": "native", "recording_id": "native",
        "leakage_group": {"id": "recording:native", "source": "recording_fallback"},
        "zarr_path": str(path), "input_format": "gray",
        "source_crop_run": "mask_tail_full_roi_v1", "keypoint_run": keypoint_run,
    }
    if annotation_run:
        dataset.update(
            annotation_source_parent="refined_keypoints_runs",
            annotation_source_run=annotation_run,
            keypoints_array_path=f"refined_keypoints_runs/{annotation_run}/keypoints_roi",
            detection_success_path=f"refined_keypoints_runs/{annotation_run}/usable_keypoints",
        )
    return {
        "input_format": "gray", "source_type": "refined",
        "pose_schema": {"kpt_shape": [19, 2], "skeleton": [[0, 1]]},
        "datasets": [dataset],
    }


@pytest.mark.parametrize("named", ["refined_annotation", "seed_keypoint_run"])
def test_merged_pose_export_refuses_through_the_same_check(keypoint_version, named):
    path, result, run = keypoint_version
    manifest = (
        _manifest(path, keypoint_run="absent", annotation_run=run)
        if named == "refined_annotation"
        else _manifest(path, keypoint_run=result["paths"]["seed"].split("/")[1])
    )

    def discover():
        return _discover_merge_sources(
            manifest, expected_input_format="gray", row_gate_policy="raw_success"
        )

    # Current: discovery proceeds past the check (a later, unrelated manifest
    # check may still stop this minimal manifest).
    try:
        discover()
    except OutdatedMaskDerivationError:  # pragma: no cover - the assertion
        pytest.fail("a current version must pass the mask derivation check")
    except ValueError:
        pass
    _edit(path, result, 1, BODY)
    with pytest.raises(OutdatedMaskDerivationError, match=r"roi 1 \(frame 11: subject_body\)"):
        discover()


def test_one_check_costs_a_bounded_read(keypoint_version):
    path, result, run = keypoint_version
    root = _root(path)
    started = time.perf_counter()
    check_mask_derivation(root, run)
    elapsed = time.perf_counter() - started
    # 3 rows x 2 channels x 128x128 uint8, against one editable run.
    assert elapsed < 5.0


@pytest.mark.parametrize("head_source", ["keypoints", "masks"])
def test_http_mask_apply_makes_the_version_outdated_and_a_successor_current(tmp_path, scratch, head_source):
    from fisheye.labeling import web
    from fisheye.labeling.assignment_store import LabelingStore
    from tests.unit.fisheye.test_labeling_web_routes import _running_server
    from tests.unit.fisheye.test_native_mask_tail_head_source import _http

    keypoints = head_source == "keypoints"
    path = build_native_store(tmp_path / "http.zarr", with_pose=keypoints)
    result, run = _approved_version(
        path, "h1", scratch,
        **({"keypoint_run": "pose"} if keypoints else {"head_source": "masks"}),
    )
    mask_run = result["paths"]["mask_edit"].split("/")[1]
    store = LabelingStore(tmp_path / "review.sqlite")
    store.assign_recording(recording_id="native", assignee_user="reviewer", assigned_by="reviewer")
    store.upsert_labeling_user(user_id="reviewer", status="active")
    store.upsert_task(
        recording_id="native", task_id="pose-task", workflow_kind="keypoints",
        run_name=run, scope={"zarr_path": str(path), "refined_run": run},
    )
    # Body for the keypoint-sourced version (a successor is published); an eye
    # for the mask-sourced one (the refresh is refused by name).
    component = "subject_body" if keypoints else "eye_left"
    store.upsert_task(
        recording_id="native", task_id="mask-task", workflow_kind="subject_mask_component",
        run_name=mask_run, component_name=component,
        scope={"zarr_path": str(path), "refined_run": mask_run},
    )
    session = store.create_session(task_id="mask-task", user="reviewer")
    route = f"/api/sessions/{session.session_id}/subject-mask"
    changed = np.asarray(_root(path)[result["paths"]["mask_edit"]]["masks_roi"][1, NAMED_EYE_LABELS.index(component)]).copy()
    changed[0, 0] = 1
    try:
        with _running_server(store, user="reviewer") as base:
            status, nav = _http(base, route + "/nav", {"position": 1})
            assert status == 200, nav
            status, saved = _http(base, route + "/save", {
                "mask": web._raw_array_payload(changed), "target_token": nav["state"]["target_token"],
            })
            assert status == 200, saved
            status, applied = _http(base, route + "/apply", {
                "apply_id": "mask-apply", "target_token": saved["state"]["target_token"],
            })
            assert status == 200, applied
    finally:
        store.close()
    check = check_mask_derivation(_root(path), run)
    assert check.status == OUTDATED
    assert [(r.roi_idx, r.channels) for r in check.outdated_rows] == [(1, (component,))]
    if keypoints:
        assert applied["result"]["tail_refresh_status"] == "complete"
        successor = next(
            name for name in _root(path)["refined_keypoints_runs"].group_keys()
            if name not in (run, "pose")
        )
        assert check_mask_derivation(_root(path), successor).status == CURRENT
    else:
        assert applied["result"]["tail_refresh_status"] == "not_supported_mask_head_source"
    with pytest.raises(ReviewedKeypointSelectionError, match=f"{run}.*is outdated"):
        _selection(path)
