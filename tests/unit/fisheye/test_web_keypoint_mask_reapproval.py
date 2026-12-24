"""The labeling app's re-approval of mask-derived labels against corrected masks.

Real generator, editor, store, keypoint runtimes and HTTP routes on
``tmp_path`` archives and stores (fixtures from the currency tests).
"""

from __future__ import annotations

import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.labeling.assignment_store import LabelingStore
from fisheye.labeling.web_keypoint_mask_reapproval import (
    REAPPROVAL_EVENT,
    ROW_SERVED_EVENT,
    TASK_OFFER_EVENT,
    TASK_SCOPE_KEY,
    keypoint_mask_reapproval_row,
    mask_outline_points,
    mask_reapproval_request,
    served_row_events,
)
from fisheye.labeling.web_mask_tail_refresh import refresh_training_tail_after_mask_apply
from fisheye.labeling.web_runtimes import _get_keypoint_runtime, _keypoint_runtime_state
from fisheye.labeling.web_subject_mask_apply_state import tail_successor_offer
from fisheye.shared.keypoint_review_state import MASK_REAPPROVAL_KEY
from fisheye.shared.mask_geometry import mask_pixel_centroid
from fisheye.training.mask_derivation_currency import (
    CURRENT,
    OUTDATED,
    ROW_PIXEL_DIGEST_RULE,
    OutdatedMaskDerivationError,
    check_mask_derivation,
    mask_derivation_row_digests,
    mask_derivation_row_pixels,
    reapprove_mask_derived_rows,
    require_current_mask_derivation,
)
from fisheye.training.mask_tail_keypoints import PIXEL_CENTER_TO_CONTINUOUS_EDGE_PX
from fisheye.tune import keypoint_review_backend as backend
from tests.unit.fisheye.mask_tail_apply_refresh_cases import (  # noqa: F401
    browser_context,
    reviewed_archive,
)
from tests.unit.fisheye.test_mask_derivation_currency import (  # noqa: F401
    BODY,
    LEFT,
    SWIM,
    _root,
    keypoint_version,
    mask_version,
    scratch,
)

STATUS = "keypoint_review_status"
RECORDING = "native"


# --------------------------------------------------------------------------
# Helpers


def _paint(path, run_path, row, channel, y, x):
    """Flip one pixel of one channel of one row of an editable mask run."""
    masks = _root(path, "a")[run_path]["masks_roi"]
    current = np.asarray(masks[row, channel])
    current[y, x] = 1 - current[y, x]
    masks[row, channel] = current


def _apply_paint(path, run_path, row, channel, y, x):
    """``_paint`` plus what the mask Apply records with it.

    The Apply's writer sets ``edit_applied[row, channel]`` to whether the
    row's channel now differs from its seed, the sealed masks. The Apply
    effect judges only such rows, so tests of the effect edit this way.
    """
    _paint(path, run_path, row, channel, y, x)
    root = _root(path, "a")
    group = root[run_path]
    sealed = root[f"subject_mask_runs/{group.attrs['source_subject_mask_run']}"]
    sealed_channel = list(sealed.attrs["mask_labels"]).index(list(group.attrs["mask_labels"])[channel])
    differs = not np.array_equal(
        np.asarray(group["masks_roi"][row, channel]),
        np.asarray(sealed["masks_roi"][row, sealed_channel]),
    )
    group["edit_applied"][row, channel] = differs


def _stamp_revision(path, run_path, revision, apply_id):
    """What a mask Apply stamps on the run it wrote (commit_mask_edit_revision)."""
    _root(path, "a")[run_path].attrs.update(
        edit_revision=int(revision),
        edit_revision_updated_at_utc=f"2026-12-23T00:00:{int(revision):02d}+00:00",
        edit_revision_last_apply_id=str(apply_id),
    )


def _store(tmp_path, *users):
    store = LabelingStore(tmp_path / "labeling.sqlite")
    store.initialize()
    for user in users:
        store.upsert_labeling_user(user_id=user, status="active")
    return store


def _keypoint_task(store, path, run, task_id, user, rows=None):
    scope = {"zarr_path": str(path), "refined_run": run, "include_all": True}
    if rows is not None:
        scope["target_roi_indices"] = list(rows)
    store.upsert_task(
        task_id=task_id, recording_id=RECORDING, workflow_kind="keypoints",
        run_name=run, scope=scope, task_assignee_user=user,
    )


def _runtime(store, task_id, user):
    lease = store.create_session(task_id=task_id, user=user, ttl_seconds=600)
    session = store.get_session(lease.session_id)
    state = SimpleNamespace(keypoint_sessions={})
    return _get_keypoint_runtime(state, session), session


def _view(store, runtime, roi_idx):
    """Serve one row as the editor's ROI payload does."""
    image = np.asarray(runtime.review_session.roi_images[roi_idx])
    return keypoint_mask_reapproval_row(
        store, runtime, roi_idx=roi_idx, image_shape=list(image.shape)
    )


def _post(store, runtime, session, user):
    return mask_reapproval_request(
        store=store, runtime=runtime, backend_module=backend, session=session, user=user,
    )


def _anchor(path):
    """Declare the full-frame size so the fixture's ordinary ``pose`` run opens in the editor."""
    _root(path, "a").attrs.update(width=640, height=480)


def _set_state(path, run, state):
    review = backend.resolve_review_session(str(path), refined_run=run, include_all=True)
    backend.apply_review_status(
        review, state=state, method="manual", intended_use="training", reviewer="r"
    )


@pytest.fixture
def outdated(mask_version, tmp_path):
    """An approved mask-head version whose eye_left mask was corrected in rows 0 and 2."""
    path, result, run = mask_version
    edit = result["paths"]["mask_edit"]
    _paint(path, edit, 0, LEFT, 26, 58)
    _paint(path, edit, 2, LEFT, 27, 58)
    _stamp_revision(path, edit, 1, "apply-1")
    store = _store(tmp_path, "alice", "bob")
    _keypoint_task(store, path, run, "kp", "alice")
    _keypoint_task(store, path, run, "kp-bob", "bob")
    try:
        yield SimpleNamespace(path=path, result=result, run=run, edit=edit, store=store)
    finally:
        store.close()


# --------------------------------------------------------------------------
# Outline convention


def test_outline_points_are_continuous_roi_points():
    single = np.zeros((8, 8), np.uint8)
    single[4, 3] = 1  # row y=4, column x=3
    assert mask_outline_points(single) == [[3.5, 4.5]]
    # The keypoint convention: the mask-head centroid of the same pixel is the
    # same point, so the outline lines up with the points the editor draws.
    centroid = np.asarray(mask_pixel_centroid(single)) + PIXEL_CENTER_TO_CONTINUOUS_EDGE_PX
    assert centroid.tolist() == [3.5, 4.5]

    block = np.zeros((8, 8), np.uint8)
    block[1:3, 2:5] = 1  # rows 1-2, columns 2-4
    assert mask_outline_points(block) == [
        [2.5, 1.5], [3.5, 1.5], [4.5, 1.5], [4.5, 2.5], [3.5, 2.5], [2.5, 2.5],
    ]
    assert mask_outline_points(np.zeros((4, 4), np.uint8)) == []


# --------------------------------------------------------------------------
# Read-only currency helpers


def test_row_pixels_digests_equal_row_digests(outdated):
    root = _root(outdated.path)
    for row in range(3):
        pixels = mask_derivation_row_pixels(root, outdated.run, row)
        digests = mask_derivation_row_digests(root, outdated.run, [row])[row]
        assert {path: digest for path, (_, digest) in pixels.items()} == digests
        (values, _), = pixels.values()
        assert values.shape == (4, 128, 128) and values.dtype == np.uint8


# --------------------------------------------------------------------------
# Served rows


def test_served_rows_are_recorded_once_and_survive_a_restart(outdated):
    store, path, run = outdated.store, outdated.path, outdated.run
    runtime, _ = _runtime(store, "kp", "alice")
    assert _view(store, runtime, 1) is None  # row 1 is current: nothing served
    first = _view(store, runtime, 0)
    assert first["outdated"] is True and first["roi_idx"] == 0
    identity = check_mask_derivation(_root(path), run).outdated_rows[0].identity
    assert first["channels"] == ["eye_left"]
    assert {key: first[key] for key in identity} == dict(identity)
    assert identity["frame_indices"] == 35
    assert first["digest_rule"] == ROW_PIXEL_DIGEST_RULE
    assert first["point_convention"] == "continuous"
    current = mask_derivation_row_digests(_root(path), run, [0, 2])
    assert first["runs"] == current[0]
    changed = [o for o in first["outlines"] if o["changed"]]
    assert [o["channel"] for o in changed] == ["eye_left"] and changed[0]["points"]
    # Moving back and forth adds nothing.
    for _ in range(3):
        _view(store, runtime, 0)
        _view(store, runtime, 2)
    events = store.list_recording_events(recording_id=RECORDING, event_type=ROW_SERVED_EVENT)
    assert len(events) == 2
    # Restart: a fresh store object on the same file answers the question.
    store.close()
    fresh = LabelingStore(store.path)
    archive = str(path.resolve())
    served = served_row_events(
        fresh, recording_id=RECORDING, archive=archive, run=run, reviewer="alice"
    )
    assert {(e["target"]["roi_idx"], e["user"]) for e in served} == {(0, "alice"), (2, "alice")}
    assert {e["target"]["roi_idx"]: e["target"]["runs"] for e in served} == current
    assert all(e["target"]["digest_rule"] == ROW_PIXEL_DIGEST_RULE for e in served)
    assert all(e["created_at_utc"] for e in served)
    assert served_row_events(fresh, recording_id=RECORDING, archive=archive, run=run, reviewer="bob") == []
    fresh.close()


# --------------------------------------------------------------------------
# The re-approval POST


def test_reapproval_requires_every_outdated_row_viewed_at_current_masks(outdated, tmp_path):
    store, path, run, edit = outdated.store, outdated.path, outdated.run, outdated.edit
    runtime, session = _runtime(store, "kp", "alice")
    status_before = dict(_root(path)[f"refined_keypoints_runs/{run}"].attrs[STATUS])

    refused = _post(store, runtime, session, "alice")
    assert refused["status"] == 409
    assert refused["payload"]["error"] == "mask_reapproval_rows_not_viewed"
    assert [r["roi_idx"] for r in refused["payload"]["rows_not_viewed"]] == [0, 2]

    _view(store, runtime, 0)
    refused = _post(store, runtime, session, "alice")
    assert [r["roi_idx"] for r in refused["payload"]["rows_not_viewed"]] == [2]

    # Another reviewer's viewing does not count for alice.
    bob, bob_session = _runtime(store, "kp-bob", "bob")
    _view(store, bob, 2)
    assert _post(store, runtime, session, "alice")["payload"]["rows_not_viewed"][0]["roi_idx"] == 2

    _view(store, runtime, 2)
    # The mask of row 2 is edited again after alice saw it.
    _paint(path, edit, 2, LEFT, 28, 58)
    refused = _post(store, runtime, session, "alice")
    assert refused["payload"]["error"] == "mask_reapproval_rows_not_viewed"
    assert refused["payload"]["rows_not_viewed"] == []
    assert [r["roi_idx"] for r in refused["payload"]["rows_changed_since_viewed"]] == [2]
    assert dict(_root(path)[f"refined_keypoints_runs/{run}"].attrs[STATUS]) == status_before

    # Viewing it again at its current masks lets the re-approval through. The
    # record equals what the currency module writes directly on a copy.
    _stamp_revision(path, edit, 2, "apply-2")
    _view(store, runtime, 2)
    copy = tmp_path / "copy.zarr"
    shutil.copytree(path, copy)
    served = mask_derivation_row_digests(_root(path), run, [0, 2])
    direct = reapprove_mask_derived_rows(_root(copy, "a"), run, reviewer="alice", served_digests=served)
    accepted = _post(store, runtime, session, "alice")
    assert accepted["status"] == 200, accepted
    record = accepted["payload"]["result"]["mask_reapproval"]
    strip = lambda rec: {**rec, "rows": [{**r, "reapproved_at_utc": None} for r in rec["rows"]]}  # noqa: E731
    assert strip(record) == strip(direct)
    assert [r["reapproved_by"] for r in record["rows"]] == ["alice", "alice"]
    status = dict(_root(path)[f"refined_keypoints_runs/{run}"].attrs[STATUS])
    assert status[MASK_REAPPROVAL_KEY] == record
    assert {k: v for k, v in status.items() if k != MASK_REAPPROVAL_KEY} == status_before
    events = store.list_events(task_id="kp", event_type=REAPPROVAL_EVENT)
    assert len(events) == 1 and events[0]["user"] == "alice"
    after_state = accepted["payload"]["state"]
    assert after_state["review_status"][MASK_REAPPROVAL_KEY] == record
    assert after_state["mask_derivation"]["status"] == CURRENT
    assert "discards that re-approval" in after_state["mask_derivation"]["ordinary_approve_warning"]

    # Export accepts it now, and refuses again after a further mask edit.
    assert require_current_mask_derivation(_root(path), run).status == CURRENT
    _paint(path, edit, 0, LEFT, 30, 58)
    with pytest.raises(OutdatedMaskDerivationError):
        require_current_mask_derivation(_root(path), run)


def test_reapproval_refuses_current_unverifiable_and_unapproved_versions(outdated):
    store, path, run = outdated.store, outdated.path, outdated.run
    runtime, session = _runtime(store, "kp", "alice")
    for row in (0, 2):
        _view(store, runtime, row)

    _set_state(path, run, "needs_review")
    refused = _post(store, runtime, session, "alice")
    assert refused["payload"]["error"] == "review_state_not_approved"
    assert refused["payload"]["review_state"] == "needs_review"
    _set_state(path, run, "approved")
    assert _post(store, runtime, session, "alice")["status"] == 200

    # Current (every differing row re-approved): nothing to re-approve.
    refused = _post(store, runtime, session, "alice")
    assert refused["payload"]["error"] == "mask_derivation_current"
    assert "2 row(s) are already re-approved" in refused["payload"]["details"]

    # Unverifiable: the sealed derivation masks are gone.
    group = _root(path, "a")[f"refined_keypoints_runs/{run}"]
    group.attrs["source_subject_mask_run"] = "subject_mask_runs/missing"
    refused = _post(store, runtime, session, "alice")
    assert refused["payload"]["error"] == "mask_derivation_unverifiable"


def test_reapproval_refuses_a_current_version_and_one_not_mask_derived(keypoint_version, tmp_path):
    path, result, run = keypoint_version
    _anchor(path)
    store = _store(tmp_path, "alice")
    _keypoint_task(store, path, run, "kp", "alice")
    _keypoint_task(store, path, "pose", "kp-pose", "alice")
    runtime, session = _runtime(store, "kp", "alice")
    refused = _post(store, runtime, session, "alice")
    assert refused["status"] == 409 and refused["payload"]["error"] == "mask_derivation_current"
    pose, pose_session = _runtime(store, "kp-pose", "alice")
    refused = _post(store, pose, pose_session, "alice")
    assert refused["payload"]["error"] == "mask_reapproval_not_applicable"
    assert store.list_recording_events(recording_id=RECORDING, event_type=ROW_SERVED_EVENT) == []
    store.close()


# --------------------------------------------------------------------------
# Editor notice and ordinary approval


def test_editor_state_names_outdated_rows_and_ordinary_approve_stays_refused(outdated):
    store, path, run = outdated.store, outdated.path, outdated.run
    runtime, _ = _runtime(store, "kp", "alice")
    state = _keypoint_runtime_state(runtime, backend, store=store)
    notice = state["mask_derivation"]
    assert notice["status"] == OUTDATED
    assert [r["roi_idx"] for r in notice["outdated_rows"]] == [0, 2]
    assert notice["reapproval_available"] is True
    assert "approving the version as usual does not change that" in notice["message"]
    assert "Use 'Re-approve against corrected masks'" in notice["message"]
    assert notice["rows_to_view"] == [0, 2] and notice["rows_changed_since_viewed"] == []
    # An ordinary approval is recorded but export still refuses the version,
    # and the editor still says why.
    _set_state(path, run, "approved")
    with pytest.raises(OutdatedMaskDerivationError):
        require_current_mask_derivation(_root(path), run)
    assert _keypoint_runtime_state(runtime, backend, store=store)["mask_derivation"]["status"] == OUTDATED


def test_current_and_other_versions_carry_no_new_keys(keypoint_version, tmp_path):
    from fisheye.labeling.web_keypoint_checkpoints import current_keypoint_payload

    path, result, run = keypoint_version
    _anchor(path)
    store = _store(tmp_path, "alice")
    for task_id, name in (("kp", run), ("kp-pose", "pose")):
        _keypoint_task(store, path, name, task_id, "alice")
        runtime, _ = _runtime(store, task_id, "alice")
        state = _keypoint_runtime_state(runtime, backend, store=store)
        assert "mask_derivation" not in state
        payload = current_keypoint_payload(store, runtime, backend, state_payload=state)
        assert "mask_reapproval_row" not in payload
    assert store.list_recording_events(recording_id=RECORDING, event_type=ROW_SERVED_EVENT) == []
    store.close()


# --------------------------------------------------------------------------
# Automatic re-approval tasks after a refused tail refresh


def _mask_runtime(store, path, result, *, user="alice", task_id="mask-task"):
    mask_run = result["paths"]["mask_edit"].split("/")[1]
    if store.get_task(task_id) is None:
        store.upsert_task(
            recording_id=RECORDING, task_id=task_id, workflow_kind="subject_mask_component",
            run_name=mask_run, component_name="eye_left", dataset_id="native:ds",
            scope={"zarr_path": str(path), "refined_run": mask_run}, task_assignee_user=user,
        )
    root = _root(path)
    return SimpleNamespace(
        root=root, zarr_path=str(path), task_id=task_id, recording_id=RECORDING, user=user,
        component_name="eye_left",
        refined=SimpleNamespace(group=root[result["paths"]["mask_edit"]], run_name=mask_run),
    )


def _reapproval_tasks(store):
    return [t for t in store.list_tasks(recording_id=RECORDING) if TASK_SCOPE_KEY in (t.get("scope") or {})]


def test_refused_refresh_opens_one_reapproval_task_per_version_and_revision(mask_version, tmp_path):
    path, result, run = mask_version
    edit = result["paths"]["mask_edit"]
    store = _store(tmp_path, "alice")
    runtime = _mask_runtime(store, path, result)

    # An Apply that changed no derivation pixel leaves the version current:
    # the offer is exactly the refusal, as before.
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-0", expected_mask_revision=0
    )
    assert set(offer) == {"tail_refresh_status", "tail_refresh_detail", "tail_refresh_mask_revision"}
    assert _reapproval_tasks(store) == []

    _apply_paint(path, edit, 0, LEFT, 26, 58)
    _stamp_revision(path, edit, 1, "apply-1")
    runtime = _mask_runtime(store, path, result)
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=1
    )
    assert offer["tail_refresh_status"] == "not_supported_mask_head_source"
    (offered,) = offer["tail_refresh_tasks"]
    task = store.get_task(offered["task_id"])
    assert task["workflow_kind"] == "keypoints" and task["run_name"] == run
    assert task["scope"]["target_roi_indices"] == [0] and task["scope"]["include_all"] is True
    assert task["scope"][TASK_SCOPE_KEY]["source_mask_edit_revision"] == 1
    assert task["task_assignee_user"] == "alice" and task["dataset_id"] == "native:ds"
    # A retried effect (background apply effects may run twice) creates nothing.
    again = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=1
    )
    assert again == offer
    assert len(_reapproval_tasks(store)) == 1
    assert len(store.list_events(task_id="mask-task", event_type=TASK_OFFER_EVENT)) == 2  # apply-0, apply-1
    # The offer survives a reload (no apply id: the latest for this task).
    assert tail_successor_offer(store, runtime) == offer

    # A later edit changes the outdated rows: the older task is superseded.
    _apply_paint(path, edit, 2, LEFT, 26, 58)
    _stamp_revision(path, edit, 2, "apply-2")
    runtime = _mask_runtime(store, path, result)
    later = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-2", expected_mask_revision=2
    )
    (newer,) = later["tail_refresh_tasks"]
    assert newer["task_id"] != offered["task_id"]
    assert store.get_task(offered["task_id"])["state"] == "superseded"
    assert store.get_task(newer["task_id"])["scope"]["target_roi_indices"] == [0, 2]
    # An edit that leaves the same rows outdated keeps the open task.
    _apply_paint(path, edit, 2, LEFT, 27, 58)
    _stamp_revision(path, edit, 3, "apply-3")
    runtime = _mask_runtime(store, path, result)
    same = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-3", expected_mask_revision=3
    )
    assert same["tail_refresh_tasks"] == [newer]
    assert [t["state"] for t in _reapproval_tasks(store)].count("pending") == 1
    store.close()


def test_whole_recording_assignment_leaves_the_task_to_the_assignee(mask_version, tmp_path):
    path, result, run = mask_version
    store = _store(tmp_path, "alice")
    store.assign_recording(recording_id=RECORDING, assignee_user="alice", assigned_by="alice")
    mask_run = result["paths"]["mask_edit"].split("/")[1]
    store.upsert_task(
        recording_id=RECORDING, task_id="mask-task", workflow_kind="subject_mask_component",
        run_name=mask_run, component_name="eye_left",
        scope={"zarr_path": str(path), "refined_run": mask_run},
    )
    _apply_paint(path, result["paths"]["mask_edit"], 1, BODY, 60, 64)
    runtime = _mask_runtime(store, path, result, user="alice")
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=1
    )
    (offered,) = offer["tail_refresh_tasks"]
    task = store.get_task(offered["task_id"])
    assert task["task_assignee_user"] is None and task["assignee_user"] == "alice"
    store.close()


def test_a_published_successor_opens_no_reapproval_task(reviewed_archive, tmp_path):
    store, runtime = browser_context(reviewed_archive, tmp_path)
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="mask-apply", expected_mask_revision=1
    )
    assert offer["tail_refresh_status"] == "complete"
    assert _reapproval_tasks(store) == []
    assert store.list_events(task_id="original-mask", event_type=TASK_OFFER_EVENT) == []
    store.close()


# --------------------------------------------------------------------------
# The real request path


def _http(base, route, payload=None):
    import json
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        base + route,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        response = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        return response.status, json.loads(response.read())


def test_http_view_refuse_approve_and_reapprove(outdated):
    from tests.unit.fisheye.test_labeling_web_routes import _running_server

    store, path, run = outdated.store, outdated.path, outdated.run
    lease = store.create_session(task_id="kp", user="alice", ttl_seconds=600)
    route = f"/api/sessions/{lease.session_id}/keypoints"
    with _running_server(store, user="alice") as base:
        status, current = _http(base, route + "/roi/current")
        assert status == 200, current
        assert current["roi_idx"] == 0
        row = current["mask_reapproval_row"]
        assert row["outdated"] is True and row["channels"] == ["eye_left"]
        assert any(o["changed"] and o["points"] for o in row["outlines"])
        notice = current["state"]["mask_derivation"]
        assert notice["status"] == "outdated" and notice["outdated_row_count"] == 2

        token = current["state"]["target_token"]
        status, refused = _http(base, route + "/mask-reapproval", {"target_token": token})
        assert status == 409, refused
        assert refused["error"] == "mask_reapproval_rows_not_viewed"
        assert [r["roi_idx"] for r in refused["rows_not_viewed"]] == [2]
        # The mutation preflight applies: a forged row selector is refused.
        status, forged = _http(base, route + "/mask-reapproval", {"target_token": token, "roi_idx": 2})
        assert status == 400, forged

        status, nav = _http(base, route + "/nav", {"position": 2})
        assert status == 200, nav
        status, current = _http(base, route + "/roi/current")
        assert current["roi_idx"] == 2 and current["mask_reapproval_row"]["outdated"] is True
        status, nav = _http(base, route + "/nav", {"position": 1})
        assert status == 200, nav
        status, current = _http(base, route + "/roi/current")
        assert "mask_reapproval_row" not in current  # row 1 is current

        # Ordinary approval: recorded, still outdated, and the editor says so.
        status, approved = _http(
            base, route + "/review-status",
            {"state": "approved", "target_token": current["state"]["target_token"]},
        )
        assert status == 200, approved
        assert approved["result"]["review_status"]["state"] == "approved"
        assert approved["state"]["mask_derivation"]["status"] == "outdated"
        with pytest.raises(OutdatedMaskDerivationError):
            require_current_mask_derivation(_root(path), run)

        status, done = _http(
            base, route + "/mask-reapproval", {"target_token": approved["state"]["target_token"]}
        )
        assert status == 200, done
        assert [r["roi_idx"] for r in done["result"]["reapproved_rows"]] == [0, 2]
        assert done["mutation"]["audit_event_type"] == REAPPROVAL_EVENT
        assert done["state"]["mask_derivation"]["status"] == "current"
        assert "discards that re-approval" in done["state"]["mask_derivation"]["ordinary_approve_warning"]
    assert require_current_mask_derivation(_root(path), run).status == CURRENT
    events = store.list_recording_events(recording_id=RECORDING, event_type=ROW_SERVED_EVENT)
    assert sorted(e["target"]["roi_idx"] for e in events) == [0, 2]


# --------------------------------------------------------------------------
# Ordinary Approve around a re-approval (pins today's behaviour; the gate in
# partial_task_review is not changed by this work)


def _ordinary_review(store, runtime, user, state="approved"):
    from fisheye.labeling.partial_task_review import apply_keypoint_review_status

    return apply_keypoint_review_status(
        store, runtime, backend, state=state, method="manual",
        intended_use="training", reviewer=user, notes=None,
    )


def _reapproved(outdated):
    """Re-approve rows 0 and 2 in a re-approval task scoped to them; return that task's runtime."""
    store = outdated.store
    _keypoint_task(store, outdated.path, outdated.run, "kp-reapprove", "alice", rows=[0, 2])
    scoped, scoped_session = _runtime(store, "kp-reapprove", "alice")
    for row in (0, 2):
        _view(store, scoped, row)
    assert _post(store, scoped, scoped_session, "alice")["status"] == 200
    return scoped


def _after(path, run):
    status = dict(_root(path)[f"refined_keypoints_runs/{run}"].attrs[STATUS])
    check = check_mask_derivation(_root(path), run)
    try:
        require_current_mask_derivation(_root(path), run)
        exported = True
    except OutdatedMaskDerivationError:
        exported = False
    return MASK_REAPPROVAL_KEY in status, check.status, exported, status["state"]


def test_ordinary_approve_in_the_scoped_task_after_reapproval_is_held_and_keeps_the_record(outdated):
    scoped = _reapproved(outdated)
    result = _ordinary_review(outdated.store, scoped, "alice")
    assert result["changed"] is False and result["task_review_scope"]["rows_awaiting_approval"] == 1
    assert _after(outdated.path, outdated.run) == (True, CURRENT, True, "approved")


def test_ordinary_approve_in_an_unscoped_session_after_reapproval_discards_the_record(outdated):
    _reapproved(outdated)
    whole, _ = _runtime(outdated.store, "kp", "alice")
    _ordinary_review(outdated.store, whole, "alice")
    assert _after(outdated.path, outdated.run) == (False, OUTDATED, False, "approved")


def test_ordinary_approve_in_the_scoped_task_before_reapproval_does_not_approve_the_version(outdated):
    store, path, run = outdated.store, outdated.path, outdated.run
    _set_state(path, run, "needs_review")
    _keypoint_task(store, path, run, "kp-reapprove", "alice", rows=[0, 2])
    scoped, scoped_session = _runtime(store, "kp-reapprove", "alice")
    for row in (0, 2):
        _view(store, scoped, row)
    result = _ordinary_review(store, scoped, "alice")
    assert result["changed"] is False
    assert _after(path, run) == (False, OUTDATED, False, "needs_review")
    refused = _post(store, scoped, scoped_session, "alice")
    assert refused["payload"]["error"] == "review_state_not_approved"


# --------------------------------------------------------------------------
# A row counts as served only when its outline was produced


def test_a_row_whose_outline_cannot_be_drawn_is_not_served(outdated):
    store, path, run = outdated.store, outdated.path, outdated.run
    runtime, session = _runtime(store, "kp", "alice")
    _view(store, runtime, 0)
    shown = keypoint_mask_reapproval_row(store, runtime, roi_idx=2, image_shape=[64, 64])
    assert shown["served"] is False and shown["outlines"] == []
    assert "do not match the image shape [64, 64]" in shown["outline_unavailable"]
    assert "served_event_id" not in shown
    events = store.list_recording_events(recording_id=RECORDING, event_type=ROW_SERVED_EVENT)
    assert [e["target"]["roi_idx"] for e in events] == [0]
    refused = _post(store, runtime, session, "alice")
    assert [r["roi_idx"] for r in refused["payload"]["rows_not_viewed"]] == [2]


def test_an_erased_channel_is_marked_empty_and_still_served(outdated):
    store, path, edit = outdated.store, outdated.path, outdated.edit
    masks = _root(path, "a")[edit]["masks_roi"]
    masks[0, LEFT] = np.zeros_like(np.asarray(masks[0, LEFT]))
    runtime, _ = _runtime(store, "kp", "alice")
    shown = _view(store, runtime, 0)
    assert shown["served"] is True and shown["empty_channels"] == ["eye_left"]
    (left,) = [o for o in shown["outlines"] if o["channel"] == "eye_left"]
    assert left == {**left, "empty": True, "points": [], "changed": True}
    assert all("empty" not in o and o["points"] for o in shown["outlines"] if o["channel"] != "eye_left")


# --------------------------------------------------------------------------
# Re-approval tasks only for approved versions


def test_an_unapproved_outdated_version_gets_no_task_until_it_is_approved(mask_version, tmp_path):
    path, result, run = mask_version
    edit = result["paths"]["mask_edit"]
    _set_state(path, run, "needs_review")
    store = _store(tmp_path, "alice")
    _apply_paint(path, edit, 0, LEFT, 26, 58)
    _stamp_revision(path, edit, 1, "apply-1")
    runtime = _mask_runtime(store, path, result)
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=1
    )
    assert "tail_refresh_tasks" not in offer
    assert offer["tail_refresh_outdated_unapproved"] == [
        {"refined_run": run, "review_state": "needs_review", "outdated_row_count": 1,
         "head_source": "masks"}
    ]
    assert _reapproval_tasks(store) == []
    (event,) = store.list_events(task_id="mask-task", event_type=TASK_OFFER_EVENT)
    (version,) = event["after"]["versions"]
    assert version["task_opened"] is False
    assert version["no_task_reason"] == "not_approved_yet_reapprove_after_approval"
    assert tail_successor_offer(store, runtime) == offer
    store.close()


def test_one_apply_opens_a_task_for_the_approved_version_only(mask_version, tmp_path, scratch):
    from fisheye.training import native_mask_tail_review as native

    path, result, run = mask_version  # approved; its editable run is the one corrected
    edit = result["paths"]["mask_edit"]
    second = native.generate_native_mask_review(
        archive=path, mask_run="masks", version="m2", head_source="masks", apply=True,
        scratch_root=scratch, refined_mask_run=edit.split("/")[1],
    )
    other = second["paths"]["pose_edit"].split("/")[1]  # snapshotted from it; not reviewed
    store = _store(tmp_path, "alice")
    _apply_paint(path, edit, 1, SWIM, 43, 64)
    _stamp_revision(path, edit, 1, "apply-1")
    runtime = _mask_runtime(store, path, result)
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=1
    )
    (offered,) = offer["tail_refresh_tasks"]
    assert store.get_task(offered["task_id"])["run_name"] == run
    (unapproved,) = offer["tail_refresh_outdated_unapproved"]
    assert unapproved["refined_run"] == other and unapproved["review_state"] != "approved"
    (event,) = store.list_events(task_id="mask-task", event_type=TASK_OFFER_EVENT)
    assert {v["refined_run"]: v["task_opened"] for v in event["after"]["versions"]} == {
        run: True, other: False,
    }
    store.close()


def test_editor_warns_before_ordinary_approve_what_it_will_do(outdated):
    store = outdated.store
    _keypoint_task(store, outdated.path, outdated.run, "kp-reapprove", "alice", rows=[0, 2])
    whole, _ = _runtime(store, "kp", "alice")
    # Outdated, no record, whole-run session: the notice itself says approval
    # does not help; there is no record to lose.
    notice = _keypoint_runtime_state(whole, backend, store=store)["mask_derivation"]
    assert notice["ordinary_approve_warning"] is None
    scoped = _reapproved(outdated)
    held = _keypoint_runtime_state(scoped, backend, store=store)["mask_derivation"]
    assert "this task's 2 row(s) only" in held["ordinary_approve_warning"]
    whole.mask_derivation_cache = None
    after = _keypoint_runtime_state(whole, backend, store=store)["mask_derivation"]
    assert after["status"] == CURRENT and after["reapproval_record_row_count"] == 2
    assert "discards that re-approval" in after["ordinary_approve_warning"]


def test_ordinary_approve_in_a_task_naming_every_row_after_reapproval_discards_the_record(outdated):
    # A scope naming every row of the run is a whole-run task to the gate.
    _paint(outdated.path, outdated.edit, 1, LEFT, 26, 58)
    store = outdated.store
    _keypoint_task(store, outdated.path, outdated.run, "kp-all", "alice", rows=[0, 1, 2])
    everything, session = _runtime(store, "kp-all", "alice")
    for row in (0, 1, 2):
        _view(store, everything, row)
    assert _post(store, everything, session, "alice")["status"] == 200
    assert "discards that re-approval" in _keypoint_runtime_state(
        everything, backend, store=store)["mask_derivation"]["ordinary_approve_warning"]
    _ordinary_review(store, everything, "alice")
    assert _after(outdated.path, outdated.run) == (False, OUTDATED, False, "approved")


# --------------------------------------------------------------------------
# Opening re-approval tasks can never fail the mask Apply


class _FailingStore(LabelingStore):
    """A labeling store whose task writes can be made to fail."""

    fail_upsert = False
    fail_supersede = False

    def upsert_task(self, **kwargs):
        if self.fail_upsert and TASK_SCOPE_KEY in (kwargs.get("scope") or {}):
            raise ValueError("cannot write this task")
        return super().upsert_task(**kwargs)

    def supersede_tasks(self, **kwargs):
        if self.fail_supersede:
            raise ValueError("cannot supersede")
        return super().supersede_tasks(**kwargs)


def _failing_store(tmp_path):
    store = _FailingStore(tmp_path / "failing.sqlite")
    store.initialize()
    store.upsert_labeling_user(user_id="alice", status="active")
    return store


def test_http_apply_completes_when_the_reapproval_task_cannot_be_created(mask_version, tmp_path, monkeypatch):
    from fisheye.labeling import web
    from fisheye.labeling.web_keypoint_mask_reapproval import TASK_ERROR_EVENT
    from fisheye.labeling.web_responses import raw_array_payload
    from tests.unit.fisheye.test_labeling_web_routes import _running_server

    path, result, run = mask_version  # approved: a task would be opened
    mask_run = result["paths"]["mask_edit"].split("/")[1]
    store = _failing_store(tmp_path)
    store.fail_upsert = True
    store.upsert_task(
        recording_id=RECORDING, task_id="mask-task", workflow_kind="subject_mask_component",
        run_name=mask_run, component_name="eye_left", task_assignee_user="alice",
        scope={"zarr_path": str(path), "refined_run": mask_run},
    )
    registry_calls = []

    def registry_effect(**kwargs):
        registry_calls.append(kwargs)
        return True

    monkeypatch.setattr(web, "_refresh_registry_for_scope", registry_effect)
    session = store.create_session(task_id="mask-task", user="alice")
    route = f"/api/sessions/{session.session_id}/subject-mask"
    changed = np.asarray(_root(path)[result["paths"]["mask_edit"]]["masks_roi"][1, LEFT]).copy()
    changed[0, 0] = 1
    with _running_server(store, user="alice") as base:
        status, nav = _http(base, route + "/nav", {"position": 1})
        assert status == 200, nav
        status, saved = _http(base, route + "/save", {
            "mask": raw_array_payload(changed), "target_token": nav["state"]["target_token"],
        })
        assert status == 200, saved
        status, applied = _http(base, route + "/apply", {
            "apply_id": "mask-apply", "target_token": saved["state"]["target_token"],
        })
        assert status == 200, applied
        offer = applied["result"]
        assert offer["tail_refresh_status"] == "not_supported_mask_head_source"
        assert offer["tail_refresh_reapproval_task_error"] == "ValueError: cannot write this task"
        assert "tail_refresh_tasks" not in offer
        # The registry refresh ran and the effects receipt was completed.
        assert [c["workflow_kind"] for c in registry_calls] == ["subject_mask_component"]
        assert store.count_pending_session_checkpoint_apply_effects(task_id="mask-task") == 0
    with _running_server(store, user="alice") as base:
        status, state = _http(base, route + "/state")
        assert state["state"]["tail_refresh"]["tail_refresh_reapproval_task_error"] == (
            "ValueError: cannot write this task"
        )
    assert len(store.list_events(task_id="mask-task", event_type=TASK_ERROR_EVENT)) == 1
    assert store.list_events(task_id="mask-task", event_type=TASK_OFFER_EVENT) == []

    # The same Apply's effect run again with a working store opens the task,
    # and the offer no longer carries the error.
    store.fail_upsert = False
    runtime = _mask_runtime(store, path, result)
    retried = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="mask-apply", expected_mask_revision=1
    )
    (offered,) = retried["tail_refresh_tasks"]
    assert store.get_task(offered["task_id"])["scope"]["target_roi_indices"] == [1]
    assert "tail_refresh_reapproval_task_error" not in retried
    assert tail_successor_offer(store, runtime) == retried
    store.close()


def test_a_failing_task_write_is_recorded_once_per_apply(mask_version, tmp_path):
    from fisheye.labeling.web_keypoint_mask_reapproval import TASK_ERROR_EVENT

    path, result, run = mask_version
    edit = result["paths"]["mask_edit"]
    store = _failing_store(tmp_path)
    store.fail_upsert = True
    _apply_paint(path, edit, 0, LEFT, 26, 58)
    _stamp_revision(path, edit, 1, "apply-1")
    runtime = _mask_runtime(store, path, result)
    for _ in range(2):  # a failing effect run twice
        offer = refresh_training_tail_after_mask_apply(
            store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=1
        )
        assert offer["tail_refresh_reapproval_task_error"] == "ValueError: cannot write this task"
    assert len(store.list_events(task_id="mask-task", event_type=TASK_ERROR_EVENT)) == 1
    assert _reapproval_tasks(store) == []
    store.close()


def test_a_failing_supersede_is_handled_like_a_failing_task_write(mask_version, tmp_path):
    from fisheye.labeling.web_keypoint_mask_reapproval import TASK_ERROR_EVENT

    path, result, run = mask_version
    edit = result["paths"]["mask_edit"]
    store = _failing_store(tmp_path)
    _apply_paint(path, edit, 0, LEFT, 26, 58)
    _stamp_revision(path, edit, 1, "apply-1")
    runtime = _mask_runtime(store, path, result)
    (first,) = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=1
    )["tail_refresh_tasks"]
    store.fail_supersede = True
    _apply_paint(path, edit, 2, LEFT, 26, 58)
    _stamp_revision(path, edit, 2, "apply-2")
    runtime = _mask_runtime(store, path, result)
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-2", expected_mask_revision=2
    )
    assert offer["tail_refresh_reapproval_task_error"] == "ValueError: cannot supersede"
    assert "tail_refresh_tasks" not in offer
    assert store.get_task(first["task_id"])["state"] == "pending"  # not stranded
    assert len(store.list_events(task_id="mask-task", event_type=TASK_ERROR_EVENT)) == 1
    store.fail_supersede = False
    retried = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-2", expected_mask_revision=2
    )
    (newer,) = retried["tail_refresh_tasks"]
    assert store.get_task(first["task_id"])["state"] == "superseded"
    assert store.get_task(newer["task_id"])["scope"]["target_roi_indices"] == [0, 2]
    assert "tail_refresh_reapproval_task_error" not in retried
    store.close()


def test_a_replacement_task_that_cannot_be_created_restores_the_older_task(mask_version, tmp_path):
    path, result, run = mask_version
    edit = result["paths"]["mask_edit"]
    store = _failing_store(tmp_path)
    _apply_paint(path, edit, 0, LEFT, 26, 58)
    _stamp_revision(path, edit, 1, "apply-1")
    runtime = _mask_runtime(store, path, result)
    (first,) = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=1
    )["tail_refresh_tasks"]
    store.fail_upsert = True
    _apply_paint(path, edit, 2, LEFT, 26, 58)
    _stamp_revision(path, edit, 2, "apply-2")
    runtime = _mask_runtime(store, path, result)
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-2", expected_mask_revision=2
    )
    assert offer["tail_refresh_reapproval_task_error"] == "ValueError: cannot write this task"
    assert store.get_task(first["task_id"])["state"] == "pending"
    store.close()


# --------------------------------------------------------------------------
# A version still being labeled: keep labeling, approve, then re-approve


def test_http_unapproved_version_is_finished_approved_and_reapproved_keeping_hand_points(tmp_path, scratch):
    from fisheye.labeling.web_responses import raw_array_payload
    from fisheye.training import native_mask_tail_review as native
    from tests.unit.fisheye.native_mask_head_fixtures import build_native_store
    from tests.unit.fisheye.test_labeling_web_routes import _running_server

    path = build_native_store(tmp_path / "labeling.zarr", with_pose=False)
    result = native.generate_native_mask_review(
        archive=path, mask_run="masks", version="m1", head_source="masks", apply=True,
        scratch_root=scratch,
    )
    run = result["paths"]["pose_edit"].split("/")[1]
    mask_run = result["paths"]["mask_edit"].split("/")[1]
    store = _store(tmp_path, "alice")
    _keypoint_task(store, path, run, "kp", "alice")
    store.upsert_task(
        recording_id=RECORDING, task_id="mask-task", workflow_kind="subject_mask_component",
        run_name=mask_run, component_name="eye_left", task_assignee_user="alice",
        scope={"zarr_path": str(path), "refined_run": mask_run},
    )
    kp = f"/api/sessions/{store.create_session(task_id='kp', user='alice').session_id}/keypoints"
    mask = f"/api/sessions/{store.create_session(task_id='mask-task', user='alice').session_id}/subject-mask"
    pose_path = f"refined_keypoints_runs/{run}"

    with _running_server(store, user="alice") as base:
        # 1. Hand-place fin points on rows 0 and 1 through Save and Apply.
        for position in (0, 1):
            status, nav = _http(base, kp + "/nav", {"position": position})
            assert status == 200, nav
            status, current = _http(base, kp + "/roi/current")
            assert "mask_reapproval_row" not in current and "mask_derivation" not in current["state"]
            fins = [i for i, label in enumerate(current["labels"]) if "pectoral" in label]
            assert fins
            points = [list(p) for p in current["points"]]
            for offset, index in enumerate(fins):
                points[index] = [70.0 + offset + position, 50.0 + offset]
            assert all(None not in p for p in points)
            status, saved = _http(base, kp + "/save", {
                "points": points, "target_token": current["state"]["target_token"],
            })
            assert status == 200, saved
        status, applied = _http(base, kp + "/apply", {
            "apply_id": "fins", "checkpoint_snapshot_sha256": saved["state"]["checkpoint_snapshot_sha256"],
            "target_token": saved["state"]["target_token"],
        })
        assert status == 200, applied
        pose = _root(path)[pose_path]
        hand_points = np.asarray(pose["keypoints_roi"][:, fins]).copy()
        hand_origins = np.asarray(pose["keypoint_origin"][:]).copy()
        assert np.isfinite(hand_points[:2]).all()

        # 2. Correct a derivation channel of row 1 through mask Save and Apply.
        status, nav = _http(base, mask + "/nav", {"position": 1})
        changed = np.asarray(_root(path)[result["paths"]["mask_edit"]]["masks_roi"][1, LEFT]).copy()
        changed[26, 63] = 1 - changed[26, 63]
        status, saved_mask = _http(base, mask + "/save", {
            "mask": raw_array_payload(changed), "target_token": nav["state"]["target_token"],
        })
        assert status == 200, saved_mask
        status, mask_applied = _http(base, mask + "/apply", {
            "apply_id": "mask-fix", "target_token": saved_mask["state"]["target_token"],
        })
        assert status == 200, mask_applied
        offer = mask_applied["result"]
        assert offer["tail_refresh_status"] == "not_supported_mask_head_source"
        assert "tail_refresh_tasks" not in offer
        assert offer["tail_refresh_outdated_unapproved"] == [{
            "refined_run": run, "review_state": None, "outdated_row_count": 1,
            "head_source": "masks",
        }]
        assert _reapproval_tasks(store) == []
        (event,) = store.list_events(task_id="mask-task", event_type=TASK_OFFER_EVENT)
        assert event["after"]["versions"][0]["no_task_reason"] == "not_approved_yet_reapprove_after_approval"

        # 3. The keypoint editor says what to do, in order, and shows row 1's
        # corrected outline already; viewing it now counts later.
        status, state = _http(base, kp + "/state")
        notice = state["state"]["mask_derivation"]
        assert notice["status"] == "outdated" and notice["review_state"] is None  # never reviewed
        assert [r["roi_idx"] for r in notice["outdated_rows"]] == [1]
        assert notice["next_steps"][0] == "Keep labeling: finish the labels and approve the version."
        assert notice["next_steps"][-1] == "Use 'Re-approve against corrected masks'."
        assert "ROI 1." in notice["message"] and "hand-placed points (fins included)" in notice["message"]
        assert notice["reapproval_available"] is False and notice["rows_to_view"] == [1]
        status, nav = _http(base, kp + "/nav", {"position": 1})
        status, current = _http(base, kp + "/roi/current")
        assert current["mask_reapproval_row"]["served"] is True
        assert any(o["changed"] and o["points"] for o in current["mask_reapproval_row"]["outlines"])
        status, refused = _http(base, kp + "/mask-reapproval", {"target_token": current["state"]["target_token"]})
        assert status == 409 and refused["error"] == "review_state_not_approved"
        assert "review state is unset. Keep labeling: finish the labels and approve the version, then re-approve" in refused["details"]
        assert "Rows you have already viewed with the corrected outline still count" in refused["details"]
        assert "hand-placed points (fins included) and hand corrections are lost" in refused["details"]

        # 4. Approve as usual in this whole-run session: the refreshed state
        # offers re-approval at once, with nothing left to view.
        status, approved = _http(base, kp + "/review-status", {
            "state": "approved", "target_token": current["state"]["target_token"],
        })
        assert status == 200, approved
        after = approved["state"]["mask_derivation"]
        assert after["review_state"] == "approved" and after["reapproval_available"] is True
        assert after["rows_to_view"] == [] and after["rows_changed_since_viewed"] == []
        assert after["next_steps"][0].startswith("View each outdated row")
        with pytest.raises(OutdatedMaskDerivationError):
            require_current_mask_derivation(_root(path), run)

        # 5. Re-approve: export accepts, and the hand-placed points are untouched.
        status, done = _http(base, kp + "/mask-reapproval", {"target_token": approved["state"]["target_token"]})
        assert status == 200, done
        assert [r["roi_idx"] for r in done["result"]["reapproved_rows"]] == [1]
    assert require_current_mask_derivation(_root(path), run).status == CURRENT
    pose = _root(path)[pose_path]
    assert np.asarray(pose["keypoints_roi"][:, fins]).tobytes() == hand_points.tobytes()
    assert np.asarray(pose["keypoint_origin"][:]).tobytes() == hand_origins.tobytes()
    store.close()
