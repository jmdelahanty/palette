"""Native tail review: head points from a named keypoint run or from approved masks.

Real producer, publisher, editor and successor paths on ``tmp_path`` stores.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.labeling.tail_successor_lineage import (
    KEYPOINT_FAMILY,
    MASK_FAMILY,
    newer_version_of,
    read_family_lineage,
)
from fisheye.labeling.web_mask_tail_refresh import refresh_training_tail_after_mask_apply
from fisheye.shared.detect_reason_codec import read_reason_labels
from fisheye.shared.keypoint_origin import KEYPOINT_ORIGIN_CODES
from fisheye.shared.mask_geometry import mask_pixel_centroid
from fisheye.shared.recovered_training_review_contract import native_head_source
from fisheye.training import native_mask_tail_review as native
from fisheye.training.mask_tail_apply_refresh import (
    regenerate_training_tail_version,
    upgrade_training_tail_geometry_version,
)
from fisheye.training.mask_tail_keypoints import (
    CONTINUOUS_MASK_CENTROID_HEAD_ORIENTATION,
    CONTINUOUS_RECIPE_IDS,
    MASK_CENTROID_HEAD_ORIENTATION,
    MASK_HEAD_POINT_METHOD,
    RECIPE,
    mask_centroid_head_points,
)
from fisheye.training.recover_merged_subject_masks import validate_initial_payload
from fisheye.tune.keypoint_review_backend import (
    resolve_review_session,
    save_roi_correction,
)
from tests.unit.fisheye.native_mask_head_fixtures import (
    NAMED_EYE_LABELS,
    build_native_store,
    payload_fingerprint,
)

MASK_DERIVED = KEYPOINT_ORIGIN_CODES["mask_derived"]
EXISTING = KEYPOINT_ORIGIN_CODES["existing_keypoint"]
MISSING = KEYPOINT_ORIGIN_CODES["missing"]

# Keypoint-sourced fingerprints captured from unmodified main (cc529083c) with
# ``payload_fingerprint`` on the same fixtures: (layout, planned, published).
MAIN_KEYPOINT_FINGERPRINTS = {
    "union": (
        "231f3b77f7fdce5c9b817e48ffd380accc1acfa26b0a613fe6e28c72bc4e7115",
        "1e4060311201e3b086ef8152adf93b93321b50368ddca2c1dadc491bfbbc9710",
    ),
    "named_eyes": (
        "14be4b2d2a45f1d3ca25be871ad56e5862cfd03e9eb485dae4755f3b3873085a",
        "d13fba92080313d28d41d18ed7844260488ca1f684510debf81f0fb4382ecfeb",
    ),
}
KEYPOINT_BINDING_KEYS = ("keypoint_run", "keypoint_run_attrs", "source_keypoint_labels")


def generate(path, version, *, scratch, **kwargs):
    kwargs.setdefault("mask_run", "masks")
    return native.generate_native_mask_review(
        archive=path, version=version, scratch_root=scratch, **kwargs
    )


@pytest.fixture
def scratch(tmp_path):
    path = tmp_path / "scratch"
    path.mkdir()
    return path


@pytest.fixture
def mask_only_store(tmp_path):
    return build_native_store(tmp_path / "mask_only.zarr", with_pose=False)


@pytest.fixture
def both_store(tmp_path):
    return build_native_store(tmp_path / "both.zarr")


def _published(path, result, key):
    root = zarr.open_group(str(path), mode="r", use_consolidated=True)
    return root[result["paths"][key]]


def _nothing_published(path, version):
    return not any(
        (path / rel).exists() for rel in native.run_paths(version, native=True).values()
    )


def test_masks_source_plans_and_publishes_without_a_keypoint_run(mask_only_store, scratch):
    plan = generate(mask_only_store, "m1", head_source="masks", scratch=scratch)
    binding = plan["source_bindings"]
    assert plan["status"] == "planned" and plan["row_count"] == 3
    assert _nothing_published(mask_only_store, "m1")
    assert binding["head_source"] == "masks"
    assert binding["head_point_method"] == MASK_HEAD_POINT_METHOD
    assert binding["head_point_labels"] == ["swim_bladder", "eye_left", "eye_right"]
    assert not any(key in binding for key in KEYPOINT_BINDING_KEYS)
    assert "source_keypoints_roi" not in binding["source_array_sha256"]

    result = generate(mask_only_store, "m1", head_source="masks", apply=True, scratch=scratch)
    seed = _published(mask_only_store, result, "seed")
    points = np.asarray(seed["keypoints_roi"][:])
    # Expected head points straight from the shared helper and the stored
    # continuous pixel-edge convention: pixel (i, j) is centred at i+0.5, j+0.5.
    source = zarr.open_group(str(mask_only_store), mode="r", use_consolidated=False)
    masks = np.asarray(source["refined_subject_masks_runs/masks/masks_roi"][:])
    rows = np.asarray(seed["source_training_crop_row_ids"][:])
    order = {int(r): i for i, r in enumerate(source["refined_subject_masks_runs/masks/source_crop_row_ids"][:])}
    for out_row, crop_row in enumerate(rows):
        for point, label in enumerate(("swim_bladder", "eye_left", "eye_right")):
            channel = masks[order[int(crop_row)], NAMED_EYE_LABELS.index(label)]
            np.testing.assert_array_equal(
                points[out_row, point], mask_pixel_centroid(channel) + 0.5
            )
    np.testing.assert_array_equal(points[0, :3], [[64.5, 43.5], [58.5, 26.5], [70.5, 26.5]])
    origins = np.asarray(seed["keypoint_origin"][:])
    assert (origins[:, :3] == MASK_DERIVED).all()
    assert (origins[:, 3:14] == MASK_DERIVED).all()
    assert (origins[:, 14:18] == MISSING).all()
    assert np.asarray(seed["tail_valid"][:]).all()
    assert result["tail_valid_count"] == 3 and not result["failures"]
    assert seed.attrs["keypoint_origin_codes"] == {"missing": 0, "mask_derived": 2, "manual": 3}
    recipe = seed.attrs["derivation_recipe"]
    # New versions use the continuous-pixel successor of the tail recipe.
    assert recipe["id"] == CONTINUOUS_RECIPE_IDS[RECIPE["id"]]
    assert recipe["orientation"] == CONTINUOUS_MASK_CENTROID_HEAD_ORIENTATION
    assert recipe["stored_point_convention"] == "continuous_pixel_edge"
    assert recipe["head_point_method"] == MASK_HEAD_POINT_METHOD
    assert recipe["existing_keypoint_policy"] == "none_no_keypoint_run_read_v1"
    for key, path in result["paths"].items():
        run = _published(mask_only_store, result, key)
        assert validate_initial_payload(mask_only_store / path)["valid"]
        assert native_head_source(run.attrs["source_bindings"]) == "masks"
        assert not any(k in run.attrs["source_bindings"] for k in KEYPOINT_BINDING_KEYS)
        assert run.attrs["run_provenance"]["input_run_ids"] == {"native_masks": "masks"}
        assert "source_keypoints_roi" not in run and "source_pose_local_row" not in run
    keypoint_task = next(t for t in result["tasks"] if t["workflow_kind"] == "keypoints")
    assert "head" in keypoint_task["title"] and "retained" not in keypoint_task["title"]
    assert "no keypoint run was read" in keypoint_task["notes"]


def test_keypoints_source_on_a_store_without_keypoints_is_refused(mask_only_store, scratch):
    with pytest.raises(
        ValueError,
        match=r"Head source 'keypoints' needs refined_keypoints_runs/pose, which this archive does not have",
    ):
        generate(mask_only_store, "k1", keypoint_run="pose", apply=True, scratch=scratch)
    with pytest.raises(ValueError, match="Exact non-hidden run names are required"):
        generate(mask_only_store, "k1", apply=True, scratch=scratch)
    assert _nothing_published(mask_only_store, "k1")


@pytest.mark.parametrize("layout", ["union", "named_eyes"])
@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
def test_keypoints_source_matches_main_exactly(tmp_path, scratch, layout, explicit):
    path = build_native_store(tmp_path / "native_training.zarr", layout=layout)
    # Since 2026-12-23 new versions use the continuous-pixel recipes; the
    # historical recipes are reproduced exactly with point_convention.
    kwargs = dict(
        keypoint_run="pose", point_convention="raster_index",
        **({"head_source": "keypoints"} if explicit else {}),
    )
    plan = generate(path, "v1", scratch=scratch, **kwargs)
    result = generate(path, "v1", apply=True, scratch=scratch, **kwargs)
    assert (payload_fingerprint(path, plan), payload_fingerprint(path, result)) == (
        MAIN_KEYPOINT_FINGERPRINTS[layout]
    )
    assert "head_source" not in result["source_bindings"]


def test_both_sources_on_one_store_differ_only_where_expected(both_store, scratch):
    kp = generate(both_store, "kp", keypoint_run="pose", apply=True, scratch=scratch)
    mk = generate(both_store, "mk", head_source="masks", apply=True, scratch=scratch)
    expected_differences = {
        "seed": {"keypoints_roi", "keypoint_origin", "keypoint_confidences", "tail_arc_length_px", "tail_spline_u"},
        "pose_edit": {"keypoints_roi", "keypoint_origin", "keypoint_confidences", "tail_arc_length_px", "tail_spline_u"},
    }
    keypoint_only = {"source_pose_local_row"}
    for key in kp["paths"]:
        a, b = _published(both_store, kp, key), _published(both_store, mk, key)
        names_a, names_b = {n for n, _ in a.arrays()}, {n for n, _ in b.arrays()}
        only_kp = keypoint_only | ({"source_keypoints_roi"} if key in expected_differences else set())
        assert names_a - names_b == only_kp and not names_b - names_a
        differing = {
            name
            for name in names_a & names_b
            if not np.array_equal(
                np.asarray(a[name][:]), np.asarray(b[name][:]),
                equal_nan=np.asarray(a[name][:]).dtype.kind == "f",
            )
        }
        assert differing == expected_differences.get(key, set()), key
    a, b = _published(both_store, kp, "seed"), _published(both_store, mk, "seed")
    pa, pb = np.asarray(a["keypoints_roi"][:]), np.asarray(b["keypoints_roi"][:])
    # The fixture's keypoints sit on the centroids' raster indices: the masks
    # source differs by exactly the half-pixel convention shift.
    np.testing.assert_array_equal(pb[:, :3], pa[:, :3] + 0.5)
    # The same masks give the same tail to well under a pixel; only the
    # orientation input moved.
    np.testing.assert_allclose(pb[:, 3:14], pa[:, 3:14], atol=1e-2)
    np.testing.assert_array_equal(a["tail_valid"][:], b["tail_valid"][:])
    oa, ob = np.asarray(a["keypoint_origin"][:]), np.asarray(b["keypoint_origin"][:])
    assert (oa[:, :3] == EXISTING).all() and (ob[:, :3] == MASK_DERIVED).all()
    assert (oa[:, 18] == EXISTING).all() and (ob[:, 18] == MASK_DERIVED).all()
    assert (oa[:, 17] == EXISTING).all() and (ob[:, 17] == MISSING).all()
    np.testing.assert_array_equal(oa[:, 3:17], ob[:, 3:17])
    kb, mb = kp["source_bindings"], mk["source_bindings"]
    assert {k for k in kb if k not in mb} == set(KEYPOINT_BINDING_KEYS)
    assert {k for k in mb if k not in kb} == {"head_source", "head_point_method", "head_point_labels"}
    assert native_head_source(kb) == "keypoints" and native_head_source(mb) == "masks"


def test_masks_source_refuses_missing_eye_channels(tmp_path, scratch):
    path = build_native_store(tmp_path / "union.zarr", layout="union", with_pose=False)
    with pytest.raises(
        ValueError,
        match=r"Head source 'masks' needs mask channels swim_bladder, eye_left, eye_right; mask run 'masks' lacks eye_left, eye_right",
    ):
        generate(path, "m1", head_source="masks", apply=True, scratch=scratch)
    assert _nothing_published(path, "m1")


@pytest.mark.parametrize("component", ["eye_left", "subject_body"])
def test_masks_source_refuses_an_unapproved_component(mask_only_store, scratch, component):
    root = zarr.open_group(str(mask_only_store), mode="a", use_consolidated=False)
    mask = root["refined_subject_masks_runs/masks"]
    reviews = dict(mask.attrs["component_review_statuses"])
    reviews[component] = {**reviews[component], "state": "needs_review"}
    mask.attrs["component_review_statuses"] = reviews
    with pytest.raises(ValueError, match="Complete, manually approved training masks are required"):
        generate(mask_only_store, "m1", head_source="masks", apply=True, scratch=scratch)
    assert _nothing_published(mask_only_store, "m1")


@pytest.mark.parametrize(
    "fault, message",
    [
        ("partial", "Partially supervised mask rows are not accepted"),
        ("unavailable", "Every declared mask channel must be available"),
        ("nonbinary", "only binary 0/1 pixels"),
        ("incomplete", "Complete, manually approved training masks are required"),
    ],
)
def test_masks_source_keeps_the_existing_mask_requirements(mask_only_store, scratch, fault, message):
    root = zarr.open_group(str(mask_only_store), mode="a", use_consolidated=False)
    mask = root["refined_subject_masks_runs/masks"]
    if fault == "partial":
        valid = np.ones((3, 4), bool)
        valid[1, 2] = False
        mask.create_array("target_valid_channels", data=valid)
    elif fault == "unavailable":
        mask["available_channels"][2] = False
    elif fault == "nonbinary":
        mask["masks_roi"][0, 2, 26, 58] = 2
    else:
        mask.attrs["palette_run_completion_status"] = "started"
    with pytest.raises(ValueError, match=message):
        generate(mask_only_store, "m1", head_source="masks", apply=True, scratch=scratch)
    assert _nothing_published(mask_only_store, "m1")


def test_unknown_head_source_and_mixed_arguments_are_refused(both_store, scratch, tmp_path):
    with pytest.raises(ValueError, match="Unknown native head source 'both'"):
        generate(both_store, "x1", keypoint_run="pose", head_source="both", scratch=scratch)
    with pytest.raises(ValueError, match="Unknown native head source 'both'"):
        native.read_native_source(both_store, mask_run="masks", head_source="both")
    with pytest.raises(ValueError, match="Head source 'masks' reads no keypoint run"):
        generate(both_store, "x1", keypoint_run="pose", head_source="masks", scratch=scratch)
    report = tmp_path / "report.json"
    base = [str(both_store), "--mask-run", "masks", "--version", "x1", "--report", str(report)]
    for argv in (
        [*base, "--head-source", "both", "--keypoint-run", "pose"],
        base,
        [*base, "--head-source", "masks", "--keypoint-run", "pose"],
    ):
        with pytest.raises(SystemExit):
            native.main(argv)
    assert not report.exists() and _nothing_published(both_store, "x1")
    native.main([*base, "--head-source", "masks", "--scratch-root", str(scratch)])
    assert report.exists() and _nothing_published(both_store, "x1")


def test_empty_eye_channel_keeps_the_row_without_inventing_a_point(tmp_path, scratch):
    path = build_native_store(tmp_path / "empty_eye.zarr", with_pose=False, empty_eye_row=0)
    result = generate(path, "m1", head_source="masks", apply=True, scratch=scratch)
    seed = _published(path, result, "seed")
    # Mask row 0 holds crop row 2; find the output row by that identity.
    row = int(np.flatnonzero(np.asarray(seed["source_training_crop_row_ids"][:]) == 2)[0])
    points = np.asarray(seed["keypoints_roi"][:])
    origins = np.asarray(seed["keypoint_origin"][:])
    assert result["row_count"] == 3 and len(points) == 3
    assert np.isnan(points[row, 1]).all() and origins[row, 1] == MISSING
    assert np.isfinite(points[row, [0, 2]]).all()
    assert (origins[row, [0, 2]] == MASK_DERIVED).all()
    assert not seed["tail_valid"][row] and np.isnan(points[row, 3:14]).all()
    assert (origins[row, 3:] == MISSING).all()
    reason = str(read_reason_labels(seed)[row])
    assert reason.startswith("tail_derivation_failed:") and "needs_manual_review" in reason
    assert [f["roi_idx"] for f in result["failures"]] == [row]
    others = [i for i in range(3) if i != row]
    assert np.asarray(seed["tail_valid"][:])[others].all()
    direct = mask_centroid_head_points(
        np.zeros((1, 4, 8, 8), np.uint8), NAMED_EYE_LABELS
    )
    assert np.isnan(direct).all()


def test_editor_opens_and_saves_a_mask_sourced_payload(mask_only_store, scratch):
    result = generate(mask_only_store, "m1", head_source="masks", apply=True, scratch=scratch)
    session = resolve_review_session(
        str(mask_only_store),
        refined_run=result["paths"]["pose_edit"].split("/")[1],
        crop_run=result["paths"]["crop"].split("/")[1],
        include_all=True,
    )
    points = np.asarray(session.kp_roi_arr[0]).copy()
    points[~np.isfinite(points).all(axis=1)] = [64, 60]
    save_roi_correction(session, position=0, points=points)
    assert session.refined["training_eligible"][0]
    assert session.refined["keypoint_origin"][0, 14] == KEYPOINT_ORIGIN_CODES["manual"]
    assert session.refined["keypoint_origin"][0, 0] == MASK_DERIVED


def test_corrected_masks_reseed_mask_heads_and_refuse_a_mixed_head_source(mask_only_store, both_store, scratch):
    first = generate(mask_only_store, "m1", head_source="masks", apply=True, scratch=scratch)
    root = zarr.open_group(str(mask_only_store), mode="a", use_consolidated=False)
    edit = first["paths"]["mask_edit"]
    left = NAMED_EYE_LABELS.index("eye_left")
    corrected = np.asarray(root[edit]["masks_roi"][0, left])
    root[edit]["masks_roi"][0, left] = np.roll(corrected, 2, axis=1)
    second = generate(
        mask_only_store, "m2", head_source="masks", apply=True, scratch=scratch,
        refined_mask_run=edit.split("/")[1],
    )
    one, two = (np.asarray(_published(mask_only_store, r, "seed")["keypoints_roi"][:]) for r in (first, second))
    np.testing.assert_array_equal(two[0, 1], one[0, 1] + [2, 0])
    np.testing.assert_array_equal(two[1:, :3], one[1:, :3])
    assert second["source_bindings"]["derivation_head_keypoints_sha256"]
    assert second["source_bindings"]["refined_mask_snapshot"]["run_path"] == edit
    # A keypoint-sourced version's corrected masks cannot seed a mask-sourced
    # version, nor the reverse.
    kp = generate(both_store, "kp", keypoint_run="pose", apply=True, scratch=scratch)
    mk = generate(both_store, "mk", head_source="masks", apply=True, scratch=scratch)
    with pytest.raises(ValueError, match="head source is 'keypoints'; this version's head source is 'masks'"):
        generate(both_store, "x", head_source="masks", scratch=scratch,
                 refined_mask_run=kp["paths"]["mask_edit"].split("/")[1])
    with pytest.raises(ValueError, match="head source is 'masks'; this version's head source is 'keypoints'"):
        generate(both_store, "x", keypoint_run="pose", scratch=scratch,
                 refined_mask_run=mk["paths"]["mask_edit"].split("/")[1])


def test_tail_successor_publishers_refuse_a_mask_sourced_payload(mask_only_store, scratch):
    result = generate(mask_only_store, "m1", head_source="masks", apply=True, scratch=scratch)
    mask_run = result["paths"]["mask_edit"].split("/")[1]
    pose_run = result["paths"]["pose_edit"].split("/")[1]
    before = sorted(p.name for p in (mask_only_store / "keypoints_runs").iterdir())
    with pytest.raises(ValueError, match=r"does not support a native payload whose head points came from masks"):
        regenerate_training_tail_version(
            archive=mask_only_store, refined_mask_run=mask_run, refined_keypoint_run=pose_run,
            apply_id="apply-1", expected_mask_revision=0, scratch_root=scratch,
        )
    with pytest.raises(ValueError, match=r"head_source='masks'"):
        upgrade_training_tail_geometry_version(
            archive=mask_only_store, refined_mask_run=mask_run, refined_keypoint_run=pose_run,
            upgrade_id="upgrade-1", expected_mask_revision=0, target_rows=[0],
            scratch_root=scratch,
        )
    assert sorted(p.name for p in (mask_only_store / "keypoints_runs").iterdir()) == before


@pytest.mark.parametrize("component", ["subject_body", "swim_bladder", "eye_left", "eye_right"])
def test_browser_mask_apply_declines_a_successor_by_name(mask_only_store, both_store, scratch, tmp_path, component):
    from fisheye.labeling.assignment_store import LabelingStore
    from fisheye.labeling.web_subject_mask_apply_state import (
        TAIL_SUCCESSOR_EVENT,
        tail_successor_offer,
    )

    result = generate(mask_only_store, "m1", head_source="masks", apply=True, scratch=scratch)
    root = zarr.open_group(str(mask_only_store), mode="r", use_consolidated=False)
    mask_run = result["paths"]["mask_edit"].split("/")[1]
    store = LabelingStore(tmp_path / "review.sqlite")
    store.assign_recording(recording_id="native", assignee_user="reviewer", assigned_by="reviewer")
    store.upsert_task(
        recording_id="native", task_id="mask-task", workflow_kind="subject_mask_component",
        run_name=mask_run, component_name=component,
        scope={"zarr_path": str(mask_only_store), "refined_run": mask_run},
    )
    runtime = SimpleNamespace(
        refined=SimpleNamespace(group=root[result["paths"]["mask_edit"]], run_name=mask_run),
        component_name=component, task_id="mask-task", recording_id="native", user="reviewer",
    )
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=0
    )
    assert offer["tail_refresh_status"] == "not_supported_mask_head_source"
    assert "--head-source masks" in offer["tail_refresh_detail"]
    assert offer["tail_refresh_mask_revision"] == 0
    # A retry of the same Apply reuses the one recorded refusal.
    assert refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=0
    ) == offer
    events = store.list_events(task_id="mask-task", event_type=TAIL_SUCCESSOR_EVENT)
    assert len(events) == 1 and events[0]["target"] == {"apply_id": "apply-1"}
    assert tail_successor_offer(store, runtime) == offer
    # A different recorded revision does not represent the current edit.
    assert tail_successor_offer(store, runtime, expected_mask_revision=1) == {}
    with pytest.raises(RuntimeError, match="different mask revision"):
        tail_successor_offer(store, runtime, apply_id="apply-1", expected_mask_revision=1)
    # A keypoint-sourced payload is unaffected: eye Apply stays not applicable.
    kp = generate(both_store, "kp", keypoint_run="pose", apply=True, scratch=scratch)
    kp_root = zarr.open_group(str(both_store), mode="r", use_consolidated=False)
    runtime.refined.group = kp_root[kp["paths"]["mask_edit"]]
    if component.startswith("eye"):
        assert refresh_training_tail_after_mask_apply(
            store=store, runtime=runtime, apply_id="apply-2", expected_mask_revision=0
        ) == {"tail_refresh_status": "not_applicable"}
    # A recorded refusal cannot be read against a keypoint-sourced mask run.
    runtime.refined.run_name = mask_run
    with pytest.raises(RuntimeError, match="conflicting source binding"):
        tail_successor_offer(store, runtime, apply_id="apply-1", expected_mask_revision=0)
    store.close()


def test_tampered_head_source_is_refused_not_read_as_either(mask_only_store, scratch):
    result = generate(mask_only_store, "m1", head_source="masks", apply=True, scratch=scratch)
    root = zarr.open_group(str(mask_only_store), mode="a", use_consolidated=False)
    group = root[result["paths"]["mask_edit"]]
    binding = dict(group.attrs["source_bindings"])
    binding["head_source"] = "bogus"
    group.attrs["source_bindings"] = binding
    runtime = SimpleNamespace(refined=SimpleNamespace(group=group, run_name="unused"), component_name="subject_body")
    with pytest.raises(ValueError, match="Unknown native head source 'bogus'"):
        refresh_training_tail_after_mask_apply(
            store=None, runtime=runtime, apply_id="apply-1", expected_mask_revision=0
        )
    assert not validate_initial_payload(mask_only_store / result["paths"]["mask_edit"])["valid"]


def test_lineage_readers_see_a_mask_sourced_payload_as_a_root_version(mask_only_store, scratch):
    result = generate(mask_only_store, "m1", head_source="masks", apply=True, scratch=scratch)
    root = zarr.open_group(str(mask_only_store), mode="r", use_consolidated=False)
    pose_run = result["paths"]["pose_edit"].split("/")[1]
    mask_run = result["paths"]["mask_edit"].split("/")[1]
    assert read_family_lineage(root, KEYPOINT_FAMILY).parent[pose_run] is None
    assert read_family_lineage(root, MASK_FAMILY).parent[mask_run] is None
    assert newer_version_of(mask_only_store, pose_run) is None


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


@pytest.mark.parametrize("component", ["subject_body", "eye_left"])
def test_http_mask_apply_on_mask_sourced_payload_reports_the_refusal_after_reload(
    mask_only_store, scratch, tmp_path, component
):
    from fisheye.labeling import web
    from fisheye.labeling.assignment_store import LabelingStore
    from tests.unit.fisheye.test_labeling_web_routes import _running_server

    result = generate(mask_only_store, "m1", head_source="masks", apply=True, scratch=scratch)
    mask_run = result["paths"]["mask_edit"].split("/")[1]
    pose_run = result["paths"]["pose_edit"].split("/")[1]
    store = LabelingStore(tmp_path / "review.sqlite")
    store.assign_recording(recording_id="native", assignee_user="reviewer", assigned_by="reviewer")
    store.upsert_labeling_user(user_id="reviewer", status="active")
    store.upsert_task(
        recording_id="native", task_id="pose-task", workflow_kind="keypoints",
        run_name=pose_run, scope={"zarr_path": str(mask_only_store), "refined_run": pose_run},
    )
    store.upsert_task(
        recording_id="native", task_id="mask-task", workflow_kind="subject_mask_component",
        run_name=mask_run, component_name=component,
        scope={"zarr_path": str(mask_only_store), "refined_run": mask_run},
    )
    session = store.create_session(task_id="mask-task", user="reviewer")
    route = f"/api/sessions/{session.session_id}/subject-mask"
    channel = NAMED_EYE_LABELS.index(component)
    edit_path = mask_only_store / result["paths"]["mask_edit"]
    changed = np.asarray(
        zarr.open_group(str(edit_path), mode="r", use_consolidated=False)["masks_roi"][1, channel]
    ).copy()
    changed[0, 0] = 1
    pose_before = np.asarray(_published(mask_only_store, result, "pose_edit")["keypoints_roi"][:])
    try:
        with _running_server(store, user="reviewer") as base:
            status, nav = _http(base, route + "/nav", {"position": 1})
            assert status == 200, nav
            status, saved = _http(base, route + "/save", {
                "mask": web._raw_array_payload(changed),
                "target_token": nav["state"]["target_token"],
            })
            assert status == 200, saved
            status, applied = _http(base, route + "/apply", {
                "apply_id": "mask-apply", "target_token": saved["state"]["target_token"],
            })
            assert status == 200, applied
            revision = applied["result"]["edit_revision_after"]
            assert revision == applied["state"]["edit_revision"] == 1
            for offer in (applied["result"], applied["state"]["tail_refresh"]):
                assert offer["tail_refresh_status"] == "not_supported_mask_head_source"
                assert "--head-source masks" in offer["tail_refresh_detail"]
                assert offer["tail_refresh_mask_revision"] == revision
            assert store.count_pending_session_checkpoint_apply_effects(task_id="mask-task") == 0
            assert store.get_task("pose-task")["state"] == "pending"
        # Reload: a fresh server and a fresh state read return the same notice.
        with _running_server(store, user="reviewer") as base:
            status, state = _http(base, route + "/state")
            assert status == 200, state
            assert state["state"]["edit_revision"] == revision
            # The edit changed a derivation channel of row 1 of a version
            # that was never approved, so the refused refresh opens no
            # re-approval task; the offer names the version, which is to be
            # approved and then re-approved (2026-12-23;
            # web_keypoint_mask_reapproval). The refusal itself
            # is unchanged.
            assert state["state"]["tail_refresh"] == {
                key: applied["state"]["tail_refresh"][key]
                for key in (
                    "tail_refresh_status", "tail_refresh_detail",
                    "tail_refresh_mask_revision", "tail_refresh_outdated_unapproved",
                )
            }
            (unapproved,) = state["state"]["tail_refresh"]["tail_refresh_outdated_unapproved"]
            assert unapproved["refined_run"] == pose_run and unapproved["outdated_row_count"] == 1
            assert len(store.list_tasks(recording_id="native")) == 2  # no task added
            status, row = _http(base, route + "/roi/status")
            assert status == 200, row
            status, replay = _http(base, route + "/apply", {
                "apply_id": "mask-apply", "target_token": state["state"]["target_token"],
            })
            assert status == 200, replay
            assert replay["result"]["tail_refresh_status"] == "not_supported_mask_head_source"
    finally:
        store.close()
    current = zarr.open_group(str(mask_only_store), mode="r", use_consolidated=False)
    np.testing.assert_array_equal(current[result["paths"]["mask_edit"]]["masks_roi"][1, channel], changed)
    # The refused refresh leaves the keypoint version untouched (see report:
    # nothing marks it stale) and publishes no successor.
    np.testing.assert_array_equal(current[result["paths"]["pose_edit"]]["keypoints_roi"][:], pose_before)
    assert sorted(current["refined_keypoints_runs"].group_keys()) == [pose_run]


def test_editor_script_shows_the_refusal_notice_for_the_current_revision():
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    assert node is not None, "Node.js is required for the browser script regression"
    repo = Path(__file__).resolve().parents[3]
    run = subprocess.run(
        [node, str(repo / "tests/unit/fisheye/test_subject_mask_tail_refusal_notice_ui.cjs")],
        cwd=repo, capture_output=True, text=True, timeout=30, check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr


# Mask-sourced fingerprints captured from unmodified main (34ba0b6a5) with
# ``payload_fingerprint``: (empty eye row, planned, published).
MAIN_MASK_HEAD_FINGERPRINTS = {
    None: (
        "1e13170ba572c602dfb570f18d6e86781b893bdaeb7fde7fb144917adbb23f70",
        "ae1490407f1aec8f997121c3146c5711ee9dc9130bbdcfa4fe2ddd578bde0aeb",
    ),
    0: (
        "d9acf4d42eb3a3879653549a8e1c09d9c796166bb22d6d3300f40970f9c0c9a7",
        "b50273900ed6adfcccf46002ffd33eda3bc036991b4ca40c1e361d72f2b6e779",
    ),
}


@pytest.mark.parametrize("empty_eye_row", [None, 0])
def test_masks_source_historical_recipe_matches_main_exactly(tmp_path, scratch, empty_eye_row):
    path = build_native_store(
        tmp_path / "native_training.zarr", with_pose=False, empty_eye_row=empty_eye_row
    )
    kwargs = dict(head_source="masks", point_convention="raster_index")
    plan = generate(path, "m1", scratch=scratch, **kwargs)
    result = generate(path, "m1", apply=True, scratch=scratch, **kwargs)
    assert (payload_fingerprint(path, plan), payload_fingerprint(path, result)) == (
        MAIN_MASK_HEAD_FINGERPRINTS[empty_eye_row]
    )
    seed = _published(path, result, "seed")
    assert seed.attrs["derivation_recipe"]["orientation"] == MASK_CENTROID_HEAD_ORIENTATION
