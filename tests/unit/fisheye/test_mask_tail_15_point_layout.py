"""The 15-point mask-tail layout: ``head_tail11_fins_v2`` without the pectoral fins.

Decided 2026-12-24: keypoints seeded from masks use a 15-point skeleton
(``head_tail11_v1``), because the pectoral fins cannot be seen reliably in
the current rig. These tests run the real generators, publisher, keypoint
editor (checkpoint Save and Apply), review, selection listing and registry
extractor on ``tmp_path`` stores. The 19-point layout stays the default; its
own tests are unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import zarr

from fisheye.labeling.assignment_store import LabelingStore
from fisheye.labeling.web_keypoint_checkpoint_apply import apply_keypoint_checkpoints
from fisheye.labeling.web_keypoint_checkpoints import (
    _validate_points,
    keypoint_checkpoint_state,
    stage_keypoint_checkpoint,
)
from fisheye.labeling.web_mask_tail_refresh import refresh_training_tail_after_mask_apply
from fisheye.labeling.web_subject_mask_apply_state import (
    TAIL_REFRESH_LAYOUT_REFUSED,
    TAIL_REFRESH_MASK_HEAD_REFUSED,
)
from fisheye.labeling.web_runtimes import (
    _get_keypoint_runtime,
    _subject_mask_tail_border_status,
)
from fisheye.registry.db import Registry
from fisheye.registry.keypoint_quality_skeleton import query_keypoint_quality_by_skeleton
from fisheye.shared.detect_reason_codec import read_reason_labels
from fisheye.shared.keypoint_origin import KEYPOINT_ORIGIN_CODES
from fisheye.shared.pose_schema import schema_from_package
from fisheye.shared.recovered_training_review_contract import (
    TRAINING_ROW_POLICY,
    initial_contract_digest,
)
from fisheye.training import native_mask_tail_review as native
from fisheye.training.mask_derivation_currency import (
    CURRENT,
    OUTDATED,
    check_mask_derivation,
)
from fisheye.training.mask_tail_apply_refresh import regenerate_training_tail_version
from fisheye.training.mask_tail_keypoints import (
    CONTINUOUS_PIXEL_EDGE_POINTS,
    CONTINUOUS_RECIPE_IDS,
    HEAD_ANCHORED_RECIPE_ID,
    LEGACY_RECIPE,
    LEGACY_SCHEMA_NAME,
    NO_FINS_RECIPE_ID,
    NO_FINS_SCHEMA_NAME,
    RECIPE,
    SCHEMA_NAME,
    VISIBLE_ENDPOINT_RECIPE_ID,
    derive_tail_seed,
    recipe_for_schema,
    recipe_point_convention,
    recipe_with_visible_endpoint,
    registered_recipe,
)
from fisheye.training.recover_merged_subject_masks import (
    recover_subject_masks,
    validate_initial_payload,
)
from fisheye.training.recovered_mask_review_payload import (
    NOT_VISIBLE_TRAINING_ROW_POLICY,
    build_review_payload,
    run_paths,
)
from fisheye.training.reviewed_keypoint_selection import select_reviewed_keypoint_run
from fisheye.tune import keypoint_review_backend as editor
from fisheye.tune.recovered_keypoint_review import not_visible_mark_refusal
from fisheye.utils import list_reviewed_keypoint_training_rows as listing
from tests.integration.fisheye.test_recover_merged_subject_masks import sources  # noqa: F401
from tests.unit.fisheye.native_mask_head_fixtures import build_native_store

REPO = Path(__file__).resolve().parents[3]
SKELETON_15 = "pose_skel_head_tail11_v1"
SKELETON_19 = "pose_skel_head_tail11_fins_v2"
FIN_LABELS = [
    "right_pectoral_fin_insertion",
    "right_pectoral_fin_tip",
    "left_pectoral_fin_insertion",
    "left_pectoral_fin_tip",
]
LABELS_15 = [
    "swim_bladder", "eye_left", "eye_right", "tail_base",
    "tail_point_01", "tail_point_02", "tail_point_03", "tail_point_04", "tail_point_05",
    "tail_point_06", "tail_point_07", "tail_point_08", "tail_point_09", "tail_tip",
    "snout_tip",
]
# Where each of the 15 points sits in the 19-point layout.
KEPT_19 = list(range(14)) + [18]
MISSING = KEYPOINT_ORIGIN_CODES["missing"]
RECOVERED_HEAD = KEYPOINT_ORIGIN_CODES["recovered_head"]
MASK_DERIVED = KEYPOINT_ORIGIN_CODES["mask_derived"]
MANUAL = KEYPOINT_ORIGIN_CODES["manual"]
EXISTING = KEYPOINT_ORIGIN_CODES["existing_keypoint"]
NOT_VISIBLE = KEYPOINT_ORIGIN_CODES["manual_not_visible"]


@pytest.fixture
def scratch(tmp_path):
    path = tmp_path / "scratch"
    path.mkdir()
    return path


def generate(path, version, *, scratch, **kwargs):
    kwargs.setdefault("mask_run", "masks")
    return native.generate_native_mask_review(
        archive=path, version=version, scratch_root=scratch, **kwargs
    )


def _root(path, mode="r"):
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


# --- the layout ------------------------------------------------------------------


def test_schema_is_the_19_point_schema_without_the_four_fin_points():
    full = schema_from_package(SCHEMA_NAME)
    layout = schema_from_package(NO_FINS_SCHEMA_NAME)
    assert full.node_names[14:18] == FIN_LABELS
    assert layout.node_names == LABELS_15
    assert layout.node_names == [full.node_names[i] for i in KEPT_19]
    assert layout.num_keypoints == 15
    assert layout.metadata["skeleton_id"] == SKELETON_15
    # Every 19-point edge between kept points, re-indexed; no others.
    remap = {old: new for new, old in enumerate(KEPT_19)}
    expected = [
        [remap[a], remap[b]] for a, b in full.edges if a in remap and b in remap
    ]
    assert [list(edge) for edge in layout.edges] == expected
    assert layout.metadata["heading_computation"] == full.metadata["heading_computation"]
    assert layout.metadata["tail_sample_s"] == full.metadata["tail_sample_s"]


def test_recipe_has_its_own_id_and_the_19_point_geometry():
    recipe = recipe_for_schema(NO_FINS_SCHEMA_NAME, point_convention=CONTINUOUS_PIXEL_EDGE_POINTS)
    nineteen = recipe_for_schema(SCHEMA_NAME, point_convention=CONTINUOUS_PIXEL_EDGE_POINTS)
    assert recipe["id"] == NO_FINS_RECIPE_ID and "_continuous_px_" in recipe["id"]
    assert {k: v for k, v in recipe.items() if k != "id"} == {
        k: v for k, v in nineteen.items() if k != "id"
    }
    assert recipe_point_convention(recipe) == CONTINUOUS_PIXEL_EDGE_POINTS
    # No id that means 18 or 19 points is reused.
    taken = {
        LEGACY_RECIPE["id"], RECIPE["id"], VISIBLE_ENDPOINT_RECIPE_ID,
        HEAD_ANCHORED_RECIPE_ID, *CONTINUOUS_RECIPE_IDS.values(),
    }
    assert NO_FINS_RECIPE_ID not in taken
    assert registered_recipe(
        NO_FINS_SCHEMA_NAME, point_convention=CONTINUOUS_PIXEL_EDGE_POINTS
    ) == recipe
    # The 19-point recipes are the same objects and ids as before.
    assert recipe_for_schema(SCHEMA_NAME) is RECIPE
    assert nineteen["id"] == CONTINUOUS_RECIPE_IDS[RECIPE["id"]]


def test_layout_has_no_raster_visible_endpoint_or_head_anchored_recipe():
    with pytest.raises(ValueError, match="no raster_index variant"):
        recipe_for_schema(NO_FINS_SCHEMA_NAME)
    with pytest.raises(ValueError, match="No visible-endpoint recipe"):
        recipe_with_visible_endpoint(
            NO_FINS_SCHEMA_NAME, point_convention=CONTINUOUS_PIXEL_EDGE_POINTS
        )
    with pytest.raises(ValueError, match="Unsupported training centerline method"):
        registered_recipe(
            NO_FINS_SCHEMA_NAME, method="head_anchored_tail_geodesic_v1",
            point_convention=CONTINUOUS_PIXEL_EDGE_POINTS,
        )
    with pytest.raises(ValueError, match="Unsupported recovered pose schema"):
        recipe_for_schema("head_tail11_v2")


def test_derivation_gives_the_19_point_values_at_the_kept_points():
    yy, xx = np.mgrid[:128, :128]
    body = ((xx - 64) / 13) ** 2 + ((yy - 60) / 48) ** 2 <= 1
    swim = ((xx - 64) / 7) ** 2 + ((yy - 43) / 9) ** 2 <= 1
    masks = np.stack([body, swim])[None].astype(np.uint8)
    head = np.array([[[64.5, 43.5], [58.5, 26.5], [70.5, 26.5]]], np.float32)
    labels = ("subject_body", "swim_bladder")
    common = dict(point_convention=CONTINUOUS_PIXEL_EDGE_POINTS)
    full = derive_tail_seed(masks, labels, head, schema_name=SCHEMA_NAME, **common)
    layout = derive_tail_seed(masks, labels, head, schema_name=NO_FINS_SCHEMA_NAME, **common)
    assert layout["keypoints_roi"].shape == (1, 15, 2)
    assert np.isfinite(layout["keypoints_roi"]).all()
    np.testing.assert_array_equal(layout["keypoints_roi"], full["keypoints_roi"][:, KEPT_19])
    np.testing.assert_array_equal(layout["keypoint_origin"], full["keypoint_origin"][:, KEPT_19])
    for name in set(full) - {"keypoints_roi", "keypoint_origin"}:
        np.testing.assert_array_equal(layout[name], full[name])
    assert set(layout) == set(full)


# --- the native generator, both head sources --------------------------------------


def test_masks_head_source_publishes_a_15_point_version(tmp_path, scratch):
    path = build_native_store(tmp_path / "masks.zarr", with_pose=False)
    plan = generate(path, "p15", head_source="masks", pose_schema=NO_FINS_SCHEMA_NAME, scratch=scratch)
    assert plan["status"] == "planned"
    assert plan["paths"]["seed"] == "keypoints_runs/head_tail11_seed_p15"
    assert plan["paths"]["pose_edit"] == "refined_keypoints_runs/head_tail11_edit_p15"
    assert not any((path / rel).exists() for rel in plan["paths"].values())

    result = generate(
        path, "p15", head_source="masks", pose_schema=NO_FINS_SCHEMA_NAME, apply=True, scratch=scratch
    )
    full = generate(path, "p19", head_source="masks", apply=True, scratch=scratch)
    assert result["paths"] == run_paths("p15", native=True, pose_schema=NO_FINS_SCHEMA_NAME)
    assert result["paths"] == {
        "crop": "crop_runs/mask_tail_full_roi_p15",
        "mask": "subject_mask_runs/mask_tail_snapshot_p15",
        "mask_edit": "refined_subject_masks_runs/mask_tail_edit_p15",
        "seed": "keypoints_runs/head_tail11_seed_p15",
        "pose_edit": "refined_keypoints_runs/head_tail11_edit_p15",
    }
    assert full["paths"]["pose_edit"] == "refined_keypoints_runs/head_tail11_fins_edit_p19"
    assert (result["pose_schema"], result["keypoint_count"]) == (NO_FINS_SCHEMA_NAME, 15)
    assert result["tail_valid_count"] == 3 and result["snout_valid_count"] == 3
    root = _root(path)
    for rel in result["paths"].values():
        assert validate_initial_payload(path / rel)["valid"]
    for key in ("seed", "pose_edit"):
        run, run19 = root[result["paths"][key]], root[full["paths"][key]]
        assert run.attrs["skeleton_id"] == SKELETON_15
        assert run.attrs["pose_schema"]["name"] == NO_FINS_SCHEMA_NAME
        assert run.attrs["keypoint_labels"] == LABELS_15
        assert run.attrs["kpt_shape"] == [15, 2]
        assert run.attrs["source_seed_run"] == "head_tail11_seed_p15"
        assert run.attrs["keypoint_origin_codes"] == {
            "missing": 0, "mask_derived": 2, "manual": 3, "manual_not_visible": 6,
        }
        assert run.attrs["training_row_policy"] == NOT_VISIBLE_TRAINING_ROW_POLICY
        recipe, recipe19 = run.attrs["derivation_recipe"], run19.attrs["derivation_recipe"]
        assert recipe["id"] == NO_FINS_RECIPE_ID
        assert {k: v for k, v in recipe.items() if k != "id"} == {
            k: v for k, v in recipe19.items() if k != "id"
        }
        assert initial_contract_digest(run) == run.attrs["initial_contract_sha256"]
        # Same points as the 19-point version of the same masks, fins left out.
        points = np.asarray(run["keypoints_roi"][:])
        assert points.shape == (3, 15, 2) and np.isfinite(points).all()
        np.testing.assert_array_equal(points, np.asarray(run19["keypoints_roi"][:])[:, KEPT_19])
        assert (np.asarray(run["keypoint_origin"][:]) == MASK_DERIVED).all()
        assert run["keypoint_manual_edit"].shape == (3, 15)
        # The 19-point version of the same store is what it was.
        assert run19.attrs["keypoint_origin_codes"] == {"missing": 0, "mask_derived": 2, "manual": 3}
        assert run19.attrs["training_row_policy"] == "all_points_finite_inside_crop_and_usable"
        assert run19.attrs["kpt_shape"] == [19, 2]
    task = next(t for t in result["tasks"] if t["workflow_kind"] == "keypoints")
    assert task["run_name"] == "head_tail11_edit_p15"
    assert "(15 points)" in task["title"] and "pectoral" not in task["title"]
    assert "no pectoral fin points" in task["notes"] and "not visible" in task["notes"]
    assert task["dataset_id"] == "native:native_mask_tail:p15"


def test_keypoints_head_source_carries_head_and_snout_by_name(tmp_path, scratch):
    path = build_native_store(tmp_path / "both.zarr")
    result = generate(
        path, "k15", keypoint_run="pose", pose_schema=NO_FINS_SCHEMA_NAME, apply=True, scratch=scratch
    )
    full = generate(path, "k19", keypoint_run="pose", apply=True, scratch=scratch)
    root = _root(path)
    seed, seed19 = root[result["paths"]["seed"]], root[full["paths"]["seed"]]
    assert seed.attrs["keypoint_labels"] == LABELS_15
    assert seed.attrs["keypoint_origin_codes"] == {
        "missing": 0, "recovered_head": 1, "mask_derived": 2, "manual": 3,
        "existing_keypoint": 4, "manual_not_visible": 6,
    }
    recipe = seed.attrs["derivation_recipe"]
    assert recipe["id"] == NO_FINS_RECIPE_ID
    assert recipe["existing_keypoint_policy"] == "preserve_head_snout_by_name_v1"
    assert seed19.attrs["derivation_recipe"]["existing_keypoint_policy"] == (
        "preserve_head_snout_fins_by_name_v1"
    )
    points, origins = np.asarray(seed["keypoints_roi"][:]), np.asarray(seed["keypoint_origin"][:])
    np.testing.assert_array_equal(points, np.asarray(seed19["keypoints_roi"][:])[:, KEPT_19])
    np.testing.assert_array_equal(origins, np.asarray(seed19["keypoint_origin"][:])[:, KEPT_19])
    # Head and snout come from the keypoint run by name; the source run's fin
    # label has no place in this layout and stays in the sealed source copy.
    assert (origins[:, :3] == EXISTING).all() and (origins[:, 14] == EXISTING).all()
    assert (origins[:, 3:14] == MASK_DERIVED).all()
    assert "left_pectoral_fin_tip" in result["source_bindings"]["source_keypoint_labels"]
    assert seed["source_keypoints_roi"].shape == (3, 5, 2)
    task = next(t for t in result["tasks"] if t["workflow_kind"] == "keypoints")
    assert "retained head and snout labels (15 points)" in task["title"]
    for rel in result["paths"].values():
        assert validate_initial_payload(path / rel)["valid"]


def test_command_line_takes_the_layout_and_defaults_to_19_points(tmp_path, scratch, capsys):
    path = build_native_store(tmp_path / "cli.zarr", with_pose=False)
    report = tmp_path / "report.json"
    native.main([
        str(path), "--mask-run", "masks", "--head-source", "masks",
        "--pose-schema", NO_FINS_SCHEMA_NAME, "--version", "c15",
        "--scratch-root", str(scratch), "--report", str(report), "--apply",
    ])
    assert json.loads(report.read_text())["keypoint_count"] == 15
    assert (path / "refined_keypoints_runs/head_tail11_edit_c15").exists()
    default = tmp_path / "default.json"
    native.main([
        str(path), "--mask-run", "masks", "--head-source", "masks", "--version", "c19",
        "--scratch-root", str(scratch), "--report", str(default), "--apply",
    ])
    assert json.loads(default.read_text())["keypoint_count"] == 19
    assert (path / "refined_keypoints_runs/head_tail11_fins_edit_c19").exists()
    with pytest.raises(SystemExit):
        native.main([
            str(path), "--mask-run", "masks", "--head-source", "masks",
            "--pose-schema", "head_tail11_fins_v1", "--version", "c18",
            "--scratch-root", str(scratch), "--report", str(tmp_path / "no.json"),
        ])
    capsys.readouterr()


def test_refuses_unknown_layouts_raster_points_and_a_version_of_another_layout(tmp_path, scratch):
    path = build_native_store(tmp_path / "refuse.zarr", with_pose=False)
    with pytest.raises(ValueError, match="Unknown native pose schema"):
        generate(path, "x", head_source="masks", pose_schema="head_tail11_fins_v1", scratch=scratch)
    with pytest.raises(ValueError, match="no raster_index variant"):
        generate(
            path, "x", head_source="masks", pose_schema=NO_FINS_SCHEMA_NAME,
            point_convention="raster_index", scratch=scratch,
        )
    assert not (path / "keypoints_runs").exists()
    generate(path, "v", head_source="masks", apply=True, scratch=scratch)
    with pytest.raises(FileExistsError):
        generate(path, "v", head_source="masks", pose_schema=NO_FINS_SCHEMA_NAME, scratch=scratch)
    generate(path, "w", head_source="masks", pose_schema=NO_FINS_SCHEMA_NAME, apply=True, scratch=scratch)
    with pytest.raises(FileExistsError):
        generate(path, "w", head_source="masks", scratch=scratch)


def test_partial_supervision_names_the_layouts_points(tmp_path, scratch):
    path = build_native_store(tmp_path / "partial.zarr", with_pose=False)
    mask = _root(path, "a")["refined_subject_masks_runs/masks"]
    valid = np.ones((3, 4), bool)
    valid[1, 0] = False  # subject_body of row 1 was never drawn.
    mask.create_array("target_valid_channels", data=valid)
    result = generate(
        path, "s15", head_source="masks", pose_schema=NO_FINS_SCHEMA_NAME,
        keep_partially_supervised_rows=True, apply=True, scratch=scratch,
    )
    record = result["source_bindings"]["partial_supervision"]
    assert record["rows"][0]["points_not_derived"] == LABELS_15[3:14] + ["snout_tip"]
    seed = _root(path)[result["paths"]["seed"]]
    origins = np.asarray(seed["keypoint_origin"][1])
    assert (origins[:3] == MASK_DERIVED).all() and (origins[3:] == MISSING).all()
    assert np.isnan(np.asarray(seed["keypoints_roi"][1, 3:])).all()
    assert np.isfinite(np.asarray(seed["keypoints_roi"][[0, 2]])).all()


# --- the recovered generator -------------------------------------------------------


def test_recovered_generator_publishes_the_layout(sources, tmp_path):  # noqa: F811
    archive, merged = sources
    plan = recover_subject_masks(
        archive=archive, merged=merged, version="r15", scratch_root=tmp_path,
        pose_schema=NO_FINS_SCHEMA_NAME,
    )
    assert plan["paths"]["pose_edit"] == "refined_keypoints_runs/head_tail11_edit_r15"
    with pytest.raises(ValueError, match="no raster_index variant"):
        recover_subject_masks(
            archive=archive, merged=merged, version="r15", scratch_root=tmp_path,
            pose_schema=NO_FINS_SCHEMA_NAME, point_convention="raster_index",
        )
    result = recover_subject_masks(
        archive=archive, merged=merged, version="r15", scratch_root=tmp_path,
        pose_schema=NO_FINS_SCHEMA_NAME, apply=True,
    )
    assert (result["pose_schema"], result["keypoint_count"]) == (NO_FINS_SCHEMA_NAME, 15)
    assert result["paths"]["seed"] == "keypoints_runs/head_tail11_seed_r15"
    root = _root(archive)
    pose = root[result["paths"]["pose_edit"]]
    assert pose.attrs["skeleton_id"] == SKELETON_15 and pose.attrs["kpt_shape"] == [15, 2]
    assert pose.attrs["keypoint_origin_codes"] == {
        "missing": 0, "recovered_head": 1, "mask_derived": 2, "manual": 3,
        "manual_not_visible": 6,
    }
    assert pose.attrs["derivation_recipe"]["id"] == NO_FINS_RECIPE_ID
    origins = np.asarray(pose["keypoint_origin"][:])
    assert (origins[:, :3] == RECOVERED_HEAD).all() and (origins[:, 3:] == MASK_DERIVED).all()
    task = result["tasks"][0]
    assert task["task_id"] == "rec-tail15-r15" and "(15 points)" in task["title"]
    assert "pectoral fin landmarks" not in task["title"]
    for rel in result["paths"].values():
        assert validate_initial_payload(archive / rel)["valid"]
    # Resuming the same version in the other layout would put two layouts'
    # keypoint runs on one editable mask run.
    with pytest.raises(FileExistsError, match="another point layout"):
        recover_subject_masks(
            archive=archive, merged=merged, version="r15", scratch_root=tmp_path,
            apply=True, resume=True,
        )
    resumed = recover_subject_masks(
        archive=archive, merged=merged, version="r15", scratch_root=tmp_path,
        pose_schema=NO_FINS_SCHEMA_NAME, apply=True, resume=True,
    )
    assert resumed["publications"] == []


def _recovered_payload(root, version, **kwargs):
    """The recovered unit fixture: two rows, row 1 with a fragmented body mask."""
    yy, xx = np.mgrid[:128, :128]
    body = ((xx - 64) / 13) ** 2 + ((yy - 60) / 48) ** 2 <= 1
    bladder = ((xx - 64) / 7) ** 2 + ((yy - 43) / 9) ** 2 <= 1
    eyes = (((xx - 58) ** 2 + (yy - 26) ** 2) <= 9) | (((xx - 70) ** 2 + (yy - 26) ** 2) <= 9)
    masks = np.repeat(np.stack([body, eyes, bladder])[None], 2, axis=0).astype(np.uint8)
    masks[1, 0, 1, 1] = 1
    arrays = {
        "roi_images": np.repeat((body * 100).astype(np.uint8)[None], 2, axis=0),
        "masks_roi": masks,
        "head_keypoints_roi": np.array([[[64, 43], [58, 26], [70, 26]]] * 2, np.float32),
        "frame_indices": np.array([15, 31]),
        "source_merged_row": np.array([200, 300]),
        "source_pose_local_row": np.array([3, 5]),
        "source_bbox_norm_coords": np.zeros((2, 4)),
        "detection_source": np.array([0, 0], np.int8),
        "target_valid_channels": np.ones((2, 3), bool),
    }
    binding = {
        "mask_run": "original",
        "recording_id": "rec",
        "mask_run_attrs": {"label_schema_id": "subject_v1_union"},
    }
    return build_review_payload(
        root, arrays, ("subject_body", "eyes_union", "swim_bladder"), binding,
        version=version, **kwargs,
    )


@pytest.fixture
def recovered_layouts(tmp_path):
    """One recovered store holding an 18-, a 19- and a 15-point version."""

    path = tmp_path / "recovered.zarr"
    root = zarr.open_group(str(path), mode="w", use_consolidated=False)
    root.attrs.update(
        {
            "zarr_purpose": "training",
            "stage_selector_eligible": False,
            "schema_id": "palette.training.merged_pose_detect_recovery_source.v1",
        }
    )
    results = {
        15: _recovered_payload(
            root, "r15", pose_schema=NO_FINS_SCHEMA_NAME,
            point_convention=CONTINUOUS_PIXEL_EDGE_POINTS,
        ),
        19: _recovered_payload(root, "r19", point_convention=CONTINUOUS_PIXEL_EDGE_POINTS),
        18: _recovered_payload(root, "r18", pose_schema=LEGACY_SCHEMA_NAME),
    }
    return path, results


def test_recovered_rows_ask_for_fins_only_in_the_layouts_that_have_them(recovered_layouts):
    """The queued reason of a recovered row: review for 15 points, fins for 18 and 19."""

    path, results = recovered_layouts
    root = _root(path)
    for count, tag, other in (
        (15, "needs_manual_review", "needs_manual_fins"),
        (19, "needs_manual_fins", "needs_manual_review"),
        (18, "needs_manual_fins", "needs_manual_review"),
    ):
        assert results[count]["keypoint_count"] == count
        for key in ("seed", "pose_edit"):
            reasons = [str(value) for value in read_reason_labels(root[results[count]["paths"][key]])]
            # Row 0 derives; row 1's fragmented body fails the tail.
            assert reasons[0] == tag, (count, key)
            failed = reasons[1].split("|")
            assert failed[0] == "tail_derivation_failed:fragmented_subject_body_mask"
            assert failed[1] == tag, (count, key)
            assert not any(other in reason.split("|") for reason in reasons)


def test_payload_builder_refuses_the_layout_in_the_raster_default(tmp_path):
    root = zarr.open_group(str(tmp_path / "t.zarr"), mode="w", use_consolidated=False)
    with pytest.raises(ValueError, match="no raster_index variant"):
        build_review_payload(
            root, {"masks_roi": np.zeros((1, 2, 8, 8), np.uint8), "roi_images": np.zeros((1, 8, 8), np.uint8)},
            ("subject_body", "swim_bladder"), {}, version="v", pose_schema=NO_FINS_SCHEMA_NAME,
        )


# --- the editor: checkpoint Save and Apply, review, selection ----------------------


@pytest.fixture
def reviewable(tmp_path, scratch):
    """A 15-point and a 19-point version of one store; row 1 has no eye_left mask."""

    path = build_native_store(tmp_path / "review.zarr", with_pose=False, empty_eye_row=1)
    result = generate(
        path, "p15", head_source="masks", pose_schema=NO_FINS_SCHEMA_NAME, apply=True, scratch=scratch
    )
    full = generate(path, "p19", head_source="masks", apply=True, scratch=scratch)
    store = LabelingStore(tmp_path / "labeling.sqlite")
    store.initialize()
    store.assign_recording(recording_id="native", assignee_user="alice", assigned_by="alice")
    runtimes = {}
    for name, generated in (("p15", result), ("p19", full)):
        task = next(t for t in generated["tasks"] if t["workflow_kind"] == "keypoints")
        # The generator's own task, as the web app receives it.
        store.upsert_task(**task, actor_user="alice")
        lease = store.create_session(task_id=task["task_id"], user="alice", ttl_seconds=600)
        runtimes[name] = _get_keypoint_runtime(
            SimpleNamespace(keypoint_sessions={}), store.get_session(lease.session_id)
        )
    yield path, result, full, store, runtimes
    store.close()


def _save(store, runtime, roi, points, **kwargs):
    runtime.position = int(np.flatnonzero(np.asarray(runtime.review_session.failures) == roi)[0])
    return stage_keypoint_checkpoint(
        store, runtime, user="alice", operation="replace_points",
        points=np.asarray(points).tolist(), **kwargs,
    )


def _apply(store, runtime, apply_id):
    state = keypoint_checkpoint_state(store, runtime)
    return apply_keypoint_checkpoints(
        store, runtime, editor, apply_id=apply_id,
        checkpoint_snapshot_sha256=str(state["checkpoint_snapshot_sha256"]),
    )


def test_editor_opens_places_moves_and_marks_not_visible(reviewable, tmp_path):
    path, result, _full, store, runtimes = reviewable
    runtime = runtimes["p15"]
    session = runtime.review_session
    assert session.recovered_roi_only and session.keypoint_count == 15
    assert list(session.keypoint_labels) == LABELS_15
    payload = editor.load_roi_payload(session, position=0)
    assert payload["labels"] == LABELS_15 and len(payload["points"]) == 15
    assert payload["not_visible_supported"] is True and payload["not_visible"] == []
    seed_before = {
        name: np.asarray(array[:]) for name, array in _root(path)[result["paths"]["seed"]].arrays()
    }
    stored = session.refined

    # Move: one tail station of a fully derived row.
    moved = np.asarray(session.kp_roi_arr[0], dtype=np.float64).copy()
    moved[8] += [1.0, 0.5]
    _save(store, runtime, 0, moved)
    # Mark: the tail tip of row 2 is called not visible; nothing else changes.
    marked = np.asarray(session.kp_roi_arr[2], dtype=np.float64).copy()
    saved = _save(store, runtime, 2, marked, not_visible=[13])
    assert saved["saved"] and not saved["canonical_zarr_mutated"]
    # Place: row 1 has no eye_left mask, so only two head points were derived.
    placed = np.asarray(session.kp_roi_arr[1], dtype=np.float64).copy()
    missing = np.flatnonzero(~np.isfinite(placed).all(axis=1)).tolist()
    assert missing == [1] + list(range(3, 15))
    with pytest.raises(ValueError, match="Cannot save incomplete keypoints. Missing: eye_left, tail_base"):
        _save(store, runtime, 1, placed)
    placed[1] = [58.5, 26.5]
    placed[3:14] = np.column_stack([np.full(11, 64.5), np.linspace(52.5, 100.5, 11)])
    placed[14] = [64.5, 13.5]
    outside = placed.copy()
    outside[12] = [64.5, 128.0]
    with pytest.raises(ValueError, match="inside the crop"):
        _save(store, runtime, 1, outside)
    # A marked point is stored as NaN whatever position the browser sent.
    _save(store, runtime, 1, outside, not_visible=[12, 13])
    # Nothing reaches the store before Apply.
    assert (np.asarray(stored["keypoint_origin"][0]) == MASK_DERIVED).all()
    assert not np.asarray(stored["edit_applied"][:]).any()

    applied = _apply(store, runtime, "apply-15")
    assert applied["applied_checkpoint_count"] == 3
    reopened = editor.resolve_review_session(
        str(path), refined_run="head_tail11_edit_p15", include_all=True
    )
    points = np.asarray(reopened.kp_roi_arr[:])
    origins = np.asarray(reopened.refined["keypoint_origin"][:])
    edited = np.asarray(reopened.refined["keypoint_manual_edit"][:])
    np.testing.assert_array_equal(points[0], moved)
    assert origins[0].tolist() == [MASK_DERIVED] * 8 + [MANUAL] + [MASK_DERIVED] * 6
    assert edited[0].tolist() == [i == 8 for i in range(15)]
    np.testing.assert_array_equal(points[2, :13], marked[:13])
    assert np.isnan(points[2, 13]).all() and np.isfinite(points[2, 14]).all()
    assert origins[2].tolist() == [MASK_DERIVED] * 13 + [NOT_VISIBLE, MASK_DERIVED]
    assert edited[2].tolist() == [i == 13 for i in range(15)]
    np.testing.assert_array_equal(points[1, :12], placed[:12].astype(np.float32))
    assert np.isnan(points[1, 12:14]).all()
    assert origins[1].tolist() == (
        [MASK_DERIVED, MANUAL, MASK_DERIVED] + [MANUAL] * 9 + [NOT_VISIBLE] * 2 + [MANUAL]
    )
    # Every row is a usable training row; the marked points have no confidence.
    assert np.asarray(reopened.refined["usable_keypoints"][:]).tolist() == [True] * 3
    assert np.asarray(reopened.refined["training_eligible"][:]).tolist() == [True] * 3
    confidences = np.asarray(reopened.refined["keypoint_confidences"][:])
    assert np.isnan(confidences[2, 13]) and np.isnan(confidences[1, 12:14]).all()
    assert np.isfinite(confidences[0]).all()
    assert editor.load_roi_payload(reopened, position=2)["not_visible"] == [13]
    # The codebook was not extended and the contract and seed are untouched.
    assert initial_contract_digest(reopened.refined) == reopened.refined.attrs["initial_contract_sha256"]
    seed = _root(path)[result["paths"]["seed"]]
    for name, values in seed_before.items():
        np.testing.assert_array_equal(np.asarray(seed[name][:]), values)

    # Placing a point that was marked not visible makes it manual again.
    again = points[2].copy()
    again[13] = [64.5, 100.5]
    editor.save_roi_correction(reopened, position=2, points=again)
    assert int(reopened.refined["keypoint_origin"][2, 13]) == MANUAL
    editor.save_roi_correction(reopened, position=2, points=points[2], not_visible=[13])
    assert int(reopened.refined["keypoint_origin"][2, 13]) == NOT_VISIBLE

    # Review, then the listing by skeleton.
    review = editor.apply_review_status(
        reopened, state="approved", method="manual", intended_use="training", reviewer="alice"
    )
    assert review["review_status"]["state"] == "approved"
    assert review["authoritative_approval"]["attempted"] is False
    out = tmp_path / "listing"
    assert listing.main(["--skeleton-id", SKELETON_15, "--zarr", str(path), "--out-dir", str(out)]) == 0
    manifest = json.loads((out / "selection.json").read_text())
    assert [run["refined_run"] for run in manifest["runs"]] == ["head_tail11_edit_p15"]
    run = manifest["runs"][0]
    assert run["skeleton_id"] == SKELETON_15
    rows, listed = pd.read_parquet(out / "rows.parquet"), pd.read_parquet(out / "points.parquet")
    assert rows["row_index"].tolist() == [0, 1, 2] and len(listed) == 45
    assert listed["bodypart"].tolist() == LABELS_15 * 3
    hidden = listed[listed["origin"] == "manual_not_visible"]
    assert sorted(zip(hidden["row_index"], hidden["point_index"])) == [(1, 12), (1, 13), (2, 13)]
    assert hidden["x"].isna().all() and hidden["manual_edit"].all()
    assert listed[listed["origin"] != "manual_not_visible"]["x"].notna().all()
    # The 19-point skeleton does not list it: that run of the store is unreviewed.
    root = _root(path)
    chosen, of_skeleton = select_reviewed_keypoint_run(root, skeleton_id=SKELETON_19, zarr_path=path)
    assert chosen is None
    assert [entry.run_name for entry in of_skeleton] == ["head_tail11_fins_edit_p19"]
    chosen, _ = select_reviewed_keypoint_run(root, skeleton_id=SKELETON_15, zarr_path=path)
    assert chosen.run_name == "head_tail11_edit_p15" and chosen.point_count == 15


def test_19_point_run_still_refuses_the_mark(reviewable):
    path, _result, _full, store, runtimes = reviewable
    runtime = runtimes["p19"]
    session = runtime.review_session
    assert session.recovered_roi_only and session.keypoint_count == 19
    payload = editor.load_roi_payload(session, position=0)
    assert payload["not_visible_supported"] is False
    points = np.asarray(session.kp_roi_arr[0], dtype=np.float64)
    codes_before = dict(session.refined.attrs["keypoint_origin_codes"])
    with pytest.raises(ValueError, match="crop-only runs cannot record a not-visible point"):
        _save(store, runtime, 0, points, not_visible=[14, 15, 16, 17])
    with pytest.raises(ValueError, match="Missing: right_pectoral_fin_insertion"):
        _save(store, runtime, 0, points)
    assert dict(session.refined.attrs["keypoint_origin_codes"]) == codes_before == {
        "missing": 0, "mask_derived": 2, "manual": 3,
    }


CROP_ONLY_REFUSAL = "crop-only runs cannot record a not-visible point"


def _rewrite_contract(path, run, **attrs):
    """Change contract attrs of ``run`` and rewrite its stored digest to match."""
    group = _root(path, "a")[f"refined_keypoints_runs/{run}"]
    group.attrs.update(attrs)
    group.attrs["initial_contract_sha256"] = initial_contract_digest(group)


def _mark_refusal(path, run):
    """The session's answer to a mark on row 0's tail tip, and what was stored."""
    session = editor.resolve_review_session(str(path), refined_run=run, include_all=True)
    payload = editor.load_roi_payload(session, position=0)
    points = np.asarray(session.kp_roi_arr[0], dtype=np.float64).copy()
    points[~np.isfinite(points).all(axis=1)] = [64.5, 40.5]
    before = _run_arrays(path, f"refined_keypoints_runs/{run}")
    with pytest.raises(ValueError) as caught:
        editor.save_roi_correction(session, position=0, points=points, not_visible=[13])
    _assert_run_unchanged(path, f"refined_keypoints_runs/{run}", before)
    return payload, str(caught.value)


def test_19_point_run_with_codebook_and_digest_rewritten_refuses_the_mark(reviewable):
    """The digest is stored beside the data, so it cannot be the only thing trusted."""

    path, _result, _full, _store, _runtimes = reviewable
    run = "head_tail11_fins_edit_p19"
    stored = _root(path)[f"refined_keypoints_runs/{run}"]
    _rewrite_contract(
        path, run,
        keypoint_origin_codes={**stored.attrs["keypoint_origin_codes"], "manual_not_visible": 6},
    )
    stored = _root(path)[f"refined_keypoints_runs/{run}"]
    # The forged run is internally consistent: it opens as a valid crop-only review.
    assert initial_contract_digest(stored) == stored.attrs["initial_contract_sha256"]
    assert stored.attrs["keypoint_origin_codes"]["manual_not_visible"] == 6
    assert stored.attrs["training_row_policy"] == TRAINING_ROW_POLICY
    assert not_visible_mark_refusal(stored, recovered_roi_only=True) == CROP_ONLY_REFUSAL
    payload, message = _mark_refusal(path, run)
    assert payload["not_visible_supported"] is False
    assert message == f"Cannot mark a point not visible: {CROP_ONLY_REFUSAL}."
    stored = _root(path)[f"refined_keypoints_runs/{run}"]
    assert not np.asarray(stored["usable_keypoints"][:]).any()
    assert not np.asarray(stored["training_eligible"][:]).any()


def test_the_mark_follows_the_row_policy_the_run_was_created_with(reviewable):
    path, _result, _full, _store, _runtimes = reviewable
    run = "head_tail11_edit_p15"
    stored = _root(path)[f"refined_keypoints_runs/{run}"]
    assert stored.attrs["training_row_policy"] == NOT_VISIBLE_TRAINING_ROW_POLICY
    assert not_visible_mark_refusal(stored, recovered_roi_only=True) is None
    session = editor.resolve_review_session(str(path), refined_run=run, include_all=True)
    assert editor.load_roi_payload(session, position=0)["not_visible_supported"] is True
    # The same run declared under the every-point-finite policy does not take it.
    _rewrite_contract(path, run, training_row_policy=TRAINING_ROW_POLICY)
    stored = _root(path)[f"refined_keypoints_runs/{run}"]
    assert stored.attrs["keypoint_origin_codes"]["manual_not_visible"] == 6
    assert not_visible_mark_refusal(stored, recovered_roi_only=True) == CROP_ONLY_REFUSAL
    payload, message = _mark_refusal(path, run)
    assert payload["not_visible_supported"] is False
    assert message == f"Cannot mark a point not visible: {CROP_ONLY_REFUSAL}."


def test_refusal_text_is_the_same_for_18_and_19_point_runs(recovered_layouts, reviewable):
    path, results = recovered_layouts
    native_path = reviewable[0]
    cases = [
        (path, results[18]["paths"]["pose_edit"].split("/")[1]),
        (path, results[19]["paths"]["pose_edit"].split("/")[1]),
        (native_path, "head_tail11_fins_edit_p19"),
    ]
    for archive, run in cases:
        stored = _root(archive)[f"refined_keypoints_runs/{run}"]
        assert stored.attrs["training_row_policy"] == "all_points_finite_inside_crop_and_usable"
        assert "manual_not_visible" not in stored.attrs["keypoint_origin_codes"]
        assert not_visible_mark_refusal(stored, recovered_roi_only=True) == CROP_ONLY_REFUSAL
        payload, message = _mark_refusal(archive, run)
        assert payload["not_visible_supported"] is False
        assert message == "Cannot mark a point not visible: crop-only runs cannot record a not-visible point."
    # The recovered 15-point version of the same store takes the mark.
    run15 = results[15]["paths"]["pose_edit"].split("/")[1]
    assert not_visible_mark_refusal(_root(path)[f"refined_keypoints_runs/{run15}"], recovered_roi_only=True) is None
    session = editor.resolve_review_session(str(path), refined_run=run15, include_all=True)
    points = np.asarray(session.kp_roi_arr[0], dtype=np.float64)
    editor.save_roi_correction(session, position=0, points=points, not_visible=[13])
    assert int(session.refined["keypoint_origin"][0, 13]) == NOT_VISIBLE


def test_web_validation_checks_placed_points_against_the_crop(reviewable):
    """The checkpoint validator itself, before any backend save, on crop-only runs."""

    _path, _result, _full, _store, runtimes = reviewable
    session = runtimes["p15"].review_session
    assert session.recovered_roi_only
    points = np.asarray(session.kp_roi_arr[0], dtype=np.float64)
    np.testing.assert_array_equal(_validate_points(session, points.tolist()), points)
    for bad in ([64.5, 128.0], [128.0, 64.5], [-0.5, 64.5], [64.5, -0.5]):
        outside = points.copy()
        outside[13] = bad
        with pytest.raises(ValueError, match="Every training keypoint must be visible inside the crop"):
            _validate_points(session, outside.tolist())
        # Marked not visible, the same point has no position to check.
        values = _validate_points(session, outside.tolist(), (13,))
        assert np.isnan(values[13]).all()
        np.testing.assert_array_equal(np.delete(values, 13, axis=0), np.delete(points, 13, axis=0))
        # Another placed point outside the crop is still refused beside a mark.
        outside[12] = bad
        with pytest.raises(ValueError, match="Every training keypoint must be visible inside the crop"):
            _validate_points(session, outside.tolist(), (13,))
    # A 19-point crop-only run: every point is placed, and checked.
    session19 = runtimes["p19"].review_session
    points19 = np.asarray(session19.kp_roi_arr[0], dtype=np.float64).copy()
    points19[14:18] = [[74.5, 43.5], [80.5, 46.5], [54.5, 43.5], [48.5, 46.5]]
    np.testing.assert_array_equal(_validate_points(session19, points19.tolist()), points19)
    points19[16] = [128.0, 46.5]
    with pytest.raises(ValueError, match="Every training keypoint must be visible inside the crop"):
        _validate_points(session19, points19.tolist())


def test_a_codebook_changed_after_creation_does_not_enable_the_mark(reviewable):
    path, _result, _full, _store, _runtimes = reviewable
    run = _root(path, "a")["refined_keypoints_runs/head_tail11_fins_edit_p19"]
    run.attrs["keypoint_origin_codes"] = {
        **run.attrs["keypoint_origin_codes"], "manual_not_visible": 6,
    }
    # The declaration is not the one the contract digest binds: the run no
    # longer opens as a valid crop-only review at all.
    with pytest.raises(ValueError, match="Invalid recovered crop-only review contract"):
        editor.resolve_review_session(
            str(path), refined_run="head_tail11_fins_edit_p19", include_all=True
        )


# --- masks edited after generation -------------------------------------------------


def _mask_runtime(path, result, store):
    root = _root(path, "a")
    mask_name = result["paths"]["mask_edit"].split("/")[1]
    return SimpleNamespace(
        root=root, zarr_path=str(path), task_id="mask-task", recording_id="native",
        user="alice", component_name="subject_body",
        refined=SimpleNamespace(group=root[result["paths"]["mask_edit"]], run_name=mask_name),
    )


def test_mask_editor_finds_the_15_point_seed_reason(reviewable):
    path, result, full, store, _runtimes = reviewable
    body = np.asarray(_root(path)[result["paths"]["mask_edit"]]["masks_roi"][1, 0])
    for generated in (result, full):
        status = _subject_mask_tail_border_status(
            _mask_runtime(path, generated, store), store=store, roi_idx=1, mask=body
        )
        assert status["original_queued_reason"].startswith("tail_derivation_failed:")
        assert status["original_queued_reason"].endswith("needs_manual_review")


def test_corrected_masks_give_a_new_15_point_version_not_a_successor(reviewable, scratch):
    path, result, full, store, _runtimes = reviewable
    pose = "head_tail11_edit_p15"
    assert check_mask_derivation(_root(path), pose).status == CURRENT
    # A person redraws row 1's missing eye in the 15-point version's editable masks.
    mask = _root(path, "a")[result["paths"]["mask_edit"]]
    yy, xx = np.mgrid[:128, :128]
    labels = list(mask.attrs["mask_labels"])
    mask["masks_roi"][1, labels.index("eye_left")] = (
        ((xx - 58) ** 2 + (yy - 26) ** 2) <= 9
    ).astype(np.uint8)
    assert check_mask_derivation(_root(path), pose).status == OUTDATED
    # As for a 19-point masks-head version, the mask Apply publishes no
    # successor: the head points are centroids of the masks before the edit.
    runtime = _mask_runtime(path, result, store)
    store.upsert_task(
        recording_id="native", task_id="mask-task", workflow_kind="subject_mask_component",
        run_name=runtime.refined.run_name, component_name="subject_body",
        scope={"zarr_path": str(path), "refined_run": runtime.refined.run_name},
    )
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="mask-apply", expected_mask_revision=1
    )
    assert offer["tail_refresh_status"] == TAIL_REFRESH_MASK_HEAD_REFUSED
    assert not (path / "refined_keypoints_runs/head_tail11_edit_p15_r1").exists()
    with pytest.raises(ValueError, match="head points came from masks"):
        regenerate_training_tail_version(
            archive=path, refined_mask_run=runtime.refined.run_name,
            refined_keypoint_run=pose, apply_id="mask-apply", expected_mask_revision=0,
            scratch_root=scratch,
        )
    # The corrected masks give a new version, in either layout's run names.
    again = generate(
        path, "p15b", head_source="masks", pose_schema=NO_FINS_SCHEMA_NAME,
        refined_mask_run="mask_tail_edit_p15", apply=True, scratch=scratch,
    )
    assert again["paths"]["pose_edit"] == "refined_keypoints_runs/head_tail11_edit_p15b"
    assert again["tail_valid_count"] == 3 and again["keypoint_count"] == 15
    points = np.asarray(_root(path)[again["paths"]["seed"]]["keypoints_roi"][:])
    assert np.isfinite(points).all()
    np.testing.assert_array_equal(points[1, 1], [58.5, 26.5])
    # A 15-point version can also start from a 19-point version's corrected masks.
    crossed = generate(
        path, "p15c", head_source="masks", pose_schema=NO_FINS_SCHEMA_NAME,
        refined_mask_run="mask_tail_edit_p19", apply=True, scratch=scratch,
    )
    assert crossed["keypoint_count"] == 15 and crossed["tail_valid_count"] == 2


def _run_arrays(path, rel):
    return {name: np.asarray(array[:]) for name, array in _root(path)[rel].arrays()}


def _assert_run_unchanged(path, rel, before):
    after = _run_arrays(path, rel)
    assert set(after) == set(before)
    for name, values in before.items():
        np.testing.assert_array_equal(after[name], values, err_msg=name)


def _mark_tail_tip(path, run, row):
    """A person marks ``row``'s tail tip not visible, through the editor's writer."""
    session = editor.resolve_review_session(str(path), refined_run=run, include_all=True)
    points = np.asarray(session.kp_roi_arr[row], dtype=np.float64)
    assert np.isfinite(points).all()
    editor.save_roi_correction(session, position=row, points=points, not_visible=[13])
    stored = _root(path)[f"refined_keypoints_runs/{run}"]
    assert int(stored["keypoint_origin"][row, 13]) == NOT_VISIBLE
    assert bool(stored["usable_keypoints"][row]) and bool(stored["training_eligible"][row])


def _apply_body_edit(path, result, row):
    """What a body-mask Apply leaves behind: changed pixels and the next revision."""
    mask = _root(path, "a")[result["paths"]["mask_edit"]]
    body = np.asarray(mask["masks_roi"][row, 0])
    body[60, 64:80] = 1
    mask["masks_roi"][row, 0] = body
    mask.attrs["edit_revision"] = 1


def _runs_on_disk(path):
    return sorted(
        str(run.relative_to(path))
        for family in ("keypoints_runs", "refined_keypoints_runs", "subject_mask_runs",
                       "refined_subject_masks_runs", "crop_runs")
        for run in (path / family).iterdir()
        if run.is_dir()
    )


def test_body_mask_apply_never_rewrites_a_marked_row_of_a_masks_head_version(reviewable):
    """The tail refresh publishes nothing for this layout, so a mark cannot be lost to it."""

    path, result, _full, store, _runtimes = reviewable
    pose_rel = result["paths"]["pose_edit"]
    _mark_tail_tip(path, "head_tail11_edit_p15", 2)
    before, seed_before = _run_arrays(path, pose_rel), _run_arrays(path, result["paths"]["seed"])
    runs_before = _runs_on_disk(path)
    _apply_body_edit(path, result, 2)
    runtime = _mask_runtime(path, result, store)
    store.upsert_task(
        recording_id="native", task_id="mask-task", workflow_kind="subject_mask_component",
        run_name=runtime.refined.run_name, component_name="subject_body",
        scope={"zarr_path": str(path), "refined_run": runtime.refined.run_name},
    )
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="body-apply", expected_mask_revision=1
    )
    assert offer["tail_refresh_status"] == TAIL_REFRESH_MASK_HEAD_REFUSED
    # No successor, and the version the person marked is exactly as they left it.
    assert _runs_on_disk(path) == runs_before
    _assert_run_unchanged(path, pose_rel, before)
    _assert_run_unchanged(path, result["paths"]["seed"], seed_before)
    pose = _root(path)[pose_rel]
    assert int(pose["keypoint_origin"][2, 13]) == NOT_VISIBLE
    assert np.isnan(np.asarray(pose["keypoints_roi"][2, 13])).all()
    assert np.asarray(pose["usable_keypoints"][:]).tolist() == before["usable_keypoints"].tolist()
    assert bool(pose["usable_keypoints"][2]) and bool(pose["training_eligible"][2])
    # The version is reported outdated for that row instead of being rewritten.
    check = check_mask_derivation(_root(path), "head_tail11_edit_p15")
    assert check.status == OUTDATED and [row.roi_idx for row in check.outdated_rows] == [2]


def test_body_mask_apply_never_rewrites_a_marked_row_of_a_keypoints_head_version(tmp_path, scratch):
    """Here the refresh records its refusal before it closes or publishes anything."""

    path = build_native_store(tmp_path / "marked.zarr")
    result = generate(
        path, "k15", keypoint_run="pose", pose_schema=NO_FINS_SCHEMA_NAME, apply=True, scratch=scratch
    )
    pose_rel = result["paths"]["pose_edit"]
    _mark_tail_tip(path, "head_tail11_edit_k15", 0)
    before = _run_arrays(path, pose_rel)
    runs_before = _runs_on_disk(path)
    _apply_body_edit(path, result, 0)
    store = LabelingStore(tmp_path / "labeling.sqlite")
    store.initialize()
    try:
        store.assign_recording(recording_id="native", assignee_user="alice", assigned_by="alice")
        pose_task = next(t for t in result["tasks"] if t["workflow_kind"] == "keypoints")
        store.upsert_task(**pose_task, actor_user="alice")
        runtime = _mask_runtime(path, result, store)
        store.upsert_task(
            recording_id="native", task_id="mask-task", workflow_kind="subject_mask_component",
            run_name=runtime.refined.run_name, component_name="subject_body",
            scope={"zarr_path": str(path), "refined_run": runtime.refined.run_name},
        )
        events = store.list_events(task_id=pose_task["task_id"], limit=100)
        offer = refresh_training_tail_after_mask_apply(
            store=store, runtime=runtime, apply_id="body-apply", expected_mask_revision=1
        )
        assert offer["tail_refresh_status"] == TAIL_REFRESH_LAYOUT_REFUSED
        assert "does not support the 15-point layout head_tail11_v1" in offer["tail_refresh_detail"]
        # The keypoint task was never closed for the refresh (test_mask_apply_15_point_refusal).
        assert store.get_task(pose_task["task_id"])["state"] == "pending"
        assert store.list_events(task_id=pose_task["task_id"], limit=100) == events
    finally:
        store.close()
    assert _runs_on_disk(path) == runs_before
    _assert_run_unchanged(path, pose_rel, before)
    pose = _root(path)[pose_rel]
    assert int(pose["keypoint_origin"][0, 13]) == NOT_VISIBLE
    assert bool(pose["usable_keypoints"][0]) and bool(pose["training_eligible"][0])


def test_keypoint_head_version_has_no_tail_successor(tmp_path, scratch):
    """Mask-Apply tail successors are built for the 18- and 19-point layouts only."""

    path = build_native_store(tmp_path / "successor.zarr")
    result = generate(
        path, "k15", keypoint_run="pose", pose_schema=NO_FINS_SCHEMA_NAME, apply=True, scratch=scratch
    )
    before = sorted(p.name for p in (path / "refined_keypoints_runs").iterdir())
    with pytest.raises(ValueError, match="does not support the 15-point layout head_tail11_v1"):
        regenerate_training_tail_version(
            archive=path, refined_mask_run=result["paths"]["mask_edit"].split("/")[1],
            refined_keypoint_run="head_tail11_edit_k15", apply_id="apply",
            expected_mask_revision=0, scratch_root=scratch,
        )
    assert sorted(p.name for p in (path / "refined_keypoints_runs").iterdir()) == before


# --- the registry ------------------------------------------------------------------


def test_registry_quality_rows_list_the_run_under_its_skeleton(tmp_path, scratch):
    path = build_native_store(tmp_path / "registry_training.zarr", with_pose=False)
    generate(path, "p15", head_source="masks", pose_schema=NO_FINS_SCHEMA_NAME, apply=True, scratch=scratch)
    generate(path, "p19", head_source="masks", apply=True, scratch=scratch)
    root = _root(path, "a")
    root.attrs["session_uuid"] = "session_layout"
    raw = root.create_group("raw_video")
    raw.create_array("images_ds", data=np.zeros((3, 8, 8), dtype=np.uint8), chunks=(1, 8, 8))
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        registry.register_from_root(_root(path), path)
        rows = {row["refined_run"]: row for row in query_keypoint_quality_by_skeleton(registry.conn)}
        assert set(rows) == {"head_tail11_edit_p15", "head_tail11_fins_edit_p19"}
        row = rows["head_tail11_edit_p15"]
        assert (row["skeleton_id"], row["keypoint_count"]) == (SKELETON_15, 15)
        assert row["source_keypoint_run"] == "head_tail11_seed_p15"
        assert (rows["head_tail11_fins_edit_p19"]["skeleton_id"], rows["head_tail11_fins_edit_p19"]["keypoint_count"]) == (SKELETON_19, 19)
        current = {
            entry["skeleton_id"]: entry["refined_run"]
            for entry in query_keypoint_quality_by_skeleton(registry.conn, current_only=True)
        }
        assert current == {SKELETON_15: "head_tail11_edit_p15", SKELETON_19: "head_tail11_fins_edit_p19"}
    finally:
        registry.close()


# --- the loader's left/right flip map ----------------------------------------------


def test_default_flip_pairs_cover_the_layout():
    """Flip pairs are named in the training config; the eyes are this layout's only pair."""

    import yaml

    from fisheye.training.zarr_yolo_dataset_loader import ZarrYOLODataset

    config = yaml.safe_load((REPO / "configs/fisheye/pose_config.yaml").read_text())
    pairs = tuple(tuple(pair) for pair in config["augmentation"]["fliplr_keypoint_pairs"])
    assert pairs == (("eye_left", "eye_right"),)

    def permutation(labels):
        return ZarrYOLODataset._resolve_pose_flip_permutation(
            SimpleNamespace(keypoint_labels=labels), pairs, axis_name="fliplr", probability=0.5
        )

    expected = np.arange(15)
    expected[[1, 2]] = [2, 1]
    np.testing.assert_array_equal(permutation(LABELS_15), expected)
    # The 19-point layout needs its fin pairs named as well, as before.
    with pytest.raises(ValueError, match="pectoral_fin"):
        permutation(schema_from_package(SCHEMA_NAME).node_names)


# --- the editor's point colours and groups -----------------------------------------


def test_editor_styles_the_layout_from_its_point_names():
    from tests.unit.fisheye.test_keypoint_style import _styles

    out = _styles(LABELS_15)  # Skips without Node, as the style tests do.
    by_name = dict(zip(LABELS_15, out["styles"]))
    assert [group["name"] for group in out["groups"]] == ["Head", "Snout", "Tail"]
    assert sorted(i for group in out["groups"] for i in group["indices"]) == list(range(15))
    assert by_name["eye_left"]["color"] == by_name["eye_right"]["color"]
    assert (by_name["eye_left"]["hollow"], by_name["eye_right"]["hollow"]) == (False, True)
    tail = [by_name[name]["color"] for name in LABELS_15 if name.startswith("tail")]
    assert len(set(tail)) == 11 and tail[0] == "#7a3a00" and tail[-1] == "#ffb35c"
