"""Native mask-tail review, head points from masks, on a store built by the training-store chain.

The store is built by the chain's own step code (``test_training_store_chain``
helpers: real detector artifact, binder, review seed, acceptance and the
full-frame crop provider). The masks on it are REPRODUCED here in the shape
PR #631's seed writer (``seed_subject_masks_promptable._write_run``) and its
editable-run step (``prepare_refined_subject_run`` with ``seed_valid``) write
them; they are not written by #631's code, which is not on main.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import zarr

from fisheye.shared.provenance_attrs import build_source_crop_snapshot_attrs
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.row_lineage import copy_row_lineage_arrays, write_direct_source_crop_row_ids
from fisheye.shared.subject_mask_chunks import subject_mask_storage_chunks
from fisheye.shared.subject_mask_component_provenance import write_subject_mask_component_provenance
from fisheye.shared.zarr_run_completion import mark_run_complete, mark_run_started, require_runs_parent
from fisheye.training.training_crop_materialization_publication import (
    add_sampled_images_full_crops_to_training_store,
)
from fisheye.tune import refined_subject_mask_review as review_mod
from tests.unit.fisheye import test_training_store_chain as chain_fx
from tests.unit.fisheye.test_training_store_chain import (  # noqa: F401
    _node_scratch_outside_tmp,
    no_registry,
)

# #631's seed vocabulary (segmentation/subject_mask_seed_validation.py).
SEED_LABELS = ("subject_body", "eye_left", "eye_right", "swim_bladder")
SEED_LABEL_SCHEMA_ID = "subject_v1_lr"
SEED_METHOD = "promptable_subject_mask_seed_v2"
SEED_RUN = "sam3_seed_nov_v1"
EDIT_RUN = "sam3_seed_nov_v1_review"
ROI = 128


def _fish(shape=(ROI, ROI)):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    body = ((xx - 64) / 13) ** 2 + ((yy - 60) / 48) ** 2 <= 1
    swim = ((xx - 64) / 7) ** 2 + ((yy - 43) / 9) ** 2 <= 1
    left = (xx - 58) ** 2 + (yy - 26) ** 2 <= 9
    right = (xx - 70) ** 2 + (yy - 26) ** 2 <= 9
    return np.stack([body, left, right, swim]).astype(np.uint8)  # SEED_LABELS order


def _bool_digest(array):
    data = np.ascontiguousarray(np.asarray(array, dtype=bool))
    digest = hashlib.sha256()
    digest.update(repr(tuple(int(v) for v in data.shape)).encode("ascii") + b"\0")
    digest.update(data.tobytes(order="C"))
    return digest.hexdigest()


def write_seed_run(store, crop_run, *, empty=()):
    """A seed run shaped as #631's ``_write_run`` writes it (reproduced).

    ``empty`` lists (row, label) pairs the model left empty: zero pixels,
    ``seed_valid`` False, reason ``no_detection`` (1).
    """
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    crop = root[f"crop_runs/{crop_run}"]
    rows = int(crop["roi_images"].shape[0])
    height, width = (int(v) for v in crop["roi_images"].shape[1:])
    parent = require_runs_parent(root, "subject_mask_runs")
    run = parent.create_group(SEED_RUN)
    mark_run_started(run, run_name=SEED_RUN, stage="subject_mask")
    copy_row_lineage_arrays(run, crop, total_rois=rows)
    write_direct_source_crop_row_ids(run, total_rois=rows)
    detection_source = (
        np.asarray(crop["detection_source"][:], dtype=np.int8)
        if "detection_source" in crop else np.zeros((rows,), dtype=np.int8)
    )
    run.create_array("detection_source", data=detection_source, overwrite=False)
    run.create_array("available_channels", data=np.ones((4,), dtype=bool), overwrite=False)
    masks = np.repeat(_fish((height, width))[None], rows, axis=0)
    valid = np.ones((rows, 4), dtype=bool)
    reasons = np.zeros((rows, 4), dtype=np.uint8)
    for row, label in empty:
        index = SEED_LABELS.index(label)
        masks[row, index] = 0
        valid[row, index] = False
        reasons[row, index] = 1
    chunks = subject_mask_storage_chunks(rows, height, width)
    run.create_array("masks_roi", data=masks, chunks=chunks, overwrite=False)
    run.create_array("mask_probs_roi", data=masks.astype(np.float16), chunks=chunks, overwrite=False)
    run.create_array("seed_valid", data=valid, overwrite=False)
    run.create_array("seed_reason_code", data=reasons, overwrite=False)
    crop_snapshot = build_source_crop_snapshot_attrs(
        dict(crop.attrs), source_crop_storage_mode=crop.attrs.get("crop_storage_mode") or "materialized"
    )
    run.attrs.update({
        "method": SEED_METHOD,
        "run_semantics": "promptable_subject_mask_seed",
        "label_schema_id": SEED_LABEL_SCHEMA_ID,
        "mask_labels": list(SEED_LABELS),
        "output_semantics": "multilabel",
        "source_crop_run": crop_run,
        **crop_snapshot,
        "seed_validity_contract": {"array": "seed_valid", "reason_array": "seed_reason_code"},
        "stage_selector_eligible": False,
        "seed_payload_sha256": "0" * 64,
    })
    for index, component in enumerate(SEED_LABELS):
        write_subject_mask_component_provenance(
            run, component_name=component, source_stage="subject_mask", source_run=SEED_RUN,
            source_method=SEED_METHOD, source_channels=[component],
            source_label_schema_id=SEED_LABEL_SCHEMA_ID, source_created_at_utc="2026-12-23T00:00:00Z",
            source_crop_run=crop_run, source_crop_snapshot=crop_snapshot,
        )
    provenance = build_writer_run_provenance(
        command="python -m fisheye.segmentation.seed_subject_masks_promptable (reproduced in a test)",
        params={"crop_run": crop_run, "run_name": SEED_RUN},
        input_run_ids={"crop_runs": crop_run},
    )
    mark_run_complete(run, parent_group=parent, run_name=SEED_RUN, run_provenance=provenance)
    return valid


def write_editable_run(store, seed_valid):
    """The editable run: main's ``prepare_refined_subject_run`` plus #631's ``seed_valid``."""
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    _source, refined = review_mod.prepare_refined_subject_run(
        root, subject_run=SEED_RUN, refined_run=EDIT_RUN
    )
    group = refined.group
    # What #631's _create_refined_subject_run_from_component_seeds adds.
    group.create_array("seed_valid", data=np.asarray(seed_valid, dtype=bool), overwrite=False)
    group.attrs["seed_validity"] = {
        "schema": "palette.refined_subject_mask_seed_validity.v1",
        "array": "seed_valid",
        "components": list(SEED_LABELS),
        "source_stage": "subject_mask_runs",
        "source_run": SEED_RUN,
        "source_method": SEED_METHOD,
        "source_seed_payload_sha256": "0" * 64,
        "seed_valid_sha256": _bool_digest(seed_valid),
        "export_rule": "supervised_where_seed_valid_or_edit_applied",
    }
    return group


def approve_all(store, *, method="manual"):
    """What the mask editor records when a person approves each component."""
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    parent = root["refined_subject_masks_runs"]
    run = parent[EDIT_RUN]
    for component in SEED_LABELS:
        review_mod.apply_component_review_status(
            parent, EDIT_RUN, run, component_name=component, state="approved",
            method=method, intended_use="training", reviewer="reviewer", notes=None,
            zarr_path=str(store),
        )


@pytest.fixture
def chain_store(tmp_path, monkeypatch, no_registry):
    store, _spec = chain_fx._store_with_detector_run(tmp_path, monkeypatch)
    chain_fx._seed_review(store)
    chain_fx._review_and_accept(store, monkeypatch)
    add_sampled_images_full_crops_to_training_store(
        training_zarr=store, run_id=chain_fx.CROP_RUN, refined_run_id=chain_fx.REFINED_RUN,
        scratch_root=chain_fx._scratch("job"), roi_size_wh=(ROI, ROI),
    )
    return store



@pytest.fixture
def scratch(tmp_path):
    path = tmp_path / "scratch"
    path.mkdir()
    return path


def _generate(store, scratch, version="v1", **kwargs):
    from fisheye.training.native_mask_tail_review import generate_native_mask_review

    kwargs.setdefault("head_source", "masks")
    return generate_native_mask_review(
        archive=store, mask_run=EDIT_RUN, version=version, scratch_root=scratch, **kwargs
    )


def _seeded_and_approved(store, *, empty=()):
    valid = write_seed_run(store, chain_fx.CROP_RUN, empty=empty)
    write_editable_run(store, valid)
    approve_all(store)


def _draw(store, row, label):
    """A person draws the missing part and applies it (edit_applied)."""
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    edit = root[f"refined_subject_masks_runs/{EDIT_RUN}"]
    index = SEED_LABELS.index(label)
    edit["masks_roi"][row, index] = _fish()[index]
    applied = np.asarray(edit["edit_applied"][:])
    applied[row, index] = True
    edit["edit_applied"][:] = applied


def test_seeded_approved_masks_on_a_chain_store_publish_a_19_point_version(chain_store, scratch):
    from fisheye.flow import probes
    from fisheye.shared.mask_geometry import mask_pixel_centroid
    from fisheye.training.mask_derivation_currency import check_mask_derivation
    from fisheye.training.native_mask_tail_review import (
        DETECTION_SOURCE_FROM_SOURCE_KIND_RULE,
        SEED_SUPERVISION_RULE,
    )
    from fisheye.training.recover_merged_subject_masks import validate_initial_payload
    from fisheye.tune.keypoint_review_backend import resolve_review_session, save_roi_correction

    _seeded_and_approved(chain_store)
    plan = _generate(chain_store, scratch)
    binding = plan["source_bindings"]
    assert plan["status"] == "planned" and plan["row_count"] == 3
    assert binding["detection_source_derivation"]["rule"] == DETECTION_SOURCE_FROM_SOURCE_KIND_RULE
    assert binding["detection_source_derivation"]["refined_detect_instances"] == (
        f"refined_detect_runs/{chain_fx.REFINED_RUN}/instances"
    )
    assert binding["mask_supervision"]["rule"] == SEED_SUPERVISION_RULE
    assert binding["head_source"] == "masks" and "keypoint_run" not in binding

    result = _generate(chain_store, scratch, apply=True)
    root = zarr.open_group(str(chain_store), mode="r", use_consolidated=True)
    for path in result["paths"].values():
        assert path in root
        assert validate_initial_payload(chain_store / path)["valid"]
    seed = root[result["paths"]["seed"]]
    points = np.asarray(seed["keypoints_roi"][:])
    fish = _fish()
    expected_head = [
        mask_pixel_centroid(fish[SEED_LABELS.index(name)]) + 0.5
        for name in ("swim_bladder", "eye_left", "eye_right")
    ]
    for row in range(3):
        np.testing.assert_array_equal(points[row, :3], expected_head)
    assert (np.asarray(seed["keypoint_origin"][:])[:, :14] == 2).all()
    assert np.asarray(seed["tail_valid"][:]).all() and not result["failures"]
    # Every chain-built row is a raw detection: the derived legacy code is 0.
    np.testing.assert_array_equal(root[result["paths"]["mask"]]["detection_source"][:], [0, 0, 0])
    assert [task["workflow_kind"] for task in result["tasks"]] == ["keypoints"]
    assert result["tasks"][0]["dataset_id"].endswith(":native_mask_tail:v1")

    session = resolve_review_session(
        str(chain_store), refined_run=result["paths"]["pose_edit"].split("/")[1],
        crop_run=result["paths"]["crop"].split("/")[1], include_all=True,
    )
    edited = np.asarray(session.kp_roi_arr[0]).copy()
    edited[~np.isfinite(edited).all(axis=1)] = [64, 60]
    save_roi_correction(session, position=0, points=edited)
    assert session.refined["training_eligible"][0]

    run = result["paths"]["pose_edit"].split("/")[1]
    plain = zarr.open_group(str(chain_store), mode="r", use_consolidated=False)
    assert check_mask_derivation(plain, run).status == "current"

    # The chain's own checks still pass after the generator consolidated the store.
    values = chain_fx._values(chain_store, chain_store.parent / "detector.model_spec.json")
    assert len(probes.refined_detect_review_run(values)) == 64
    gate = probes.detection_review_approved(values)
    assert len(probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})) == 64


def test_an_interpolated_review_row_is_coded_1(chain_store, scratch):
    _seeded_and_approved(chain_store)
    root = zarr.open_group(str(chain_store), mode="r+", use_consolidated=False)
    instances = root[f"refined_detect_runs/{chain_fx.REFINED_RUN}/instances"]
    crop = root[f"crop_runs/{chain_fx.CROP_RUN}"]
    kinds = np.asarray(instances["source_kind_codes"][:])
    review_rows = np.asarray(instances["refined_row_ids"][:])
    target = int(np.flatnonzero(review_rows == crop["source_refined_row_ids"][1])[0])
    kinds[target] = instances.attrs["source_kind_code_map"]["interpolated"]
    instances["source_kind_codes"][:] = kinds
    plan = _generate(chain_store, scratch)
    assert plan["source_bindings"]["detection_source_derivation"]["source_kind_code_map"][
        "interpolated"
    ] == 2
    from fisheye.training.native_mask_tail_review import read_native_source

    arrays, _, _ = read_native_source(chain_store, mask_run=EDIT_RUN, head_source="masks")
    np.testing.assert_array_equal(arrays["detection_source"], [0, 1, 0])


def test_a_crop_run_with_neither_detection_source_nor_review_rows_is_refused(chain_store, scratch):
    _seeded_and_approved(chain_store)
    crop = zarr.open_group(str(chain_store), mode="r+", use_consolidated=False)[
        f"crop_runs/{chain_fx.CROP_RUN}"
    ]
    del crop.attrs["source_refined_detect_run"]
    with pytest.raises(ValueError, match="no detection_source and binds no refined detection"):
        _generate(chain_store, scratch)


def test_an_empty_seed_row_is_refused_until_a_person_draws_it(chain_store, scratch):
    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    with pytest.raises(ValueError, match=r"nobody drew and applied them .*'eye_left': \[1\]"):
        _generate(chain_store, scratch)
    _draw(chain_store, 1, "eye_left")
    plan = _generate(chain_store, scratch)
    assert plan["status"] == "planned"
    record = plan["source_bindings"]["mask_supervision"]
    assert record["edit_applied_sha256"] != record["seed_valid_sha256"]


def test_a_seed_derived_run_without_its_validity_is_refused(chain_store, scratch):
    _seeded_and_approved(chain_store)
    root = zarr.open_group(str(chain_store), mode="r+", use_consolidated=False)
    edit = root[f"refined_subject_masks_runs/{EDIT_RUN}"]
    del edit.attrs["seed_validity"]
    with pytest.raises(ValueError, match="made from a mask seed but carries no valid seed validity"):
        _generate(chain_store, scratch)


def test_a_mask_component_approved_by_another_method_is_refused(chain_store, scratch):
    valid = write_seed_run(chain_store, chain_fx.CROP_RUN)
    write_editable_run(chain_store, valid)
    approve_all(chain_store, method="algorithmic")
    with pytest.raises(ValueError, match="manually approved training masks"):
        _generate(chain_store, scratch)


def test_keypoint_head_source_works_on_a_chain_store_too(chain_store, scratch):
    _seeded_and_approved(chain_store)
    root = zarr.open_group(str(chain_store), mode="r+", use_consolidated=False)
    crop = root[f"crop_runs/{chain_fx.CROP_RUN}"]
    n = int(crop["roi_images"].shape[0])
    parent = require_runs_parent(root, "refined_keypoints_runs")
    pose = parent.create_group("pose")
    pose.attrs.update(
        source_crop_run=chain_fx.CROP_RUN,
        keypoint_labels=["swim_bladder", "eye_left", "eye_right"],
        keypoint_review_status={"state": "approved", "method": "manual", "intended_use": "training"},
        palette_run_completion_status="complete",
    )
    pose.create_array("keypoints_roi", data=np.array([[[64.5, 43.5], [58.5, 26.5], [70.5, 26.5]]] * n, np.float32))
    pose.create_array("source_crop_row_ids", data=np.arange(n, dtype=np.int64))
    pose.create_array("frame_indices", data=np.asarray(crop["frame_indices"][:]))
    result = _generate(chain_store, scratch, head_source="keypoints", keypoint_run="pose", apply=True)
    assert result["source_bindings"]["detection_source_derivation"]["rule"]
    assert result["tail_valid_count"] == n


# --- keeping partially supervised rows (--keep-partially-supervised-rows) ----

TAIL = [f"tail_point_{i:02d}" for i in range(1, 10)]
TAIL_NAMES = ["tail_base", *TAIL, "tail_tip"]


def _stray(store, row, label):
    """The model left ``label`` unsupervised on ``row`` but some stray pixels remain."""
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    index = SEED_LABELS.index(label)
    for path in (f"subject_mask_runs/{SEED_RUN}", f"refined_subject_masks_runs/{EDIT_RUN}"):
        stray = np.zeros((ROI, ROI), np.uint8)
        stray[5:8, 5:8] = 1
        root[path]["masks_roi"][row, index] = stray


def _add_pose(store):
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    crop = root[f"crop_runs/{chain_fx.CROP_RUN}"]
    n = int(crop["roi_images"].shape[0])
    pose = require_runs_parent(root, "refined_keypoints_runs").create_group("pose")
    pose.attrs.update(
        source_crop_run=chain_fx.CROP_RUN,
        keypoint_labels=["swim_bladder", "eye_left", "eye_right"],
        keypoint_review_status={"state": "approved", "method": "manual", "intended_use": "training"},
        palette_run_completion_status="complete",
    )
    pose.create_array("keypoints_roi", data=np.array([[[64.5, 43.5], [58.5, 26.5], [70.5, 26.5]]] * n, np.float32))
    pose.create_array("source_crop_row_ids", data=np.arange(n, dtype=np.int64))
    pose.create_array("frame_indices", data=np.asarray(crop["frame_indices"][:]))


def _reasons(group):
    from fisheye.shared.detect_reason_codec import read_reason_labels

    return [str(value) for value in read_reason_labels(group)]


def test_without_the_option_an_unsupervised_row_refuses_and_names_the_option(chain_store, scratch):
    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    with pytest.raises(ValueError, match=r"'eye_left': \[1\].*--keep-partially-supervised-rows"):
        _generate(chain_store, scratch)
    assert not (chain_store / "crop_runs" / "mask_tail_full_roi_v1").exists()


def test_masks_head_keeps_the_row_with_the_eye_and_what_needs_it_missing(chain_store, scratch):
    from fisheye.training.mask_derivation_currency import check_mask_derivation
    from fisheye.training.mask_tail_apply_refresh import regenerate_training_tail_version
    from fisheye.training.native_mask_tail_review import PARTIAL_SUPERVISION_RULE
    from fisheye.training.recover_merged_subject_masks import validate_initial_payload
    from fisheye.tune.keypoint_review_backend import resolve_review_session, save_roi_correction
    from fisheye.utils import export_subject_mask_training_zarr as mask_export

    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    _stray(chain_store, 1, "eye_left")
    source = zarr.open_group(str(chain_store), mode="r", use_consolidated=False)
    crop_frames = np.asarray(source[f"crop_runs/{chain_fx.CROP_RUN}/frame_indices"][:])
    crop_rows = np.asarray(source[f"refined_subject_masks_runs/{EDIT_RUN}/source_crop_row_ids"][:])

    plan = _generate(chain_store, scratch, keep_partially_supervised_rows=True)
    assert plan["row_count"] == 3
    assert plan["partially_supervised_row_count"] == 1 and plan["points_not_derived_count"] == 13
    record = plan["source_bindings"]["partial_supervision"]
    assert record == {
        "rule": PARTIAL_SUPERVISION_RULE,
        "option": "keep_partially_supervised_rows",
        "row_count": 3,
        "affected_row_count": 1,
        "points_not_derived_count": 13,
        "rows": [{
            "mask_row": 1,
            "source_crop_row_id": int(crop_rows[1]),
            "frame_index": int(crop_frames[crop_rows[1]]),
            "unsupervised_components": ["eye_left"],
            "points_not_derived": ["eye_left", *TAIL_NAMES, "snout_tip"],
        }],
    }

    result = _generate(chain_store, scratch, apply=True, keep_partially_supervised_rows=True)
    root = zarr.open_group(str(chain_store), mode="r", use_consolidated=False)
    for key, path in result["paths"].items():
        assert validate_initial_payload(chain_store / path)["valid"], key
        assert root[path]["frame_indices"].shape == (3,)
    snapshot = root[result["paths"]["mask"]]
    expected_valid = np.ones((3, 4), bool)
    expected_valid[1, SEED_LABELS.index("eye_left")] = False
    np.testing.assert_array_equal(snapshot["target_valid_channels"][:], expected_valid)
    # The snapshot keeps the source pixels, stray ones included; no point uses them.
    assert np.asarray(snapshot["masks_roi"][1, SEED_LABELS.index("eye_left")]).sum() == 9
    seed = root[result["paths"]["seed"]]
    points = np.asarray(seed["keypoints_roi"][:])
    origins = np.asarray(seed["keypoint_origin"][:])
    assert np.isnan(points[1, 1]).all() and origins[1, 1] == 0
    assert np.isfinite(points[1, [0, 2]]).all()
    assert np.isnan(points[1, 3:14]).all() and (origins[1, 3:14] == 0).all()
    assert np.isnan(points[1, 18]).all() and origins[1, 18] == 0
    assert not seed["tail_valid"][1] and not seed["snout_valid"][1]
    assert np.isfinite(points[[0, 2], :14]).all() and np.asarray(seed["tail_valid"][:])[[0, 2]].all()
    reason = _reasons(seed)[1]
    assert "tail_derivation_failed:mask_component_unsupervised:eye_left" in reason
    assert [f["roi_idx"] for f in result["failures"]] == [1]
    # The mask exporter cannot read a payload mask run at all (its crop has no
    # bbox_norm_coords), so it cannot train "no eye" from it; the array a
    # mask reader would read is target_valid_channels above.
    with pytest.raises(ValueError, match="missing bbox_norm_coords"):
        mask_export._resolve_source_spec(
            mask_export.SubjectMergeSourceSpec(
                source_zarr=chain_store, subject_run=result["paths"]["mask"].split("/")[1],
                crop_run=result["paths"]["crop"].split("/")[1], stage_group="subject_mask_runs",
            ),
            registry_path=None, target_schema_id="subject_v1_lr", requested_input_format=None,
        )

    # The labeler can place the missing points.
    session = resolve_review_session(
        str(chain_store), refined_run=result["paths"]["pose_edit"].split("/")[1],
        crop_run=result["paths"]["crop"].split("/")[1], include_all=True,
    )
    placed = np.asarray(session.kp_roi_arr[1]).copy()
    placed[1] = [58.5, 26.5]
    placed[3:14] = np.asarray(session.kp_roi_arr[0])[3:14]
    placed[14:18] = [[64, 60]] * 4
    placed[18] = np.asarray(session.kp_roi_arr[0])[18]
    save_roi_correction(session, position=1, points=placed)
    assert session.refined["training_eligible"][1]
    assert (np.asarray(session.refined["keypoint_origin"][1])[[1, *range(3, 14), 18]] == 3).all()

    run = result["paths"]["pose_edit"].split("/")[1]
    assert check_mask_derivation(root, run).status == "current"
    # Drawing the eye in the version's editable mask run is a mask correction
    # of that row: the version becomes outdated on that row and channel ...
    mask_edit = zarr.open_group(str(chain_store), mode="r+", use_consolidated=False)[result["paths"]["mask_edit"]]
    mask_edit["masks_roi"][1, SEED_LABELS.index("eye_left")] = _fish()[SEED_LABELS.index("eye_left")]
    mask_edit.attrs["edit_revision"] = 1
    check = check_mask_derivation(zarr.open_group(str(chain_store), mode="r", use_consolidated=False), run)
    assert check.status == "outdated"
    assert [(r.roi_idx, r.channels) for r in check.outdated_rows] == [(1, ("eye_left",))]
    # ... a mask-sourced version gets no successor, by name ...
    with pytest.raises(ValueError, match="head_source='masks'"):
        regenerate_training_tail_version(
            archive=chain_store, refined_mask_run=result["paths"]["mask_edit"].split("/")[1],
            refined_keypoint_run=run, apply_id="apply-one", expected_mask_revision=1,
            scratch_root=scratch,
        )
    # ... and a fresh version from those corrected masks still treats the eye
    # as unsupervised: the supervision comes from the source mask run.
    again = _generate(
        chain_store, scratch, version="v2", keep_partially_supervised_rows=True,
        refined_mask_run=result["paths"]["mask_edit"].split("/")[1],
    )
    assert again["partially_supervised_row_count"] == 1
    # Drawing it in the source mask run (edit_applied) does supervise it.
    _draw(chain_store, 1, "eye_left")
    fresh = _generate(chain_store, scratch, version="v3", keep_partially_supervised_rows=True)
    assert fresh["partially_supervised_row_count"] == 0


def test_keypoint_head_with_an_unsupervised_eye_derives_the_tail(chain_store, scratch):
    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    _stray(chain_store, 1, "eye_left")
    _add_pose(chain_store)
    with pytest.raises(ValueError, match="--keep-partially-supervised-rows"):
        _generate(chain_store, scratch, head_source="keypoints", keypoint_run="pose")
    result = _generate(
        chain_store, scratch, apply=True, keep_partially_supervised_rows=True,
        head_source="keypoints", keypoint_run="pose",
    )
    record = result["source_bindings"]["partial_supervision"]
    assert [(r["mask_row"], r["unsupervised_components"], r["points_not_derived"]) for r in record["rows"]] == [
        (1, ["eye_left"], [])
    ]
    seed = zarr.open_group(str(chain_store), mode="r", use_consolidated=False)[result["paths"]["seed"]]
    assert np.asarray(seed["tail_valid"][:]).all()
    assert np.isfinite(np.asarray(seed["keypoints_roi"][:])[:, :14]).all()


def _apply_mask_edit(store, result, row, label, pixels):
    """A person edits one row/component in the version's editable mask run and
    applies it, through the editor's own write (sets edit_applied)."""
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    source, refined = review_mod.prepare_refined_subject_run(
        root, subject_run=result["paths"]["mask"].split("/")[1],
        refined_run=result["paths"]["mask_edit"].split("/")[1],
    )
    stack = np.asarray(refined.group["masks_roi"][row]).copy()
    stack[SEED_LABELS.index(label)] = pixels
    review_mod.save_refined_subject_roi(
        source=source, refined=refined, roi_idx=row, edited_masks=stack,
        component_names=[label],
    )
    group = zarr.open_group(str(store), mode="r+", use_consolidated=False)[result["paths"]["mask_edit"]]
    group.attrs["edit_revision"] = int(group.attrs.get("edit_revision", 0)) + 1
    return group


def _keypoint_version_with_unsupervised_body(store, scratch):
    _seeded_and_approved(store, empty=((2, "subject_body"),))
    _add_pose(store)
    return _generate(
        store, scratch, apply=True, keep_partially_supervised_rows=True,
        head_source="keypoints", keypoint_run="pose",
    )


def _refresh(store, result, scratch, revision=1):
    from fisheye.training.mask_tail_apply_refresh import regenerate_training_tail_version

    return regenerate_training_tail_version(
        archive=store, refined_mask_run=result["paths"]["mask_edit"].split("/")[1],
        refined_keypoint_run=result["paths"]["pose_edit"].split("/")[1],
        apply_id=f"apply-{revision}", expected_mask_revision=revision, scratch_root=scratch,
    )


def test_keypoint_head_with_an_unsupervised_body_leaves_tail_and_snout_missing(chain_store, scratch):
    result = _keypoint_version_with_unsupervised_body(chain_store, scratch)
    (row,) = result["source_bindings"]["partial_supervision"]["rows"]
    assert row["points_not_derived"] == [*TAIL_NAMES, "snout_tip"]
    seed = zarr.open_group(str(chain_store), mode="r", use_consolidated=False)[result["paths"]["seed"]]
    points = np.asarray(seed["keypoints_roi"][:])
    assert np.isfinite(points[2, :3]).all()
    assert np.isnan(points[2, 3:14]).all() and np.isnan(points[2, 18]).all()
    assert "mask_component_unsupervised:subject_body" in _reasons(seed)[2]
    assert np.asarray(seed["tail_valid"][:])[[0, 1]].all()


def test_a_body_drawn_later_is_supervised_in_the_successor(chain_store, scratch):
    from fisheye.training.mask_derivation_currency import check_mask_derivation
    from fisheye.training.mask_tail_keypoints import SUPERVISION_FROM_EDITS_RULE

    result = _keypoint_version_with_unsupervised_body(chain_store, scratch)
    edit = _apply_mask_edit(chain_store, result, 2, "subject_body", _fish()[0])
    assert np.asarray(edit["edit_applied"][:])[2].tolist() == [True, False, False, False]
    successor = _refresh(chain_store, result, scratch)
    current = zarr.open_group(str(chain_store), mode="r", use_consolidated=False)
    seed = current[successor["paths"]["seed"]]
    assert np.asarray(seed["tail_valid"][:]).all()
    assert np.isfinite(np.asarray(seed["keypoints_roi"][:])[2, 3:14]).all()
    assert (np.asarray(seed["keypoint_origin"][:])[2, 3:14] == 2).all()
    np.testing.assert_array_equal(
        current[successor["paths"]["mask"]]["target_valid_channels"][:], np.ones((3, 4), bool)
    )
    record = successor["source_bindings"]["mask_apply_refresh"]["supervision_from_edits"]
    crop_frames = np.asarray(current[f"crop_runs/{chain_fx.CROP_RUN}/frame_indices"][:])
    assert record["snapshot_run"].strip("/") == result["paths"]["mask"]
    assert {k: v for k, v in record.items() if k not in ("snapshot_run", "editable_run")} == {
        "rule": SUPERVISION_FROM_EDITS_RULE,
        "rows": [{
            "mask_row": 2, "source_crop_row_id": 2, "frame_index": int(crop_frames[2]),
            "component": "subject_body", "by": "edit_applied_in_editable_run",
            "pixels_present": True,
        }],
    }
    assert record["editable_run"].strip("/") == result["paths"]["mask_edit"]
    old = result["paths"]["pose_edit"].split("/")[1]
    new = successor["paths"]["pose_edit"].split("/")[1]
    assert check_mask_derivation(current, old).status == "outdated"
    assert check_mask_derivation(current, new).status == "current"


def test_hand_placed_points_survive_the_successor_that_now_derives_them(chain_store, scratch):
    from fisheye.tune.keypoint_review_backend import resolve_review_session, save_roi_correction

    result = _keypoint_version_with_unsupervised_body(chain_store, scratch)
    session = resolve_review_session(
        str(chain_store), refined_run=result["paths"]["pose_edit"].split("/")[1],
        crop_run=result["paths"]["crop"].split("/")[1], include_all=True,
    )
    placed = np.asarray(session.kp_roi_arr[2]).copy()
    placed[3:14] = [[60.5 + i, 50.5 + 4 * i] for i in range(11)]
    placed[14:18] = [[64, 60]] * 4
    placed[18] = [64.5, 12.5]
    save_roi_correction(session, position=2, points=placed)
    _apply_mask_edit(chain_store, result, 2, "subject_body", _fish()[0])
    successor = _refresh(chain_store, result, scratch)
    current = zarr.open_group(str(chain_store), mode="r", use_consolidated=False)
    pose = current[successor["paths"]["pose_edit"]]
    np.testing.assert_array_equal(np.asarray(pose["keypoints_roi"][:])[2, 3:14], placed[3:14])
    assert (np.asarray(pose["keypoint_origin"][:])[2, 3:14] == 3).all()
    np.testing.assert_array_equal(np.asarray(pose["keypoints_roi"][:])[2, 18], placed[18])
    # The immutable seed holds the derivation; the hand-placed points win in the editable run.
    seed = current[successor["paths"]["seed"]]
    assert seed["tail_valid"][2]


def test_an_eye_drawn_later_is_supervised_in_a_refined_mask_version(chain_store, scratch):
    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    first = _generate(chain_store, scratch, apply=True, keep_partially_supervised_rows=True)
    _apply_mask_edit(chain_store, first, 1, "eye_left", _fish()[SEED_LABELS.index("eye_left")])
    second = _generate(
        chain_store, scratch, version="v2", apply=True, keep_partially_supervised_rows=True,
        refined_mask_run=first["paths"]["mask_edit"].split("/")[1],
    )
    assert second["partially_supervised_row_count"] == 0
    record = second["source_bindings"]["supervision_from_edits"]
    assert [(r["mask_row"], r["component"], r["by"], r["pixels_present"]) for r in record["rows"]] == [
        (1, "eye_left", "edit_applied_in_editable_run", True)
    ]
    seed = zarr.open_group(str(chain_store), mode="r", use_consolidated=False)[second["paths"]["seed"]]
    points = np.asarray(seed["keypoints_roi"][:])
    assert np.isfinite(points[1, :14]).all() and np.isfinite(points[1, 18]).all()
    assert (np.asarray(seed["keypoint_origin"][:])[1, [0, 1, 2, *range(3, 14), 18]] == 2).all()
    np.testing.assert_array_equal(
        zarr.open_group(str(chain_store), mode="r", use_consolidated=False)[second["paths"]["mask"]][
            "target_valid_channels"
        ][:],
        np.ones((3, 4), bool),
    )
    # A third version from the second's (unedited) editable run keeps the
    # supervision through the second version's snapshot.
    third = _generate(
        chain_store, scratch, version="v3", keep_partially_supervised_rows=True,
        refined_mask_run=second["paths"]["mask_edit"].split("/")[1],
    )
    assert third["partially_supervised_row_count"] == 0
    assert [r["by"] for r in third["source_bindings"]["supervision_from_edits"]["rows"]] == [
        "earlier_version_snapshot"
    ]


def test_an_erase_only_edit_supervises_an_empty_part_and_derives_nothing_from_it(chain_store, scratch):
    _seeded_and_approved(chain_store, empty=((1, "eye_left"),))
    _stray(chain_store, 1, "eye_left")
    first = _generate(chain_store, scratch, apply=True, keep_partially_supervised_rows=True)
    _apply_mask_edit(chain_store, first, 1, "eye_left", np.zeros((ROI, ROI), np.uint8))
    second = _generate(
        chain_store, scratch, version="v2", apply=True, keep_partially_supervised_rows=True,
        refined_mask_run=first["paths"]["mask_edit"].split("/")[1],
    )
    (row,) = second["source_bindings"]["supervision_from_edits"]["rows"]
    assert (row["component"], row["pixels_present"]) == ("eye_left", False)
    seed = zarr.open_group(str(chain_store), mode="r", use_consolidated=False)[second["paths"]["seed"]]
    points = np.asarray(seed["keypoints_roi"][:])
    origins = np.asarray(seed["keypoint_origin"][:])
    # A reviewed-empty eye: no eye point, so no body frame, so no tail or snout.
    assert np.isnan(points[1, 1]).all() and origins[1, 1] == 0
    assert np.isnan(points[1, 3:14]).all() and np.isnan(points[1, 18]).all()
    reason = _reasons(seed)[1]
    assert "mask_component_unsupervised" not in reason
    assert reason.startswith("tail_derivation_failed:")


def test_every_row_supervised_records_an_empty_list(chain_store, scratch):
    _seeded_and_approved(chain_store)
    plan = _generate(chain_store, scratch, keep_partially_supervised_rows=True)
    assert plan["partially_supervised_row_count"] == 0 and plan["points_not_derived_count"] == 0
    assert plan["source_bindings"]["partial_supervision"]["rows"] == []
    assert "partial_supervision" not in _generate(chain_store, scratch)["source_bindings"]


def test_the_command_line_option(chain_store, scratch, tmp_path):
    import json

    from fisheye.training import native_mask_tail_review as native

    _seeded_and_approved(chain_store, empty=((0, "swim_bladder"),))
    report = tmp_path / "plan.json"
    native.main([
        str(chain_store), "--mask-run", EDIT_RUN, "--head-source", "masks", "--version", "v1",
        "--scratch-root", str(scratch), "--report", str(report), "--keep-partially-supervised-rows",
    ])
    plan = json.loads(report.read_text())
    assert plan["row_count"] == 3 and plan["partially_supervised_row_count"] == 1
    assert plan["points_not_derived_count"] == 13
