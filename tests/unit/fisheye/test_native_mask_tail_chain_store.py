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
