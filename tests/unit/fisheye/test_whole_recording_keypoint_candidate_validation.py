"""Candidate validation of a whole-recording keypoint plan on a published chain.

``fisheye.cluster.keypoints.registry_finalize`` is the last job of a
whole-recording keypoint plan.  These tests run the unchanged finalizer on a
small terminal artifact, so the four members are really published, and then
validate them against a plan record.

A target may name two crop runs: the cache's crop run, whose pixels the
terminal job read, and a separate crop-geometry run.  The planner then gives
the finalizer the geometry run, and the published members bind that run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.cluster.keypoints import registry_finalize as validator
from fisheye.cluster.keypoints import whole_recording as planner
from fisheye.cluster.lsf import LsfResources
from fisheye.shared.json_safety import write_json_atomic
from fisheye.shared.zarr.benchmark_runtime import sha256_array
from fisheye.shared.zarr.keypoint_manifest import KeypointPreprocessingReference
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr_helpers import consolidate_metadata_capture_expected_warnings
from fisheye.shared.zarr_run_completion import (
    COMPLETION_EPOCH_STRICT,
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
)
from fisheye.utils import finalize_whole_recording_keypoint_v2 as finalizer
from fisheye.utils.run_whole_recording_keypoint_terminal import (
    TERMINAL_RECEIPT_NAME,
    WHOLE_RECORDING_KEYPOINT_TERMINAL_SCHEMA_ID,
    WHOLE_RECORDING_KEYPOINT_TERMINAL_SCHEMA_VERSION,
)
from tests.unit.fisheye.test_clipped_keypoint_finalization import _crop
from tests.unit.fisheye.test_keypoint_publication import _pose_binding
from tests.unit.fisheye.test_whole_recording_keypoint_planner import _build_plan

PROVIDER_RUN = "provider_v1"
RUN_NAMES = {
    "keypoint_run": "raw_v2",
    "keypoint_quality_run": "quality_v1",
    "refined_keypoint_run": "refined_v2",
    "body_frame_run": "body_v1",
}


def publish_candidate_chain(
    tmp_path: Path, monkeypatch, *, terminal_crop_run: str | None = None
) -> SimpleNamespace:
    """Run the finalizer on a four-row terminal artifact and return what it bound.

    With ``terminal_crop_run`` the terminal artifact names that run as its pixel
    provider while the finalizer is given the crop-geometry run, as the planner
    does for a target with both.  The provider-against-geometry proof needs a
    signed hybrid crop run and is replaced by a stand-in; what the members
    bind is decided by the unchanged finalizer.
    """

    crop = _crop(tmp_path)
    archive = tmp_path / "recording_analysis.zarr"
    archive_root = zarr.open_group(str(archive), mode="w", zarr_format=3)
    crop_parent = archive_root.create_group("crop_runs")
    crop_parent.attrs["palette_completion_epoch"] = COMPLETION_EPOCH_STRICT
    persisted_crop = crop_parent.create_group(crop.run_id)
    persisted_crop.attrs.update(
        {
            "status": "complete",
            "stage_selector_eligible": False,
            RUN_COMPLETION_STATUS_ATTR: RUN_STATUS_COMPLETE,
            "run_manifest": crop.manifest,
        }
    )
    consolidate_metadata_capture_expected_warnings(archive)
    monkeypatch.setattr(
        finalizer, "open_persisted_crop_geometry_publication", lambda *_a, **_k: crop
    )
    monkeypatch.setattr(
        "fisheye.shared.zarr.clipped_keypoint_finalization."
        "validate_crop_geometry_shadow_publication",
        lambda publication: (),
    )
    if terminal_crop_run is not None:
        monkeypatch.setattr(
            finalizer,
            "_require_terminal_crop_provider_compatible",
            lambda **kwargs: {
                "mode": "stand_in_for_signed_hybrid_provider_proof",
                "geometry_crop_run": kwargs["crop"].run_id,
                "terminal_crop_run": kwargs["terminal_crop_run"],
            },
        )

    keys = np.asarray(crop.arrays["instance_key"], dtype=np.uint64)
    origins = np.asarray(crop.arrays["roi_coordinates_full"], dtype=np.float64)
    points = np.asarray(
        [
            [[5, 10], [15, 5], [15, 15]],
            [[6, 11], [16, 6], [16, 16]],
            [[7, 12], [17, 7], [17, 17]],
            [[8, 13], [18, 8], [18, 18]],
        ],
        dtype=np.float64,
    )
    bbox = np.asarray([[1, 1, 19, 19]] * 4, dtype=np.float64)
    source_arrays = {
        "instance_key": keys,
        "source_crop_row_ids": np.arange(keys.size, dtype=np.int64),
        "source_acquisition_frame_index": np.asarray(
            crop.arrays["source_acquisition_frame_index"], dtype=np.int64
        ),
        "frame_indices": np.asarray(crop.arrays["frame_indices"], dtype=np.int64),
        "keypoints_roi": points,
        "keypoints_img": points + origins[:, None, :],
        "keypoint_confidences": np.full((keys.size, 3), 0.9, dtype=np.float64),
        "confidence": np.full(keys.size, 0.95, dtype=np.float64),
        "pose_bbox_xyxy_roi": bbox,
        "pose_bbox_xyxy_img": bbox + np.column_stack((origins, origins)),
        "detection_success": np.ones(keys.size, dtype=bool),
        "pose_failure_codes": np.zeros(keys.size, dtype=np.uint8),
    }
    terminal = tmp_path / "terminal.zarr"
    terminal_root = zarr.open_group(str(terminal), mode="w", zarr_format=3)
    run = terminal_root.create_group("keypoint_terminal_runs").create_group("terminal")
    run.attrs.update(
        {
            "status": "complete",
            "stage_selector_eligible": False,
            RUN_COMPLETION_STATUS_ATTR: RUN_STATUS_COMPLETE,
        }
    )
    for name, values in source_arrays.items():
        run.create_array(name, data=values, chunks=values.shape)
    consolidate_metadata_capture_expected_warnings(terminal)

    cache_manifest = tmp_path / "cache.json"
    cache_manifest.write_text("{}\n", encoding="utf-8")
    binding = _pose_binding()
    payload = {
        "status": "complete",
        "analysis_zarr": str(archive.resolve()),
        "crop_run": terminal_crop_run or crop.run_id,
        "terminal_run_id": "terminal",
        "cache": {
            "manifest_path": str(cache_manifest),
            "manifest_sha256": hashlib.sha256(cache_manifest.read_bytes()).hexdigest(),
        },
        "model": {
            "pose_model_schema_binding": binding,
            "pose_model_schema_binding_digest": canonical_json_sha256(binding),
        },
        "preprocessing": KeypointPreprocessingReference(
            profile_id="yolo_pose_flat_cache_v1",
            profile_version=1,
            input_mode="flat_bin_node_scratch",
            document={"cache": "test"},
        ).as_manifest(),
        "source_array_hashes": {
            name: sha256_array(values) for name, values in source_arrays.items()
        },
    }
    write_json_atomic(
        terminal / TERMINAL_RECEIPT_NAME,
        {
            "schema_id": WHOLE_RECORDING_KEYPOINT_TERMINAL_SCHEMA_ID,
            "schema_version": WHOLE_RECORDING_KEYPOINT_TERMINAL_SCHEMA_VERSION,
            "payload_digest": canonical_json_sha256(payload),
            "payload": payload,
        },
    )
    result_json = tmp_path / "run" / "finalization" / "target_a.json"
    result_json.parent.mkdir(parents=True)
    finalizer.finalize_whole_recording_keypoint_v2(
        analysis_zarr=archive,
        crop_run=crop.run_id,
        terminal_crop_run=terminal_crop_run,
        terminal_artifact=terminal,
        raw_run_id=RUN_NAMES["keypoint_run"],
        quality_run_id=RUN_NAMES["keypoint_quality_run"],
        refined_run_id=RUN_NAMES["refined_keypoint_run"],
        body_frame_run_id=RUN_NAMES["body_frame_run"],
        recording_identity="keypoint_v2_canary",
        refined_lineage_id="33333333-3333-4333-8333-333333333333",
        refined_snapshot_id="44444444-4444-4444-8444-444444444444",
        scratch_root=tmp_path / "scratch",
        result_json=result_json,
    )
    return SimpleNamespace(
        archive=archive,
        run_root=tmp_path / "run",
        geometry_crop_run=crop.run_id,
        binding=binding,
        result_json=result_json,
    )


def plan_record(
    chain: SimpleNamespace, *, cache_crop_run: str, geometry_crop_run: str | None
) -> dict:
    """A plan whose one target names the published chain and the given crop runs.

    The chain's model is bound by an explicit digest assertion, as a
    TailCycleNet model is, so the record is a producer plan.
    """

    return {
        "schema": planner.PRODUCER_PLAN_SCHEMA,
        "registry": str(chain.run_root.parent / "registry.sqlite"),
        "targets": [
            {
                "target": {
                    "target_id": "target_a",
                    "recording_id": "recording_a",
                    "analysis_zarr": str(chain.archive),
                    "crop_run": cache_crop_run,
                    "geometry_crop_run": geometry_crop_run,
                },
                "keypoint_producer": {
                    "producer": "tailcyclenet",
                    "model": {"sha256": chain.binding["model"]["sha256"]},
                    "pose_model_schema_binding_sha256": chain.binding["binding_sha256"],
                },
                "cache": {"crop_run": cache_crop_run},
                "run_names": dict(RUN_NAMES),
                "finalization_result": str(chain.result_json),
            }
        ],
    }


def _validate(plan: dict) -> dict:
    (row,) = validator._target_rows(plan)  # noqa: SLF001
    return validator._validate_target(row)  # noqa: SLF001


def test_members_bind_the_crop_run_the_finalizer_was_given(
    tmp_path: Path, monkeypatch
) -> None:
    chain = publish_candidate_chain(tmp_path, monkeypatch)
    root = zarr.open_group(str(chain.archive), mode="r", use_consolidated=True)
    raw = root["keypoints_runs/raw_v2"].attrs[
        validator.KEYPOINT_RUN_MANIFEST_ATTRIBUTE
    ]["payload"]
    refined = root["refined_keypoints_runs/refined_v2"].attrs[
        validator.REFINED_KEYPOINT_RUN_MANIFEST_ATTRIBUTE
    ]["payload"]

    assert raw["source_crop_snapshot"]["run_id"] == chain.geometry_crop_run
    assert refined["source_bindings"]["crop_snapshot"]["run_id"] == (
        chain.geometry_crop_run
    )


def test_target_with_one_crop_run_passes_as_before(tmp_path: Path, monkeypatch) -> None:
    chain = publish_candidate_chain(tmp_path, monkeypatch)

    validated = _validate(
        plan_record(
            chain, cache_crop_run=chain.geometry_crop_run, geometry_crop_run=None
        )
    )

    assert validated["crop_run"] == chain.geometry_crop_run
    assert validated["finalizer_crop_run"] == chain.geometry_crop_run
    assert validated["runs"] == {
        "raw_keypoints": "raw_v2",
        "keypoint_quality": "quality_v1",
        "refined_keypoints": "refined_v2",
        "body_frame": "body_v1",
    }
    assert validated["registry_status"] == "unchanged_candidate_validated"
    assert validated["selector_status"] == "unchanged_candidate_ineligible"
    assert sorted(validated["manifest_digests"]) == [
        "body_frame",
        "keypoint_quality",
        "raw_keypoints",
        "refined_keypoints",
    ]


def test_target_with_one_crop_run_is_refused_when_members_bind_another(
    tmp_path: Path, monkeypatch
) -> None:
    chain = publish_candidate_chain(tmp_path, monkeypatch)

    with pytest.raises(
        RuntimeError, match="Raw keypoint manifest binds a different crop run"
    ):
        _validate(
            plan_record(chain, cache_crop_run=PROVIDER_RUN, geometry_crop_run=None)
        )


def test_target_with_a_separate_geometry_run_passes_when_members_bind_it(
    tmp_path: Path, monkeypatch
) -> None:
    chain = publish_candidate_chain(
        tmp_path, monkeypatch, terminal_crop_run=PROVIDER_RUN
    )

    validated = _validate(
        plan_record(
            chain,
            cache_crop_run=PROVIDER_RUN,
            geometry_crop_run=chain.geometry_crop_run,
        )
    )

    # The report keeps both: the pixel provider and the run the members bind.
    assert validated["crop_run"] == PROVIDER_RUN
    assert validated["finalizer_crop_run"] == chain.geometry_crop_run
    assert validated["runs"]["raw_keypoints"] == "raw_v2"


@pytest.mark.parametrize("geometry_crop_run", ["some_other_geometry_run", PROVIDER_RUN])
def test_target_with_a_separate_geometry_run_is_refused_when_members_bind_another(
    tmp_path: Path, monkeypatch, geometry_crop_run: str
) -> None:
    chain = publish_candidate_chain(
        tmp_path, monkeypatch, terminal_crop_run=PROVIDER_RUN
    )

    with pytest.raises(
        RuntimeError, match="Raw keypoint manifest binds a different crop run"
    ):
        _validate(
            plan_record(
                chain, cache_crop_run=PROVIDER_RUN, geometry_crop_run=geometry_crop_run
            )
        )


def test_refined_member_is_checked_against_the_finalizer_crop_run_too(
    tmp_path: Path, monkeypatch
) -> None:
    """Let the raw member's check pass so the refined member's is the one reached."""

    chain = publish_candidate_chain(tmp_path, monkeypatch)
    plan = plan_record(
        chain, cache_crop_run=chain.geometry_crop_run, geometry_crop_run=None
    )
    (row,) = validator._target_rows(plan)  # noqa: SLF001

    class RawOnly(dict):
        """Answer the raw check with the published run, every later one as named."""

        def __init__(self, values: dict, first: str) -> None:
            super().__init__(values)
            self._reads = 0
            self._first = first

        def __getitem__(self, key: str) -> str:
            if key != "finalizer_crop_run":
                return super().__getitem__(key)
            self._reads += 1
            return self._first if self._reads == 1 else super().__getitem__(key)

    wrong = RawOnly(
        {**row, "finalizer_crop_run": "some_other_geometry_run"},
        first=chain.geometry_crop_run,
    )
    with pytest.raises(RuntimeError, match="Refined candidate source bindings"):
        validator._validate_target(wrong)  # noqa: SLF001


def test_plan_rows_name_the_crop_run_the_finalize_job_is_given(
    tmp_path: Path, monkeypatch
) -> None:
    """The validator's rule and the planner's finalize command must agree."""

    _build_plan(tmp_path, monkeypatch, target_count=2)
    manifest = tmp_path / "targets.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["targets"][1]["geometry_crop_run"] = "crop_strict_geometry_v2"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    plan = _build_plan_from(tmp_path)

    rows = {
        row["target_id"]: row for row in validator._target_rows(plan.to_json())
    }  # noqa: SLF001
    jobs = {job.job_key: job for job in plan.lsf_workflow.jobs}
    for target_id, expected in (
        ("target_0", "crop_001"),
        ("target_1", "crop_strict_geometry_v2"),
    ):
        command = jobs[f"refine:{target_id}"].command
        assert command[command.index("--crop-run") + 1] == expected
        assert rows[target_id]["finalizer_crop_run"] == expected
        assert rows[target_id]["crop_run"] == "crop_001"
    target_1 = jobs["refine:target_1"].command
    assert target_1[target_1.index("--terminal-crop-run") + 1] == "crop_001"
    assert "--terminal-crop-run" not in jobs["refine:target_0"].command


def _build_plan_from(tmp_path: Path):
    """Plan the manifest already on disk with the stand-ins ``_build_plan`` installed."""

    return planner.build_plan(
        manifest_path=tmp_path / "targets.json",
        run_label="goodcopbadcop_20260710",
        repo=tmp_path / "repo",
        palette_commit="a" * 40,
        registry=tmp_path / "registry.sqlite",
        run_root=tmp_path / "run",
        model_set_id="pose_set",
        model_run_id="pose_run",
        model_input_contract_path=tmp_path / "pose_model_input_contract.json",
        pose_schema="traditional_v2",
        min_roi_size=348,
        batch_size=256,
        device="0",
        input_mode="model-contract",
        model_input_stride=None,
        progress_every_batches=1,
        prediction_resources=LsfResources(queue="gpu_l4", ncores=4, mem_gb=32, gpus=1),
        refinement_resources=LsfResources(queue="short", ncores=4, mem_gb=16),
        refine_chunk_size=2048,
        refine_scheduler="threads",
        refine_num_workers=4,
        refine_memory_limit=None,
        finalizer_resources=LsfResources(queue="short", ncores=1, mem_gb=8),
    )
