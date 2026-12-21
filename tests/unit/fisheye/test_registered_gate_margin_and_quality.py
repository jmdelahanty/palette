"""Gate margin in millimetres and detect quality that applies the gate first."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.analysis_workflows.materializers import (
    arena_geometry_candidates as candidates,
)
from fisheye.analysis_workflows.materializers import (
    arena_geometry_selection as selection,
)
from fisheye.analysis_workflows.materializers import registered_detection_gate as gate
from fisheye.analysis_workflows.materializers import (
    registered_detection_gate_margin as margin_module,
)
from fisheye.refinement import detect_quality_collection as quality
from fisheye.refinement import refine_detect
from fisheye.shared.json_safety import strict_json_dumps
from fisheye.shared.recording_geometry import (
    BoundRegisteredDishMask,
    CircleGeometry,
    CitrusRegistrationStatus,
    MaterializedAssetStatus,
    RegisteredDishMask,
    RegisteredDishMaskKey,
)
from fisheye.shared.zarr.detection_schema import CanonicalDetectionDimensions
from fisheye.shared.zarr_io import open_zarr_root

WIDTH = 640
HEIGHT = 480
CENTER = (320.0, 240.0)
RIM_PX = 200.0
# Rig outset of 0.4 mm at 5 px/mm: the candidate's own valid_detection_region.
REGION_PX = 202.0
PIXELS_PER_MM = 5.0
PHYSICAL_RADIUS_MM = RIM_PX / PIXELS_PER_MM
# Rows: (frame, radial offset in px from the rim centre along +x).
#   frame 0: fish at the centre
#   frame 1: fish 1.0 mm beyond the rim AND a bubble 2.7 mm beyond the rim
#   frame 2: fish near the centre
#   frame 3: two fish-like rows inside the rim
#   frame 4: bubble only
ROWS = (
    (0, 0.0),
    (1, RIM_PX + 1.0 * PIXELS_PER_MM),
    (1, RIM_PX + 2.7 * PIXELS_PER_MM),
    (2, 10.0),
    (3, 12.0),
    (3, -40.0),
    (4, RIM_PX + 2.7 * PIXELS_PER_MM),
)
N_FRAMES = 10
# Generated run name of the no-margin gate for this exact fixture, captured from
# the pre-margin code (commit 24f77164).  A no-margin gate must keep it.
NO_MARGIN_GATE_RUN = "registered_detection_gate_ed6870987ad21abe40af"


def _observation_bytes() -> bytes:
    observation = {
        "artifact_id": "dishrim-fixture",
        "accepted_inner_rim_boundary": {
            "coordinate_space": "camera_native_pixels",
            "target_plane": "dish_top_rim",
            "geometry": {
                "type": "circle",
                "center_px": {"x": CENTER[0], "y": CENTER[1]},
                "radius_px": RIM_PX,
            },
            "camera_scale": {
                "accepted_radius_px": RIM_PX,
                "coordinate_space": "camera_native_pixels",
                "derivation": (
                    "accepted_camera_radius_px_divided_by_physical_inner_radius_mm"
                ),
                "mm_per_pixel": 1.0 / PIXELS_PER_MM,
                "physical_radius_mm": PHYSICAL_RADIUS_MM,
                "pixels_per_mm": PIXELS_PER_MM,
                "target_plane": "dish_top_rim",
            },
        },
    }
    return json.dumps(observation, sort_keys=True).encode("utf-8")


def _observation_path(recording: Path) -> Path:
    return (
        recording
        / "raw/recording_geometry_bundle/recording_geometry_assets/cameras"
        / "Cam2010093/daily_registration/rim_observation/observation.json"
    )


def _candidate_record(observation_sha: str) -> dict[str, object]:
    mask = RegisteredDishMask(
        key=RegisteredDishMaskKey("omnifin0", "shadow", "arena_1", "2010093"),
        artifact_id="dishrim-fixture",
        source_observation_sha256="sha256:" + observation_sha,
        registration_id="dailyreg-1",
        registration_sha256="sha256:" + "b" * 64,
        source_contract_sha256="sha256:" + "c" * 64,
        h5_scope_sha256=None,
        physical_inner_rim=CircleGeometry(CENTER[0], CENTER[1], RIM_PX),
        valid_detection_gate=CircleGeometry(CENTER[0], CENTER[1], REGION_PX),
        native_width_px=WIDTH,
        native_height_px=HEIGHT,
        coordinate_space="camera_native_pixels",
        palette_space_id="source_camera_image_px",
        coordinate_profile_id="source_camera_image_px.top_left_y_down.v1",
        pixel_convention="continuous",
        origin="top_left",
        positive_x="right",
        positive_y="down",
        target_plane="dish_top_rim",
        gating_semantics="bounding_box_centroid_inside_valid_detection_region",
        materialized_asset_status=MaterializedAssetStatus.COMPLETE,
        citrus_registration_status=CitrusRegistrationStatus.MISSING,
        source_valid_until_utc=None,
        producer_operator_accepted=True,
        producer_quality_flags=(),
        selected_daily_registration_applied_by_citrus=False,
        source_kind="orange_recording_folder",
        source_location="recording_geometry_contract.json",
        producer_contract_linkage_status="recording_bound",
        recovery_receipt_sha256=None,
        independent_fit_required_before_operational_use=True,
    )
    bound = BoundRegisteredDishMask(
        mask=mask,
        pixel_frame_record_ref=(
            "/analysis/coordinate_frames/source_camera/2010093/"
            "continuous@pixel_frame_authority"
        ),
        pixel_frame_record_sha256="e" * 64,
    )
    return candidates.build_acquisition_geometry_candidate_record(
        bound, recovery_binding=None
    )


@pytest.fixture(autouse=True)
def _canonical_detection_authority_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gate,
        "require_active_coordinate_canonical_detection",
        lambda root, *, group_path, **_kwargs: root[group_path].attrs["run_manifest"],
    )
    monkeypatch.setattr(
        gate,
        "canonical_detection_dimensions_from_manifest",
        lambda _manifest: CanonicalDetectionDimensions(
            n_frames=N_FRAMES,
            n_instances=len(ROWS),
            source_width=WIDTH,
            source_height=HEIGHT,
        ),
    )


def _archive(tmp_path: Path, *, observation: bytes | None = None) -> tuple[Path, str]:
    """Recording folder with observation, candidate, selection and detections."""

    recording = tmp_path / "recording"
    payload = _observation_bytes() if observation is None else observation
    observation_path = _observation_path(recording)
    observation_path.parent.mkdir(parents=True)
    observation_path.write_bytes(payload)
    archive = recording / "zarr" / "recording_analysis.zarr"
    root = zarr.open_group(str(archive), mode="w", zarr_format=3)
    root.attrs.update(
        {
            "recording_path": str(recording),
            "experiment_setup": {"setup_type": "single_dish", "total_expected_fish": 1},
        }
    )
    analysis = root.create_group("analysis")
    parent = analysis.create_group(candidates.CANDIDATE_RUNS_PARENT)
    record = _candidate_record(hashlib.sha256(_observation_bytes()).hexdigest())
    digest = hashlib.sha256(strict_json_dumps(record).encode()).hexdigest()
    candidate_run = f"arena-geometry-acquisition-{digest[:24]}"
    run = parent.create_group(candidate_run)
    run.attrs.update(
        {
            "candidate_id": candidate_run,
            "candidate_record": record,
            "candidate_record_sha256": digest,
            "palette_run_completion_status": "complete",
            "stage_selector_eligible": True,
            "operational_selection_status": "not_selected",
            "detection_gate_applied": False,
        }
    )
    plan = selection.build_arena_geometry_selection_plan(
        archive,
        candidate_run=candidate_run,
        selected_by="reviewer@example.org",
        decision_reason="fixture",
    )
    selection.publish_arena_geometry_selection(
        plan, scratch_root=tmp_path / "selection_scratch"
    )
    source_root = open_zarr_root(archive, mode="a")
    source = source_root.create_group("detect_runs").create_group("detect_test")
    source.attrs.update(
        {
            "palette_run_completion_status": "complete",
            "stage_selector_eligible": True,
            "source_video_width": WIDTH,
            "source_video_height": HEIGHT,
            "num_frames": N_FRAMES,
            "run_manifest": {"payload_digest": "f" * 64, "fixture": "canonical-v3"},
        }
    )
    boxes = np.asarray(
        [
            [(CENTER[0] + offset) / WIDTH, CENTER[1] / HEIGHT, 0.02, 0.02]
            for _, offset in ROWS
        ],
        dtype=np.float64,
    )
    bbox = source.create_array("bbox_norm_coords", data=boxes)
    bbox.attrs["coordinate_descriptor"] = {
        "geometry_type": "bbox_cxcywh",
        "component_units": ["normalized"] * 4,
    }
    source.create_array(
        "frame_indices", data=np.asarray([row[0] for row in ROWS], dtype=np.int64)
    )
    source.create_array(
        "instance_key",
        data=np.arange(100, 100 + len(ROWS), dtype=np.uint64),
    )
    return archive, plan.selection_id


def _gate_plan(archive: Path, selection_run: str, **kwargs: object):
    return gate.build_registered_detection_gate_plan(
        archive,
        source_group_path="detect_runs/detect_test",
        selection_run=selection_run,
        inner_rows=4,
        shard_rows=8,
        **kwargs,
    )


def _publish(tmp_path: Path, plan) -> zarr.Group:
    gate.publish_registered_detection_gate(plan, scratch_root=tmp_path / "gate_scratch")
    root = open_zarr_root(plan.source_zarr, mode="r")
    return root[f"analysis/{gate.GATE_RUNS_PARENT}/{plan.output_run}"]


def _consume(archive: Path, gate_run: str) -> dict[str, object]:
    # The fixture selection is legacy (no comparison); production consumers
    # also require a modern operational selection, which the rehearsal covers.
    return gate.validate_registered_detection_gate_consumption(
        archive,
        source_group_path="detect_runs/detect_test",
        gate_run=gate_run,
        expected_instance_keys=np.arange(100, 100 + len(ROWS), dtype=np.uint64),
    )


def test_no_margin_gate_keeps_identity_and_valid_region(tmp_path: Path) -> None:
    archive, selection_run = _archive(tmp_path)
    plan = _gate_plan(archive, selection_run)

    assert plan.gate_margin is None
    assert plan.output_run == NO_MARGIN_GATE_RUN
    run = _publish(tmp_path, plan)
    assert run.attrs["schema_version"] == 1
    assert run.attrs["algorithm_version"] == 1
    assert run.attrs["additional_palette_tolerance_px"] == 0.0
    assert "gate_margin" not in run.attrs
    # 1.0 mm beyond the rim lies outside the 0.4 mm rig outset.
    np.testing.assert_array_equal(
        run["inside_registered_dish_mask"][:],
        [True, False, False, True, True, True, False],
    )
    assert "gate_margin" not in _consume(archive, plan.output_run)


def test_margin_gate_widens_physical_rim_and_records_scale(tmp_path: Path) -> None:
    archive, selection_run = _archive(tmp_path)
    plan = _gate_plan(archive, selection_run, margin_mm=1.5)

    assert plan.output_run != NO_MARGIN_GATE_RUN
    assert plan.output_run != _gate_plan(archive, selection_run, margin_mm=1.0).output_run
    run = _publish(tmp_path, plan)
    stored = run.attrs["gate_margin"]
    assert stored["margin_mm"] == 1.5
    assert stored["unit"] == "mm"
    assert stored["pixels_per_mm"] == PIXELS_PER_MM
    assert stored["base_radius_px"] == RIM_PX
    assert stored["margin_px"] == 7.5
    assert stored["gate_radius_px"] == RIM_PX + 7.5
    assert stored["replaced_valid_detection_region_radius_px"] == REGION_PX
    assert stored["camera_scale"]["source_observation_sha256"] == hashlib.sha256(
        _observation_bytes()
    ).hexdigest()
    assert run.attrs["schema_version"] == gate.GATE_MARGIN_RUN_SCHEMA_VERSION
    assert run.attrs["gate_geometry"]["geometry"]["radius_px"] == RIM_PX + 7.5
    assert run.attrs["additional_palette_tolerance_px"] == RIM_PX + 7.5 - REGION_PX
    # 1.0 mm beyond the rim is inside with 1.5 mm; the 2.7 mm bubble is not.
    np.testing.assert_array_equal(
        run["inside_registered_dish_mask"][:],
        [True, True, False, True, True, True, False],
    )
    evidence = _consume(archive, plan.output_run)
    assert evidence["gate_margin"] == stored
    assert evidence["accepted_count"] == 5


def test_margin_gate_validation_detects_tampered_scale(tmp_path: Path) -> None:
    archive, selection_run = _archive(tmp_path)
    plan = _gate_plan(archive, selection_run, margin_mm=1.5)
    _publish(tmp_path, plan)
    root = open_zarr_root(archive, mode="a")
    run = root[f"analysis/{gate.GATE_RUNS_PARENT}/{plan.output_run}"]
    tampered = dict(run.attrs["gate_margin"])
    tampered["camera_scale"] = {**tampered["camera_scale"], "pixels_per_mm": 6.0}
    run.attrs["gate_margin"] = tampered
    with pytest.raises(ValueError, match="pixels_per_mm"):
        _consume(archive, plan.output_run)


def test_margin_requires_observation_bound_by_the_candidate(tmp_path: Path) -> None:
    archive, selection_run = _archive(tmp_path, observation=b'{"other": true}')
    with pytest.raises(ValueError, match="source_observation_sha256"):
        _gate_plan(archive, selection_run, margin_mm=1.5)
    with pytest.raises(ValueError, match="non-negative"):
        margin_module.normalize_margin_mm(-0.5)
    with pytest.raises(ValueError, match="only valid with a gate margin"):
        _gate_plan(archive, selection_run, rim_observation_path=archive)


def test_margin_refuses_palette_candidate() -> None:
    with pytest.raises(ValueError, match="acquisition candidate"):
        margin_module.selected_acquisition_candidate_record(
            None, {"candidate_kind": candidates.PALETTE_CANDIDATE_KIND}
        )


# --- detect quality --------------------------------------------------------


def _trace(rows: list[tuple[int, float, float]]) -> dict[str, np.ndarray]:
    frames = np.asarray([row[0] for row in rows], dtype=np.int64)
    return {
        "frame_indices": frames,
        "instance_key": np.arange(1, len(rows) + 1, dtype=np.uint64),
        "centroids_px": np.asarray([[row[1], row[2]] for row in rows], dtype=np.float32),
        "bbox_sizes": np.full(len(rows), 0.1, dtype=np.float32),
        "bbox_out_of_range": np.zeros(len(rows), dtype=bool),
        "bbox_malformed": np.zeros(len(rows), dtype=bool),
    }


def _aggregate(trace: dict[str, np.ndarray], gate_inside=None) -> dict[str, object]:
    return quality._aggregate_quality(  # noqa: SLF001
        trace,
        frame_count=8,
        expected_subject_count=1,
        jump_threshold_pixels=20.0,
        blip_gap_threshold=10,
        relocation_confirm_count=3,
        relocation_cluster_radius_pixels=10.0,
        gate_inside=gate_inside,
    )


def test_outside_row_no_longer_makes_inside_fish_over_expected() -> None:
    # frame 2 holds the fish and a bubble; frame 4 holds an isolated excursion
    # beside a bubble; frame 5 holds two inside rows.
    rows = [
        (0, 10, 10),
        (1, 11, 10),
        (2, 12, 10),
        (2, 300, 300),  # bubble, outside
        (3, 12, 11),
        (4, 90, 90),  # excursion: must still be judged a jump
        (4, 300, 300),  # bubble, outside
        (5, 13, 10),
        (5, 14, 10),  # two inside rows: still over-expected
        (6, 14, 11),
    ]
    inside = np.asarray([True, True, True, False, True, True, False, True, True, True])

    ungated = _aggregate(_trace(rows))
    gated = _aggregate(_trace(rows), gate_inside=inside)

    assert list(ungated["detection_quality_labels"]) == [0, 0, 4, 4, 0, 4, 4, 4, 4, 0]
    assert list(gated["detection_quality_labels"]) == [0, 0, 0, 6, 0, 3, 6, 4, 4, 0]
    assert list(gated["quality_flags"]) == [0, 0, 0, 0, 3, 4, 0, -1]
    assert gated["registered_gate"]["outside_detections"] == 2
    assert gated["registered_gate"]["frames_with_outside_detections"] == 2
    assert gated["summary"]["frames_over_expected"] == 1
    assert gated["summary"]["registered_gate_outside_detections"] == 2


def test_frame_with_only_outside_rows_has_no_detection() -> None:
    rows = [(0, 10, 10), (1, 300, 300), (2, 11, 10)]
    gated = _aggregate(_trace(rows), gate_inside=np.asarray([True, False, True]))
    assert list(gated["quality_flags"][:3]) == [0, -1, 0]
    assert list(gated["detection_quality_labels"]) == [0, 6, 0]
    assert gated["registered_gate"]["frames_with_only_outside_detections"] == 1


def test_all_inside_gate_reproduces_ungated_arrays_and_summaries() -> None:
    rows = [(0, 10, 10), (1, 11, 10), (1, 50, 50), (3, 80, 80), (4, 81, 80)]
    ungated = _aggregate(_trace(rows))
    gated = _aggregate(_trace(rows), gate_inside=np.ones(len(rows), dtype=bool))
    for name in ("quality_flags", "detection_quality_labels", "frame_counts"):
        np.testing.assert_array_equal(ungated[name], gated[name])
    for name in ("coverage", "bbox_validation", "artifacts", "quality_score"):
        assert ungated[name] == gated[name]
    summary = dict(gated["summary"])
    summary.pop("registered_gate_outside_detections")
    summary.pop("registered_gate_inside_detections")
    assert summary == ungated["summary"]
    assert "registered_gate" not in ungated


def _quality_digest(group: zarr.Group) -> str:
    digest = hashlib.sha256()
    for name in ("quality_flags", "detection_quality_labels", "instance_key"):
        digest.update(np.ascontiguousarray(group[name][:]).view(np.uint8))
    attrs = {
        key: value
        for key, value in dict(group.attrs).items()
        if key
        not in {
            "run_provenance",
            "collection_quality_completed_at_utc",
            "palette_run_started_at_utc",
            "palette_run_completed_at_utc",
            "quality_params",
            "quality_params_hash",
        }
    }
    params = dict(group.attrs["quality_params"])
    params.pop("source_publication_receipt", None)
    attrs["quality_params"] = params
    digest.update(json.dumps(attrs, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _run_quality(archive: Path, output_run: str, **kwargs: object) -> zarr.Group:
    quality.run_collection_detect_quality(
        zarr_path=archive,
        source_group_path="detect_runs/detect_test",
        output_run=output_run,
        recording_frame_count=N_FRAMES,
        width=WIDTH,
        height=HEIGHT,
        jump_threshold=20,
        threshold_mode="pixels",
        shard_rows=4,
        row_chunk_rows=2,
        frame_chunk_rows=2,
        work_dir=archive.parent / "traces",
        apply=True,
        **kwargs,
    )
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    return root[f"detect_quality_runs/{output_run}"]


# Digest of the ungated quality arrays and attrs for this fixture (minus
# timestamps and provenance), captured from the pre-change code (24f77164).
UNGATED_QUALITY_GOLDEN_SHA256 = "1c6f6c82ddb6aed2750a94591c0696941b5272fd8fd186c5d4f1679dc812d8d6"


def test_ungated_quality_output_is_unchanged(tmp_path: Path) -> None:
    archive, _selection_run = _archive(tmp_path)
    group = _run_quality(archive, "quality_ungated")
    assert "registered_detection_gate" not in group.attrs
    assert "6" not in group.attrs["quality_label_codes"]
    assert _quality_digest(group) == UNGATED_QUALITY_GOLDEN_SHA256


def test_gated_quality_uses_the_validated_gate_join(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, selection_run = _archive(tmp_path)
    plan = _gate_plan(archive, selection_run, margin_mm=1.5)
    _publish(tmp_path, plan)
    real = gate.validate_registered_detection_gate_consumption
    seen: dict[str, object] = {}

    def legacy_selection_fixture(*args: object, **kwargs: object):
        seen.update(kwargs)
        kwargs["require_modern_operational_selection"] = False
        return real(*args, **kwargs)

    monkeypatch.setattr(
        gate, "validate_registered_detection_gate_consumption", legacy_selection_fixture
    )
    group = _run_quality(archive, "quality_gated", registered_gate_run=plan.output_run)

    assert seen["require_modern_operational_selection"] is True
    # Frame 1: the row inside with 1.5 mm is no longer over-expected; it sits
    # 205 px from the frame-0 fish, so the temporal reconciliation (which it
    # now takes part in) calls it a jump.  The 2.7 mm bubbles carry the gate
    # label.  Frame 3 keeps two inside rows and stays over-expected.
    np.testing.assert_array_equal(
        group["detection_quality_labels"][:], [0, 3, 6, 0, 4, 4, 6]
    )
    assert group.attrs["quality_label_codes"]["6"] == "outside_registered_detection_gate"
    binding = group.attrs["registered_detection_gate"]
    assert binding["gate_run"] == plan.output_run
    assert binding["outside_detections"] == 2
    assert binding["gate_margin"]["margin_mm"] == 1.5
    assert group.attrs["registered_detection_gate_applied"] is True
    assert group.attrs["quality_params"]["registered_detection_gate"]["gate_run"] == (
        plan.output_run
    )
    assert group.attrs["collection_quality_validation"]["label_counts"]["6"] == 2

    # Refinement with the gate required keeps rejecting outside rows for the
    # gate reason and keeps the inside fish.
    labels, stats = refine_detect._apply_registered_detection_gate(  # noqa: SLF001
        zarr_path=archive,
        source_detect_path="detect_runs/detect_test",
        raw_instance_keys=np.arange(100, 100 + len(ROWS), dtype=np.uint64),
        detection_quality_labels=np.asarray(group["detection_quality_labels"][:]),
        requirement="required",
        gate_run=plan.output_run,
    )
    np.testing.assert_array_equal(labels, [0, 3, 6, 0, 4, 4, 6])
    assert stats["status"] == "applied"
    assert stats["gate_margin"]["margin_mm"] == 1.5
    assert refine_detect._filtered_reason_from_quality_label(6) == (  # noqa: SLF001
        "outside_registered_detection_gate"
    )


def test_quality_refuses_an_invalid_gate(tmp_path: Path) -> None:
    archive, _selection_run = _archive(tmp_path)
    with pytest.raises(ValueError, match="Registered detection gate for quality"):
        _run_quality(archive, "quality_bad", registered_gate_run="missing_gate")
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert "detect_quality_runs" not in root
