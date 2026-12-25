"""Raw-member binding of the raw-agreement quality recipe (stages 3 to 5).

Covers the persisted grammar that records the raw ``eyes_union`` source
(quality manifest v4, partition receipt and assembly v3, bundle v5), the
opt-in producer wiring, and the refusals listed in section 6 of the recipe
design.  Real Zarr stores under ``tmp_path`` only.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.cluster.subject_masks import activate_recording_bundle as command
from fisheye.shared.zarr.benchmark_runtime import sha256_array
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_FAMILY,
    SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_VERSION,
    SUBJECT_MASK_BUNDLE_MANIFEST_SUPPORTED_VERSIONS,
    SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION,
    activate_subject_mask_bundle,
    publish_subject_mask_bundle_candidate,
    validate_subject_mask_bundle_admission,
)
from fisheye.shared.zarr.subject_mask_cache_publication import (
    publish_selector_ineligible_subject_mask_sampled_contours,
)
from fisheye.shared.zarr.subject_mask_core_publication import (
    publish_selector_ineligible_subject_mask_core_snapshot,
)
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    SUBJECT_MASK_QUALITY_LOGICAL_CONTENT_SCHEMA_VERSION,
    SUBJECT_MASK_QUALITY_RAW_BOUND_LOGICAL_CONTENT_SCHEMA_VERSION,
    SUBJECT_MASK_QUALITY_RAW_BOUND_RUN_MANIFEST_SCHEMA_VERSION,
    SUBJECT_MASK_QUALITY_RUN_MANIFEST_SCHEMA_VERSION,
    SUBJECT_MASK_QUALITY_RUN_MANIFEST_SUPPORTED_VERSIONS,
    quality_policy_from_manifest,
    subject_mask_quality_assembly_raw_binding_errors,
    validate_subject_mask_quality_publication,
    validate_subject_mask_quality_run_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_partition import (
    SUBJECT_MASK_QUALITY_PARTITION_ASSEMBLY_SCHEMA_VERSION,
    SUBJECT_MASK_QUALITY_PARTITION_RECEIPT_SCHEMA_VERSION,
    SUBJECT_MASK_QUALITY_RAW_BOUND_PARTITION_ASSEMBLY_SCHEMA_VERSION,
    SUBJECT_MASK_QUALITY_RAW_BOUND_PARTITION_RECEIPT_SCHEMA_VERSION,
    build_subject_mask_quality_partition_assembly,
    compute_subject_mask_quality_partition,
    load_subject_mask_quality_partition_arrays,
    validate_subject_mask_quality_partition,
    validate_subject_mask_quality_partition_assembly,
)
from fisheye.shared.zarr.subject_mask_quality_producer import (
    SUBJECT_V1_LR_COMPONENTS,
    SubjectV1LrObservationQualityPolicy,
)
from fisheye.shared.zarr.subject_mask_quality_publication import (
    publish_selector_ineligible_subject_mask_quality_snapshot,
)
from fisheye.shared.zarr.subject_mask_quality_raw_agreement import (
    COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION,
    OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION,
    OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB,
    SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID,
    SubjectV1LrRawAgreementQualityPolicy,
    raw_agreement_quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_raw_source import (
    SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS,
    build_subject_mask_quality_raw_source_reference,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE,
    subject_mask_quality_recipe_names,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SubjectMaskQualitySourceReference,
)
from fisheye.shared.zarr.subject_mask_schema import (
    SubjectMaskComponentRegistry,
    derive_subject_mask_frame_row_offsets,
    derive_subject_mask_metrics,
)
from fisheye.shared.zarr.subject_mask_validation_receipt import (
    subject_mask_array_unit_document,
)

RAW_ID = SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_PROFILE_ID
RAW_RECIPE = SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE
H = W = 24
BODY, LEFT, RIGHT, BLADDER = range(4)
RAW_LABELS = ("subject_body", "eyes_union", "swim_bladder")
# 6x6 raw eye blobs (36 px each) inside a body covering rows/cols 1..22.
BLOB_A = (slice(4, 10), slice(4, 10))
BLOB_B = (slice(4, 10), slice(14, 20))
A_LEFT_HALF = (slice(4, 10), slice(4, 7))
A_RIGHT_HALF = (slice(4, 10), slice(7, 10))
CLEAN, CUT, SHAVED = 0, 1, 2
CUT_FLAG = OBSERVATION_FLAG_EYE_PAIR_ON_ONE_RAW_BLOB_WITH_UNLABELLED_RAW_BLOB
SHAVED_FLAG = OBSERVATION_FLAG_EYE_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
KEYS = np.asarray([101, 102, 201, 301], dtype=np.uint64)
FRAMES = np.asarray([0, 0, 2, 3], dtype=np.int64)


def _plane(*regions: tuple[slice, slice]) -> np.ndarray:
    plane = np.zeros((H, W), dtype=np.uint8)
    for region in regions:
        plane[region] = 1
    return plane


def _surfaces() -> tuple[np.ndarray, np.ndarray]:
    """Refined masks [4,4,H,W] and raw uint8 probabilities [4,3,H,W].

    Row 0 and 3 are clean; row 1 is one raw blob cut in two with the other
    raw blob unlabelled; row 2 keeps only 30 of 36 pixels of its left blob.
    """

    shaved = _plane(BLOB_A)
    shaved[4, 4:10] = 0  # 6 pixels shaved: kept 30/36 = 0.833 < 0.90
    pairs = (
        (_plane(BLOB_A), _plane(BLOB_B)),
        (_plane(A_LEFT_HALF), _plane(A_RIGHT_HALF)),
        (shaved, _plane(BLOB_B)),
        (_plane(BLOB_A), _plane(BLOB_B)),
    )
    masks = np.zeros((4, 4, H, W), dtype=np.uint8)
    probabilities = np.zeros((4, 3, H, W), dtype=np.uint8)
    for row, (left, right) in enumerate(pairs):
        masks[row, BODY, 1:23, 1:23] = 1
        masks[row, LEFT] = left
        masks[row, RIGHT] = right
        masks[row, BLADDER, 18:20, 10:12] = 1
        probabilities[row, 0] = masks[row, BODY] * np.uint8(230)
        probabilities[row, 1] = _plane(BLOB_A, BLOB_B) * np.uint8(200)
        probabilities[row, 2] = masks[row, BLADDER] * np.uint8(240)
    return masks, probabilities


# --- Partition-level fixtures (worker shapes, no recording publication) ---


class _Run(dict):
    def __init__(self, arrays: dict[str, Any], *, path: str, attrs: dict) -> None:
        super().__init__(arrays)
        self.path = path
        self.attrs = attrs


def _receipt(stage_kind: str, run_path: str, array: str, values: np.ndarray, **extra):
    document = subject_mask_array_unit_document({array: values}, (array,), unit_rows=2)
    payload = {
        "stage_kind": stage_kind,
        "run_path": run_path,
        "arrays": {array: document[array]},
        **extra,
    }
    return {
        "digest_algorithm": "sha256_canonical_json_v1",
        "payload_digest": canonical_json_sha256(payload),
        "payload": payload,
    }


def _science(*, threshold: float = 0.5, labels=RAW_LABELS) -> dict[str, Any]:
    payload = {
        "inference_contract": {
            "probability_encoding": "linear_uint8_0_255",
            "mask_probability_threshold": threshold,
            "mask_labels": list(labels),
        }
    }
    return {"digest": canonical_json_sha256(payload), "payload": payload}


def _worker_fixture(
    *,
    rows: slice = slice(0, 4),
    raw_name: str = "raw_worker_000",
    refined_name: str = "refined_worker_000",
    raw_probabilities: np.ndarray | None = None,
    raw_labels=RAW_LABELS,
    raw_threshold_attr: float = 0.5,
    science_threshold: float = 0.5,
    raw_rows: np.ndarray | None = None,
    raw_keys: np.ndarray | None = None,
) -> dict[str, Any]:
    masks, probabilities = _surfaces()
    masks = masks[rows]
    probabilities = (
        probabilities[rows] if raw_probabilities is None else raw_probabilities
    )
    start = int(rows.start)
    count = int(masks.shape[0])
    crop_rows = np.arange(start, start + count, dtype=np.int64)
    refined_path = f"refined_subject_masks_runs/{refined_name}"
    raw_path = f"subject_mask_shard_runs/{raw_name}"
    refined = _Run(
        {
            "masks_roi": masks,
            "available_channels": np.ones((4,), dtype=bool),
            "instance_key": KEYS[rows],
            "source_crop_row_ids": crop_rows,
        },
        path=refined_path,
        attrs={"mask_labels": list(SUBJECT_V1_LR_COMPONENTS)},
    )
    science = _science(threshold=science_threshold, labels=raw_labels)
    raw = _Run(
        {
            "mask_probs_roi": probabilities,
            "available_channels": np.ones((len(raw_labels),), dtype=bool),
            "source_crop_row_ids": crop_rows if raw_rows is None else raw_rows,
            "instance_key": KEYS[rows] if raw_keys is None else raw_keys,
        },
        path=raw_path,
        attrs={
            "mask_labels": list(raw_labels),
            "mask_probability_threshold": raw_threshold_attr,
        },
    )
    raw_receipt = _receipt(
        "raw_subject_mask",
        raw_path,
        "mask_probs_roi",
        probabilities,
        scientific_identity_digest=science["digest"],
    )
    refined_receipt = _receipt("refined_subject_mask", refined_path, "masks_roi", masks)
    return {
        "refined": refined,
        "raw": raw,
        "raw_receipt": raw_receipt,
        "refined_receipt": refined_receipt,
        "science": science,
        "frames": FRAMES[rows],
        "start": start,
        "count": count,
    }


def _partition(fixture: dict[str, Any], destination: Path, *, recipe=RAW_ID, **kw):
    raw_kwargs = (
        {
            "quality_recipe": recipe,
            "raw_run": fixture["raw"],
            "raw_worker_receipt": fixture["raw_receipt"],
            "raw_scientific_identity": fixture["science"],
        }
        if recipe == RAW_ID
        else ({} if recipe is None else {"quality_recipe": recipe})
    )
    raw_kwargs.update(kw)
    return compute_subject_mask_quality_partition(
        fixture["refined"],
        source_acquisition_frame_index=fixture["frames"],
        global_start_row=fixture["start"],
        global_frame_start=int(fixture["frames"].min()),
        global_frame_stop=int(fixture["frames"].max()) + 1,
        work_unit_id=f"fixture:{fixture['start']}",
        work_unit_index=fixture["start"],
        source_worker_receipt=fixture["refined_receipt"],
        producer_commit="c" * 40,
        destination=destination,
        compute_workers=1,
        source_compute_block_bytes=4 * H * W,
        receipt_unit_rows=2,
        **raw_kwargs,
    )


def _evidence(fixtures: list[dict[str, Any]], *, raw: bool) -> dict[str, Any]:
    workers = []
    for fixture in fixtures:
        interval = {
            "start_row": fixture["start"],
            "stop_row": fixture["start"] + fixture["count"],
        }
        if raw:
            workers.append(
                {
                    "run_path": fixture["raw"].path,
                    "global_row_interval": interval,
                    "worker_receipt_payload_digest": fixture["raw_receipt"][
                        "payload_digest"
                    ],
                    "scientific_identity_digest": fixture["science"]["digest"],
                    "scientific_identity": fixture["science"],
                    "worker_receipt": fixture["raw_receipt"],
                }
            )
        else:
            workers.append(
                {
                    "run_path": fixture["refined"].path,
                    "global_row_interval": interval,
                    "worker_receipt_payload_digest": fixture["refined_receipt"][
                        "payload_digest"
                    ],
                }
            )
    return {"workers": workers}


def test_default_versions_and_recipe_names_are_unchanged() -> None:
    assert SUBJECT_MASK_QUALITY_RUN_MANIFEST_SCHEMA_VERSION == 3
    assert SUBJECT_MASK_QUALITY_RUN_MANIFEST_SUPPORTED_VERSIONS == (2, 3)
    assert SUBJECT_MASK_QUALITY_LOGICAL_CONTENT_SCHEMA_VERSION == 2
    assert SUBJECT_MASK_QUALITY_PARTITION_RECEIPT_SCHEMA_VERSION == 2
    assert SUBJECT_MASK_QUALITY_PARTITION_ASSEMBLY_SCHEMA_VERSION == 2
    assert SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_VERSION == 4
    assert SUBJECT_MASK_BUNDLE_MANIFEST_SUPPORTED_VERSIONS == (1, 2, 3, 4)
    assert SUBJECT_MASK_QUALITY_RAW_BOUND_RUN_MANIFEST_SCHEMA_VERSION == 4
    assert SUBJECT_MASK_QUALITY_RAW_BOUND_LOGICAL_CONTENT_SCHEMA_VERSION == 3
    assert SUBJECT_MASK_QUALITY_RAW_BOUND_PARTITION_RECEIPT_SCHEMA_VERSION == 3
    assert SUBJECT_MASK_QUALITY_RAW_BOUND_PARTITION_ASSEMBLY_SCHEMA_VERSION == 3
    assert SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION == 5
    assert subject_mask_quality_recipe_names() == (
        "subject_v1_lr_observation_local",
        "subject_v1_lr_eye_pair_connectivity_body_containment_observation_local",
        "subject_v1_lr_eye_pair_connectivity_observation_local",
        RAW_ID,
    )


def test_raw_policy_round_trips_through_its_persisted_parser() -> None:
    policy = SubjectV1LrRawAgreementQualityPolicy(shaved_eye_unusable_kept_fraction=0.8)
    assert quality_policy_from_manifest(policy.as_manifest()) == policy
    default = SubjectV1LrObservationQualityPolicy()
    assert quality_policy_from_manifest(default.as_manifest()) == default
    tampered = policy.as_manifest()
    tampered["shaved_eye_recorded_kept_fraction"] = 0.97
    with pytest.raises(ValueError, match="differs from its builder"):
        quality_policy_from_manifest(tampered)


def test_raw_bound_partition_records_the_binding_and_new_flags(tmp_path: Path) -> None:
    fixture = _worker_fixture()
    receipt = _partition(fixture, tmp_path / "partition")
    payload = receipt["payload"]

    assert receipt["schema_version"] == 3
    binding = payload["source_raw_worker"]
    assert binding["run_path"] == "subject_mask_shard_runs/raw_worker_000"
    assert binding["threshold"] == 0.5
    assert binding["probability_encoding"] == "linear_uint8_0_255"
    assert binding["raw_channel"] == "eyes_union"
    assert binding["raw_channel_index"] == 1
    assert payload["quality_profile"]["profile_id"] == RAW_ID
    validate_subject_mask_quality_partition(
        tmp_path / "partition",
        source_worker_receipt=fixture["refined_receipt"],
        raw_worker_receipt=fixture["raw_receipt"], quality_recipe=RAW_RECIPE
    )
    arrays = load_subject_mask_quality_partition_arrays(tmp_path / "partition")
    flags = np.asarray(arrays["observation_quality_flags"])
    usable = np.asarray(arrays["proposed_observation_usable"])
    assert flags[CUT] & CUT_FLAG
    assert flags[SHAVED] & SHAVED_FLAG
    assert not usable[CUT] and not usable[SHAVED]
    assert usable[CLEAN] and usable[3]
    assert np.asarray(arrays["component_quality_flags"])[SHAVED, LEFT] & (
        COMPONENT_FLAG_KEPT_PRIMARY_RAW_BLOB_BELOW_UNUSABLE_FRACTION
    )


def test_default_partition_keeps_the_existing_grammar(tmp_path: Path) -> None:
    fixture = _worker_fixture()
    receipt = _partition(fixture, tmp_path / "partition", recipe=None)
    assert receipt["schema_version"] == 2
    assert "source_raw_worker" not in receipt["payload"]
    with pytest.raises(ValueError, match="does not bind a raw worker"):
        validate_subject_mask_quality_partition(
            tmp_path / "partition", raw_worker_receipt=fixture["raw_receipt"]
        )
    with pytest.raises(ValueError, match="does not read the raw member"):
        _partition(
            fixture,
            tmp_path / "refused",
            recipe=None,
            raw_run=fixture["raw"],
        )
    with pytest.raises(ValueError, match="do not yet bind"):
        _partition(
            fixture, tmp_path / "missing_raw", recipe=None, quality_recipe=RAW_ID
        )


def test_partition_refuses_a_raw_worker_receipt_from_another_run(
    tmp_path: Path,
) -> None:
    fixture = _worker_fixture()
    other = _worker_fixture(raw_name="raw_worker_999")
    with pytest.raises(ValueError, match="raw worker binding"):
        _partition(fixture, tmp_path / "a", raw_worker_receipt=other["raw_receipt"])
    _partition(fixture, tmp_path / "b")
    # A receipt of another raw run cannot even form a binding for this path.
    with pytest.raises(ValueError, match="lacks a valid raw worker binding"):
        validate_subject_mask_quality_partition(
            tmp_path / "b",
            raw_worker_receipt=other["raw_receipt"],
            quality_recipe=RAW_RECIPE,
        )
    # A valid receipt of the same raw run path with other probabilities forms
    # a binding, but not the one the partition sealed.
    _, probabilities = _surfaces()
    probabilities[0, 1, 0, 0] = 17
    same_path = _worker_fixture(raw_probabilities=probabilities)
    with pytest.raises(ValueError, match="^Quality partition binds another raw worker"):
        validate_subject_mask_quality_partition(
            tmp_path / "b",
            raw_worker_receipt=same_path["raw_receipt"],
            quality_recipe=RAW_RECIPE,
        )


def test_partition_refuses_tampered_raw_probabilities(tmp_path: Path) -> None:
    fixture = _worker_fixture()
    tampered = np.asarray(fixture["raw"]["mask_probs_roi"]).copy()
    tampered[1, 1, 12, 12] = 255
    fixture["raw"]["mask_probs_roi"] = tampered
    with pytest.raises(ValueError, match="differ from their worker receipt"):
        _partition(fixture, tmp_path / "partition")
    assert not (tmp_path / "partition").exists()


def test_partition_refuses_a_threshold_differing_from_the_sealed_one(
    tmp_path: Path,
) -> None:
    fixture = _worker_fixture(raw_threshold_attr=0.4)
    with pytest.raises(ValueError, match="sealed inference contract"):
        _partition(fixture, tmp_path / "partition")


def test_partition_refuses_raw_rows_reordered_or_other_instance_keys(
    tmp_path: Path,
) -> None:
    reordered = _worker_fixture(raw_rows=np.asarray([1, 0, 2, 3], dtype=np.int64))
    with pytest.raises(ValueError, match="Raw worker rows differ"):
        _partition(reordered, tmp_path / "a")
    other_keys = _worker_fixture(raw_keys=KEYS[[1, 0, 2, 3]])
    with pytest.raises(ValueError, match="instance keys differ"):
        _partition(other_keys, tmp_path / "b")


def test_partition_refuses_a_raw_registry_without_eyes_union(tmp_path: Path) -> None:
    masks, _ = _surfaces()
    fixture = _worker_fixture(
        raw_probabilities=masks * np.uint8(255),
        raw_labels=tuple(SUBJECT_V1_LR_COMPONENTS),
    )
    with pytest.raises(ValueError, match="raw worker binding"):
        _partition(fixture, tmp_path / "partition")


def test_partition_refuses_an_roi_shape_mismatch(tmp_path: Path) -> None:
    fixture = _worker_fixture(
        raw_probabilities=np.zeros((4, 3, H - 4, W), dtype=np.uint8)
    )
    with pytest.raises(ValueError, match="ROI shapes differ"):
        _partition(fixture, tmp_path / "partition")


def test_assembly_joins_raw_workers_and_refuses_gaps_and_mixed_profiles(
    tmp_path: Path,
) -> None:
    first = _worker_fixture(rows=slice(0, 2), raw_name="raw_a", refined_name="ref_a")
    second = _worker_fixture(rows=slice(2, 4), raw_name="raw_b", refined_name="ref_b")
    receipts = [
        _partition(first, tmp_path / "p0"),
        _partition(second, tmp_path / "p1"),
    ]
    refined_evidence = _evidence([first, second], raw=False)
    raw_evidence = _evidence([first, second], raw=True)
    assembly = build_subject_mask_quality_partition_assembly(
        receipts,
        n_rois=4,
        producer_commit="c" * 40,
        source_producer_evidence=refined_evidence,
        raw_source_producer_evidence=raw_evidence,
    )
    assert assembly["schema_version"] == 3
    assert assembly["payload"]["raw_source_producer_evidence_digest"] == (
        canonical_json_sha256(raw_evidence)
    )
    validate_subject_mask_quality_partition_assembly(
        assembly,
        n_rois=4,
        quality_recipe=RAW_RECIPE,
    )

    # Raw-bound partitions without raw evidence, and the reverse, refuse.
    with pytest.raises(ValueError, match="Raw producer evidence"):
        build_subject_mask_quality_partition_assembly(
            receipts,
            n_rois=4,
            producer_commit="c" * 40,
            source_producer_evidence=refined_evidence,
        )
    # A gap in raw worker coverage: evidence names a raw worker no partition binds.
    extra = _worker_fixture(rows=slice(2, 4), raw_name="raw_extra")
    gapped = copy.deepcopy(raw_evidence)
    gapped["workers"].append(_evidence([extra], raw=True)["workers"][0])
    with pytest.raises(ValueError, match="every raw worker"):
        build_subject_mask_quality_partition_assembly(
            receipts,
            n_rois=4,
            producer_commit="c" * 40,
            source_producer_evidence=refined_evidence,
            raw_source_producer_evidence=gapped,
        )
    # The raw worker's sealed threshold differs from what the partition used.
    resealed = copy.deepcopy(raw_evidence)
    science = _science(threshold=0.6)
    science["digest"] = first["science"]["digest"]
    resealed["workers"][0]["scientific_identity"] = science
    with pytest.raises(ValueError, match="sealed inference contract"):
        build_subject_mask_quality_partition_assembly(
            receipts,
            n_rois=4,
            producer_commit="c" * 40,
            source_producer_evidence=refined_evidence,
            raw_source_producer_evidence=resealed,
        )
    # Mixed profiles: a default (v2) partition beside a raw-bound one.
    mixed = [
        receipts[0],
        _partition(second, tmp_path / "p1_default", recipe=None),
    ]
    with pytest.raises(ValueError, match="mix receipt grammars"):
        build_subject_mask_quality_partition_assembly(
            mixed,
            n_rois=4,
            producer_commit="c" * 40,
            source_producer_evidence=refined_evidence,
            raw_source_producer_evidence=raw_evidence,
        )
    # An old-version assembly must not carry the raw grammar.
    downgraded = copy.deepcopy(assembly)
    downgraded["schema_version"] = 2
    with pytest.raises(ValueError, match="assembly differs"):
        validate_subject_mask_quality_partition_assembly(downgraded, n_rois=4)


# --- Recording-level members (real Zarr) ------------------------------------


def _common_arrays(n_channels: int) -> dict[str, np.ndarray]:
    return {
        "source_crop_row_ids": np.arange(4, dtype=np.int64),
        "instance_key": KEYS,
        "source_acquisition_frame_index": FRAMES,
        "frame_row_offsets": derive_subject_mask_frame_row_offsets(FRAMES, n_frames=4),
        "source_crop_xywh": np.asarray(
            [[0, 0, W, H], [1, 0, W, H], [0, 1, W, H], [1, 1, W, H]],
            dtype=np.float32,
        ),
        "available_channels": np.ones((n_channels,), dtype=bool),
    }


def _crop_arrays() -> dict[str, np.ndarray]:
    common = _common_arrays(4)
    return {
        "instance_key": common["instance_key"],
        "source_acquisition_frame_index": FRAMES,
        "source_crop_xywh": common["source_crop_xywh"],
    }


def _publish_raw(
    root: Path,
    run_id: str,
    *,
    probabilities: np.ndarray | None = None,
    labels=RAW_LABELS,
    keys: np.ndarray | None = None,
):
    _, default_probabilities = _surfaces()
    values = default_probabilities if probabilities is None else probabilities
    binary = (values >= 128).astype(np.uint8)
    metrics = derive_subject_mask_metrics(binary)
    arrays = {
        **_common_arrays(len(labels)),
        **{f"metrics/{name}": value for name, value in metrics.items()},
        "mask_probs_roi": values,
        "metrics/prob_max": (
            np.max(values, axis=(2, 3)).astype(np.float32) / np.float32(255.0)
        ),
    }
    crop = _crop_arrays()
    if keys is not None:
        arrays["instance_key"] = keys
        crop["instance_key"] = keys
    return publish_selector_ineligible_subject_mask_core_snapshot(
        arrays,
        source_crop_arrays=crop,
        source_manifest={"schema_id": "pytest.raw_source", "run_id": run_id},
        n_frames=4,
        components=SubjectMaskComponentRegistry(tuple(labels)),
        destination=root / f"{run_id}.zarr",
        run_id=run_id,
        kind="raw_probability_uint8",
        source_run_path=f"subject_mask_shard_runs/{run_id}",
        created_by="pytest",
    )


def _publish_refined(root: Path, run_id: str = "refined_001"):
    masks, _ = _surfaces()
    metrics = derive_subject_mask_metrics(masks)
    arrays = {
        **_common_arrays(4),
        **{f"metrics/{name}": value for name, value in metrics.items()},
        "masks_roi": masks,
    }
    return publish_selector_ineligible_subject_mask_core_snapshot(
        arrays,
        source_crop_arrays=_crop_arrays(),
        source_manifest={"schema_id": "pytest.refined_source", "run_id": run_id},
        n_frames=4,
        components=SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS),
        destination=root / f"{run_id}.zarr",
        run_id=run_id,
        kind="refined_dense_core",
        source_run_path=f"refined_subject_mask_shard_runs/{run_id}",
        created_by="pytest",
    )


def _open_run(publication, family: str) -> zarr.Group:
    return zarr.open_group(
        str(publication.output_path / family / publication.run_id),
        mode="r",
        use_consolidated=False,
    )


_SOURCE_PATHS = (
    "masks_roi",
    "instance_key",
    "source_crop_row_ids",
    "source_acquisition_frame_index",
    "frame_row_offsets",
    "available_channels",
)


def _refined_quality_source(refined) -> SubjectMaskQualitySourceReference:
    run = _open_run(refined, "refined_subject_masks_runs")
    return SubjectMaskQualitySourceReference(
        run_name=refined.run_id,
        manifest_digest=canonical_json_sha256(refined.manifest),
        dense_array_values_sha256=sha256_array(np.asarray(run["masks_roi"][...])),
        component_registry_digest=canonical_json_sha256(
            SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS).as_manifest()
        ),
        source_array_values_sha256={
            path: sha256_array(np.asarray(run[path][...])) for path in _SOURCE_PATHS
        },
    )


def _publish_quality(
    tmp_path: Path,
    refined,
    raw,
    *,
    run_id: str = "quality_raw_001",
    raw_arrays: dict[str, Any] | None = None,
    raw_manifest: dict[str, Any] | None = None,
    policy: Any = None,
):
    refined_run = _open_run(refined, "refined_subject_masks_runs")
    raw_run = _open_run(raw, "subject_mask_runs")
    root = tmp_path / "quality"
    return publish_selector_ineligible_subject_mask_quality_snapshot(
        {path: refined_run[path] for path in _SOURCE_PATHS},
        n_frames=4,
        components=SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS),
        source=_refined_quality_source(refined),
        source_manifest=refined.manifest,
        destination=root / f"{run_id}.zarr",
        run_id=run_id,
        shadow_root=root,
        policy=SubjectV1LrRawAgreementQualityPolicy() if policy is None else policy,
        source_compute_block_bytes=4 * H * W,
        created_by="pytest",
        raw_source_arrays=(
            {
                path: raw_run[path]
                for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS
            }
            if raw_arrays is None
            else raw_arrays
        ),
        raw_source_manifest=raw.manifest if raw_manifest is None else raw_manifest,
    )


@pytest.fixture()
def members(tmp_path: Path) -> dict[str, Any]:
    raw = _publish_raw(tmp_path, "raw_001")
    refined = _publish_refined(tmp_path)
    quality = _publish_quality(tmp_path, refined, raw)
    return {"raw": raw, "refined": refined, "quality": quality}


def test_inline_raw_bound_quality_publication(members: dict[str, Any]) -> None:
    quality = members["quality"]
    manifest = quality.manifest
    payload = manifest["payload"]

    assert manifest["schema_version"] == 4
    assert payload["logical_content"]["document"]["schema_version"] == 3
    snapshot = payload["source_raw_subject_mask_snapshot"]
    assert snapshot["run_name"] == "raw_001"
    assert snapshot["threshold"] == 0.5
    assert snapshot["probability_encoding"] == "linear_uint8_0_255"
    assert snapshot["manifest_digest"] == canonical_json_sha256(members["raw"].manifest)
    assert payload["policy"]["policy_id"] == RAW_ID
    assert validate_subject_mask_quality_run_manifest(manifest) == ()
    run = _open_run(quality, "subject_mask_quality_runs")
    flags = np.asarray(run["observation_quality_flags"][...])
    usable = np.asarray(run["proposed_observation_usable"][...])
    assert flags[CUT] & CUT_FLAG and flags[SHAVED] & SHAVED_FLAG
    assert not usable[CUT] and not usable[SHAVED] and usable[CLEAN]
    profile = raw_agreement_quality_profile_for_policy(
        SubjectV1LrRawAgreementQualityPolicy()
    )
    assert run["component_metric_values"].shape == (
        4,
        4,
        len(profile.component_metrics),
    )


def test_publication_validator_requires_the_exact_raw_manifest(
    tmp_path: Path, members: dict[str, Any]
) -> None:
    quality = members["quality"]
    run = _open_run(quality, "subject_mask_quality_runs")
    from fisheye.shared.zarr.subject_mask_quality_publication import (
        subject_mask_quality_metadata_declaration_maps,
    )

    direct, consolidated = subject_mask_quality_metadata_declaration_maps(
        quality.output_path, run_id=quality.run_id, plans=quality.plans
    )
    arrays = {entry.rule.path: run[entry.rule.path] for entry in quality.plans.entries}
    kwargs = dict(
        direct_metadata_declarations=direct,
        consolidated_metadata_declarations=consolidated,
        arrays=arrays,
        source_manifest=members["refined"].manifest,
    )
    assert (
        validate_subject_mask_quality_publication(
            quality.manifest, raw_source_manifest=members["raw"].manifest, **kwargs
        )
        == ()
    )
    assert "subject-mask quality raw-bound run requires its raw member manifest" in (
        validate_subject_mask_quality_publication(quality.manifest, **kwargs)
    )
    # Raw manifest digest mismatch: another raw member of the same rows.
    _, other_probabilities = _surfaces()
    other_probabilities[:, 1] = np.where(other_probabilities[:, 1] > 0, 199, 0)
    other = _publish_raw(
        tmp_path / "other", "raw_001", probabilities=other_probabilities
    )
    assert "subject-mask quality raw source manifest digest mismatch" in (
        validate_subject_mask_quality_publication(
            quality.manifest, raw_source_manifest=other.manifest, **kwargs
        )
    )


def _redigest(manifest: dict[str, Any]) -> dict[str, Any]:
    manifest["payload_digest"] = canonical_json_sha256(manifest["payload"])
    return manifest


def test_manifest_version_and_raw_snapshot_must_agree(
    members: dict[str, Any],
) -> None:
    manifest = members["quality"].manifest

    missing = copy.deepcopy(manifest)
    del missing["payload"]["source_raw_subject_mask_snapshot"]
    errors = validate_subject_mask_quality_run_manifest(_redigest(missing))
    assert "subject-mask quality raw-bound manifest lacks its raw source" in errors

    for version in (2, 3):
        old = copy.deepcopy(manifest)
        old["schema_version"] = version
        errors = validate_subject_mask_quality_run_manifest(old)
        assert "subject-mask quality manifest version cannot carry a raw source" in (
            errors
        )

    # Profile and policy swapped across versions: v4 with the default recipe.
    swapped = copy.deepcopy(manifest)
    default = SubjectV1LrObservationQualityPolicy()
    swapped["payload"]["policy"] = default.as_manifest()
    errors = validate_subject_mask_quality_run_manifest(_redigest(swapped))
    assert "subject-mask quality policy/profile digests differ" in errors
    assert "subject-mask quality profile differs from policy builder" in errors

    tampered = copy.deepcopy(manifest)
    tampered["payload"]["source_raw_subject_mask_snapshot"]["threshold"] = 0.4
    errors = validate_subject_mask_quality_run_manifest(_redigest(tampered))
    assert any("logical_content source_raw_snapshot_digest" in item for item in errors)


def test_inline_publication_refuses_raw_members_that_do_not_bind(
    tmp_path: Path,
) -> None:
    refined = _publish_refined(tmp_path)
    # Raw rows differ (instance_key) from the refined member.
    other_keys = _publish_raw(tmp_path / "keys", "raw_keys", keys=KEYS[[1, 0, 2, 3]])
    with pytest.raises(ValueError, match="row identity at 'instance_key'"):
        _publish_quality(tmp_path / "a", refined, other_keys)
    # Raw registry without eyes_union.
    masks, _ = _surfaces()
    no_union = _publish_raw(
        tmp_path / "lr",
        "raw_lr",
        probabilities=masks * np.uint8(255),
        labels=tuple(SUBJECT_V1_LR_COMPONENTS),
    )
    with pytest.raises(ValueError, match="lacks 'eyes_union'"):
        _publish_quality(tmp_path / "b", refined, no_union)
    # Tampered live probabilities (differ from the raw manifest's identity).
    raw = _publish_raw(tmp_path / "raw", "raw_001")
    raw_run = _open_run(raw, "subject_mask_runs")
    live = {path: raw_run[path] for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS}
    probabilities = np.asarray(live["mask_probs_roi"][...]).copy()
    probabilities[3, 1, 20, 20] = 255
    live["mask_probs_roi"] = probabilities
    with pytest.raises(ValueError, match="differ from the bound raw source identity"):
        _publish_quality(tmp_path / "c", refined, raw, raw_arrays=live)
    assert not (tmp_path / "c" / "quality" / "quality_raw_001.zarr").exists()
    # A raw manifest supplied for the default recipe is refused.
    with pytest.raises(ValueError, match="does not use the bound extra inputs"):
        _publish_quality(
            tmp_path / "d", refined, raw, policy=SubjectV1LrObservationQualityPolicy()
        )


def test_raw_source_refuses_an_roi_shape_mismatch(tmp_path: Path) -> None:
    refined = _publish_refined(tmp_path)
    raw = _publish_raw(tmp_path / "raw", "raw_001")
    reference = build_subject_mask_quality_raw_source_reference(raw.manifest)
    assert reference.roi_shape == (H, W)
    from fisheye.shared.zarr.subject_mask_quality_raw_source import (
        require_raw_source_row_identity,
    )
    from fisheye.shared.zarr.subject_mask_quality_schema import (
        SubjectMaskQualityDimensions,
    )

    dimensions = SubjectMaskQualityDimensions(
        n_frames=4,
        n_rois=4,
        n_channels=4,
        roi_height=H + 2,
        roi_width=W,
        n_component_metrics=12,
        n_observation_metrics=14,
    )
    with pytest.raises(ValueError, match="ROI shape"):
        require_raw_source_row_identity(
            reference,
            refined_source=_refined_quality_source(refined),
            dimensions=dimensions,
        )


def test_assembly_raw_join_requires_the_sealed_raw_member(
    tmp_path: Path, members: dict[str, Any]
) -> None:
    snapshot = members["quality"].manifest["payload"][
        "source_raw_subject_mask_snapshot"
    ]
    from fisheye.shared.zarr.subject_mask_quality_raw_source import (
        quality_raw_source_from_manifest,
    )

    raw_source = quality_raw_source_from_manifest(snapshot)
    contract = {
        "component_labels": list(RAW_LABELS),
        "raw_channel": "eyes_union",
        "raw_channel_index": 1,
        "raw_channel_available": True,
        "probability_encoding": "linear_uint8_0_255",
        "threshold": 0.5,
    }
    assembly = {
        "schema_version": 3,
        "payload": {
            "raw_source_contract": contract,
            "raw_source_producer_evidence_digest": "ab" * 32,
        },
    }
    errors = subject_mask_quality_assembly_raw_binding_errors(
        assembly, raw_bound=True, raw_source=raw_source
    )
    # A non-coordinate raw core has no sealed producer evidence to join.
    assert errors == [
        "subject-mask quality worker raw evidence differs from the raw member"
    ]
    contract["threshold"] = 0.4
    errors = subject_mask_quality_assembly_raw_binding_errors(
        assembly, raw_bound=True, raw_source=raw_source
    )
    assert (
        "subject-mask quality worker raw contract differs from the sealed raw member"
        in errors
    )
    assert subject_mask_quality_assembly_raw_binding_errors(
        assembly, raw_bound=False, raw_source=None
    ) == ["subject-mask quality worker assembly raw grammar differs"]


# --- Bundle v5 (stage 5) -----------------------------------------------------


def _cache(tmp_path: Path, refined):
    return publish_selector_ineligible_subject_mask_sampled_contours(
        refined_snapshot_root=refined.output_path,
        refined_run_id=refined.run_id,
        destination=tmp_path / "cache.zarr",
        cache_run_id="cache_001",
        source_compute_block_bytes=4 * H * W,
        created_by="pytest",
    )


def _archive(tmp_path: Path) -> Path:
    path = tmp_path / "analysis.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.attrs["recording_id"] = "recording_001"
    return path


def _bundle(archive: Path, *, raw, refined, quality, cache, bundle_id="bundle_005"):
    return publish_subject_mask_bundle_candidate(
        analysis_zarr=archive,
        recording_identity="recording_001",
        raw_snapshot_root=raw.output_path,
        raw_run_id=raw.run_id,
        refined_snapshot_root=refined.output_path,
        refined_run_id=refined.run_id,
        quality_snapshot_root=quality.output_path,
        quality_run_id=quality.run_id,
        cache_snapshot_root=cache.output_path if cache is not None else None,
        cache_run_id=cache.run_id if cache is not None else None,
        bundle_id=bundle_id,
    )


def test_bundle_v5_binds_the_raw_member_and_activates(
    tmp_path: Path, members: dict[str, Any]
) -> None:
    cache = _cache(tmp_path, members["refined"])
    archive = _archive(tmp_path)
    receipt = _bundle(archive, cache=cache, **members)

    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    manifest = root[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_005"].attrs["run_manifest"]
    assert manifest["schema_version"] == 5
    raw_binding = manifest["payload"]["cross_binding"]["quality_raw_source"]
    assert raw_binding["raw_run_id"] == "raw_001"
    assert raw_binding["raw_manifest_payload_digest"] == (
        members["raw"].manifest["payload_digest"]
    )
    assert raw_binding["threshold"] == 0.5
    assert receipt["selector_eligible"] is False
    admission = validate_subject_mask_bundle_admission(
        analysis_zarr=archive, bundle_id="bundle_005"
    )
    assert admission["status"] == "admitted"

    plan = command.activate_recording_bundle(
        analysis_zarr=archive, bundle_id="bundle_005", apply=False
    )
    assert plan["status"] != "refused"
    applied = command.activate_recording_bundle(
        analysis_zarr=archive, bundle_id="bundle_005", apply=True
    )
    assert applied["status"] == "activated"
    again = activate_subject_mask_bundle(analysis_zarr=archive, bundle_id="bundle_005")
    assert again["bundle_id"] == "bundle_005"


def test_bundle_refuses_a_quality_run_binding_another_raw_run_before_import(
    tmp_path: Path,
) -> None:
    raw = _publish_raw(tmp_path, "raw_001")
    refined = _publish_refined(tmp_path)
    _, other_probabilities = _surfaces()
    other_probabilities[:, 1] = np.where(other_probabilities[:, 1] > 0, 199, 0)
    other_raw = _publish_raw(
        tmp_path / "other", "raw_001", probabilities=other_probabilities
    )
    quality = _publish_quality(tmp_path, refined, other_raw)
    cache = _cache(tmp_path, refined)
    archive = _archive(tmp_path)

    with pytest.raises(ValueError, match="binds another raw run"):
        _bundle(archive, raw=raw, refined=refined, quality=quality, cache=cache)
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert "subject_mask_runs" not in root
    assert "subject_mask_quality_runs" not in root
    assert SUBJECT_MASK_BUNDLE_FAMILY not in root


def test_raw_bound_quality_needs_bundle_v5_and_v5_needs_raw_bound_quality(
    tmp_path: Path, members: dict[str, Any]
) -> None:
    archive = _archive(tmp_path)
    with pytest.raises(ValueError, match="four-member bundle v5"):
        _bundle(archive, cache=None, **members)
    from fisheye.shared.zarr import subject_mask_bundle_publication as bundle_mod

    manifests = {
        role: zarr.open_group(
            str(publication.output_path / family / publication.run_id),
            mode="r",
            use_consolidated=False,
        ).attrs["run_manifest"]
        for role, family, publication in (
            ("raw", "subject_mask_runs", members["raw"]),
            ("refined", "refined_subject_masks_runs", members["refined"]),
            ("quality", "subject_mask_quality_runs", members["quality"]),
        )
    }
    for version in (1, 2, 3, 4):
        with pytest.raises(
            ValueError,
            match=(
                "^A raw-bound quality member requires bundle v5, "
                f"not bundle v{version}"
            ),
        ):
            bundle_mod._bundle_cross_binding(  # noqa: SLF001
                raw_manifest=manifests["raw"],
                refined_manifest=manifests["refined"],
                quality_manifest=manifests["quality"],
                refined_run_id="refined_001",
                schema_version=version,
            )
    default_quality = publish_selector_ineligible_subject_mask_quality_snapshot(
        {
            path: _open_run(members["refined"], "refined_subject_masks_runs")[path]
            for path in _SOURCE_PATHS
        },
        n_frames=4,
        components=SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS),
        source=_refined_quality_source(members["refined"]),
        source_manifest=members["refined"].manifest,
        destination=tmp_path / "default_quality" / "q.zarr",
        run_id="quality_default",
        shadow_root=tmp_path / "default_quality",
        source_compute_block_bytes=4 * H * W,
        created_by="pytest",
    )
    assert default_quality.manifest["schema_version"] == 2
    with pytest.raises(
        ValueError, match="^Bundle v5 requires a raw-bound quality member"
    ):
        bundle_mod._bundle_cross_binding(  # noqa: SLF001
            raw_manifest=manifests["raw"],
            refined_manifest=manifests["refined"],
            quality_manifest=default_quality.manifest,
            refined_run_id="refined_001",
            schema_version=5,
            cache_manifest={},
        )


def test_frozen_default_manifests_still_validate_and_carry_no_raw_source() -> None:
    frozen = (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "subject_mask_quality_preservation"
    )
    for version in (2, 3):
        manifest = json.loads(
            (frozen / f"quality_run_manifest_v{version}.json").read_text(
                encoding="utf-8"
            )
        )
        assert validate_subject_mask_quality_run_manifest(manifest) == ()
        assert "source_raw_subject_mask_snapshot" not in manifest["payload"]


# --- Opt-in producer wiring through the recording publisher (stage 4) -------


def _defect_surfaces_8x8() -> tuple[np.ndarray, np.ndarray]:
    """8x8 rows for the coordinate fixture: clean, cut, shaved, clean."""

    blob_a = (slice(0, 4), slice(0, 4))  # 16 px
    blob_b = (slice(5, 8), slice(3, 8))  # 15 px, not 8-connected to A

    def plane(*regions: tuple[slice, slice]) -> np.ndarray:
        value = np.zeros((8, 8), dtype=np.uint8)
        for region in regions:
            value[region] = 1
        return value

    shaved = plane(blob_a)
    shaved[0, 0:2] = 0  # kept 14/16 = 0.875 < 0.90
    pairs = (
        (plane(blob_a), plane(blob_b)),
        (plane((slice(0, 4), slice(0, 2))), plane((slice(0, 4), slice(2, 4)))),
        (shaved, plane(blob_b)),
        (plane(blob_a), plane(blob_b)),
    )
    masks = np.zeros((4, 4, 8, 8), dtype=np.uint8)
    probabilities = np.zeros((4, 3, 8, 8), dtype=np.uint8)
    for row, (left, right) in enumerate(pairs):
        masks[row, BODY] = 1
        masks[row, LEFT] = left
        masks[row, RIGHT] = right
        masks[row, BLADDER, 4, 0] = 1
        probabilities[row, 0] = masks[row, BODY] * np.uint8(255)
        probabilities[row, 1] = plane(blob_a, blob_b) * np.uint8(255)
        probabilities[row, 2] = masks[row, BLADDER] * np.uint8(255)
    return masks, probabilities


def _rewrite_draft_surfaces(draft: Path) -> None:
    from tests.unit.fisheye import test_subject_mask_recording_bundle_publication as rec

    root = zarr.open_group(str(draft), mode="a", use_consolidated=False)
    masks, probabilities = _defect_surfaces_8x8()
    for raw_name, refined_name, rows in (
        ("raw_clip_a", "refined_clip_a", slice(0, 2)),
        ("raw_clip_b", "refined_clip_b", slice(2, 4)),
    ):
        raw = root[f"subject_mask_shard_runs/{raw_name}"]
        raw_values = probabilities[rows]
        raw_metrics = derive_subject_mask_metrics((raw_values >= 128).astype(np.uint8))
        rec._create_array(raw, "mask_probs_roi", raw_values)  # noqa: SLF001
        rec._create_array(  # noqa: SLF001
            raw,
            "metrics/prob_max",
            np.max(raw_values, axis=(2, 3)).astype(np.float32) / np.float32(255.0),
        )
        for name, value in raw_metrics.items():
            rec._create_array(raw, f"metrics/{name}", value)  # noqa: SLF001
        refined = root[f"refined_subject_masks_runs/{refined_name}"]
        rec._create_array(refined, "masks_roi", masks[rows])  # noqa: SLF001
        for name, value in derive_subject_mask_metrics(masks[rows]).items():
            rec._create_array(refined, f"metrics/{name}", value)  # noqa: SLF001


def _install_raw_bound_partitions(draft: Path) -> tuple[Path, ...]:
    root = zarr.open_group(str(draft), mode="r", use_consolidated=False)
    crop = root["crop_runs/crop_001"]
    destination_root = draft.parent / "raw_bound_quality_partitions"
    destination_root.mkdir()
    paths: list[Path] = []
    for index, (refined_name, raw_name) in enumerate(
        (("refined_clip_a", "raw_clip_a"), ("refined_clip_b", "raw_clip_b"))
    ):
        run = root[f"refined_subject_masks_runs/{refined_name}"]
        raw = root[f"subject_mask_shard_runs/{raw_name}"]

        def receipt_of(group: zarr.Group) -> dict[str, Any]:
            binding = group.attrs["subject_mask_worker_semantic_receipt_binding"]
            return json.loads(
                (draft / binding["relative_path"]).read_text(encoding="utf-8")
            )

        crop_rows = np.asarray(run["source_crop_row_ids"][:], dtype=np.int64)
        frames = np.asarray(
            crop["source_acquisition_frame_index"][crop_rows], dtype=np.int64
        )
        quality_run = _Run(
            {
                "masks_roi": run["masks_roi"],
                "available_channels": run["available_channels"],
                "instance_key": crop["instance_key"][crop_rows],
                "source_crop_row_ids": run["source_crop_row_ids"],
            },
            path=run.path,
            attrs=run.attrs,
        )
        destination = destination_root / refined_name
        compute_subject_mask_quality_partition(
            quality_run,
            source_acquisition_frame_index=frames,
            global_start_row=int(crop_rows[0]),
            global_frame_start=int(frames.min()),
            global_frame_stop=int(frames.max()) + 1,
            work_unit_id=f"pytest_collection:clip_{int(frames.min())}",
            work_unit_index=index,
            source_worker_receipt=receipt_of(run),
            producer_commit="b" * 40,
            destination=destination,
            compute_workers=1,
            source_compute_block_bytes=512,
            receipt_unit_rows=2,
            quality_recipe=RAW_ID,
            raw_run=raw,
            raw_worker_receipt=receipt_of(raw),
            raw_scientific_identity=raw.attrs["subject_mask_scientific_identity"],
        )
        paths.append(destination)
    return tuple(paths)


def test_recording_publisher_opt_in_recipe_binds_raw_through_bundle_v5(
    tmp_path: Path,
) -> None:
    from fisheye.analysis_workflows.availability import discover_stage_availability
    from fisheye.cluster.subject_masks.publish_recording_bundle import (
        publish_recording_subject_mask_bundle,
    )
    from fisheye.shared.zarr.subject_mask_bundle_coordinate_authority import (
        load_recording_subject_mask_coordinate_authority,
    )
    from fisheye.shared.zarr.subject_mask_core_publication import (
        SubjectMaskCoreValidationMode,
    )
    from tests.unit.fisheye import test_subject_mask_recording_bundle_publication as rec

    raw_runs = ("raw_clip_a", "raw_clip_b")
    refined_runs = ("refined_clip_a", "refined_clip_b")
    draft = rec._draft(  # noqa: SLF001
        tmp_path,
        raw_parent="subject_mask_shard_runs",
        raw_slices={"raw_clip_a": slice(0, 2), "raw_clip_b": slice(2, 4)},
        refined_slices={"refined_clip_a": slice(0, 2), "refined_clip_b": slice(2, 4)},
        split_eye_registry=True,
    )
    _rewrite_draft_surfaces(draft)
    rec._install_crop_v2(draft)  # noqa: SLF001
    rec._upgrade_workers_to_coordinate_science_v2(draft)  # noqa: SLF001
    contour_receipts = rec._install_worker_sampled_contours(  # noqa: SLF001
        draft, refined_runs=refined_runs
    )
    partitions = _install_raw_bound_partitions(draft)
    raw_packages, refined_packages = (
        rec._install_composable_final_layout_packages(  # noqa: SLF001
            draft, raw_runs=raw_runs, refined_runs=refined_runs
        )
    )
    analysis = tmp_path / "analysis.zarr"
    root = zarr.open_group(str(analysis), mode="w", zarr_format=3)
    root.attrs["recording_id"] = "crop_manifest_test"
    rec._install_source_camera_authorities(root, archive_path=analysis)  # noqa: SLF001
    rec._install_crop_v2(analysis)  # noqa: SLF001
    work_units = tuple(
        {
            "work_unit_id": f"pytest_collection:clip_{2 * index}",
            "work_unit_index": index,
            "source_clip_id": f"clip_{2 * index}",
            "source_clip_index": index,
            "frame_start": 2 * index,
            "frame_stop": 2 * index + 2,
            "row_start": 2 * index,
            "row_stop": 2 * index + 2,
        }
        for index in range(2)
    )
    common = dict(
        analysis_zarr=analysis,
        draft_zarr=draft,
        crop_run="crop_001",
        raw_draft_parent="subject_mask_shard_runs",
        raw_draft_run=raw_runs[0],
        raw_draft_runs=raw_runs,
        refined_draft_run=refined_runs[0],
        refined_draft_runs=refined_runs,
        expected_work_units=work_units,
        core_validation_mode=SubjectMaskCoreValidationMode.PRODUCTION_COMPOSABLE,
        raw_final_layout_unit_packages=raw_packages,
        refined_final_layout_unit_packages=refined_packages,
        require_complete_final_layout_units=True,
        sampled_contour_worker_receipts=contour_receipts,
        require_worker_sampled_contours=True,
        sampled_contour_producer_commit="a" * 40,
        quality_partition_roots=partitions,
        require_worker_quality=True,
        quality_partition_producer_commit="b" * 40,
    )
    # Raw-bound partitions are refused by the default recipe: each adopted
    # partition must declare the publication's (default) recipe.
    with pytest.raises(
        ValueError, match="^Quality partition component or quality contract differs"
    ):
        publish_recording_subject_mask_bundle(
            raw_run="raw_refused",
            refined_run="refined_refused",
            quality_run="quality_refused",
            cache_run="cache_refused",
            bundle_id="bundle_refused",
            local_output_root=tmp_path / "refused_outputs",
            quality_scratch_root=tmp_path / "refused_scratch",
            **common,
        )

    result = publish_recording_subject_mask_bundle(
        raw_run="raw_v5",
        refined_run="refined_v5",
        quality_run="quality_v5",
        cache_run="cache_v5",
        bundle_id="bundle_v5",
        local_output_root=tmp_path / "outputs",
        quality_scratch_root=tmp_path / "scratch",
        quality_recipe=RAW_ID,
        **common,
    )

    assert result["publication_execution"]["quality_source_mode"] == (
        "receipt_bound_worker_partitions"
    )
    published = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    quality = published["subject_mask_quality_runs/quality_v5"]
    manifest = quality.attrs["run_manifest"]
    assert manifest["schema_version"] == 4
    assembly = manifest["payload"]["write_receipt"]["worker_assembly"]
    assert assembly["schema_version"] == 3
    snapshot = manifest["payload"]["source_raw_subject_mask_snapshot"]
    assert snapshot["run_name"] == "raw_v5"
    assert snapshot["producer_evidence_digest"] == (
        assembly["payload"]["raw_source_producer_evidence_digest"]
    )
    assert validate_subject_mask_quality_run_manifest(manifest) == ()
    # The adopted partitions were made with the default raw-agreement policy;
    # a manifest declaring any other policy is refused by the validator.
    changed = dataclasses.replace(
        SubjectV1LrRawAgreementQualityPolicy(), shaved_eye_unusable_kept_fraction=0.8
    )
    forged = copy.deepcopy(dict(manifest))
    forged["payload"]["policy"] = changed.as_manifest()
    changed_profile = raw_agreement_quality_profile_for_policy(changed)
    forged["payload"]["logical_schema"]["profile"] = changed_profile.as_manifest()
    document = forged["payload"]["logical_content"]["document"]
    document["profile_digest"] = changed_profile.profile_digest
    document["policy_digest"] = changed_profile.policy_digest
    forged["payload"]["logical_content"]["digest"] = canonical_json_sha256(document)
    forged["payload_digest"] = canonical_json_sha256(forged["payload"])
    assert validate_subject_mask_quality_run_manifest(forged) == (
        "subject-mask quality worker assembly policy differs from the publication "
        "policy",
    )
    flags = np.asarray(quality["observation_quality_flags"][...])
    usable = np.asarray(quality["proposed_observation_usable"][...])
    assert flags[CUT] & CUT_FLAG and flags[SHAVED] & SHAVED_FLAG
    assert not usable[CUT] and not usable[SHAVED] and usable[CLEAN]
    bundle = published[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_v5"].attrs["run_manifest"]
    assert bundle["schema_version"] == 5
    assert (
        bundle["payload"]["cross_binding"]["quality_raw_source"][
            "refined_raw_core_bound"
        ]
        is True
    )

    authority = load_recording_subject_mask_coordinate_authority(
        analysis, bundle_id="bundle_v5", allow_inactive=True
    )
    assert authority.active is False
    activated = command.activate_recording_bundle(
        analysis_zarr=analysis, bundle_id="bundle_v5", apply=True
    )
    assert activated["status"] == "activated"
    after = discover_stage_availability(
        analysis, "refined_subject_masks", requested_run="bundle/bundle_v5"
    )
    assert after.available is True
    assert load_recording_subject_mask_coordinate_authority(analysis).active is True


def test_clip_package_evidence_builds_a_raw_bound_partition(tmp_path: Path) -> None:
    from fisheye.utils import finalize_subject_mask_clip_package as clip
    from tests.unit.fisheye import test_subject_mask_recording_bundle_publication as rec

    draft = rec._draft(  # noqa: SLF001
        tmp_path,
        raw_parent="subject_mask_shard_runs",
        raw_slices={"raw_clip_a": slice(0, 2), "raw_clip_b": slice(2, 4)},
        refined_slices={"refined_clip_a": slice(0, 2), "refined_clip_b": slice(2, 4)},
        split_eye_registry=True,
    )
    _rewrite_draft_surfaces(draft)
    rec._install_crop_v2(draft)  # noqa: SLF001
    rec._upgrade_workers_to_coordinate_science_v2(draft)  # noqa: SLF001
    rec._install_worker_sampled_contours(  # noqa: SLF001
        draft, refined_runs=("refined_clip_a", "refined_clip_b")
    )
    root = zarr.open_group(str(draft), mode="r", use_consolidated=False)
    common = dict(
        root=root,
        staged_zarr=draft,
        raw_run=root["subject_mask_shard_runs/raw_clip_a"],
        refined_run=root["refined_subject_masks_runs/refined_clip_a"],
        crop_run=root["crop_runs/crop_001"],
        producer_commit="c" * 40,
        work_unit_id="unit_0",
        work_unit_index=0,
        source_clip_id="clip_0",
        source_clip_index=0,
        global_frame_start=0,
        global_frame_stop=1,
        quality_compute_workers=1,
    )
    clip._build_publication_evidence(  # noqa: SLF001
        destination=tmp_path / "evidence_raw", quality_recipe=RAW_ID, **common
    )
    clip._build_publication_evidence(  # noqa: SLF001
        destination=tmp_path / "evidence_default", **common
    )
    raw_bound = json.loads(
        (tmp_path / "evidence_raw/quality_partition/receipt.json").read_text()
    )
    default = json.loads(
        (tmp_path / "evidence_default/quality_partition/receipt.json").read_text()
    )
    assert raw_bound["schema_version"] == 3
    assert raw_bound["payload"]["source_raw_worker"]["run_path"] == (
        "subject_mask_shard_runs/raw_clip_a"
    )
    assert default["schema_version"] == 2
    arrays = load_subject_mask_quality_partition_arrays(
        tmp_path / "evidence_raw/quality_partition"
    )
    assert np.asarray(arrays["observation_quality_flags"])[CUT] & CUT_FLAG


def test_clip_package_recipe_option_is_opt_in_and_refused_without_evidence(
    tmp_path: Path,
) -> None:
    from fisheye.cluster.subject_masks import (
        publish_receipt_composed_bundle as composed,
    )
    from fisheye.cluster.subject_masks import publish_recording_bundle as recording
    from fisheye.utils import finalize_subject_mask_clip_package as clip

    assert (
        clip.build_arg_parser()
        .parse_args(
            [
                "--source-zarr",
                "x",
                "--subject-shard-run",
                "r",
                "--target-crop-run",
                "c",
                "--refined-run",
                "f",
                "--package-path",
                "p",
            ]
        )
        .quality_recipe
        is None
    )
    with pytest.raises(ValueError, match="receipt-composed publication evidence"):
        clip.finalize_subject_mask_clip_package(
            source_zarr=tmp_path / "missing.zarr",
            subject_shard_run="r",
            target_crop_run="c",
            refined_run="f",
            package_path=tmp_path / "p.tar.gz",
            quality_recipe=RAW_ID,
        )
    with pytest.raises(ValueError, match="Unknown subject-mask quality recipe"):
        clip.finalize_subject_mask_clip_package(
            source_zarr=tmp_path / "missing.zarr",
            subject_shard_run="r",
            target_crop_run="c",
            refined_run="f",
            package_path=tmp_path / "p.tar.gz",
            quality_recipe="not_a_recipe",
        )
    assert not (tmp_path / "missing.zarr").exists()
    for parser in (recording._build_parser(), composed._parser()):  # noqa: SLF001
        action = next(
            item
            for item in parser._actions
            if item.dest == "quality_recipe"  # noqa: SLF001
        )
        assert action.default is None
        assert tuple(action.choices) == subject_mask_quality_recipe_names()
    with pytest.raises(ValueError, match="requires --cache-run"):
        recording.publish_recording_subject_mask_bundle(
            analysis_zarr=tmp_path / "a.zarr",
            draft_zarr=tmp_path / "d.zarr",
            crop_run="c",
            raw_draft_run="r",
            refined_draft_run="f",
            raw_run="raw",
            refined_run="refined",
            quality_run="quality",
            bundle_id="bundle",
            local_output_root=tmp_path / "out",
            quality_scratch_root=tmp_path / "scratch",
            quality_recipe=RAW_ID,
        )
    assert not (tmp_path / "out").exists()


# --- Cluster planners (stage 4) ---------------------------------------------


def _clipped_plan_with_recipe(tmp_path: Path, monkeypatch, recipe, **kwargs):
    import functools

    from fisheye.cluster import clipped_inference as clipped_workflow
    from tests.unit.fisheye.test_clipped_inference import _build_fixture_plan

    original = clipped_workflow.build_plan
    clipped_workflow.build_plan = functools.partial(
        original, subject_mask_quality_recipe=recipe
    )
    try:
        return _build_fixture_plan(tmp_path, monkeypatch, work_unit_count=2, **kwargs)
    finally:
        clipped_workflow.build_plan = original


def _commands(node: Any, module: str) -> list[list[str]]:
    found: list[list[str]] = []

    def collect(value: Any) -> None:
        if isinstance(value, list):
            if (
                value
                and all(isinstance(item, str) for item in value)
                and (module in value)
            ):
                found.append(value)
                return
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)

    collect(json.loads(json.dumps(node, default=str)))
    return found


def _recipe_args(command: list[str]) -> list[str]:
    return [
        command[index + 1]
        for index, value in enumerate(command)
        if value == "--quality-recipe"
    ]


@pytest.mark.parametrize("scope", ["full", "downstream"])
def test_clipped_planner_renders_the_recipe_only_when_selected(
    tmp_path: Path, monkeypatch, scope: str
) -> None:
    from tests.unit.fisheye.test_eye_assignment_method_planners import (
        CLIPPED_DOWNSTREAM_GOLDEN,
        CLIPPED_FULL_GOLDEN,
        _normalized,
    )

    plan = _clipped_plan_with_recipe(
        tmp_path / "raw", monkeypatch, RAW_ID, workflow_scope=scope
    )
    assert plan.to_json()["subject_mask_quality_recipe"] == RAW_ID
    workflow = plan.lsf_workflow.to_json()
    packages = _commands(workflow, "fisheye.utils.finalize_subject_mask_clip_package")
    publishers = _commands(
        workflow, "fisheye.cluster.subject_masks.publish_receipt_composed_bundle"
    )
    assert packages and publishers
    for command in (*packages, *publishers):
        assert _recipe_args(command) == [RAW_ID]

    # Naming the default recipe explicitly renders nothing: same plan bytes.
    # The downstream golden is pinned without the default package cleanup job
    # (see planner_fingerprints in test_eye_assignment_method_planners).
    explicit_default = _clipped_plan_with_recipe(
        tmp_path / "default",
        monkeypatch,
        "subject_v1_lr_observation_local",
        workflow_scope=scope,
        **({} if scope == "full" else {"cleanup_nrs_after_success": False}),
    )
    assert "subject_mask_quality_recipe" not in explicit_default.to_json()
    assert _normalized(explicit_default.to_json(), tmp_path / "default") == (
        CLIPPED_FULL_GOLDEN if scope == "full" else CLIPPED_DOWNSTREAM_GOLDEN
    )


def test_clipped_planner_refuses_unknown_or_inapplicable_recipe(
    tmp_path: Path, monkeypatch
) -> None:
    with pytest.raises(ValueError, match="Unknown subject-mask quality recipe"):
        _clipped_plan_with_recipe(tmp_path / "a", monkeypatch, "nope")
    with pytest.raises(ValueError, match="applies only to workflow scopes"):
        _clipped_plan_with_recipe(
            tmp_path / "b", monkeypatch, RAW_ID, workflow_scope="keypoints"
        )


def test_whole_recording_planner_renders_the_recipe_only_when_selected(
    tmp_path: Path, monkeypatch
) -> None:
    from tests.unit.fisheye.test_eye_assignment_method_planners import (
        _whole_recording_plan,
    )

    plan = _whole_recording_plan(
        tmp_path / "raw", monkeypatch, mask_quality_recipe=RAW_ID
    )
    publishers = _commands(
        plan.to_json(), "fisheye.cluster.subject_masks.publish_recording_bundle"
    )
    assert publishers
    for command in publishers:
        assert _recipe_args(command) == [RAW_ID]
    default = _whole_recording_plan(
        tmp_path / "default",
        monkeypatch,
        mask_quality_recipe="subject_v1_lr_observation_local",
    )
    for command in _commands(
        default.to_json(), "fisheye.cluster.subject_masks.publish_recording_bundle"
    ):
        assert _recipe_args(command) == []
