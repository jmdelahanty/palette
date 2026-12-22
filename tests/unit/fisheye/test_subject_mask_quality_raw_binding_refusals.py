"""Raw-member binding refusals of the raw-agreement quality recipe.

Follow-up coverage for the raw-bound grammar (quality manifest v4, partition
receipt and assembly v3, bundle v5): the raw channel is the recipe's, crop
boxes are part of the quality layer's row identity, adopted partitions must
carry the publication's policy, the bundle manifest validator enforces the v5
field, naming the default recipe is a no-op, and every refusal branch of the
raw join asserts its own message.  Real Zarr stores under ``tmp_path`` only;
fixtures come from ``test_subject_mask_quality_raw_binding``.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
import tarfile
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.shared.zarr import subject_mask_bundle_publication as bundle_mod
from fisheye.shared.zarr import subject_mask_quality_publication as publication_mod
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR,
    SUBJECT_MASK_BUNDLE_FAMILY,
    SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR,
    activate_subject_mask_bundle,
    validate_subject_mask_bundle_admission,
    validate_subject_mask_bundle_candidate,
    validate_subject_mask_bundle_manifest,
)
from fisheye.shared.zarr.subject_mask_core_publication import (
    publish_selector_ineligible_subject_mask_core_snapshot,
)
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    build_subject_mask_quality_run_manifest,
    validate_subject_mask_quality_publication,
    validate_subject_mask_quality_run_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_partition import (
    build_subject_mask_quality_partition_assembly,
    load_subject_mask_quality_partition_arrays,
    validate_subject_mask_quality_partition,
    validate_subject_mask_quality_partition_assembly,
)
from fisheye.shared.zarr.subject_mask_quality_producer import SUBJECT_V1_LR_COMPONENTS
from fisheye.shared.zarr.subject_mask_quality_publication import (
    publish_selector_ineligible_subject_mask_quality_snapshot,
    subject_mask_quality_metadata_declaration_maps,
)
from fisheye.shared.zarr.subject_mask_quality_raw_agreement import (
    SubjectV1LrRawAgreementQualityPolicy,
    raw_agreement_quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_raw_source import (
    SUBJECT_MASK_QUALITY_RAW_ROW_IDENTITY_PATHS,
    SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS,
    build_subject_mask_quality_raw_source_reference,
    quality_raw_source_from_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE,
    selected_subject_mask_quality_recipe_name,
    subject_mask_quality_recipe_raw_channel,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as t

RAW_ID = t.RAW_ID
RAW_RECIPE = SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE
DEFAULT_ID = "subject_v1_lr_observation_local"
H, W = t.H, t.W


def _reseal_receipt(root: Path, mutate) -> None:
    path = root / "receipt.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    mutate(receipt["payload"])
    receipt["payload_digest"] = canonical_json_sha256(receipt["payload"])
    path.write_text(json.dumps(receipt), encoding="utf-8")


def _reseal_assembly(assembly: dict[str, Any], mutate) -> dict[str, Any]:
    changed = copy.deepcopy(assembly)
    mutate(changed["payload"])
    payload = changed["payload"]
    payload["workers_digest"] = canonical_json_sha256(payload["workers"])
    changed["payload_digest"] = canonical_json_sha256(payload)
    return changed


def _reseal_quality_snapshot(manifest: dict[str, Any], mutate) -> dict[str, Any]:
    changed = copy.deepcopy(manifest)
    snapshot = changed["payload"]["source_raw_subject_mask_snapshot"]
    mutate(snapshot)
    document = changed["payload"]["logical_content"]["document"]
    document["source_raw_snapshot_digest"] = canonical_json_sha256(snapshot)
    changed["payload"]["logical_content"]["digest"] = canonical_json_sha256(document)
    changed["payload_digest"] = canonical_json_sha256(changed["payload"])
    return changed


def _raw_bound_assembly(tmp_path: Path, fixture: dict[str, Any]) -> dict[str, Any]:
    receipt = t._partition(fixture, tmp_path / "partition")  # noqa: SLF001
    return build_subject_mask_quality_partition_assembly(
        [receipt],
        n_rois=4,
        producer_commit="c" * 40,
        source_producer_evidence=t._evidence([fixture], raw=False),  # noqa: SLF001
        raw_source_producer_evidence=t._evidence([fixture], raw=True),  # noqa: SLF001
    )


def _publish_adopting(
    tmp_path: Path,
    *,
    refined,
    raw,
    assembly: dict[str, Any],
    arrays: dict[str, Any],
    policy: Any,
):
    run = t._open_run(refined, "refined_subject_masks_runs")  # noqa: SLF001
    raw_run = t._open_run(raw, "subject_mask_runs")  # noqa: SLF001
    return publish_selector_ineligible_subject_mask_quality_snapshot(
        {path: run[path] for path in t._SOURCE_PATHS},  # noqa: SLF001
        n_frames=4,
        components=SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS),
        source=t._refined_quality_source(refined),  # noqa: SLF001
        source_manifest=refined.manifest,
        destination=tmp_path / "q" / "q.zarr",
        run_id="q",
        shadow_root=tmp_path / "q",
        policy=policy,
        source_compute_block_bytes=4 * H * W,
        created_by="pytest",
        precomputed_arrays=arrays,
        worker_assembly=assembly,
        raw_source_arrays={
            path: raw_run[path] for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS
        },
        raw_source_manifest=raw.manifest,
    )


def _publish_raw_with_crop_boxes(root: Path, run_id: str, boxes: np.ndarray):
    _, probabilities = t._surfaces()  # noqa: SLF001
    binary = (probabilities >= 128).astype(np.uint8)
    arrays = {
        **t._common_arrays(len(t.RAW_LABELS)),  # noqa: SLF001
        **{
            f"metrics/{name}": value
            for name, value in t.derive_subject_mask_metrics(binary).items()
        },
        "mask_probs_roi": probabilities,
        "metrics/prob_max": (
            np.max(probabilities, axis=(2, 3)).astype(np.float32) / np.float32(255.0)
        ),
        "source_crop_xywh": boxes,
    }
    crop = {**t._crop_arrays(), "source_crop_xywh": boxes}  # noqa: SLF001
    return publish_selector_ineligible_subject_mask_core_snapshot(
        arrays,
        source_crop_arrays=crop,
        source_manifest={"schema_id": "pytest.raw_source", "run_id": run_id},
        n_frames=4,
        components=SubjectMaskComponentRegistry(tuple(t.RAW_LABELS)),
        destination=root / f"{run_id}.zarr",
        run_id=run_id,
        kind="raw_probability_uint8",
        source_run_path=f"subject_mask_shard_runs/{run_id}",
        created_by="pytest",
    )


@pytest.fixture()
def members(tmp_path: Path) -> dict[str, Any]:
    raw = t._publish_raw(tmp_path, "raw_001")  # noqa: SLF001
    refined = t._publish_refined(tmp_path)  # noqa: SLF001
    quality = t._publish_quality(tmp_path, refined, raw)  # noqa: SLF001
    return {"raw": raw, "refined": refined, "quality": quality}


def _publication_kwargs(quality, refined) -> dict[str, Any]:
    run = t._open_run(quality, "subject_mask_quality_runs")  # noqa: SLF001
    direct, consolidated = subject_mask_quality_metadata_declaration_maps(
        quality.output_path, run_id=quality.run_id, plans=quality.plans
    )
    return dict(
        direct_metadata_declarations=direct,
        consolidated_metadata_declarations=consolidated,
        arrays={
            entry.rule.path: run[entry.rule.path] for entry in quality.plans.entries
        },
        source_manifest=refined.manifest,
    )


# --- Fix 1: the raw channel is the recipe's ---------------------------------


def test_recipe_declares_the_eyes_union_channel() -> None:
    assert (
        subject_mask_quality_recipe_raw_channel(
            SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE
        )
        == "eyes_union"
    )


def test_raw_source_naming_another_channel_is_refused_everywhere(
    tmp_path: Path, members: dict[str, Any]
) -> None:
    raw, refined, quality = members["raw"], members["refined"], members["quality"]
    with pytest.raises(ValueError, match="'subject_body' is not the channel"):
        build_subject_mask_quality_raw_source_reference(
            raw.manifest, raw_channel="subject_body"
        )

    def other_channel(snapshot: dict[str, Any]) -> None:
        snapshot["raw_channel"] = "subject_body"
        snapshot["raw_channel_index"] = 0

    forged = _reseal_quality_snapshot(quality.manifest, other_channel)
    with pytest.raises(ValueError, match="'subject_body' is not the channel"):
        quality_raw_source_from_manifest(
            forged["payload"]["source_raw_subject_mask_snapshot"]
        )
    errors = validate_subject_mask_quality_run_manifest(forged)
    assert any(
        "raw source is invalid" in error
        and "'subject_body' is not the channel" in error
        for error in errors
    ), errors
    errors = validate_subject_mask_quality_publication(
        forged,
        raw_source_manifest=raw.manifest,
        **_publication_kwargs(quality, refined),
    )
    assert "subject-mask quality raw source could not be reconstructed" in errors
    with pytest.raises(ValueError, match="'subject_body' is not the channel"):
        bundle_mod._quality_raw_cross_binding(  # noqa: SLF001
            raw_manifest=raw.manifest,
            refined_manifest=refined.manifest,
            quality_manifest=forged,
        )

    # Partition receipt and assembly: a raw-worker binding of another channel.
    fixture = t._worker_fixture()  # noqa: SLF001
    receipt = t._partition(fixture, tmp_path / "partition")  # noqa: SLF001

    def channel_in_binding(payload: dict[str, Any]) -> None:
        payload["source_raw_worker"]["raw_channel"] = "subject_body"
        payload["source_raw_worker"]["raw_channel_index"] = 0

    _reseal_receipt(tmp_path / "partition", channel_in_binding)
    with pytest.raises(ValueError, match="raw-worker binding differs"):
        validate_subject_mask_quality_partition(
            tmp_path / "partition", verify_values=False, quality_recipe=RAW_RECIPE
        )
    forged_receipt = copy.deepcopy(receipt)
    channel_in_binding(forged_receipt["payload"])
    forged_receipt["payload_digest"] = canonical_json_sha256(forged_receipt["payload"])
    with pytest.raises(ValueError, match="raw-worker binding differs"):
        build_subject_mask_quality_partition_assembly(
            [forged_receipt],
            n_rois=4,
            producer_commit="c" * 40,
            source_producer_evidence=t._evidence([fixture], raw=False),  # noqa: SLF001
            raw_source_producer_evidence=t._evidence(  # noqa: SLF001
                [fixture], raw=True
            ),
        )
    assembly = _raw_bound_assembly(tmp_path / "ok", fixture)

    def channel_in_assembly(payload: dict[str, Any]) -> None:
        payload["raw_source_contract"]["raw_channel"] = "subject_body"
        payload["raw_source_contract"]["raw_channel_index"] = 0
        for worker in payload["workers"]:
            worker["source_raw_worker"]["raw_channel"] = "subject_body"
            worker["source_raw_worker"]["raw_channel_index"] = 0

    with pytest.raises(ValueError, match="raw-worker binding differs"):
        validate_subject_mask_quality_partition_assembly(
            _reseal_assembly(assembly, channel_in_assembly),
            n_rois=4,
            quality_recipe=RAW_RECIPE,
        )


# --- Fix 4: crop boxes are part of the quality layer's row identity ---------


def test_quality_layer_binds_the_raw_crop_boxes(
    tmp_path: Path, members: dict[str, Any]
) -> None:
    assert "source_crop_xywh" in SUBJECT_MASK_QUALITY_RAW_ROW_IDENTITY_PATHS
    snapshot = members["quality"].manifest["payload"][
        "source_raw_subject_mask_snapshot"
    ]
    assert "source_crop_xywh" in snapshot["row_identity_paths"]
    assert "source_crop_xywh" in snapshot["source_array_identities"]

    boxes = np.asarray(
        [[0, 0, W, H], [2, 0, W, H], [0, 1, W, H], [1, 1, W, H]], dtype=np.float32
    )
    shifted = _publish_raw_with_crop_boxes(tmp_path / "shifted", "raw_shift", boxes)
    with pytest.raises(ValueError, match="row identity at 'source_crop_xywh'"):
        t._publish_quality(  # noqa: SLF001
            tmp_path / "refused", members["refined"], shifted
        )
    assert not (tmp_path / "refused" / "quality").exists()

    # The bundle's quality cross-binding compares the same crop boxes.
    refined_manifest = copy.deepcopy(members["refined"].manifest)
    arrays = refined_manifest["payload"]["logical_content"]["document"]["arrays"]
    arrays["source_crop_xywh"]["sha256"] = "00" * 32
    with pytest.raises(ValueError, match="crop boxes differ from the refined"):
        bundle_mod._quality_raw_cross_binding(  # noqa: SLF001
            raw_manifest=members["raw"].manifest,
            refined_manifest=refined_manifest,
            quality_manifest=members["quality"].manifest,
        )


def test_partition_refuses_raw_and_refined_crop_boxes_that_differ(
    tmp_path: Path,
) -> None:
    fixture = t._worker_fixture()  # noqa: SLF001
    boxes = t._common_arrays(4)["source_crop_xywh"]  # noqa: SLF001
    fixture["refined"]["source_crop_xywh"] = boxes
    fixture["raw"]["source_crop_xywh"] = boxes + np.float32(1)
    with pytest.raises(ValueError, match="worker crop boxes differ"):
        t._partition(fixture, tmp_path / "partition")  # noqa: SLF001
    fixture["raw"]["source_crop_xywh"] = boxes.copy()
    t._partition(fixture, tmp_path / "equal")  # noqa: SLF001


# --- Fix 5: adopted partitions carry the publication's policy ---------------


def test_raw_bound_adoption_requires_the_partitions_policy(
    tmp_path: Path, members: dict[str, Any]
) -> None:
    fixture = t._worker_fixture()  # noqa: SLF001
    assembly = _raw_bound_assembly(tmp_path, fixture)
    arrays = dict(load_subject_mask_quality_partition_arrays(tmp_path / "partition"))
    default = SubjectV1LrRawAgreementQualityPolicy()
    changed = dataclasses.replace(default, shaved_eye_unusable_kept_fraction=0.8)
    message = (
        "subject-mask quality worker assembly policy differs from the "
        "publication policy"
    )
    with pytest.raises(ValueError, match="do not bind the raw member") as refused:
        _publish_adopting(
            tmp_path / "changed",
            refined=members["refined"],
            raw=members["raw"],
            assembly=assembly,
            arrays=arrays,
            policy=changed,
        )
    assert message in str(refused.value)
    # The default policy is the partitions' policy; the remaining refusal is
    # only the (non-coordinate) raw member's missing producer evidence.
    with pytest.raises(ValueError, match="do not bind the raw member") as other:
        _publish_adopting(
            tmp_path / "default",
            refined=members["refined"],
            raw=members["raw"],
            assembly=assembly,
            arrays=arrays,
            policy=default,
        )
    assert message not in str(other.value)
    assert "raw evidence differs from the raw member" in str(other.value)


def test_raw_bound_adoption_refuses_raw_channel_availability_mismatch(
    tmp_path: Path, members: dict[str, Any]
) -> None:
    fixture = t._worker_fixture()  # noqa: SLF001
    fixture["raw"]["available_channels"] = np.asarray([True, False, True])
    assembly = _raw_bound_assembly(tmp_path, fixture)
    assert assembly["payload"]["raw_source_contract"]["raw_channel_available"] is False
    arrays = dict(load_subject_mask_quality_partition_arrays(tmp_path / "partition"))
    with pytest.raises(
        ValueError,
        match="quality worker raw channel availability differs from the raw member",
    ):
        _publish_adopting(
            tmp_path / "q",
            refined=members["refined"],
            raw=members["raw"],
            assembly=assembly,
            arrays=arrays,
            policy=SubjectV1LrRawAgreementQualityPolicy(),
        )


# --- Fix 3: the bundle manifest validator enforces the v5 field -------------


def _v5_bundle(
    tmp_path: Path, members: dict[str, Any]
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    cache = t._cache(tmp_path, members["refined"])  # noqa: SLF001
    archive = t._archive(tmp_path)  # noqa: SLF001
    receipt = t._bundle(archive, cache=cache, **members)  # noqa: SLF001
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    manifest = root[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_005"].attrs["run_manifest"]
    return archive, copy.deepcopy(dict(manifest)), dict(receipt)


def test_bundle_manifest_validator_requires_raw_source_exactly_for_v5(
    tmp_path: Path, members: dict[str, Any]
) -> None:
    _archive, manifest, _receipt = _v5_bundle(tmp_path, members)
    assert validate_subject_mask_bundle_manifest(manifest) == ()

    omitted = copy.deepcopy(manifest)
    del omitted["payload"]["cross_binding"]["quality_raw_source"]
    omitted["payload_digest"] = canonical_json_sha256(omitted["payload"])
    assert validate_subject_mask_bundle_manifest(omitted) == (
        "subject-mask bundle v5 cross_binding lacks quality_raw_source",
    )
    carried = copy.deepcopy(manifest)
    carried["schema_version"] = 4
    assert validate_subject_mask_bundle_manifest(carried) == (
        "subject-mask bundle version before v5 cannot carry quality_raw_source",
    )


# --- Bundle v5 activation recovery -----------------------------------------


def _bundle_paths(manifest: dict[str, Any]) -> tuple[str, ...]:
    return (
        f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_005",
        *(member["run_path"] for member in manifest["payload"]["members"].values()),
    )


def test_bundle_v5_activation_failure_restores_flags_and_root_attrs(
    tmp_path: Path, members: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, manifest, _receipt = _v5_bundle(tmp_path, members)
    assert len(manifest["payload"]["members"]) == 4
    original = bundle_mod._validate_live_bundle  # noqa: SLF001
    calls = 0

    def fail_second_validation(archive_path: Path, *, bundle_id: str):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected v5 activation failure")
        return original(archive_path, bundle_id=bundle_id)

    monkeypatch.setattr(bundle_mod, "_validate_live_bundle", fail_second_validation)
    with pytest.raises(RuntimeError, match="injected v5 activation failure"):
        activate_subject_mask_bundle(analysis_zarr=archive, bundle_id="bundle_005")
    monkeypatch.setattr(bundle_mod, "_validate_live_bundle", original)

    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR not in root.attrs
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR not in root.attrs
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR not in root.attrs
    for path in _bundle_paths(manifest):
        assert root[path].attrs.get(SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR) in (
            None,
            False,
        )
    admission = validate_subject_mask_bundle_admission(
        analysis_zarr=archive, bundle_id="bundle_005"
    )
    assert admission["status"] == "admitted"


def test_bundle_v5_activation_recovers_a_stale_precommit_lease(
    tmp_path: Path, members: dict[str, Any]
) -> None:
    archive, manifest, receipt = _v5_bundle(tmp_path, members)
    root = zarr.open_group(str(archive), mode="a", use_consolidated=False)
    for path in _bundle_paths(manifest):
        root[path].attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] = True
    root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR] = {
        "owner_uuid": "dead-worker",
        "bundle_id": "bundle_005",
        "bundle_manifest_digest": receipt["bundle_manifest_digest"],
        "next_generation": 1,
        "policy": bundle_mod.SUBJECT_MASK_BUNDLE_ACTIVATION_POLICY,
    }

    authority = activate_subject_mask_bundle(
        analysis_zarr=archive, bundle_id="bundle_005"
    )

    reopened = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert authority["bundle_id"] == "bundle_005"
    assert authority["generation"] == 1
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR not in reopened.attrs
    assert reopened.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR] == authority
    for path in _bundle_paths(manifest):
        assert reopened[path].attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] is True


# --- Fix 2: naming the default recipe is a no-op ----------------------------


def test_naming_the_default_recipe_normalises_to_not_given() -> None:
    assert selected_subject_mask_quality_recipe_name(None) is None
    assert selected_subject_mask_quality_recipe_name(DEFAULT_ID) is None
    assert selected_subject_mask_quality_recipe_name(f" {DEFAULT_ID} ") is None
    assert selected_subject_mask_quality_recipe_name(RAW_ID) == RAW_ID
    with pytest.raises(ValueError, match="Unknown subject-mask quality recipe"):
        selected_subject_mask_quality_recipe_name("not_a_recipe")


def _finalize_clip(tmp_path: Path, monkeypatch, label: str, **extra):
    from fisheye.utils import finalize_subject_mask_clip_package as clip

    source_zarr = tmp_path / f"{label}.zarr"
    root = zarr.open_group(str(source_zarr), mode="w")
    root.require_group("crop_runs").create_group("crop_collection")
    root.require_group("subject_mask_shard_runs").create_group("subject_clip")

    def fake_finalize(root, **kwargs):  # noqa: ANN001, ANN003
        refined = root.require_group("refined_subject_masks_runs").create_group(
            kwargs["refined_run"]
        )
        refined.attrs["mask_labels"] = ["subject_body"]
        refined.create_array(
            "masks_roi", data=np.zeros((1, 1, 2, 2), dtype=np.uint8), overwrite=True
        )
        return {"status": "ok"}

    monkeypatch.setattr(clip, "finalize_subject_mask_run", fake_finalize)
    monkeypatch.setenv("LSB_JOBID", "1")
    monkeypatch.setenv("LSB_JOBINDEX", "1")
    package_path = tmp_path / "packages" / "clip.tar.gz"
    result = clip.finalize_subject_mask_clip_package(
        source_zarr=source_zarr,
        subject_shard_run="subject_clip",
        target_crop_run="crop_collection",
        refined_run="refined_clip",
        package_path=package_path,
        staging_root=tmp_path / "scratch",
        components=("subject_body",),
        **extra,
    )
    with tarfile.open(package_path, "r:gz") as tar:
        member = tar.extractfile("package.json")
        assert member is not None
        package = json.loads(member.read().decode("utf-8"))
    return result, package


def test_clip_package_with_the_default_recipe_named_equals_omitting_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    omitted, omitted_package = _finalize_clip(tmp_path / "a", monkeypatch, "source")
    named, named_package = _finalize_clip(
        tmp_path / "b", monkeypatch, "source", quality_recipe=DEFAULT_ID
    )
    assert "quality_recipe" not in named and "quality_recipe" not in named_package
    # Wall-clock fields (creation time, durations, archive size/hash) differ
    # between any two runs; everything else must be identical.
    volatile = {"duration_seconds", "runtime_telemetry", "size_bytes", "sha256"}

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: scrub(item)
                for key, item in value.items()
                if key not in volatile and key != "created_at_utc"
            }
        if isinstance(value, list):
            return [scrub(item) for item in value]
        return value

    def normalised(value: dict[str, Any], base: Path) -> str:
        return json.dumps(scrub(value), sort_keys=True, default=str).replace(
            str(base), "<B>"
        )

    assert normalised(named, tmp_path / "b") == normalised(omitted, tmp_path / "a")
    assert normalised(named_package, tmp_path / "b") == normalised(
        omitted_package, tmp_path / "a"
    )


# --- Untested refusal branches of the raw join ------------------------------


def test_assembly_refuses_a_raw_worker_not_in_the_raw_evidence(
    tmp_path: Path,
) -> None:
    fixture = t._worker_fixture()  # noqa: SLF001
    receipt = t._partition(fixture, tmp_path / "partition")  # noqa: SLF001
    evidence = t._evidence([fixture], raw=True)  # noqa: SLF001
    evidence["workers"][0]["run_path"] = "subject_mask_shard_runs/raw_worker_999"
    with pytest.raises(
        ValueError, match="^Quality partition binds another raw worker assembly"
    ):
        build_subject_mask_quality_partition_assembly(
            [receipt],
            n_rois=4,
            producer_commit="c" * 40,
            source_producer_evidence=t._evidence([fixture], raw=False),  # noqa: SLF001
            raw_source_producer_evidence=evidence,
        )


def test_assembly_refuses_partitions_with_different_raw_contracts(
    tmp_path: Path,
) -> None:
    first = t._worker_fixture(  # noqa: SLF001
        rows=slice(0, 2), raw_name="raw_a", refined_name="ref_a"
    )
    second = t._worker_fixture(  # noqa: SLF001
        rows=slice(2, 4),
        raw_name="raw_b",
        refined_name="ref_b",
        raw_threshold_attr=0.6,
        science_threshold=0.6,
    )
    receipts = [
        t._partition(first, tmp_path / "p0"),  # noqa: SLF001
        t._partition(second, tmp_path / "p1"),  # noqa: SLF001
    ]
    with pytest.raises(
        ValueError, match="^Quality partitions bind different raw contracts"
    ):
        build_subject_mask_quality_partition_assembly(
            receipts,
            n_rois=4,
            producer_commit="c" * 40,
            source_producer_evidence=t._evidence(  # noqa: SLF001
                [first, second], raw=False
            ),
            raw_source_producer_evidence=t._evidence(  # noqa: SLF001
                [first, second], raw=True
            ),
        )


def test_assembly_validator_refuses_raw_coverage_and_incomplete_contract(
    tmp_path: Path,
) -> None:
    assembly = _raw_bound_assembly(tmp_path, t._worker_fixture())  # noqa: SLF001
    validate_subject_mask_quality_partition_assembly(
        assembly,
        n_rois=4,
        quality_recipe=RAW_RECIPE,
    )

    def unverified(payload: dict[str, Any]) -> None:
        payload["workers"][0]["source_raw_verification"] = {
            "mode": "required_qc_read_compared_to_raw_worker_unit_receipt_v1",
            "status": "skipped",
        }

    with pytest.raises(
        ValueError, match="^Quality partition assembly raw coverage differs"
    ):
        validate_subject_mask_quality_partition_assembly(
            _reseal_assembly(assembly, unverified), n_rois=4, quality_recipe=RAW_RECIPE
        )

    def incomplete(payload: dict[str, Any]) -> None:
        del payload["raw_source_contract"]["threshold"]

    with pytest.raises(
        ValueError, match="^Quality partition assembly raw contract is incomplete"
    ):
        validate_subject_mask_quality_partition_assembly(
            _reseal_assembly(assembly, incomplete), n_rois=4, quality_recipe=RAW_RECIPE
        )


def test_v3_partition_or_assembly_with_the_default_profile_is_refused(
    tmp_path: Path,
) -> None:
    fixture = t._worker_fixture()  # noqa: SLF001
    default_receipt = t._partition(  # noqa: SLF001
        fixture, tmp_path / "default", recipe=None
    )
    assembly = _raw_bound_assembly(tmp_path, fixture)

    def default_profile(payload: dict[str, Any]) -> None:
        payload["quality_profile"] = default_receipt["payload"]["quality_profile"]
        payload["quality_policy"] = default_receipt["payload"]["quality_policy"]

    _reseal_receipt(tmp_path / "partition", default_profile)
    with pytest.raises(
        ValueError, match="^Quality partition component or quality contract differs"
    ):
        validate_subject_mask_quality_partition(tmp_path / "partition")
    with pytest.raises(ValueError, match="^Quality partition assembly is incomplete"):
        validate_subject_mask_quality_partition_assembly(
            _reseal_assembly(assembly, default_profile), n_rois=4
        )


def test_partition_refuses_a_raw_worker_binding_of_another_grammar(
    tmp_path: Path,
) -> None:
    t._partition(t._worker_fixture(), tmp_path / "partition")  # noqa: SLF001

    def integer_threshold(payload: dict[str, Any]) -> None:
        payload["source_raw_worker"]["threshold"] = 1

    _reseal_receipt(tmp_path / "partition", integer_threshold)
    with pytest.raises(
        ValueError, match="^Quality partition raw-worker binding differs"
    ):
        validate_subject_mask_quality_partition(
            tmp_path / "partition",
            quality_recipe=RAW_RECIPE,
        )


def test_inline_publication_refuses_a_live_raw_narrow_array_mismatch(
    tmp_path: Path, members: dict[str, Any]
) -> None:
    raw_run = t._open_run(members["raw"], "subject_mask_runs")  # noqa: SLF001
    live = {path: raw_run[path] for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS}
    live["source_crop_row_ids"] = np.asarray([0, 1, 2, 4], dtype=np.int64)
    with pytest.raises(
        ValueError,
        match="^Live raw array 'source_crop_row_ids' differs from its raw manifest",
    ):
        t._publish_quality(  # noqa: SLF001
            tmp_path / "live", members["refined"], members["raw"], raw_arrays=live
        )


def test_publication_validator_refuses_a_snapshot_differing_from_its_raw_manifest(
    members: dict[str, Any],
) -> None:
    quality = members["quality"]

    def other_threshold(snapshot: dict[str, Any]) -> None:
        snapshot["threshold"] = 0.4

    forged = _reseal_quality_snapshot(quality.manifest, other_threshold)
    errors = validate_subject_mask_quality_publication(
        forged,
        raw_source_manifest=members["raw"].manifest,
        **_publication_kwargs(quality, members["refined"]),
    )
    assert "subject-mask quality raw source differs from its raw manifest" in errors


def _captured_builder_kwargs(
    tmp_path: Path, members: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def capture(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return build_subject_mask_quality_run_manifest(**kwargs)

    monkeypatch.setattr(
        publication_mod, "build_subject_mask_quality_run_manifest", capture
    )
    t._publish_quality(  # noqa: SLF001
        tmp_path / "capture", members["refined"], members["raw"]
    )
    monkeypatch.undo()
    return captured


def test_manifest_builder_refuses_a_raw_source_differing_from_its_manifest(
    tmp_path: Path, members: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _captured_builder_kwargs(tmp_path, members, monkeypatch)
    raw_source = captured["raw_source"]
    with pytest.raises(
        ValueError, match="^Raw source manifest differs from the bound raw source"
    ):
        build_subject_mask_quality_run_manifest(
            **{**captured, "raw_source": dataclasses.replace(raw_source, threshold=0.4)}
        )


def test_manifest_builder_compares_raw_crop_boxes_with_the_refined_manifest(
    tmp_path: Path, members: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _captured_builder_kwargs(tmp_path, members, monkeypatch)
    raw_source = captured["raw_source"]
    # A raw source whose crop boxes are not the refined member's.  The raw
    # manifest rebuild is stubbed so only the crop-box comparison can refuse.
    shifted = dataclasses.replace(
        raw_source,
        source_array_identities={
            **{
                path: dict(value)
                for path, value in raw_source.source_array_identities.items()
            },
            "source_crop_xywh": {
                **dict(raw_source.source_array_identities["source_crop_xywh"]),
                "sha256": "11" * 32,
            },
        },
    )
    monkeypatch.setattr(
        "fisheye.shared.zarr.subject_mask_quality_manifest."
        "build_subject_mask_quality_raw_source_reference",
        lambda manifest, *, raw_channel: shifted,
    )
    with pytest.raises(ValueError, match="row identity at 'source_crop_xywh'"):
        build_subject_mask_quality_run_manifest(**{**captured, "raw_source": shifted})


# --- Inline raw-bound quality over composable cores (real publisher) --------


def test_recording_publisher_inline_raw_recipe_over_composable_cores(
    tmp_path: Path,
) -> None:
    from fisheye.cluster.subject_masks.publish_recording_bundle import (
        publish_recording_subject_mask_bundle,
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
    t._rewrite_draft_surfaces(draft)  # noqa: SLF001
    rec._install_crop_v2(draft)  # noqa: SLF001
    rec._upgrade_workers_to_coordinate_science_v2(draft)  # noqa: SLF001
    contour_receipts = rec._install_worker_sampled_contours(  # noqa: SLF001
        draft, refined_runs=refined_runs
    )
    raw_packages, refined_packages = rec._install_composable_final_layout_packages(  # noqa: SLF001
        draft, raw_runs=raw_runs, refined_runs=refined_runs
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
    publish_recording_subject_mask_bundle(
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
        raw_run="raw_x",
        refined_run="refined_x",
        quality_run="quality_x",
        cache_run="cache_x",
        bundle_id="bundle_x",
        local_output_root=tmp_path / "outputs",
        quality_scratch_root=tmp_path / "scratch",
        quality_recipe=RAW_ID,
    )

    published = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    quality = published["subject_mask_quality_runs/quality_x"]
    manifest = quality.attrs["run_manifest"]
    assert manifest["schema_version"] == 4
    assert manifest["payload"]["write_receipt"]["source_mode"] == (
        "inline_dense_quality_compute"
    )
    assert manifest["payload"]["write_receipt"]["worker_assembly"] is None
    snapshot = manifest["payload"]["source_raw_subject_mask_snapshot"]
    assert snapshot["run_name"] == "raw_x"
    assert snapshot["raw_channel"] == "eyes_union"
    raw_manifest = published["subject_mask_runs/raw_x"].attrs["run_manifest"]
    probabilities = raw_manifest["payload"]["logical_content"]["document"]["arrays"][
        "mask_probs_roi"
    ]
    assert "units" in probabilities  # composable unit identity, not a whole hash
    assert validate_subject_mask_quality_run_manifest(manifest) == ()
    flags = np.asarray(quality["observation_quality_flags"][...])
    usable = np.asarray(quality["proposed_observation_usable"][...])
    assert flags[t.CUT] & t.CUT_FLAG and flags[t.SHAVED] & t.SHAVED_FLAG
    assert not usable[t.CUT] and not usable[t.SHAVED] and usable[t.CLEAN]
    bundle = published[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_x"].attrs["run_manifest"]
    assert bundle["schema_version"] == 5
    assert validate_subject_mask_bundle_manifest(bundle) == ()
    assert (
        validate_subject_mask_bundle_candidate(
            analysis_zarr=analysis, bundle_id="bundle_x"
        )["status"]
        == "valid"
    )
    assert (
        raw_agreement_quality_profile_for_policy(
            SubjectV1LrRawAgreementQualityPolicy()
        ).profile_id
        == (manifest["payload"]["policy"]["policy_id"])
    )
