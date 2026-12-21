"""Bundle v6: a new bundle may reference an already-published raw member.

Stage 1 of "bundles that share a member".  Every test uses real Zarr stores.
The module fixture publishes bundle 1 through the recording publisher (raw
member ``raw_shared``), then builds a second refinement of the same raw
predictions (eye channels swapped by a recorded eye-assignment method and
parameters) whose refined core binds the archive's ``raw_shared`` manifest.
Two more refinements bind the same raw member: masks identical to bundle 1's
under that recorded assignment method (a different derivation of the same
masks), and bundle 1's own refinement again (the same derivation).  The
recording publisher cannot publish that second refinement into the archive
today (it re-imports raw and is refused); the bundle publisher's reference
mode is what is under test here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import zarr

import fisheye.shared.zarr.subject_mask_bundle_publication as bundle_publication
from fisheye.cluster.subject_masks import publish_recording_bundle as recording_module
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_bundle_coordinate_authority import (
    load_recording_subject_mask_coordinate_authority,
)
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR,
    SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_POLICY,
    SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_SCHEMA_ID,
    SUBJECT_MASK_BUNDLE_FAMILY,
    SUBJECT_MASK_BUNDLE_DUPLICATE_RULE,
    SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD,
    SUBJECT_MASK_BUNDLE_READINESS_ABSENT,
    SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED,
    SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED,
    SUBJECT_MASK_BUNDLE_REFERENCED_INVENTORY_LEVEL,
    SUBJECT_MASK_BUNDLE_REFERENCE_VERIFICATION_POLICY,
    SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_VERSION,
    SUBJECT_MASK_BUNDLE_MANIFEST_SUPPORTED_VERSIONS,
    SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION,
    SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR,
    SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION,
    activate_subject_mask_bundle,
    build_subject_mask_bundle_manifest,
    publish_subject_mask_bundle_candidate,
    validate_subject_mask_bundle_admission,
    validate_subject_mask_bundle_candidate,
    validate_subject_mask_bundle_manifest,
)
from fisheye.shared.zarr.subject_mask_core_publication import (
    SubjectMaskCoreValidationMode,
)
from fisheye.shared.zarr.subject_mask_schema import derive_subject_mask_metrics
from tests.unit.fisheye import test_subject_mask_bundle_publication as legacy
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb
from tests.unit.fisheye import test_subject_mask_recording_bundle_publication as rec

RAW = "subject_mask_runs/raw_shared"
RAW_RUNS = ("raw_clip_a", "raw_clip_b")
REFINED_RUNS = ("refined_clip_a", "refined_clip_b")
WORK_UNITS = tuple(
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
# A recorded eye-assignment method and parameters for the second refinement.
EYE_ASSIGNMENT_METHOD = "subject_eyes_union_component_assignment_v1"
EYE_ASSIGNMENT_PARAMETERS = {
    "midline_axis_source": "keypoints",
    "min_component_area_px": 4,
    "split_policy": "largest_two_components_v1",
}
FROZEN_DIR = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "subject_mask_bundle_preservation"
)


# --- Fixture construction -----------------------------------------------------


def _with_recorded_eye_assignment(build: Any) -> Any:
    """Wrap the scientific-identity builder: refined eyes record a method."""

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stage_kind") == "refined_subject_mask":
            contract = copy.deepcopy(kwargs["inference_contract"])
            for component in ("eye_left", "eye_right"):
                contract["component_sources_and_policies"][component] = {
                    "source": "pytest",
                    "assignment_method": EYE_ASSIGNMENT_METHOD,
                    "assignment_parameters": dict(EYE_ASSIGNMENT_PARAMETERS),
                }
            kwargs["inference_contract"] = contract
        return build(*args, **kwargs)

    return wrapped


def _prepared_draft(
    root: Path,
    *,
    swap_refined_eyes: bool,
    record_eye_assignment: bool = False,
) -> dict[str, Any]:
    root.mkdir(parents=True)
    draft = rec._draft(  # noqa: SLF001
        root,
        raw_parent="subject_mask_shard_runs",
        raw_slices={"raw_clip_a": slice(0, 2), "raw_clip_b": slice(2, 4)},
        refined_slices={"refined_clip_a": slice(0, 2), "refined_clip_b": slice(2, 4)},
        split_eye_registry=True,
    )
    rb._rewrite_draft_surfaces(draft)  # noqa: SLF001
    if swap_refined_eyes:
        # The same raw predictions refined differently: a different eye
        # assignment swaps the left and right eye channels.
        mutable = zarr.open_group(str(draft), mode="a", use_consolidated=False)
        for name in REFINED_RUNS:
            run = mutable[f"refined_subject_masks_runs/{name}"]
            swapped = np.asarray(run["masks_roi"][...])[:, [0, 2, 1, 3]]
            rec._create_array(run, "masks_roi", swapped)  # noqa: SLF001
            for metric, value in derive_subject_mask_metrics(swapped).items():
                rec._create_array(run, f"metrics/{metric}", value)  # noqa: SLF001
    rec._install_crop_v2(draft)  # noqa: SLF001
    with pytest.MonkeyPatch.context() as patch:
        if record_eye_assignment:
            patch.setattr(
                rec,
                "build_subject_mask_scientific_identity",
                _with_recorded_eye_assignment(
                    rec.build_subject_mask_scientific_identity
                ),
            )
        rec._upgrade_workers_to_coordinate_science_v2(draft)  # noqa: SLF001
    contours = rec._install_worker_sampled_contours(  # noqa: SLF001
        draft, refined_runs=REFINED_RUNS
    )
    default_partitions = rec._install_worker_quality_partitions(  # noqa: SLF001
        draft, refined_runs=REFINED_RUNS
    )
    raw_bound_partitions = rb._install_raw_bound_partitions(draft)  # noqa: SLF001
    raw_packages, refined_packages = (
        rec._install_composable_final_layout_packages(  # noqa: SLF001
            draft, raw_runs=RAW_RUNS, refined_runs=REFINED_RUNS
        )
    )
    return {
        "draft": draft,
        "contours": contours,
        "default_partitions": default_partitions,
        "raw_bound_partitions": raw_bound_partitions,
        "raw_packages": raw_packages,
        "refined_packages": refined_packages,
    }


def _analysis(path: Path) -> Path:
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.attrs["recording_id"] = "crop_manifest_test"
    rec._install_source_camera_authorities(root, archive_path=path)  # noqa: SLF001
    rec._install_crop_v2(path)  # noqa: SLF001
    return path


def _recording_publication(
    draft: dict[str, Any],
    *,
    analysis: Path,
    suffix: str,
    raw_run: str,
    outputs: Path,
    raw_bound_quality: bool = False,
) -> dict[str, object]:
    return recording_module.publish_recording_subject_mask_bundle(
        analysis_zarr=analysis,
        draft_zarr=draft["draft"],
        crop_run="crop_001",
        raw_draft_parent="subject_mask_shard_runs",
        raw_draft_run=RAW_RUNS[0],
        raw_draft_runs=RAW_RUNS,
        refined_draft_run=REFINED_RUNS[0],
        refined_draft_runs=REFINED_RUNS,
        raw_run=raw_run,
        refined_run=f"refined_{suffix}",
        quality_run=f"quality_{suffix}",
        cache_run=f"cache_{suffix}",
        bundle_id=f"bundle_{suffix}",
        local_output_root=outputs,
        quality_scratch_root=outputs.parent / f"{outputs.name}_scratch",
        expected_work_units=WORK_UNITS,
        core_validation_mode=SubjectMaskCoreValidationMode.PRODUCTION_COMPOSABLE,
        raw_final_layout_unit_packages=draft["raw_packages"],
        refined_final_layout_unit_packages=draft["refined_packages"],
        require_complete_final_layout_units=True,
        sampled_contour_worker_receipts=draft["contours"],
        require_worker_sampled_contours=True,
        sampled_contour_producer_commit="a" * 40,
        quality_partition_roots=(
            draft["raw_bound_partitions"]
            if raw_bound_quality
            else draft["default_partitions"]
        ),
        require_worker_quality=True,
        quality_partition_producer_commit="b" * 40,
        quality_recipe=rb.RAW_ID if raw_bound_quality else None,
    )


def _second_refinement_snapshots(
    draft: dict[str, Any],
    *,
    analysis: Path,
    suffix: str,
    outputs: Path,
    raw_bound_quality: bool,
) -> dict[str, Any]:
    """Local refined/quality/cache snapshots that bind the archive raw member.

    The recording publisher always re-materializes raw.  Here its raw step
    is replaced by a local copy of the archive's published ``raw_shared``
    (after proving the draft's raw evidence is the one that member sealed),
    so the refined core it builds binds that exact raw manifest.  Its final
    bundle call into the archive is then refused by today's preflight,
    leaving the local snapshots for the reference-mode publisher.
    """

    archive_raw = zarr.open_group(
        str(analysis / RAW), mode="r", use_consolidated=False
    )
    archive_raw_manifest = dict(archive_raw.attrs["run_manifest"])
    original = recording_module.publish_selector_ineligible_subject_mask_core_snapshot

    def raw_from_archive(arrays: Any, **kwargs: Any) -> Any:
        if kwargs["kind"] != "raw_probability_uint8":
            return original(arrays, **kwargs)
        source = archive_raw_manifest["payload"]["source"]
        assert (
            kwargs["source_validation_receipt"]["payload_digest"]
            == source["validation_receipt"]["payload_digest"]
        )
        assert canonical_json_sha256(kwargs["source_manifest"]) == (
            source["manifest_digest"]
        )
        destination = Path(kwargs["destination"])
        local = zarr.open_group(str(destination), mode="w-", zarr_format=3)
        local.create_group("subject_mask_runs")
        shutil.copytree(
            analysis / RAW, destination / "subject_mask_runs" / kwargs["run_id"]
        )
        zarr.consolidate_metadata(str(destination))
        return SimpleNamespace(
            manifest=archive_raw_manifest,
            output_path=destination,
            run_id=kwargs["run_id"],
            same_layout_stored_unit_copies={},
            phase_seconds={},
        )

    before = _tree_identity(analysis)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            recording_module,
            "publish_selector_ineligible_subject_mask_core_snapshot",
            raw_from_archive,
        )
        with pytest.raises(
            FileExistsError,
            match=(
                "^Immutable subject-mask publication targets already exist: "
                "subject_mask_runs/raw_shared$"
            ),
        ):
            _recording_publication(
                draft,
                analysis=analysis,
                suffix=suffix,
                raw_run="raw_shared",
                outputs=outputs,
                raw_bound_quality=raw_bound_quality,
            )
    assert _tree_identity(analysis) == before
    return {
        "refined_snapshot_root": outputs / "refined.zarr",
        "refined_run_id": f"refined_{suffix}",
        "quality_snapshot_root": outputs / "quality.zarr",
        "quality_run_id": f"quality_{suffix}",
        "cache_snapshot_root": outputs / "cache.zarr",
        "cache_run_id": f"cache_{suffix}",
    }


def _tree_identity(path: Path) -> dict[str, tuple[str, int, int]]:
    identity: dict[str, tuple[str, int, int]] = {}
    for item in sorted(path.rglob("*")):
        if item.is_file():
            stat = item.stat()
            identity[str(item.relative_to(path))] = (
                hashlib.sha256(item.read_bytes()).hexdigest(),
                stat.st_ino,
                stat.st_mtime_ns,
            )
    return identity


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    base = tmp_path_factory.mktemp("shared_members")
    first = _prepared_draft(base / "first", swap_refined_eyes=False)
    second = _prepared_draft(
        base / "second", swap_refined_eyes=True, record_eye_assignment=True
    )
    # Bundle 1's masks again, derived under the recorded assignment method.
    fourth = _prepared_draft(
        base / "fourth", swap_refined_eyes=False, record_eye_assignment=True
    )
    analysis = _analysis(base / "first" / "analysis.zarr")
    _recording_publication(
        first,
        analysis=analysis,
        suffix="001",
        raw_run="raw_shared",
        outputs=base / "outputs_001",
    )
    default_snapshots = _second_refinement_snapshots(
        second,
        analysis=analysis,
        suffix="002",
        outputs=base / "outputs_002",
        raw_bound_quality=False,
    )
    raw_bound_snapshots = _second_refinement_snapshots(
        second,
        analysis=analysis,
        suffix="003",
        outputs=base / "outputs_003",
        raw_bound_quality=True,
    )
    same_masks_other_derivation = _second_refinement_snapshots(
        fourth,
        analysis=analysis,
        suffix="004",
        outputs=base / "outputs_004",
        raw_bound_quality=False,
    )
    same_derivation_as_first = _second_refinement_snapshots(
        first,
        analysis=analysis,
        suffix="005",
        outputs=base / "outputs_005",
        raw_bound_quality=True,
    )
    # The same raw predictions published again under another run id, and
    # again under the same run id (a different manifest digest).
    other = _analysis(base / "other" / "analysis.zarr")
    _recording_publication(
        first, analysis=other, suffix="001", raw_run="raw_other",
        outputs=base / "outputs_other",
    )
    stale = _analysis(base / "stale" / "analysis.zarr")
    _recording_publication(
        first, analysis=stale, suffix="001", raw_run="raw_shared",
        outputs=base / "outputs_stale",
    )
    return {
        "analysis": analysis,
        "default": default_snapshots,
        "raw_bound": raw_bound_snapshots,
        "same_masks_other_derivation": same_masks_other_derivation,
        "same_derivation_as_first": same_derivation_as_first,
        "other": other,
        "stale": stale,
    }


def _copy_archive(source: Path, tmp_path: Path) -> Path:
    destination = tmp_path / source.parent.name / "analysis.zarr"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    return destination


def _raw_digest(archive: Path, run: str = RAW) -> str:
    return str(
        zarr.open_group(str(archive / run), mode="r", use_consolidated=False).attrs[
            "run_manifest"
        ]["payload_digest"]
    )


def _publish_shared(
    archive: Path,
    snapshots: dict[str, Any],
    *,
    bundle_id: str,
    digest: str | None = None,
    raw_run_id: str = "raw_shared",
    recording_identity: str = "crop_manifest_test",
    **options: Any,
) -> dict[str, object]:
    return publish_subject_mask_bundle_candidate(
        analysis_zarr=archive,
        recording_identity=recording_identity,
        raw_snapshot_root=None,
        raw_run_id=raw_run_id,
        bundle_id=bundle_id,
        referenced_members={
            "raw": digest if digest is not None else _raw_digest(archive)
        },
        **snapshots,
        **options,
    )


def _bundle_manifest(archive: Path, bundle_id: str) -> dict[str, Any]:
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    return dict(root[f"{SUBJECT_MASK_BUNDLE_FAMILY}/{bundle_id}"].attrs["run_manifest"])


def _member_names(archive: Path) -> set[str]:
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    names: set[str] = set()
    for family in (
        "subject_mask_runs",
        "refined_subject_masks_runs",
        "subject_mask_quality_runs",
        "subject_mask_cache_runs",
        SUBJECT_MASK_BUNDLE_FAMILY,
    ):
        if family in root:
            names.update(f"{family}/{name}" for name in root[family].group_keys())
    return names


# --- Constants ----------------------------------------------------------------


def test_existing_version_constants_are_unchanged() -> None:
    assert SUBJECT_MASK_BUNDLE_MANIFEST_SCHEMA_VERSION == 4
    assert SUBJECT_MASK_BUNDLE_MANIFEST_SUPPORTED_VERSIONS == (1, 2, 3, 4)
    assert SUBJECT_MASK_BUNDLE_RAW_BOUND_QUALITY_MANIFEST_SCHEMA_VERSION == 5
    assert SUBJECT_MASK_BUNDLE_SHARED_MEMBER_MANIFEST_SCHEMA_VERSION == 6


# --- Happy path ---------------------------------------------------------------


def test_v6_bundle_references_the_raw_member_without_writing_it(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    raw_before = _tree_identity(archive / "subject_mask_runs")
    first = _bundle_manifest(archive, "bundle_001")
    assert first["schema_version"] == 4

    receipt = _publish_shared(archive, world["default"], bundle_id="bundle_002")

    assert _tree_identity(archive / "subject_mask_runs") == raw_before
    manifest = _bundle_manifest(archive, "bundle_002")
    payload = manifest["payload"]
    assert manifest["schema_version"] == 6
    assert validate_subject_mask_bundle_manifest(manifest) == ()
    assert payload["member_acquisition"] == {
        "presentation_cache": "imported",
        "quality": "imported",
        "raw": "referenced",
        "refined": "imported",
    }
    assert set(payload["import_receipt_digests"]) == {
        "refined",
        "quality",
        "presentation_cache",
    }
    assert payload["members"]["raw"] == first["payload"]["members"]["raw"]
    assert payload["members"]["refined"]["run_id"] == "refined_002"
    assert "quality_raw_source" not in payload["cross_binding"]
    assert payload["cross_binding"]["coordinate_contract"][
        "refined_raw_core_binding"
    ]["run_id"] == "raw_shared"
    assert set(receipt["import_receipts"]) == {
        "refined",
        "quality",
        "presentation_cache",
    }
    assert set(receipt["member_import_seconds"]) == set(receipt["import_receipts"])
    assert receipt["member_acquisition"] == payload["member_acquisition"]
    raw_staging = zarr.open_group(
        str(archive / RAW), mode="r", use_consolidated=False
    ).attrs["cluster_output_staging"]["physical_copy"]
    assert payload["reference_verification"] == {
        "policy": SUBJECT_MASK_BUNDLE_REFERENCE_VERIFICATION_POLICY,
        "duplicate_rule": SUBJECT_MASK_BUNDLE_DUPLICATE_RULE,
        "members": {
            "raw": {
                "physical_inventory": SUBJECT_MASK_BUNDLE_REFERENCED_INVENTORY_LEVEL,
                "receipt_file_count": raw_staging["file_count"],
                "receipt_inventory_sha256": raw_staging["inventory_sha256"],
                "content": SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED,
            }
        },
    }
    assert receipt["reference_verification"] == payload["reference_verification"]

    summary = payload["derivation_summary"]
    assert summary["schema_id"] == SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_SCHEMA_ID
    assert summary["policy"] == SUBJECT_MASK_BUNDLE_DERIVATION_SUMMARY_POLICY
    assert summary["prediction_set"] == {
        "raw_run_id": "raw_shared",
        "raw_manifest_payload_digest": _raw_digest(archive),
        "raw_logical_content_digest": first["payload"]["members"]["raw"][
            "logical_content_digest"
        ],
    }
    assert summary["refined"]["refined_run_id"] == "refined_002"
    assert summary["refined"]["finalization_method"] == (
        "smart_finalize_subject_masks_v1"
    )
    recorded = {
        "assignment_method": EYE_ASSIGNMENT_METHOD,
        "assignment_parameters_digest": canonical_json_sha256(
            EYE_ASSIGNMENT_PARAMETERS
        ),
    }
    assert summary["refined"]["eye_assignment"] == {
        "eye_left": recorded,
        "eye_right": recorded,
    }
    assert summary["worker_producer_commits"] == {
        "quality": "b" * 40,
        "presentation_cache": "a" * 40,
    }
    # A different refinement of the same predictions.
    assert payload["members"]["refined"]["logical_content_digest"] != (
        first["payload"]["members"]["refined"]["logical_content_digest"]
    )

    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR not in root.attrs
    for bundle_id in ("bundle_001", "bundle_002"):
        assert validate_subject_mask_bundle_admission(
            analysis_zarr=archive, bundle_id=bundle_id
        )["status"] == "admitted"
        assert validate_subject_mask_bundle_candidate(
            analysis_zarr=archive, bundle_id=bundle_id
        )["status"] == "valid"
        authority = load_recording_subject_mask_coordinate_authority(
            archive, bundle_id=bundle_id, allow_inactive=True
        )
        assert authority.active is False
        assert authority.raw_run_path == RAW
    assert _tree_identity(archive / "subject_mask_runs") == raw_before


def test_v6_composes_with_raw_bound_quality(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    raw_before = _tree_identity(archive / "subject_mask_runs")

    _publish_shared(archive, world["raw_bound"], bundle_id="bundle_003")

    assert _tree_identity(archive / "subject_mask_runs") == raw_before
    manifest = _bundle_manifest(archive, "bundle_003")
    assert manifest["schema_version"] == 6
    raw_source = manifest["payload"]["cross_binding"]["quality_raw_source"]
    assert raw_source["raw_run_id"] == "raw_shared"
    assert raw_source["raw_manifest_payload_digest"] == _raw_digest(archive)
    assert raw_source["refined_raw_core_bound"] is True
    assert validate_subject_mask_bundle_admission(
        analysis_zarr=archive, bundle_id="bundle_003"
    )["status"] == "admitted"
    assert validate_subject_mask_bundle_candidate(
        analysis_zarr=archive, bundle_id="bundle_003"
    )["status"] == "valid"


# --- Refusals before anything is imported ------------------------------------


def _assert_refused_without_change(
    archive: Path,
    snapshots: dict[str, Any],
    *,
    match: str,
    error: type[Exception] = RuntimeError,
    **kwargs: Any,
) -> None:
    names = _member_names(archive)
    raw_before = _tree_identity(archive / "subject_mask_runs")
    with pytest.raises(error, match=match):
        _publish_shared(archive, snapshots, bundle_id="bundle_refused", **kwargs)
    assert _member_names(archive) == names
    assert _tree_identity(archive / "subject_mask_runs") == raw_before


def test_refuses_a_missing_referenced_member(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _assert_refused_without_change(
        archive,
        world["default"],
        match=(
            "^Referenced raw member subject_mask_runs/raw_missing does not exist "
            "in this archive\\.$"
        ),
        raw_run_id="raw_missing",
        digest="0" * 64,
    )


@pytest.mark.parametrize(
    ("attribute", "value", "message"),
    (
        ("palette_run_completion_status", "failed", "is not complete\\.$"),
        ("stage_selector_eligible", True, "is selector-eligible at stage level\\.$"),
    ),
)
def test_refuses_an_incomplete_or_stage_eligible_referenced_member(
    world: dict[str, Any],
    tmp_path: Path,
    attribute: str,
    value: object,
    message: str,
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    digest = _raw_digest(archive)
    zarr.open_group(str(archive / RAW), mode="a", use_consolidated=False).attrs[
        attribute
    ] = value
    _assert_refused_without_change(
        archive,
        world["default"],
        match=f"^Referenced raw member subject_mask_runs/raw_shared {message}",
        digest=digest,
    )


def test_refuses_a_family_selected_referenced_member(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    zarr.open_group(
        str(archive / "subject_mask_runs"), mode="a", use_consolidated=False
    ).attrs["latest"] = "raw_shared"
    _assert_refused_without_change(
        archive,
        world["default"],
        match="is selected by family selectors \\['latest'\\]\\.$",
    )


def test_refuses_a_legacy_core_raw_member(
    world: dict[str, Any], tmp_path: Path
) -> None:
    legacy_archive, _receipt = legacy._publish_bundle(tmp_path)  # noqa: SLF001
    _assert_refused_without_change(
        legacy_archive,
        world["default"],
        match=(
            "^Referenced raw member subject_mask_runs/raw_001 is not a "
            "coordinate-v4/v5 core; legacy cores carry no raw-core binding"
        ),
        raw_run_id="raw_001",
        digest=_raw_digest(legacy_archive, "subject_mask_runs/raw_001"),
        recording_identity="recording_001",
    )


def test_refuses_a_digest_other_than_the_callers(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _assert_refused_without_change(
        archive,
        world["default"],
        match="manifest payload digest differs from the digest the caller supplied",
        digest="0" * 64,
    )


def test_refuses_a_member_outside_every_complete_bundle(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    zarr.open_group(
        str(archive / SUBJECT_MASK_BUNDLE_FAMILY / "bundle_001"),
        mode="a",
        use_consolidated=False,
    ).attrs["palette_run_completion_status"] = "failed"
    _assert_refused_without_change(
        archive,
        world["default"],
        match="belongs to no complete subject-mask bundle of this recording\\.$",
    )


_DUPLICATE_MESSAGE = (
    "^Subject-mask bundle would duplicate existing bundle '{bundle}' \\(rule "
    + SUBJECT_MASK_BUNDLE_DUPLICATE_RULE
    + "\\): same referenced raw member, same refined logical content and same "
    "refined derivation .* differs only in its quality or presentation-cache "
    "member is a duplicate until a refined member can be referenced\\.$"
)


def test_refuses_a_duplicate_member_set(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(archive, world["default"], bundle_id="bundle_002")
    # The raw-bound snapshots refine the same raw identically under the same
    # derivation (only quality differs), so they would store another copy of
    # bundle_002's refined member.
    _assert_refused_without_change(
        archive,
        world["raw_bound"],
        match=_DUPLICATE_MESSAGE.format(bundle="bundle_002"),
    )


def test_refuses_a_stale_raw_member_the_refined_core_does_not_bind(
    world: dict[str, Any], tmp_path: Path
) -> None:
    """Same run id and content, another manifest digest than refined binds."""

    archive = _copy_archive(world["stale"], tmp_path)
    assert _raw_digest(archive) != _raw_digest(world["analysis"])
    _assert_refused_without_change(
        archive,
        world["default"],
        error=ValueError,
        match="^Refined coordinate member binds another raw core\\.$",
    )


def test_refuses_a_raw_member_with_the_same_content_and_another_run_id(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["other"], tmp_path)
    other = zarr.open_group(
        str(archive / "subject_mask_runs/raw_other"), mode="r", use_consolidated=False
    ).attrs["run_manifest"]
    shared = zarr.open_group(
        str(world["analysis"] / RAW), mode="r", use_consolidated=False
    ).attrs["run_manifest"]
    assert other["payload"]["logical_content"]["digest"] == (
        shared["payload"]["logical_content"]["digest"]
    )
    _assert_refused_without_change(
        archive,
        world["default"],
        error=ValueError,
        match="^Refined coordinate member binds another raw core\\.$",
        raw_run_id="raw_other",
        digest=_raw_digest(archive, "subject_mask_runs/raw_other"),
    )


def _rewrite_raw_manifest(archive: Path, manifest: dict[str, Any]) -> None:
    zarr.open_group(str(archive / RAW), mode="a", use_consolidated=False).attrs[
        "run_manifest"
    ] = manifest
    zarr.consolidate_metadata(str(archive))


def test_refuses_a_tampered_referenced_manifest(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    digest = _raw_digest(archive)
    original = zarr.open_group(
        str(archive / RAW), mode="r", use_consolidated=False
    ).attrs["run_manifest"]
    # Payload edited, digest left: the persisted-core validator refuses it.
    edited = copy.deepcopy(dict(original))
    edited["payload"]["threshold_note"] = "tampered"
    _rewrite_raw_manifest(archive, edited)
    _assert_refused_without_change(
        archive,
        world["default"],
        match="failed persisted-core validation",
        digest=digest,
    )
    # Payload edited and re-digested: no longer the digest the caller holds.
    edited["payload_digest"] = canonical_json_sha256(edited["payload"])
    _rewrite_raw_manifest(archive, edited)
    _assert_refused_without_change(
        archive,
        world["default"],
        match="differs from the digest the caller supplied",
        digest=digest,
    )


def test_refuses_tampered_referenced_array_metadata_and_samples(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    instance_key = zarr.open_array(
        str(archive / RAW / "instance_key"), mode="a"
    )
    instance_key.attrs["tampered"] = True
    # Stale consolidated metadata is refused as a direct/consolidated split.
    _assert_refused_without_change(
        archive,
        world["default"],
        match=(
            "failed persisted-core validation: .*Direct and consolidated "
            "subject-mask metadata differ"
        ),
    )
    # Re-consolidated, the edit no longer matches the manifest-bound digest.
    zarr.consolidate_metadata(str(archive))
    _assert_refused_without_change(
        archive,
        world["default"],
        match="failed persisted-core validation: .*metadata digest differs",
    )

    archive = _copy_archive(world["analysis"], tmp_path / "samples")
    probabilities = zarr.open_array(
        str(archive / RAW / "mask_probs_roi"), mode="a"
    )
    values = np.asarray(probabilities[0:1])
    probabilities[0:1] = np.where(values > 0, 0, 255).astype(values.dtype)
    _assert_refused_without_change(
        archive,
        world["default"],
        match="failed persisted-core validation: .*bounded sample differs",
    )


def test_refuses_unsupported_reference_arguments(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    snapshots = world["default"]
    digest = _raw_digest(archive)
    names = _member_names(archive)
    with pytest.raises(ValueError, match="^Only the raw member may be referenced"):
        publish_subject_mask_bundle_candidate(
            analysis_zarr=archive,
            recording_identity="crop_manifest_test",
            raw_snapshot_root=None,
            raw_run_id="raw_shared",
            bundle_id="bundle_refused",
            referenced_members={"raw": digest, "refined": digest},
            **snapshots,
        )
    with pytest.raises(ValueError, match="takes no local raw snapshot root"):
        publish_subject_mask_bundle_candidate(
            analysis_zarr=archive,
            recording_identity="crop_manifest_test",
            raw_snapshot_root=tmp_path,
            raw_run_id="raw_shared",
            bundle_id="bundle_refused",
            referenced_members={"raw": digest},
            **snapshots,
        )
    without_cache = {
        key: value
        for key, value in snapshots.items()
        if key not in {"cache_snapshot_root", "cache_run_id"}
    }
    with pytest.raises(ValueError, match="four-member bundle v6"):
        publish_subject_mask_bundle_candidate(
            analysis_zarr=archive,
            recording_identity="crop_manifest_test",
            raw_snapshot_root=None,
            raw_run_id="raw_shared",
            bundle_id="bundle_refused",
            referenced_members={"raw": digest},
            **without_cache,
        )
    assert _member_names(archive) == names


# --- Retry ----------------------------------------------------------------------


def test_refused_publication_leaves_no_orphan_and_can_be_retried(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _assert_refused_without_change(
        archive,
        world["default"],
        match="differs from the digest the caller supplied",
        digest="0" * 64,
    )
    receipt = _publish_shared(archive, world["default"], bundle_id="bundle_002")
    assert receipt["status"] == "complete"


def test_failed_seal_keeps_the_shared_raw_and_a_retry_succeeds(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A seal failure after import retains imported members (existing policy).

    The shared raw member is not touched, the failed bundle is not complete
    (so it neither vouches for the raw member nor counts as a duplicate), the
    production-style bundle still admits, and a retry under fresh names
    succeeds.
    """

    archive = _copy_archive(world["analysis"], tmp_path)
    raw_before = _tree_identity(archive / "subject_mask_runs")

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("injected final-gate failure")

    with monkeypatch.context() as patch:
        patch.setattr(bundle_publication, "_validate_persisted_members", fail)
        with pytest.raises(RuntimeError, match="injected final-gate failure"):
            _publish_shared(archive, world["default"], bundle_id="bundle_002")

    assert _tree_identity(archive / "subject_mask_runs") == raw_before
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    failed = root[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_002"]
    assert failed.attrs["palette_run_completion_status"] == "failed"
    assert failed.attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] is False
    for path in (
        "refined_subject_masks_runs/refined_002",
        "subject_mask_quality_runs/quality_002",
        "subject_mask_cache_runs/cache_002",
    ):
        assert root[path].attrs["stage_selector_eligible"] is False
    assert validate_subject_mask_bundle_admission(
        analysis_zarr=archive, bundle_id="bundle_001"
    )["status"] == "admitted"

    retry = _publish_shared(archive, world["raw_bound"], bundle_id="bundle_003")
    assert retry["status"] == "complete"
    assert _tree_identity(archive / "subject_mask_runs") == raw_before


# --- Activation, rollback and stale-lease recovery ---------------------------


def _raw_metadata_identity(archive: Path) -> tuple[str, int, int, dict[str, Any]]:
    path = archive / RAW / "zarr.json"
    stat = path.stat()
    attrs = dict(
        zarr.open_group(str(archive / RAW), mode="r", use_consolidated=False).attrs
    )
    return (
        hashlib.sha256(path.read_bytes()).hexdigest(),
        stat.st_ino,
        stat.st_mtime_ns,
        attrs,
    )


def _v6_paths() -> tuple[str, ...]:
    return (
        f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_002",
        "refined_subject_masks_runs/refined_002",
        "subject_mask_quality_runs/quality_002",
        "subject_mask_cache_runs/cache_002",
    )


def test_activating_v6_over_the_production_bundle_never_writes_the_shared_raw(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(archive, world["default"], bundle_id="bundle_002")
    activate_subject_mask_bundle(analysis_zarr=archive, bundle_id="bundle_001")
    raw_before = _raw_metadata_identity(archive)
    assert raw_before[3][SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] is True

    authority = activate_subject_mask_bundle(
        analysis_zarr=archive, bundle_id="bundle_002"
    )

    assert _raw_metadata_identity(archive) == raw_before
    assert authority["bundle_id"] == "bundle_002"
    assert authority["members"]["raw"]["run_path"] == RAW
    for view in (
        zarr.open_group(str(archive), mode="r", use_consolidated=False),
        zarr.open_group(str(archive), mode="r", use_consolidated=True),
    ):
        assert view.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR] == authority
        assert view.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR] == 2
        for path in (*_v6_paths(), RAW):
            assert view[path].attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] is True
    active = load_recording_subject_mask_coordinate_authority(archive)
    assert active.bundle_id == "bundle_002"
    assert active.active is True


def _fail_second_live_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    original = bundle_publication._validate_live_bundle  # noqa: SLF001
    calls = 0

    def fail_second(archive_path: Path, *, bundle_id: str) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected activation validation failure")
        return original(archive_path, bundle_id=bundle_id)

    monkeypatch.setattr(bundle_publication, "_validate_live_bundle", fail_second)


def test_activation_rollback_leaves_the_shared_raw_exactly_as_it_was(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(archive, world["default"], bundle_id="bundle_002")
    production = activate_subject_mask_bundle(
        analysis_zarr=archive, bundle_id="bundle_001"
    )
    raw_before = _raw_metadata_identity(archive)
    _fail_second_live_validation(monkeypatch)

    with pytest.raises(RuntimeError, match="injected activation validation failure"):
        activate_subject_mask_bundle(analysis_zarr=archive, bundle_id="bundle_002")

    assert _raw_metadata_identity(archive) == raw_before
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR] == production
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR not in root.attrs
    for path in _v6_paths():
        assert root[path].attrs.get(SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR) in (
            None,
            False,
        )


def test_activation_rollback_restores_a_shared_raw_it_had_to_mark(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no bundle active, activation must mark the raw member; rollback
    restores its attributes exactly."""

    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(archive, world["default"], bundle_id="bundle_002")
    attrs_before = _raw_metadata_identity(archive)[3]
    assert SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR not in attrs_before
    _fail_second_live_validation(monkeypatch)

    with pytest.raises(RuntimeError, match="injected activation validation failure"):
        activate_subject_mask_bundle(analysis_zarr=archive, bundle_id="bundle_002")

    assert _raw_metadata_identity(archive)[3] == attrs_before
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR not in root.attrs


def _interrupted_v6_lease(archive: Path) -> dict[str, Any]:
    """The state a v6 activation of bundle_002 leaves if it dies pre-commit."""

    root = zarr.open_group(str(archive), mode="a", use_consolidated=False)
    manifest = root[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_002"].attrs["run_manifest"]
    ready = (
        f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_002",
        *(
            manifest["payload"]["members"][role]["run_path"]
            for role in sorted(manifest["payload"]["members"])
        ),
    )
    written = {
        path: root[path].attrs.get(
            SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR,
            SUBJECT_MASK_BUNDLE_READINESS_ABSENT,
        )
        for path in ready
        if root[path].attrs.get(SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR) is not True
    }
    lease = {
        "owner_uuid": "dead-worker",
        "bundle_id": "bundle_002",
        "bundle_manifest_digest": manifest["payload_digest"],
        "next_generation": int(
            root.attrs.get(SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR, 0)
        )
        + 1,
        "policy": bundle_publication.SUBJECT_MASK_BUNDLE_ACTIVATION_POLICY,
        SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD: written,
    }
    root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR] = lease
    for path in written:
        root[path].attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] = True
    return lease


def test_stale_lease_recovery_leaves_the_shared_raw_exactly_as_it_was(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(archive, world["default"], bundle_id="bundle_002")
    activate_subject_mask_bundle(analysis_zarr=archive, bundle_id="bundle_001")
    raw_before = _raw_metadata_identity(archive)
    lease = _interrupted_v6_lease(archive)
    assert RAW not in lease[SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD]

    bundle_publication._recover_stale_activation_lease(archive)  # noqa: SLF001

    assert _raw_metadata_identity(archive) == raw_before
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR not in root.attrs
    assert root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR]["bundle_id"] == "bundle_001"
    for path in _v6_paths():
        assert root[path].attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] is False

    authority = activate_subject_mask_bundle(
        analysis_zarr=archive, bundle_id="bundle_002"
    )
    assert authority["generation"] == 2
    assert _raw_metadata_identity(archive) == raw_before


def test_stale_lease_recovery_leaves_a_sticky_shared_raw_flag_alone(
    world: dict[str, Any], tmp_path: Path
) -> None:
    """No bundle active, but the shared raw still carries a ready flag (as a
    superseded bundle's members do today).  Recovery must not clear it."""

    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(archive, world["default"], bundle_id="bundle_002")
    zarr.open_group(str(archive / RAW), mode="a", use_consolidated=False).attrs[
        SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR
    ] = True
    zarr.consolidate_metadata(str(archive))
    raw_before = _raw_metadata_identity(archive)
    lease = _interrupted_v6_lease(archive)
    assert RAW not in lease[SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD]

    bundle_publication._recover_stale_activation_lease(archive)  # noqa: SLF001

    assert _raw_metadata_identity(archive) == raw_before
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR not in root.attrs
    for path in _v6_paths():
        assert root[path].attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] is False


def test_stale_lease_grammar_must_match_the_bundle_version(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(archive, world["default"], bundle_id="bundle_002")
    lease = _interrupted_v6_lease(archive)
    root = zarr.open_group(str(archive), mode="a", use_consolidated=False)
    without = {
        key: value
        for key, value in lease.items()
        if key != SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD
    }
    root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR] = without
    with pytest.raises(RuntimeError, match="stale lease grammar differs"):
        bundle_publication._recover_stale_activation_lease(archive)  # noqa: SLF001

    v4 = _bundle_manifest(archive, "bundle_001")
    root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR] = {
        "owner_uuid": "dead-worker",
        "bundle_id": "bundle_001",
        "bundle_manifest_digest": v4["payload_digest"],
        "next_generation": 1,
        "policy": bundle_publication.SUBJECT_MASK_BUNDLE_ACTIVATION_POLICY,
        SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD: {},
    }
    with pytest.raises(RuntimeError, match="stale lease grammar differs"):
        bundle_publication._recover_stale_activation_lease(archive)  # noqa: SLF001


# --- Grammar ------------------------------------------------------------------


@pytest.fixture(scope="module")
def published_v6(world: dict[str, Any], tmp_path_factory: pytest.TempPathFactory):
    base = tmp_path_factory.mktemp("published_v6")
    default = _copy_archive(world["analysis"], base / "default")
    _publish_shared(default, world["default"], bundle_id="bundle_002")
    raw_bound = _copy_archive(world["analysis"], base / "raw_bound")
    _publish_shared(raw_bound, world["raw_bound"], bundle_id="bundle_003")
    return {
        "default": (default, _bundle_manifest(default, "bundle_002")),
        "raw_bound": (raw_bound, _bundle_manifest(raw_bound, "bundle_003")),
    }


def _redigest(manifest: dict[str, Any]) -> dict[str, Any]:
    manifest["payload_digest"] = canonical_json_sha256(manifest["payload"])
    return manifest


@pytest.mark.parametrize("version", (2, 3, 4, 5))
def test_versions_before_v6_reject_the_new_fields(
    version: int, published_v6: dict[str, Any]
) -> None:
    import json

    frozen = json.loads(
        (FROZEN_DIR / f"bundle_v{version}.json").read_text(encoding="utf-8")
    )["bundle_manifest"]
    v6_payload = published_v6["default"][1]["payload"]
    for name in ("member_acquisition", "derivation_summary"):
        carrying = copy.deepcopy(frozen)
        carrying["payload"][name] = copy.deepcopy(v6_payload[name])
        errors = validate_subject_mask_bundle_manifest(_redigest(carrying))
        assert f"subject-mask bundle version before v6 cannot carry {name}" in errors
        assert "subject-mask bundle payload fields are not exact" in errors
    payload = frozen["payload"]
    with pytest.raises(ValueError, match="^Only subject-mask bundle v6 carries"):
        build_subject_mask_bundle_manifest(
            bundle_id=payload["bundle_id"],
            recording_identity=payload["recording_identity"],
            members=payload["members"],
            cross_binding=payload["cross_binding"],
            import_receipt_digests=payload["import_receipt_digests"],
            metadata_digest=payload["publication"]["metadata_digest"],
            schema_version=version,
            member_acquisition=v6_payload["member_acquisition"],
            derivation_summary=v6_payload["derivation_summary"],
        )


def test_v1_rejects_the_new_fields(published_v6: dict[str, Any]) -> None:
    manifest = copy.deepcopy(published_v6["default"][1])
    manifest["schema_version"] = 1
    errors = validate_subject_mask_bundle_manifest(manifest)
    assert "subject-mask bundle version before v6 cannot carry member_acquisition" in (
        errors
    )
    assert "subject-mask bundle version before v6 cannot carry derivation_summary" in (
        errors
    )


def test_v6_requires_member_acquisition_and_derivation_summary(
    published_v6: dict[str, Any],
) -> None:
    manifest = published_v6["default"][1]
    payload = manifest["payload"]
    for name in ("member_acquisition", "derivation_summary"):
        missing = copy.deepcopy(manifest)
        del missing["payload"][name]
        errors = validate_subject_mask_bundle_manifest(_redigest(missing))
        assert f"subject-mask bundle v6 lacks {name}" in errors
    with pytest.raises(ValueError, match="^Subject-mask bundle v6 requires"):
        build_subject_mask_bundle_manifest(
            bundle_id=payload["bundle_id"],
            recording_identity=payload["recording_identity"],
            members=payload["members"],
            cross_binding=payload["cross_binding"],
            import_receipt_digests=payload["import_receipt_digests"],
            metadata_digest=payload["publication"]["metadata_digest"],
            schema_version=6,
        )


def test_v6_member_acquisition_grammar(published_v6: dict[str, Any]) -> None:
    manifest = published_v6["default"][1]

    def errors_for(acquisition: dict[str, str], receipts=None) -> tuple[str, ...]:
        changed = copy.deepcopy(manifest)
        changed["payload"]["member_acquisition"] = acquisition
        if receipts is not None:
            changed["payload"]["import_receipt_digests"] = receipts
        return validate_subject_mask_bundle_manifest(_redigest(changed))

    base = dict(manifest["payload"]["member_acquisition"])
    assert "subject-mask bundle role refined cannot be referenced" in errors_for(
        {**base, "refined": "referenced"}
    )
    assert "subject-mask bundle v6 references no member" in errors_for(
        {**base, "raw": "imported"}
    )
    assert "subject-mask bundle member_acquisition is invalid for raw" in errors_for(
        {**base, "raw": "linked"}
    )
    receipts = dict(manifest["payload"]["import_receipt_digests"])
    assert "subject-mask bundle import receipt digests are not exact" in errors_for(
        base, receipts={**receipts, "raw": "0" * 64}
    )


def test_v6_quality_raw_source_is_present_exactly_when_quality_is_raw_bound(
    published_v6: dict[str, Any],
) -> None:
    default = copy.deepcopy(published_v6["default"][1])
    raw_bound = copy.deepcopy(published_v6["raw_bound"][1])
    default["payload"]["cross_binding"]["quality_raw_source"] = copy.deepcopy(
        raw_bound["payload"]["cross_binding"]["quality_raw_source"]
    )
    assert (
        "subject-mask bundle v6 carries quality_raw_source without a raw-bound "
        "quality member"
    ) in validate_subject_mask_bundle_manifest(_redigest(default))
    del raw_bound["payload"]["cross_binding"]["quality_raw_source"]
    assert (
        "subject-mask bundle v6 with a raw-bound quality member lacks "
        "quality_raw_source"
    ) in validate_subject_mask_bundle_manifest(_redigest(raw_bound))


def test_v6_cross_binding_requires_coordinate_cores() -> None:
    import json

    document = json.loads(
        (FROZEN_DIR / "bundle_v3.json").read_text(encoding="utf-8")
    )
    members = document["member_manifests"]
    with pytest.raises(ValueError, match="^Bundle v6 requires coordinate-v4/v5"):
        bundle_publication._bundle_cross_binding(  # noqa: SLF001
            raw_manifest=members["raw"],
            refined_manifest=members["refined"],
            quality_manifest=members["quality"],
            refined_run_id="refined_001",
            cache_manifest=members["presentation_cache"],
            schema_version=6,
        )


def _install_bundle_manifest(
    archive: Path, bundle_id: str, manifest: dict[str, Any]
) -> None:
    zarr.open_group(
        str(archive / SUBJECT_MASK_BUNDLE_FAMILY / bundle_id),
        mode="a",
        use_consolidated=False,
    ).attrs["run_manifest"] = manifest
    zarr.consolidate_metadata(str(archive))


def test_derivation_summary_is_refused_when_it_disagrees_with_the_members(
    published_v6: dict[str, Any], tmp_path: Path
) -> None:
    source, manifest = published_v6["default"]
    # Disagrees with the bundle's own member references: grammar refusal.
    wrong_raw = copy.deepcopy(manifest)
    wrong_raw["payload"]["derivation_summary"]["prediction_set"][
        "raw_logical_content_digest"
    ] = "0" * 64
    assert (
        "subject-mask bundle derivation summary differs from its raw member"
        in validate_subject_mask_bundle_manifest(_redigest(wrong_raw))
    )

    # Disagrees with a field copied from the refined member manifest:
    # admission refuses it.
    archive = _copy_archive(source, tmp_path / "manifest_field")
    wrong_producer = copy.deepcopy(manifest)
    wrong_producer["payload"]["derivation_summary"]["refined"][
        "producer_identity_digest"
    ] = "0" * 64
    _install_bundle_manifest(archive, "bundle_002", _redigest(wrong_producer))
    with pytest.raises(
        RuntimeError,
        match="derivation summary differs from its member manifests",
    ):
        validate_subject_mask_bundle_admission(
            analysis_zarr=archive, bundle_id="bundle_002"
        )

    # Disagrees with the refined sidecar (an index field only): admission
    # does not reread the sidecar, the deep validator refuses it.
    archive = _copy_archive(source, tmp_path / "sidecar_field")
    wrong_method = copy.deepcopy(manifest)
    wrong_method["payload"]["derivation_summary"]["refined"][
        "finalization_method"
    ] = "another_method_v9"
    _install_bundle_manifest(archive, "bundle_002", _redigest(wrong_method))
    assert validate_subject_mask_bundle_admission(
        analysis_zarr=archive, bundle_id="bundle_002"
    )["status"] == "admitted"
    with pytest.raises(
        RuntimeError,
        match="derivation summary differs from its verified member sources",
    ):
        validate_subject_mask_bundle_candidate(
            analysis_zarr=archive, bundle_id="bundle_002"
        )


# --- Follow-up review: checks proven before import ----------------------------


@pytest.mark.parametrize("mode", ("delete", "edit", "same_size_edit"))
def test_refuses_a_missing_or_edited_referenced_raw_sidecar_before_import(
    world: dict[str, Any], tmp_path: Path, mode: str
) -> None:
    """The referenced raw's sidecar is checked before anything is imported:
    a deleted or resized sidecar by the member's physical inventory, a
    same-size edit by the sidecar binding read for the producer join."""

    archive = _copy_archive(world["analysis"], tmp_path)
    sidecar = archive / RAW / "source_validation_receipt.json"
    if mode == "delete":
        sidecar.unlink()
    elif mode == "edit":
        document = json.loads(sidecar.read_text(encoding="utf-8"))
        document["payload"]["tampered"] = True
        sidecar.write_text(json.dumps(document), encoding="utf-8")
    else:
        text = sidecar.read_text(encoding="utf-8")
        key = text.index('"payload_digest"')
        position = text.index('"', key + len('"payload_digest"')) + 1
        flipped = "1" if text[position] != "1" else "2"
        edited = text[:position] + flipped + text[position + 1 :]
        assert len(edited) == len(text) and edited != text
        sidecar.write_text(edited, encoding="utf-8")
    _assert_refused_without_change(
        archive,
        world["default"],
        match=(
            "^Referenced raw member subject_mask_runs/raw_shared "
            + (
                "failed its source-receipt producer join before import: "
                "ValueError: Coordinate core source-receipt document changed\\.$"
                if mode == "same_size_edit"
                else "files differ from the physical inventory its import receipt "
                "recorded\\.$"
            )
        ),
    )


def test_refuses_a_referenced_raw_whose_files_differ_from_its_import_receipt(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    (archive / RAW / "stray.bin").write_bytes(b"not part of the member")
    _assert_refused_without_change(
        archive,
        world["default"],
        match=(
            "^Referenced raw member subject_mask_runs/raw_shared files differ "
            "from the physical inventory its import receipt recorded\\.$"
        ),
    )

    archive = _copy_archive(world["analysis"], tmp_path / "no_receipt")
    raw = zarr.open_group(str(archive / RAW), mode="a", use_consolidated=False)
    del raw.attrs["cluster_output_staging"]
    zarr.consolidate_metadata(str(archive))
    _assert_refused_without_change(
        archive,
        world["default"],
        match="lacks its import receipt physical inventory\\.$",
    )


def _swap_same_size_chunks(archive: Path) -> None:
    """Exchange two equally sized chunk files of different arrays."""

    left = archive / RAW / "instance_key" / "c" / "0"
    right = archive / RAW / "source_crop_row_ids" / "c" / "0"
    left_bytes, right_bytes = left.read_bytes(), right.read_bytes()
    assert len(left_bytes) == len(right_bytes) and left_bytes != right_bytes
    left.write_bytes(right_bytes)
    right.write_bytes(left_bytes)


def test_decoded_content_verification_and_its_recorded_skip(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A same-size content change keeps the physical inventory; with the
    bounded samples blinded, only the decoded logical identity catches it.
    Skipping that check is explicit and recorded in the manifest."""

    archive = _copy_archive(world["analysis"], tmp_path)
    _swap_same_size_chunks(archive)
    monkeypatch.setattr(
        bundle_publication,
        "validate_persisted_subject_mask_core_publication",
        lambda *args, **kwargs: (),
    )
    _assert_refused_without_change(
        archive,
        world["default"],
        match=(
            "^Referenced raw member subject_mask_runs/raw_shared failed decoded "
            "logical-content verification: .*decoded logical content differs at "
        ),
    )
    monkeypatch.undo()

    archive = _copy_archive(world["analysis"], tmp_path / "skipped")
    _publish_shared(
        archive,
        world["default"],
        bundle_id="bundle_002",
        referenced_member_content_verification=(
            SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED
        ),
    )
    payload = _bundle_manifest(archive, "bundle_002")["payload"]
    assert payload["reference_verification"]["members"]["raw"]["content"] == (
        SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED
    )
    with pytest.raises(ValueError, match="referenced_member_content_verification"):
        _publish_shared(
            archive,
            world["raw_bound"],
            bundle_id="bundle_003",
            referenced_member_content_verification="trust_me",
        )


def test_reference_verification_grammar(published_v6: dict[str, Any]) -> None:
    manifest = published_v6["default"][1]

    def errors_for(change: Any) -> tuple[str, ...]:
        changed = copy.deepcopy(manifest)
        change(changed["payload"]["reference_verification"])
        return validate_subject_mask_bundle_manifest(_redigest(changed))

    assert "subject-mask bundle reference verification header differs" in (
        errors_for(lambda value: value.update(duplicate_rule="content_only_v0"))
    )
    assert (
        "subject-mask bundle reference verification is invalid for raw"
        in errors_for(lambda value: value["members"]["raw"].update(content="none"))
    )
    assert (
        "subject-mask bundle reference verification members differ from its "
        "referenced members"
    ) in errors_for(lambda value: value["members"].pop("raw"))
    missing = copy.deepcopy(manifest)
    del missing["payload"]["reference_verification"]
    assert "subject-mask bundle v6 lacks reference_verification" in (
        validate_subject_mask_bundle_manifest(_redigest(missing))
    )


# --- Follow-up review: the duplicate rule ---------------------------------------


def test_identical_masks_from_another_derivation_are_not_a_duplicate(
    world: dict[str, Any], tmp_path: Path
) -> None:
    """Bundle 1's masks, re-derived under a recorded eye-assignment method."""

    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(
        archive, world["same_masks_other_derivation"], bundle_id="bundle_004"
    )
    first = _bundle_manifest(archive, "bundle_001")["payload"]
    fourth = _bundle_manifest(archive, "bundle_004")["payload"]
    assert fourth["members"]["refined"]["logical_content_digest"] == (
        first["members"]["refined"]["logical_content_digest"]
    )
    eyes = fourth["derivation_summary"]["refined"]["eye_assignment"]
    assert eyes["eye_left"]["assignment_method"] == EYE_ASSIGNMENT_METHOD
    assert eyes["eye_left"]["assignment_parameters_digest"] == canonical_json_sha256(
        EYE_ASSIGNMENT_PARAMETERS
    )
    assert validate_subject_mask_bundle_admission(
        analysis_zarr=archive, bundle_id="bundle_004"
    )["status"] == "admitted"


def test_same_derivation_as_a_pre_v6_bundle_is_a_duplicate(
    world: dict[str, Any], tmp_path: Path
) -> None:
    """Bundle 1 (v4) carries no derivation summary; its refined member's
    derivation is read from its sidecar.  Only quality differs here."""

    archive = _copy_archive(world["analysis"], tmp_path)
    assert _bundle_manifest(archive, "bundle_001")["schema_version"] == 4
    _assert_refused_without_change(
        archive,
        world["same_derivation_as_first"],
        match=_DUPLICATE_MESSAGE.format(bundle="bundle_001"),
    )


def test_an_unreadable_pre_v6_derivation_is_not_provably_the_same(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    refined_001 = archive / "refined_subject_masks_runs" / "refined_001"
    (refined_001 / "source_validation_receipt.json").unlink()
    receipt = _publish_shared(
        archive, world["same_derivation_as_first"], bundle_id="bundle_005"
    )
    assert receipt["status"] == "complete"


def test_overlapping_duplicate_publications_only_the_first_to_seal_completes(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The duplicate check runs again at seal under the publication lock."""

    archive = _copy_archive(world["analysis"], tmp_path)
    original = bundle_publication._preflight_immutable_targets  # noqa: SLF001
    nested: dict[str, Any] = {}

    def interleave(root: Any, **kwargs: Any) -> None:
        # The outer publication has passed its pre-import duplicate check; a
        # second publication of the same refinement completes meanwhile.
        if not nested:
            nested["started"] = True
            nested["receipt"] = _publish_shared(
                archive, world["raw_bound"], bundle_id="bundle_003"
            )
        original(root, **kwargs)

    monkeypatch.setattr(bundle_publication, "_preflight_immutable_targets", interleave)
    with pytest.raises(
        RuntimeError, match=_DUPLICATE_MESSAGE.format(bundle="bundle_003")
    ):
        _publish_shared(archive, world["default"], bundle_id="bundle_002")
    monkeypatch.undo()

    assert nested["receipt"]["status"] == "complete"
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    family = root[SUBJECT_MASK_BUNDLE_FAMILY]
    assert family["bundle_002"].attrs["palette_run_completion_status"] == "failed"
    assert family["bundle_003"].attrs["palette_run_completion_status"] == "complete"
    assert validate_subject_mask_bundle_admission(
        analysis_zarr=archive, bundle_id="bundle_003"
    )["status"] == "admitted"


# --- Follow-up review: rechecks after import --------------------------------------


def test_a_referenced_member_selected_during_import_is_refused(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    original = bundle_publication._atomic_import_member  # noqa: SLF001

    def import_then_select(**kwargs: Any) -> Any:
        receipt = original(**kwargs)
        if kwargs["role"] == "presentation_cache":
            zarr.open_group(
                str(archive / "subject_mask_runs"), mode="a", use_consolidated=False
            ).attrs["latest"] = "raw_shared"
        return receipt

    monkeypatch.setattr(bundle_publication, "_atomic_import_member", import_then_select)
    with pytest.raises(
        RuntimeError,
        match=(
            "^Referenced raw member subject_mask_runs/raw_shared changed during "
            "publication: .*selected by family selectors"
        ),
    ):
        _publish_shared(archive, world["default"], bundle_id="bundle_002")
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert "bundle_002" not in root[SUBJECT_MASK_BUNDLE_FAMILY]


def test_a_derivation_summary_changed_during_import_is_refused(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    original = bundle_publication._bundle_derivation_summary  # noqa: SLF001

    def changed_after_import(root_path: Path, manifests: Any) -> Any:
        summary = original(root_path, manifests)
        if Path(root_path) == archive.resolve():
            summary["refined"]["finalization_method"] = "another_method_v9"
        return summary

    monkeypatch.setattr(
        bundle_publication, "_bundle_derivation_summary", changed_after_import
    )
    with pytest.raises(
        RuntimeError,
        match="^Subject-mask bundle derivation summary changed during import\\.$",
    ):
        _publish_shared(archive, world["default"], bundle_id="bundle_002")


def _rewrite_bundle_manifest(
    archive: Path, bundle_id: str, change: Any
) -> dict[str, Any]:
    manifest = copy.deepcopy(_bundle_manifest(archive, bundle_id))
    change(manifest["payload"])
    _install_bundle_manifest(archive, bundle_id, _redigest(manifest))
    return manifest


def test_a_raw_vouched_only_by_another_recordings_bundle_is_refused(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    manifest = _rewrite_bundle_manifest(
        archive,
        "bundle_001",
        lambda payload: payload.update(recording_identity="another_recording"),
    )
    assert validate_subject_mask_bundle_manifest(manifest) == ()
    _assert_refused_without_change(
        archive,
        world["default"],
        match="belongs to no complete subject-mask bundle of this recording\\.$",
    )


def test_a_raw_vouched_only_by_a_grammar_invalid_bundle_is_refused(
    world: dict[str, Any], tmp_path: Path
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    manifest = _rewrite_bundle_manifest(
        archive,
        "bundle_001",
        lambda payload: payload["publication"].update(activation_state="active"),
    )
    assert "subject-mask bundle publication declaration differs" in (
        validate_subject_mask_bundle_manifest(manifest)
    )
    _assert_refused_without_change(
        archive,
        world["default"],
        match="belongs to no complete subject-mask bundle of this recording\\.$",
    )


def test_v6_manifest_without_its_coordinate_contract_is_refused(
    published_v6: dict[str, Any],
) -> None:
    manifest = copy.deepcopy(published_v6["default"][1])
    del manifest["payload"]["cross_binding"]["coordinate_contract"]
    assert "subject-mask bundle v6 lacks its coordinate cross-binding" in (
        validate_subject_mask_bundle_manifest(_redigest(manifest))
    )


# --- Follow-up review: real interrupted activations -------------------------------


def _crash_image_of_activation(
    archive: Path,
    bundle_id: str,
    image: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Copy the archive at the moment a real activation has written its lease
    and readiness flags, then fail it.  The copy is what a crash leaves."""

    original = bundle_publication._validate_live_bundle  # noqa: SLF001
    calls = 0

    def crash(archive_path: Path, *, bundle_id: str) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(archive, image)
            raise RuntimeError("injected crash")
        return original(archive_path, bundle_id=bundle_id)

    with monkeypatch.context() as patch:
        patch.setattr(bundle_publication, "_validate_live_bundle", crash)
        with pytest.raises(RuntimeError, match="injected crash"):
            activate_subject_mask_bundle(analysis_zarr=archive, bundle_id=bundle_id)
    return image


def _raw_bytes_and_attrs(archive: Path) -> tuple[str, dict[str, Any]]:
    identity = _raw_metadata_identity(archive)
    return identity[0], identity[3]


@pytest.mark.parametrize("prior", (SUBJECT_MASK_BUNDLE_READINESS_ABSENT, False))
def test_recovery_of_a_real_interrupted_v6_activation_restores_the_shared_raw(
    world: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prior: object,
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(archive, world["default"], bundle_id="bundle_002")
    if prior is False:
        zarr.open_group(str(archive / RAW), mode="a", use_consolidated=False).attrs[
            SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR
        ] = False
        zarr.consolidate_metadata(str(archive))
    before = _raw_bytes_and_attrs(archive)
    image = _crash_image_of_activation(
        archive, "bundle_002", tmp_path / "image" / "analysis.zarr", monkeypatch
    )

    root = zarr.open_group(str(image), mode="r", use_consolidated=False)
    lease = root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR]
    states = lease[SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD]
    assert states[RAW] == prior
    assert set(states) == {*_v6_paths(), RAW}
    assert root[RAW].attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] is True

    bundle_publication._recover_stale_activation_lease(image)  # noqa: SLF001

    assert _raw_bytes_and_attrs(image) == before
    recovered = zarr.open_group(str(image), mode="r", use_consolidated=False)
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR not in recovered.attrs
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR not in recovered.attrs
    for path in _v6_paths():
        flag = recovered[path].attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR]
        assert flag is False


def test_v6_lease_grammar_refusals(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(archive, world["default"], bundle_id="bundle_002")
    image = _crash_image_of_activation(
        archive, "bundle_002", tmp_path / "image" / "analysis.zarr", monkeypatch
    )
    root = zarr.open_group(str(image), mode="a", use_consolidated=False)
    lease = dict(root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR])
    states = dict(lease[SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD])

    def refused(candidate: dict[str, Any]) -> None:
        root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR] = candidate
        with pytest.raises(RuntimeError, match="malformed stale lease"):
            bundle_publication._recover_stale_activation_lease(image)  # noqa: SLF001

    # A path outside the bundle.
    outside = dict(states)
    outside["refined_subject_masks_runs/refined_001"] = (
        SUBJECT_MASK_BUNDLE_READINESS_ABSENT
    )
    refused({**lease, SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD: outside})
    # A prior state that is neither absent nor boolean.
    refused(
        {
            **lease,
            SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD: {**states, RAW: "maybe"},
        }
    )
    # The superseded grammar: written paths without their prior states.
    old = {
        key: value
        for key, value in lease.items()
        if key != SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD
    }
    refused({**old, "readiness_written_paths": sorted(states)})


def test_recovering_a_pre_v6_owner_activation_leaves_an_active_shared_raw_alone(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(archive, world["default"], bundle_id="bundle_002")
    activate_subject_mask_bundle(analysis_zarr=archive, bundle_id="bundle_002")
    image = _crash_image_of_activation(
        archive, "bundle_001", tmp_path / "image" / "analysis.zarr", monkeypatch
    )
    root = zarr.open_group(str(image), mode="r", use_consolidated=False)
    lease = root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR]
    assert lease["bundle_id"] == "bundle_001"
    assert SUBJECT_MASK_BUNDLE_LEASE_PRIOR_STATES_FIELD not in lease
    raw_before = _raw_metadata_identity(image)

    bundle_publication._recover_stale_activation_lease(image)  # noqa: SLF001

    assert _raw_metadata_identity(image) == raw_before
    recovered = zarr.open_group(str(image), mode="r", use_consolidated=False)
    assert recovered.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR]["bundle_id"] == (
        "bundle_002"
    )
    assert load_recording_subject_mask_coordinate_authority(image).bundle_id == (
        "bundle_002"
    )


def test_activating_a_pre_v6_owner_over_an_active_v6_sharer_keeps_the_shared_raw(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _copy_archive(world["analysis"], tmp_path)
    _publish_shared(archive, world["default"], bundle_id="bundle_002")
    activate_subject_mask_bundle(analysis_zarr=archive, bundle_id="bundle_002")
    raw_before = _raw_metadata_identity(archive)

    with monkeypatch.context() as patch:
        _fail_second_live_validation(patch)
        with pytest.raises(RuntimeError, match="injected activation validation"):
            activate_subject_mask_bundle(analysis_zarr=archive, bundle_id="bundle_001")
    assert _raw_metadata_identity(archive) == raw_before

    authority = activate_subject_mask_bundle(
        analysis_zarr=archive, bundle_id="bundle_001"
    )
    assert authority["bundle_id"] == "bundle_001"
    assert _raw_metadata_identity(archive) == raw_before
