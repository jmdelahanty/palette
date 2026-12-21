"""Stage 2: the recording-level publishers in raw reference mode.

Producer to publisher on real Zarr stores.  Two clips' raw and refined
workers (the stage-1 fixtures in ``test_subject_mask_bundle_shared_members``)
are published as bundle 1 through the unchanged recording publisher and
activated, as production is.  The same clips are then refined again under a
recorded eye-assignment method (the eye channels swap; the raw workers and
their receipts are the same) and published as bundle 2 with
``reference_raw_member``: raw is neither materialized nor imported, bundle 2
is manifest v6 and references bundle 1's raw member.  The receipt-composed
publisher is exercised the same way from real clip packages built from those
workers.

The second refinement is the fixture's re-finalization (recorded
eye-assignment policy, swapped eye channels); ``finalize_subject_masks`` is not
run here.
"""

from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

import fisheye.shared.zarr.subject_mask_bundle_publication as bundle_publication
from fisheye.cluster.subject_masks import publish_receipt_composed_bundle as composed
from fisheye.cluster.subject_masks import publish_recording_bundle as recording_module
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_bundle_coordinate_authority import (
    load_recording_subject_mask_coordinate_authority,
)
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR,
    SUBJECT_MASK_BUNDLE_FAMILY,
    SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED,
    SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED,
    activate_subject_mask_bundle,
    read_subject_mask_refined_derivation_from_sidecar,
    validate_subject_mask_bundle_admission,
    validate_subject_mask_bundle_candidate,
)
from fisheye.shared.zarr.subject_mask_core_publication import (
    SubjectMaskCoreValidationMode,
)
from fisheye.shared.zarr.subject_mask_quality_partition import (
    compute_subject_mask_quality_partition,
)
from tests.unit.fisheye import test_subject_mask_bundle_shared_members as sm
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

RAW = sm.RAW
RAW_RUNS = sm.RAW_RUNS
REFINED_RUNS = sm.REFINED_RUNS
WORK_UNITS = sm.WORK_UNITS
COMMIT = "a" * 40
_REWRITE_DRAFT_SURFACES = rb._rewrite_draft_surfaces  # noqa: SLF001


# --- Fixture construction -----------------------------------------------------


def _perturbed_surfaces(draft: Path) -> None:
    """Rewrite the fixture surfaces, then change one raw probability.

    The value changes below the threshold and below the channel maximum, so
    masks and metrics are unchanged but the raw worker's receipt (and so the
    raw evidence a refinement binds) differs: a different raw prediction set.
    """

    _REWRITE_DRAFT_SURFACES(draft)
    root = zarr.open_group(str(draft), mode="a", use_consolidated=False)
    probabilities = root["subject_mask_shard_runs/raw_clip_a/mask_probs_roi"]
    values = np.asarray(probabilities[...])
    # Row 0, eyes_union channel: a zero pixel in a channel whose maximum is 255.
    plane = values[0, 1]
    low = np.argwhere(plane == 0)[0]
    assert int(plane.max()) == 255
    values[0, 1, low[0], low[1]] = 1
    probabilities[...] = values


def _foreign_draft(root: Path) -> dict[str, Any]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rb, "_rewrite_draft_surfaces", _perturbed_surfaces)
        return sm._prepared_draft(  # noqa: SLF001
            root, swap_refined_eyes=True, record_eye_assignment=True
        )


def _quality_partitions(draft: Path, *, producer_commit: str) -> tuple[Path, ...]:
    """Default-recipe worker quality partitions under one producer commit.

    The receipt-composed publisher binds every clip's evidence to one commit.
    """

    root = zarr.open_group(str(draft), mode="r", use_consolidated=False)
    destination_root = draft.parent / f"quality_partitions_{producer_commit[:4]}"
    destination_root.mkdir()
    crop = root["crop_runs/crop_001"]
    paths: list[Path] = []
    for index, refined_name in enumerate(REFINED_RUNS):
        run = root[f"refined_subject_masks_runs/{refined_name}"]
        binding = run.attrs["subject_mask_worker_semantic_receipt_binding"]
        receipt = json.loads((draft / binding["relative_path"]).read_text())
        rows = np.asarray(run["source_crop_row_ids"][:], dtype=np.int64)
        frames = np.asarray(crop["source_acquisition_frame_index"][rows], dtype=np.int64)

        class _QualityRun(dict[str, object]):
            pass

        quality_run = _QualityRun(
            masks_roi=run["masks_roi"],
            available_channels=run["available_channels"],
            instance_key=crop["instance_key"][rows],
        )
        quality_run.path = run.path  # type: ignore[attr-defined]
        quality_run.attrs = run.attrs  # type: ignore[attr-defined]
        destination = destination_root / refined_name
        compute_subject_mask_quality_partition(
            quality_run,
            source_acquisition_frame_index=frames,
            global_start_row=int(rows[0]),
            global_frame_start=int(frames.min()),
            global_frame_stop=int(frames.max()) + 1,
            work_unit_id=WORK_UNITS[index]["work_unit_id"],
            work_unit_index=index,
            source_worker_receipt=receipt,
            producer_commit=producer_commit,
            destination=destination,
            compute_workers=1,
            source_compute_block_bytes=512,
            receipt_unit_rows=2,
        )
        paths.append(destination)
    return tuple(paths)


def _clip_packages(draft: dict[str, Any], *, name: str) -> tuple[Path, ...]:
    """Real clip packages (the finalizer's grammar) from the draft's workers."""

    draft_path = Path(draft["draft"])
    partitions = _quality_partitions(draft_path, producer_commit=COMMIT)
    packages: list[Path] = []
    for index, refined_name in enumerate(REFINED_RUNS):
        payload = draft_path.parent / f"{name}_payload_{index}"
        run_dir = payload / "refined_subject_masks_runs" / refined_name
        shutil.copytree(
            draft_path / "refined_subject_masks_runs" / refined_name, run_dir
        )
        evidence = payload / "publication_evidence"
        shutil.copytree(draft["raw_packages"][index], evidence / "raw_final_layout_unit")
        shutil.copytree(
            draft["refined_packages"][index], evidence / "refined_final_layout_unit"
        )
        shutil.copy2(draft["contours"][index], evidence / "sampled_contour_receipt.json")
        shutil.copytree(partitions[index], evidence / "quality_partition")
        unit = WORK_UNITS[index]
        (payload / "package.json").write_text(
            json.dumps(
                {
                    "schema_id": composed.PACKAGE_SCHEMA_ID,
                    "package_completion_status": "complete",
                    "run_group_path": f"refined_subject_masks_runs/{refined_name}",
                    "publication_evidence": {
                        "schema_id": "palette.subject_mask.clip_publication_evidence",
                        "schema_version": 1,
                        "producer_commit": COMMIT,
                        "work_unit_id": unit["work_unit_id"],
                        "work_unit_index": unit["work_unit_index"],
                        "source_clip_id": unit["source_clip_id"],
                        "source_clip_index": unit["source_clip_index"],
                        "global_frame_interval": {
                            "start_frame": unit["frame_start"],
                            "stop_frame": unit["frame_stop"],
                        },
                        "global_row_interval": {
                            "start_row": unit["row_start"],
                            "stop_row": unit["row_stop"],
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        package = draft_path.parent / f"{name}_clip_{index}.tar.gz"
        with tarfile.open(package, "w:gz") as handle:
            handle.add(run_dir, arcname=f"refined_subject_masks_runs/{refined_name}")
            handle.add(evidence, arcname="publication_evidence")
            handle.add(payload / "package.json", arcname="package.json")
        packages.append(package)
    return tuple(packages)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    base = tmp_path_factory.mktemp("reference_mode")
    first = sm._prepared_draft(base / "first", swap_refined_eyes=False)  # noqa: SLF001
    second = sm._prepared_draft(  # noqa: SLF001
        base / "second", swap_refined_eyes=True, record_eye_assignment=True
    )
    foreign = _foreign_draft(base / "foreign")
    # Bundle 1, published and activated as production is.
    analysis = sm._analysis(base / "first" / "analysis.zarr")  # noqa: SLF001
    sm._recording_publication(  # noqa: SLF001
        first,
        analysis=analysis,
        suffix="001",
        raw_run="raw_shared",
        outputs=base / "outputs_001",
    )
    activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id="bundle_001")
    # The receipt-composed archive holds the raw shard runs, as a clipped
    # recording's archive does, and is published from clip packages.
    clipped = sm._analysis(base / "clipped" / "analysis.zarr")  # noqa: SLF001
    shutil.copytree(
        Path(first["draft"]) / "subject_mask_shard_runs",
        clipped / "subject_mask_shard_runs",
    )
    return {
        "analysis": analysis,
        "clipped": clipped,
        "first": first,
        "second": second,
        "foreign": foreign,
        "first_packages": _clip_packages(first, name="first"),
        "second_packages": _clip_packages(second, name="second"),
        "foreign_packages": _clip_packages(foreign, name="foreign"),
    }


def _reference_publication(
    draft: dict[str, Any],
    *,
    archive: Path,
    suffix: str,
    outputs: Path,
    raw_bound_quality: bool = False,
    **overrides: Any,
) -> dict[str, object]:
    kwargs: dict[str, Any] = {
        "analysis_zarr": archive,
        "draft_zarr": draft["draft"],
        "crop_run": "crop_001",
        "raw_draft_parent": "subject_mask_shard_runs",
        "raw_draft_run": RAW_RUNS[0],
        "raw_draft_runs": RAW_RUNS,
        "refined_draft_run": REFINED_RUNS[0],
        "refined_draft_runs": REFINED_RUNS,
        "refined_run": f"refined_{suffix}",
        "quality_run": f"quality_{suffix}",
        "cache_run": f"cache_{suffix}",
        "bundle_id": f"bundle_{suffix}",
        "local_output_root": outputs,
        "quality_scratch_root": outputs.parent / f"{outputs.name}_scratch",
        "expected_work_units": WORK_UNITS,
        "core_validation_mode": SubjectMaskCoreValidationMode.PRODUCTION_COMPOSABLE,
        "refined_final_layout_unit_packages": draft["refined_packages"],
        "require_complete_final_layout_units": True,
        "sampled_contour_worker_receipts": draft["contours"],
        "require_worker_sampled_contours": True,
        "sampled_contour_producer_commit": "a" * 40,
        "quality_partition_roots": (
            draft["raw_bound_partitions"]
            if raw_bound_quality
            else draft["default_partitions"]
        ),
        "require_worker_quality": True,
        "quality_partition_producer_commit": "b" * 40,
        "quality_recipe": rb.RAW_ID if raw_bound_quality else None,
        "reference_raw_member": "raw_shared",
    }
    kwargs.update(overrides)
    return recording_module.publish_recording_subject_mask_bundle(**kwargs)


def _root_authority(archive: Path) -> object:
    return zarr.open_group(str(archive), mode="r", use_consolidated=False).attrs.get(
        SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR
    )


def _raw_runs(archive: Path) -> list[str]:
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    return sorted(root["subject_mask_runs"].group_keys())


# --- Recording publisher: happy path -----------------------------------------


def test_reference_mode_publishes_a_second_derivation_without_touching_raw(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = sm._copy_archive(world["analysis"], tmp_path)  # noqa: SLF001
    raw_before = sm._tree_identity(archive / RAW)  # noqa: SLF001
    authority_before = _root_authority(archive)
    first = sm._bundle_manifest(archive, "bundle_001")  # noqa: SLF001
    core_kinds: list[str] = []
    quality_raw_sources: list[tuple[Path, str]] = []
    original_core = recording_module.publish_selector_ineligible_subject_mask_core_snapshot
    original_quality = (
        recording_module.publish_selector_ineligible_subject_mask_quality_snapshot
    )

    def spy_core(arrays: Any, **kwargs: Any) -> Any:
        core_kinds.append(kwargs["kind"])
        return original_core(arrays, **kwargs)

    def spy_quality(*args: Any, **kwargs: Any) -> Any:
        array = kwargs["raw_source_arrays"]["mask_probs_roi"]
        quality_raw_sources.append(
            (Path(array.store_path.store.root), str(array.store_path.path))
        )
        return original_quality(*args, **kwargs)

    monkeypatch.setattr(
        recording_module,
        "publish_selector_ineligible_subject_mask_core_snapshot",
        spy_core,
    )
    monkeypatch.setattr(
        recording_module,
        "publish_selector_ineligible_subject_mask_quality_snapshot",
        spy_quality,
    )
    outputs = tmp_path / "outputs_002"

    result = _reference_publication(
        world["second"],
        archive=archive,
        suffix="002",
        outputs=outputs,
        raw_bound_quality=True,
    )

    # Raw was neither materialized nor imported, and no file of it changed.
    assert core_kinds == ["refined_dense_core"]
    assert not (outputs / "raw.zarr").exists()
    assert sm._tree_identity(archive / RAW) == raw_before  # noqa: SLF001
    assert _raw_runs(archive) == ["raw_shared"]
    # Quality read raw from the archive member itself.
    assert quality_raw_sources == [
        (archive.resolve(), "subject_mask_runs/raw_shared/mask_probs_roi")
    ]
    raw_digest = sm._raw_digest(archive)  # noqa: SLF001
    assert result["raw_manifest_digest"] == raw_digest
    assert result["raw_member_acquisition"] == "referenced"
    reference = result["raw_reference"]
    assert reference["raw_run_id"] == "raw_shared"
    assert reference["manifest_payload_digest"] == raw_digest
    assert reference["owner_bundle_ids"] == ["bundle_001"]
    assert reference["content_verification"] == (
        SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED
    )
    assert reference["local_raw_materialized"] is False
    assert reference["raw_imported"] is False
    execution = result["publication_execution"]
    assert execution["raw_phase_seconds"] is None
    assert execution["raw_final_layout_unit_adoption"] is None
    assert result["bundle"]["member_acquisition"]["raw"] == "referenced"
    assert set(result["bundle"]["import_receipts"]) == {
        "refined",
        "quality",
        "presentation_cache",
    }

    manifest = sm._bundle_manifest(archive, "bundle_002")  # noqa: SLF001
    payload = manifest["payload"]
    assert manifest["schema_version"] == 6
    assert payload["member_acquisition"]["raw"] == "referenced"
    assert payload["members"]["raw"] == first["payload"]["members"]["raw"]
    assert payload["reference_verification"]["members"]["raw"]["content"] == (
        SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_DECODED
    )
    # Quality is bound to the archive raw exactly as an imported raw would be.
    raw_source = payload["cross_binding"]["quality_raw_source"]
    assert raw_source["raw_run_id"] == "raw_shared"
    assert raw_source["raw_manifest_payload_digest"] == raw_digest
    assert raw_source["refined_raw_core_bound"] is True
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    quality_manifest = root["subject_mask_quality_runs/quality_002"].attrs[
        "run_manifest"
    ]
    snapshot = quality_manifest["payload"]["source_raw_subject_mask_snapshot"]
    assert snapshot["run_name"] == "raw_shared"
    assert snapshot["manifest_payload_digest"] == raw_digest
    refined_raw_core = root["refined_subject_masks_runs/refined_002"].attrs[
        "run_manifest"
    ]["payload"]["coordinate_dependencies"]["document"]["raw_core"]
    assert refined_raw_core["run_id"] == "raw_shared"
    assert refined_raw_core["manifest_payload_digest"] == raw_digest

    # B validates and opens explicitly as an inactive candidate.
    for bundle_id in ("bundle_001", "bundle_002"):
        assert validate_subject_mask_bundle_candidate(
            analysis_zarr=archive, bundle_id=bundle_id
        )["status"] == "valid"
        assert validate_subject_mask_bundle_admission(
            analysis_zarr=archive, bundle_id=bundle_id
        )["status"] == "admitted"
    candidate = load_recording_subject_mask_coordinate_authority(
        archive, bundle_id="bundle_002", allow_inactive=True
    )
    assert candidate.active is False
    assert candidate.raw_run_path == RAW
    # A is still the active bundle and opens by default.
    assert _root_authority(archive) == authority_before
    active = load_recording_subject_mask_coordinate_authority(archive)
    assert active.bundle_id == "bundle_001"
    assert active.active is True

    # B's derivation differs from A's (A, pre-v6, is read from its sidecar).
    summary = payload["derivation_summary"]["refined"]
    first_refined = root[first["payload"]["members"]["refined"]["run_path"]].attrs[
        "run_manifest"
    ]
    first_derivation = read_subject_mask_refined_derivation_from_sidecar(
        archive, first_refined
    )
    recorded = {
        "assignment_method": sm.EYE_ASSIGNMENT_METHOD,
        "assignment_parameters_digest": canonical_json_sha256(
            sm.EYE_ASSIGNMENT_PARAMETERS
        ),
    }
    assert summary["eye_assignment"] == {"eye_left": recorded, "eye_right": recorded}
    assert first_derivation["eye_assignment"] != summary["eye_assignment"]
    assert payload["derivation_summary"]["prediction_set"]["raw_run_id"] == (
        "raw_shared"
    )
    assert payload["members"]["refined"]["logical_content_digest"] != (
        first["payload"]["members"]["refined"]["logical_content_digest"]
    )
    assert sm._tree_identity(archive / RAW) == raw_before  # noqa: SLF001


# --- Recording publisher: refusals before any local work ---------------------


def _forbid_local_work(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("local subject-mask work started before refusal")

    for name in (
        "publish_selector_ineligible_subject_mask_core_snapshot",
        "publish_selector_ineligible_subject_mask_quality_snapshot",
        "publish_selector_ineligible_subject_mask_sampled_contours",
        "_refined_shard_collection",
        "_raw_shard_collection",
    ):
        monkeypatch.setattr(recording_module, name, forbidden)


def _set_root_recording_id(archive: Path, value: str) -> None:
    zarr.open_group(str(archive), mode="a", use_consolidated=False).attrs[
        "recording_id"
    ] = value
    # Rewriting root attributes drops the inline consolidated block.
    zarr.consolidate_metadata(str(archive))


def _fail_bundle_001(archive: Path, _value: str) -> None:
    zarr.open_group(
        str(archive / SUBJECT_MASK_BUNDLE_FAMILY / "bundle_001"),
        mode="a",
        use_consolidated=False,
    ).attrs["palette_run_completion_status"] = "failed"


@pytest.mark.parametrize(
    ("case", "mutate", "draft_key", "overrides", "error", "match"),
    (
        (
            "wrong_raw_run",
            None,
            "second",
            {"reference_raw_member": "raw_missing"},
            RuntimeError,
            "^Referenced raw member subject_mask_runs/raw_missing does not exist",
        ),
        (
            "raw_of_another_recording",
            _set_root_recording_id,
            "second",
            {},
            RuntimeError,
            "belongs to no complete subject-mask bundle of this recording",
        ),
        (
            "raw_not_in_a_complete_bundle",
            _fail_bundle_001,
            "second",
            {},
            RuntimeError,
            "belongs to no complete subject-mask bundle of this recording",
        ),
        (
            "packages_finalized_from_another_raw",
            None,
            "foreign",
            {},
            RuntimeError,
            "^Refined draft 'refined_clip_a' was not finalized from Referenced raw "
            "member subject_mask_runs/raw_shared",
        ),
        (
            "pinned_digest_differs",
            None,
            "second",
            {"reference_raw_manifest_payload_digest": "0" * 64},
            RuntimeError,
            "manifest payload digest differs from the digest the caller supplied",
        ),
        (
            "raw_drafts_are_not_its_workers",
            None,
            "second",
            {"raw_draft_runs": ("raw_clip_a",)},
            RuntimeError,
            "was assembled from workers",
        ),
        (
            "new_member_name_exists",
            None,
            "second",
            {"refined_run": "refined_001"},
            FileExistsError,
            "^Immutable subject-mask publication targets already exist: "
            "refined_subject_masks_runs/refined_001$",
        ),
    ),
)
def test_reference_mode_refuses_before_any_local_output(
    world: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    mutate: Any,
    draft_key: str,
    overrides: dict[str, Any],
    error: type[Exception],
    match: str,
) -> None:
    archive = sm._copy_archive(world["analysis"], tmp_path)  # noqa: SLF001
    if mutate is not None:
        mutate(archive, "another_recording")
    names = sm._member_names(archive)  # noqa: SLF001
    raw_before = sm._tree_identity(archive / RAW)  # noqa: SLF001
    _forbid_local_work(monkeypatch)
    outputs = tmp_path / f"outputs_{case}"

    with pytest.raises(error, match=match):
        _reference_publication(
            world[draft_key],
            archive=archive,
            suffix="002",
            outputs=outputs,
            **overrides,
        )

    assert not outputs.exists()
    assert sm._member_names(archive) == names  # noqa: SLF001
    assert sm._tree_identity(archive / RAW) == raw_before  # noqa: SLF001


@pytest.mark.parametrize(
    ("overrides", "match"),
    (
        ({"raw_run": "raw_other"}, "raw_run must be omitted or equal"),
        (
            {"raw_final_layout_unit_packages": ("unused",)},
            "raw final-layout packages must not be supplied",
        ),
        (
            {
                "cache_run": None,
                "sampled_contour_worker_receipts": (),
                "require_worker_sampled_contours": False,
            },
            "requires --cache-run",
        ),
        (
            {"coordinate_contract_policy": "legacy_allow_missing"},
            "requires the crop-v2 coordinate contract",
        ),
        (
            {"referenced_raw_content_verification": "none"},
            "referenced_raw_content_verification must be one of",
        ),
        (
            {
                "reference_raw_member": None,
                "raw_run": "raw_shared",
                "reference_raw_manifest_payload_digest": "0" * 64,
            },
            "requires reference_raw_member",
        ),
        ({"reference_raw_member": None}, "^raw_run is required"),
    ),
)
def test_reference_mode_argument_refusals(
    world: dict[str, Any],
    tmp_path: Path,
    overrides: dict[str, Any],
    match: str,
) -> None:
    outputs = tmp_path / "outputs"
    with pytest.raises(ValueError, match=match):
        _reference_publication(
            world["second"],
            archive=world["analysis"],
            suffix="002",
            outputs=outputs,
            **overrides,
        )
    assert not outputs.exists()


# --- Recording publisher: retry after a failed publication -------------------


def test_rerun_after_a_failure_before_import_reuses_the_names(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = sm._copy_archive(world["analysis"], tmp_path)  # noqa: SLF001
    names = sm._member_names(archive)  # noqa: SLF001
    raw_before = sm._tree_identity(archive / RAW)  # noqa: SLF001

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("injected cache failure")

    with monkeypatch.context() as patch:
        patch.setattr(
            recording_module,
            "publish_selector_ineligible_subject_mask_sampled_contours",
            fail,
        )
        with pytest.raises(RuntimeError, match="injected cache failure"):
            _reference_publication(
                world["second"],
                archive=archive,
                suffix="002",
                outputs=tmp_path / "outputs_failed",
            )
    assert sm._member_names(archive) == names  # noqa: SLF001

    result = _reference_publication(
        world["second"],
        archive=archive,
        suffix="002",
        outputs=tmp_path / "outputs_retry",
    )

    assert result["status"] == "complete"
    assert result["bundle"]["bundle_id"] == "bundle_002"
    assert sm._tree_identity(archive / RAW) == raw_before  # noqa: SLF001
    assert "quality_raw_source" not in (
        sm._bundle_manifest(archive, "bundle_002")["payload"]["cross_binding"]  # noqa: SLF001
    )


def test_rerun_after_a_failed_seal_succeeds_under_fresh_names(
    world: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = sm._copy_archive(world["analysis"], tmp_path)  # noqa: SLF001
    raw_before = sm._tree_identity(archive / RAW)  # noqa: SLF001

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("injected final-gate failure")

    with monkeypatch.context() as patch:
        patch.setattr(bundle_publication, "_validate_persisted_members", fail)
        with pytest.raises(RuntimeError, match="injected final-gate failure"):
            _reference_publication(
                world["second"],
                archive=archive,
                suffix="002",
                outputs=tmp_path / "outputs_failed",
            )
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert root[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_002"].attrs[
        "palette_run_completion_status"
    ] == "failed"
    # The same names are refused early now (the failed attempt's members are
    # retained by policy); fresh names succeed.
    with pytest.raises(FileExistsError, match="already exist"):
        _reference_publication(
            world["second"],
            archive=archive,
            suffix="002",
            outputs=tmp_path / "outputs_same_names",
        )
    assert not (tmp_path / "outputs_same_names").exists()
    result = _reference_publication(
        world["second"],
        archive=archive,
        suffix="003",
        outputs=tmp_path / "outputs_retry",
    )
    assert result["status"] == "complete"
    assert sm._tree_identity(archive / RAW) == raw_before  # noqa: SLF001
    assert _raw_runs(archive) == ["raw_shared"]


# --- Recording publisher CLI -------------------------------------------------


def _cli_args(*extra: str) -> list[str]:
    return [
        "--analysis-zarr",
        "/archive.zarr",
        "--draft-zarr",
        "/draft.zarr",
        "--crop-run",
        "crop_001",
        "--raw-draft-run",
        "raw_clip_a",
        "--refined-draft-run",
        "refined_clip_a",
        "--refined-run",
        "refined_002",
        "--quality-run",
        "quality_002",
        "--cache-run",
        "cache_002",
        "--bundle-id",
        "bundle_002",
        "--local-output-root",
        "/out",
        "--quality-scratch-root",
        "/scratch",
        *extra,
    ]


def test_cli_passes_reference_options_only_when_given(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict[str, Any]] = []

    def fake(**kwargs: Any) -> dict[str, object]:
        calls.append(kwargs)
        return {"status": "complete"}

    monkeypatch.setattr(
        recording_module, "publish_recording_subject_mask_bundle", fake
    )
    assert recording_module.main(_cli_args("--raw-run", "raw_002")) == 0
    assert calls[-1]["raw_run"] == "raw_002"
    assert not {
        "reference_raw_member",
        "reference_raw_manifest_payload_digest",
        "referenced_raw_content_verification",
    } & set(calls[-1])

    assert recording_module.main(
        _cli_args(
            "--reference-raw-member",
            "raw_shared",
            "--reference-raw-manifest-digest",
            "1" * 64,
            "--referenced-raw-content-verification",
            SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED,
        )
    ) == 0
    assert calls[-1]["raw_run"] is None
    assert calls[-1]["reference_raw_member"] == "raw_shared"
    assert calls[-1]["reference_raw_manifest_payload_digest"] == "1" * 64
    assert calls[-1]["referenced_raw_content_verification"] == (
        SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED
    )
    capsys.readouterr()


# --- Receipt-composed publisher ----------------------------------------------


def _composed(
    archive: Path,
    packages: tuple[Path, ...],
    *,
    suffix: str,
    outputs: Path,
    **options: Any,
) -> dict[str, object]:
    return composed.publish_receipt_composed_bundle(
        analysis_zarr=archive,
        crop_run="crop_001",
        raw_draft_runs=RAW_RUNS,
        refined_package_paths=packages,
        refined_run=f"refined_{suffix}",
        quality_run=f"quality_{suffix}",
        cache_run=f"cache_{suffix}",
        bundle_id=f"bundle_{suffix}",
        producer_commit=COMMIT,
        local_output_root=outputs,
        quality_scratch_root=outputs.parent / f"{outputs.name}_scratch",
        core_physical_unit_workers=1,
        package_extract_workers=1,
        **options,
    )


@pytest.fixture(scope="module")
def clipped_archive(
    world: dict[str, Any], tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Bundle 1 published from clip packages through the unchanged path."""

    base = tmp_path_factory.mktemp("clipped_bundle_001")
    archive = sm._copy_archive(world["clipped"], base)  # noqa: SLF001
    result = _composed(
        archive,
        world["first_packages"],
        suffix="001",
        outputs=base / "outputs_001",
        raw_run="raw_shared",
    )
    assert result["status"] == "complete"
    assert "raw_reference" not in result
    assert "raw_final_layout_units" not in result["package_extraction"]
    assert sm._bundle_manifest(archive, "bundle_001")["schema_version"] == 4  # noqa: SLF001
    return archive


def test_receipt_composed_reference_mode_from_real_clip_packages(
    world: dict[str, Any], clipped_archive: Path, tmp_path: Path
) -> None:
    archive = sm._copy_archive(clipped_archive, tmp_path)  # noqa: SLF001
    raw_before = sm._tree_identity(archive / RAW)  # noqa: SLF001
    shards_before = sm._tree_identity(  # noqa: SLF001
        archive / "subject_mask_shard_runs"
    )
    outputs = tmp_path / "outputs_002"

    result = _composed(
        archive,
        world["second_packages"],
        suffix="002",
        outputs=outputs,
        reference_raw_member="raw_shared",
        referenced_raw_content_verification=(
            SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED
        ),
    )

    assert result["status"] == "complete"
    assert result["raw_member_acquisition"] == "referenced"
    assert result["raw_reference"]["owner_bundle_ids"] == ["bundle_001"]
    assert result["raw_reference"]["content_verification"] == (
        SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED
    )
    extraction = result["package_extraction"]
    assert extraction["raw_final_layout_units"] == (
        "required_not_extracted_raw_member_referenced_v1"
    )
    assert extraction["raw_final_layout_unit_bytes_not_extracted"] > 0
    assert result["referenced_raw_archive_preflight_seconds"] >= 0
    phases = [
        phase["name"]
        for phase in result["receipt_composed_runtime_telemetry"]["phases"]
    ]
    assert phases[0] == "referenced_raw_archive_preflight"
    assert not (outputs / "raw.zarr").exists()
    assert sm._tree_identity(archive / RAW) == raw_before  # noqa: SLF001
    assert sm._tree_identity(  # noqa: SLF001
        archive / "subject_mask_shard_runs"
    ) == shards_before
    assert _raw_runs(archive) == ["raw_shared"]
    manifest = sm._bundle_manifest(archive, "bundle_002")  # noqa: SLF001
    assert manifest["schema_version"] == 6
    assert manifest["payload"]["member_acquisition"]["raw"] == "referenced"
    assert manifest["payload"]["reference_verification"]["members"]["raw"][
        "content"
    ] == SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED
    assert validate_subject_mask_bundle_candidate(
        analysis_zarr=archive, bundle_id="bundle_002"
    )["status"] == "valid"
    assert load_recording_subject_mask_coordinate_authority(
        archive, bundle_id="bundle_002", allow_inactive=True
    ).active is False


def test_receipt_composed_reference_mode_refusals(
    world: dict[str, Any], clipped_archive: Path, tmp_path: Path
) -> None:
    archive = sm._copy_archive(clipped_archive, tmp_path)  # noqa: SLF001
    names = sm._member_names(archive)  # noqa: SLF001
    raw_before = sm._tree_identity(archive / RAW)  # noqa: SLF001

    # Archive-side refusal: before the output root, extraction or assembly.
    outputs = tmp_path / "outputs_missing"
    with pytest.raises(RuntimeError, match="raw_missing does not exist"):
        _composed(
            archive,
            world["second_packages"],
            suffix="002",
            outputs=outputs,
            reference_raw_member="raw_missing",
        )
    assert not outputs.exists()

    # Packages finalized from another raw: refused after extraction, before
    # any local member is assembled or materialized.
    outputs = tmp_path / "outputs_foreign"
    with pytest.raises(RuntimeError, match="was not finalized from"):
        _composed(
            archive,
            world["foreign_packages"],
            suffix="002",
            outputs=outputs,
            reference_raw_member="raw_shared",
        )
    assert sorted(path.name for path in outputs.iterdir()) == []

    assert sm._member_names(archive) == names  # noqa: SLF001
    assert sm._tree_identity(archive / RAW) == raw_before  # noqa: SLF001

    # A rerun with a fresh output root after these refusals succeeds.
    result = _composed(
        archive,
        world["second_packages"],
        suffix="002",
        outputs=tmp_path / "outputs_retry",
        reference_raw_member="raw_shared",
        referenced_raw_content_verification=(
            SUBJECT_MASK_BUNDLE_REFERENCED_CONTENT_SKIPPED
        ),
    )
    assert result["status"] == "complete"
