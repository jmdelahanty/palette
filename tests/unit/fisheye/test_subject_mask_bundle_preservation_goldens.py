"""Preservation goldens and characterizations for subject-mask bundles v1-v5.

The frozen bundle manifests and their member manifests under
``tests/fixtures/subject_mask_bundle_preservation`` were produced by real
publications on unmodified source (branch head ``ddf5dafec``), before bundle
manifests could reference an already-published member.  Every published
bundle is admitted only when current code recomputes its cross-binding and
member references exactly, so a change to any digest here would strand every
existing bundle of that version.  Change a golden only through an explicit,
versioned compatibility decision; never to make a refactor pass.

The characterization tests at the end record behaviour that exists today,
including one known defect that a later stage corrects deliberately.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
import zarr

import fisheye.shared.zarr.subject_mask_bundle_publication as bundle_publication
from fisheye.shared.zarr.manifest_digest import (
    canonical_json_bytes,
    canonical_json_sha256,
)
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR,
    SUBJECT_MASK_BUNDLE_FAMILY,
    SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR,
    activate_subject_mask_bundle,
    build_subject_mask_bundle_manifest,
    publish_subject_mask_bundle_candidate,
    validate_subject_mask_bundle_manifest,
)
from fisheye.shared.zarr.subject_mask_bundle_coordinate_authority import (
    SubjectMaskBundleCoordinateAuthorityError,
    load_recording_subject_mask_coordinate_authority,
)
from tests.unit.fisheye import test_subject_mask_bundle_publication as legacy

FROZEN_DIR = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "subject_mask_bundle_preservation"
)

# sha256 of canonical_json_bytes(frozen bundle manifest), its payload digest,
# and canonical_json_sha256 of its cross_binding, per bundle version.
GOLDEN_BUNDLES = {
    2: (
        "74c30353be20e51b2233529d9da1803ddb39c697fbd6c925bcd912337abcd5f6",
        "c83ea3ca327047dab2e4c8b575aa3344cb3f86bf3c6b99fd379ca2b60b8b19e7",
        "eb82850572a4df89cb824667944cbfc325a2c47dc5aea9934755cf5a2f43adb9",
    ),
    3: (
        "528acf879e6c485a47d8ec8bb92ea7d2ca6d86442883a6e5e5763d7854753d26",
        "bd32e2bd1562972717534a785a057ccc9de5c7371273cd80f9734d47e9fe3ddd",
        "5f986613f6ae61d4a3f651103b4e0d8127bca22825cfb52a6bf6968888b04eb5",
    ),
    4: (
        "f46127e009004e74c88dc867852af146cf66869aae6b8fd868792084155ce929",
        "ff762f3a2cbafa6d0cb6148cb57a43cebc3cd262d52d1e64fa9635734af991b8",
        "b99fb59b6f118b13586c91bfb3dc19e8678a592fd31020ec8398f45473cfb28a",
    ),
    5: (
        "ccd814629265796aa7fb3a2c36092e8bc43f32ebd4e568c94742a168c7a0457f",
        "007425ff234adc9bd1636e9d2ee2e8dc7600d4507ff57e84487d01e3476f8d33",
        "85e8b4b52e063c3d371e11c869b01c9b6c289951ef737595959fd9955e069521",
    ),
}
# Bundle v1 is read-compatible only; no current publisher writes it.  Its
# goldens are the v1 cross-binding and manifest rebuilt from the frozen v2
# members and v2 publication inputs.
GOLDEN_V1_CROSS_BINDING_DIGEST = (
    "bf1a908f939f3e50a03c4d27b99b93dd075d8c0a43507696f001052d1efefbd3"
)
GOLDEN_V1_MANIFEST_BYTES_SHA256 = (
    "f0a71f621c9037c2cdeb968d56d85d010cf9d3af6e1cf0381ac6442cd13be312"
)
# sha256 of the canonical bytes of the root authority envelope produced by
# activating a fresh bundle with a fixed clock and owner uuid, with the three
# publication-specific digests replaced by placeholders.
GOLDEN_NORMALIZED_AUTHORITY_ENVELOPE_SHA256 = (
    "8b3d7652b8aa81d4d3dc2179c7c725b9ca85f755ef4d116a5ecbf973f4c49973"
)
_FIXED_ACTIVATION_TIME = "2026-12-21T00:00:00.000000Z"
_FIXED_OWNER = UUID("00000000-0000-4000-8000-000000000001")


def _frozen(version: int) -> dict[str, Any]:
    return json.loads(
        (FROZEN_DIR / f"bundle_v{version}.json").read_text(encoding="utf-8")
    )


def _recomputed_cross_binding(
    document: dict[str, Any], *, version: int
) -> dict[str, object]:
    members = document["member_manifests"]
    return bundle_publication._bundle_cross_binding(  # noqa: SLF001
        raw_manifest=members["raw"],
        refined_manifest=members["refined"],
        quality_manifest=members["quality"],
        refined_run_id=document["bundle_manifest"]["payload"]["members"]["refined"][
            "run_id"
        ],
        cache_manifest=members.get("presentation_cache"),
        schema_version=version,
    )


def _rebuilt_manifest(
    document: dict[str, Any],
    *,
    version: int,
    cross_binding: dict[str, object],
) -> dict[str, object]:
    payload = document["bundle_manifest"]["payload"]
    return build_subject_mask_bundle_manifest(
        bundle_id=payload["bundle_id"],
        recording_identity=payload["recording_identity"],
        members=payload["members"],
        cross_binding=cross_binding,
        import_receipt_digests=payload["import_receipt_digests"],
        metadata_digest=payload["publication"]["metadata_digest"],
        schema_version=version,
    )


@pytest.mark.parametrize("version", (2, 3, 4, 5))
def test_frozen_bundle_manifest_bytes_and_validation_are_preserved(
    version: int,
) -> None:
    document = _frozen(version)
    manifest = document["bundle_manifest"]
    manifest_sha, payload_digest, cross_digest = GOLDEN_BUNDLES[version]

    assert manifest["schema_version"] == version
    assert hashlib.sha256(canonical_json_bytes(manifest)).hexdigest() == manifest_sha
    assert manifest["payload_digest"] == payload_digest
    assert canonical_json_sha256(manifest["payload"]["cross_binding"]) == (
        cross_digest
    )
    assert validate_subject_mask_bundle_manifest(manifest) == ()


@pytest.mark.parametrize("version", (2, 3, 4, 5))
def test_cross_binding_and_manifest_builder_reproduce_frozen_bytes(
    version: int,
) -> None:
    document = _frozen(version)
    manifest = document["bundle_manifest"]
    cross_binding = _recomputed_cross_binding(document, version=version)

    assert cross_binding == manifest["payload"]["cross_binding"]
    assert canonical_json_sha256(cross_binding) == GOLDEN_BUNDLES[version][2]
    rebuilt = _rebuilt_manifest(document, version=version, cross_binding=cross_binding)
    assert canonical_json_bytes(rebuilt) == canonical_json_bytes(manifest)


@pytest.mark.parametrize("version", (2, 3, 4, 5))
def test_member_references_reproduce_frozen_members(version: int) -> None:
    document = _frozen(version)
    members = document["bundle_manifest"]["payload"]["members"]
    for role, reference in members.items():
        assert (
            bundle_publication._member_reference(  # noqa: SLF001
                role=role,
                family=reference["family"],
                run_id=reference["run_id"],
                manifest=document["member_manifests"][role],
            )
            == reference
        )


def test_bundle_v1_cross_binding_and_manifest_bytes_are_preserved() -> None:
    document = _frozen(2)
    cross_binding = _recomputed_cross_binding(document, version=1)
    assert canonical_json_sha256(cross_binding) == GOLDEN_V1_CROSS_BINDING_DIGEST
    rebuilt = _rebuilt_manifest(document, version=1, cross_binding=cross_binding)
    assert (
        hashlib.sha256(canonical_json_bytes(rebuilt)).hexdigest()
        == GOLDEN_V1_MANIFEST_BYTES_SHA256
    )
    assert validate_subject_mask_bundle_manifest(rebuilt) == ()


def _normalized_authority(authority: dict[str, Any]) -> dict[str, Any]:
    normalized = json.loads(json.dumps(authority))
    normalized["bundle_manifest_digest"] = "<bundle_manifest_payload_digest>"
    for member in normalized["members"].values():
        for name in (
            "manifest_payload_digest",
            "manifest_document_digest",
            "logical_content_digest",
        ):
            member[name] = f"<{name}>"
    return normalized


def test_root_authority_envelope_bytes_are_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, receipt = legacy._publish_bundle(tmp_path)  # noqa: SLF001
    monkeypatch.setattr(bundle_publication, "utc_now", lambda: _FIXED_ACTIVATION_TIME)
    monkeypatch.setattr(bundle_publication, "uuid4", lambda: _FIXED_OWNER)

    authority = activate_subject_mask_bundle(
        analysis_zarr=archive, bundle_id="bundle_001"
    )

    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    manifest = root[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_001"].attrs["run_manifest"]
    assert authority["bundle_manifest_digest"] == receipt["bundle_manifest_digest"]
    assert authority["members"] == manifest["payload"]["members"]
    assert root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR] == authority
    assert root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR] == 1
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR not in root.attrs
    assert (
        hashlib.sha256(
            canonical_json_bytes(_normalized_authority(authority))
        ).hexdigest()
        == GOLDEN_NORMALIZED_AUTHORITY_ENVELOPE_SHA256
    )


# --- Characterization of today's refusals ------------------------------------


def test_second_publication_reusing_member_names_is_refused_by_preflight(
    tmp_path: Path,
) -> None:
    """Today a member that already exists can only be imported again by copy.

    A second bundle naming the existing raw run (here, every existing run)
    is refused before any import, so nothing new appears in the archive.
    """

    archive, _receipt = legacy._publish_bundle(tmp_path / "first")  # noqa: SLF001
    raw, refined, quality = legacy._publish_members(  # noqa: SLF001
        tmp_path / "second"
    )
    before = sorted(
        str(path.relative_to(archive)) for path in archive.rglob("zarr.json")
    )

    with pytest.raises(
        FileExistsError,
        match=(
            "^Immutable subject-mask publication targets already exist: "
            "refined_subject_masks_runs/refined_001, "
            "subject_mask_quality_runs/quality_001, subject_mask_runs/raw_001$"
        ),
    ):
        publish_subject_mask_bundle_candidate(
            analysis_zarr=archive,
            recording_identity="recording_001",
            raw_snapshot_root=raw.output_path,
            raw_run_id=raw.run_id,
            refined_snapshot_root=refined.output_path,
            refined_run_id=refined.run_id,
            quality_snapshot_root=quality.output_path,
            quality_run_id=quality.run_id,
            bundle_id="bundle_002",
        )

    after = sorted(
        str(path.relative_to(archive)) for path in archive.rglob("zarr.json")
    )
    assert after == before


def test_member_import_refuses_an_existing_member_behind_the_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The atomic member import independently refuses an occupied run name."""

    archive, _receipt = legacy._publish_bundle(tmp_path / "first")  # noqa: SLF001
    raw, refined, quality = legacy._publish_members(  # noqa: SLF001
        tmp_path / "second"
    )
    monkeypatch.setattr(
        bundle_publication,
        "_preflight_immutable_targets",
        lambda *args, **kwargs: None,
    )

    with pytest.raises(
        FileExistsError,
        match="^Immutable subject-mask member exists: .*/subject_mask_runs/raw_001$",
    ):
        publish_subject_mask_bundle_candidate(
            analysis_zarr=archive,
            recording_identity="recording_001",
            raw_snapshot_root=raw.output_path,
            raw_run_id=raw.run_id,
            refined_snapshot_root=refined.output_path,
            refined_run_id=refined.run_id,
            quality_snapshot_root=quality.output_path,
            quality_run_id=quality.run_id,
            bundle_id="bundle_002",
        )

    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    assert "bundle_002" not in root[SUBJECT_MASK_BUNDLE_FAMILY]


def _coordinate_archive(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """Draft and analysis archive for coordinate-core (v5) bundle publication."""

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
    )
    rec._install_crop_v2(draft)  # noqa: SLF001
    rec._upgrade_workers_to_coordinate_science_v2(draft)  # noqa: SLF001
    contours = rec._install_worker_sampled_contours(  # noqa: SLF001
        draft, refined_runs=refined_runs
    )
    partitions = rec._install_worker_quality_partitions(  # noqa: SLF001
        draft, refined_runs=refined_runs
    )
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
    common = dict(
        analysis_zarr=analysis,
        draft_zarr=draft,
        crop_run="crop_001",
        raw_draft_parent="subject_mask_shard_runs",
        raw_draft_run=raw_runs[0],
        raw_draft_runs=raw_runs,
        refined_draft_run=refined_runs[0],
        refined_draft_runs=refined_runs,
        expected_work_units=tuple(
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
        ),
        core_validation_mode=SubjectMaskCoreValidationMode.PRODUCTION_COMPOSABLE,
        raw_final_layout_unit_packages=raw_packages,
        refined_final_layout_unit_packages=refined_packages,
        require_complete_final_layout_units=True,
        sampled_contour_worker_receipts=contours,
        require_worker_sampled_contours=True,
        sampled_contour_producer_commit="a" * 40,
        quality_partition_roots=partitions,
        require_worker_quality=True,
        quality_partition_producer_commit="b" * 40,
    )
    return analysis, common


def test_known_defect_superseded_bundle_cannot_be_opened_explicitly(
    tmp_path: Path,
) -> None:
    """KNOWN DEFECT, characterized on purpose; a later stage corrects it.

    Activation sets ``subject_mask_bundle_selector_eligible`` on the bundle it
    activates and never clears it on the bundle it replaces.  The explicit
    inactive loader judges "inactive" by that sticky flag instead of by the
    root authority, so after bundle A is activated and bundle B then replaces
    it, opening A by name with ``allow_inactive=True`` is refused.  This was
    observed on a real store (its superseded bundle keeps the flag ``true``).
    The test pins the current behaviour; correcting it is a declared
    enforcement change for a later stage, not part of this one.
    """

    from fisheye.cluster.subject_masks.publish_recording_bundle import (
        publish_recording_subject_mask_bundle,
    )

    analysis, common = _coordinate_archive(tmp_path)
    for suffix in ("a", "b"):
        publish_recording_subject_mask_bundle(
            raw_run=f"raw_{suffix}",
            refined_run=f"refined_{suffix}",
            quality_run=f"quality_{suffix}",
            cache_run=f"cache_{suffix}",
            bundle_id=f"bundle_{suffix}",
            local_output_root=tmp_path / f"outputs_{suffix}",
            quality_scratch_root=tmp_path / f"scratch_{suffix}",
            **common,
        )

    # Never-activated bundles open explicitly as inactive candidates.
    for bundle_id in ("bundle_a", "bundle_b"):
        assert (
            load_recording_subject_mask_coordinate_authority(
                analysis, bundle_id=bundle_id, allow_inactive=True
            ).active
            is False
        )
    activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id="bundle_a")
    activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id="bundle_b")

    root = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    assert root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR]["bundle_id"] == "bundle_b"
    # The sticky flag: bundle A is superseded but still marked selector eligible.
    assert (
        root[f"{SUBJECT_MASK_BUNDLE_FAMILY}/bundle_a"].attrs[
            SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR
        ]
        is True
    )
    assert load_recording_subject_mask_coordinate_authority(analysis).active is True
    with pytest.raises(
        SubjectMaskBundleCoordinateAuthorityError,
        match="^Inactive explicit bundle unexpectedly became selector eligible\\.$",
    ):
        load_recording_subject_mask_coordinate_authority(
            analysis, bundle_id="bundle_a", allow_inactive=True
        )
