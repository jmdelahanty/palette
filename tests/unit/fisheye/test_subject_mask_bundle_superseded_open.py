"""An explicitly named, superseded subject-mask bundle stays openable.

Enforcement correction.  Activation sets ``subject_mask_bundle_selector_eligible``
on a bundle and never clears it when a later activation replaces the root
``subject_mask_authority``.  Before the correction the strict coordinate
loader refused every non-active bundle whose flag was not ``False``, so a
bundle that had been the authority could no longer be opened by name, and
runs sealed to it stopped re-verifying.  (The characterization test for that
refusal passed on the unmodified source and was converted into
``test_superseded_bundle_opens_by_name_only_with_inactive_option``.)

The loader now opens a ready-flagged non-active bundle only when the
activation protocol state proves it was superseded; a flag with no such
evidence, an unfinished activation lease, or an inconsistent authority chain
is still refused.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import zarr

from fisheye.analysis.subject_shape_storage import (
    SUBJECT_SHAPE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
    SUBJECT_SHAPE_ACCESS_AWARE_SUPPORTED_PROFILE_ID,
)
from fisheye.analysis_workflows.materializers.subject_shape import (
    build_subject_shape_materialization_plan,
    materialize_subject_shape,
)
from fisheye.cluster.subject_masks.publish_recording_bundle import (
    publish_recording_subject_mask_bundle,
)
from fisheye.shared.subject_shape_coordinate_publication import (
    load_persisted_subject_shape_coordinate_publication,
)
from fisheye.shared.zarr import subject_mask_bundle_publication as bundle_publication
from fisheye.shared.zarr.subject_mask_bundle_coordinate_authority import (
    SubjectMaskBundleCoordinateAuthorityError,
    load_recording_subject_mask_coordinate_authority,
)
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_ACTIVATION_POLICY,
    SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR,
    SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE,
    SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR,
    activate_subject_mask_bundle,
)
from fisheye.shared.zarr_helpers import (
    consolidate_metadata_capture_expected_warnings,
)
from tests.unit.fisheye.test_subject_mask_recording_bundle_publication import (
    _draft,
    _install_crop_v2,
    _install_source_camera_authorities,
    _upgrade_workers_to_coordinate_science_v2,
)

_FAMILY = "subject_mask_bundle_runs"
_WORK_UNITS = (
    {
        "work_unit_id": "pytest_collection:clip_0",
        "work_unit_index": 0,
        "source_clip_id": "clip_0",
        "source_clip_index": 0,
        "frame_start": 0,
        "frame_stop": 2,
        "row_start": 0,
        "row_stop": 2,
    },
    {
        "work_unit_id": "pytest_collection:clip_2",
        "work_unit_index": 1,
        "source_clip_id": "clip_2",
        "source_clip_index": 1,
        "frame_start": 2,
        "frame_stop": 4,
        "row_start": 2,
        "row_stop": 4,
    },
)
_NO_EVIDENCE = "without evidence that it was ever the subject-mask authority"
_SHAPE_KWARGS: dict[str, Any] = {
    "components": ("subject_body", "swim_bladder", "eye_left", "eye_right"),
    "block_rows": 2,
    "output_shard_rows": 4,
    "execution_backend": "serial_driver",
    "scheduler": "single-threaded",
    "num_workers": 1,
    "shard_copy_workers": 1,
    "native_threads": 1,
}


def _recording(tmp_path: Path) -> tuple[Path, Path]:
    draft = _draft(
        tmp_path,
        raw_parent="subject_mask_shard_runs",
        raw_slices={"raw_clip_a": slice(0, 2), "raw_clip_b": slice(2, 4)},
        refined_slices={
            "refined_clip_a": slice(0, 2),
            "refined_clip_b": slice(2, 4),
        },
    )
    _install_crop_v2(draft)
    _upgrade_workers_to_coordinate_science_v2(draft)
    analysis = tmp_path / "analysis_superseded.zarr"
    root = zarr.open_group(str(analysis), mode="w", zarr_format=3)
    root.attrs["recording_id"] = "crop_manifest_test"
    _install_source_camera_authorities(root, archive_path=analysis)
    _install_crop_v2(analysis)
    return draft, analysis


def _publish(tmp_path: Path, draft: Path, analysis: Path, name: str) -> str:
    bundle_id = f"bundle_{name}"
    result = publish_recording_subject_mask_bundle(
        analysis_zarr=analysis,
        draft_zarr=draft,
        crop_run="crop_001",
        raw_draft_parent="subject_mask_shard_runs",
        raw_draft_run="raw_clip_a",
        raw_draft_runs=("raw_clip_a", "raw_clip_b"),
        refined_draft_run="refined_clip_a",
        refined_draft_runs=("refined_clip_a", "refined_clip_b"),
        raw_run=f"raw_{name}",
        refined_run=f"refined_{name}",
        quality_run=f"quality_{name}",
        bundle_id=bundle_id,
        local_output_root=tmp_path / f"outputs_{name}",
        quality_scratch_root=tmp_path / f"quality_scratch_{name}",
        expected_work_units=_WORK_UNITS,
    )
    assert result["status"] == "complete"
    return bundle_id


def _open(analysis: Path, bundle_id: str | None = None, **kwargs: Any) -> Any:
    return load_recording_subject_mask_coordinate_authority(
        analysis, bundle_id=bundle_id, **kwargs
    )


def _set_root_attrs(analysis: Path, **changes: Any) -> None:
    root = zarr.open_group(str(analysis), mode="a", use_consolidated=False)
    attrs = dict(root.attrs)
    for name, value in changes.items():
        if value is None:
            attrs.pop(name, None)
        else:
            attrs[name] = value
    root.attrs.put(attrs)
    consolidate_metadata_capture_expected_warnings(analysis)


def _set_readiness(analysis: Path, bundle_id: str, value: bool) -> None:
    """Out-of-protocol flag write (tamper or stray writer), bundle + members."""

    root = zarr.open_group(str(analysis), mode="a", use_consolidated=False)
    bundle = root[f"{_FAMILY}/{bundle_id}"]
    paths = [f"{_FAMILY}/{bundle_id}"] + [
        str(member["run_path"])
        for member in bundle.attrs[SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE]["payload"][
            "members"
        ].values()
    ]
    for path in paths:
        root[path].attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] = value
    consolidate_metadata_capture_expected_warnings(analysis)


def _readiness(analysis: Path, bundle_id: str) -> object:
    root = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    return root[f"{_FAMILY}/{bundle_id}"].attrs.get(
        SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR
    )


def _superseded_store(tmp_path: Path) -> tuple[Path, Path, str, str, str]:
    """A activated then replaced by B; C published and never activated."""

    draft, analysis = _recording(tmp_path)
    bundle_a = _publish(tmp_path, draft, analysis, "a")
    activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id=bundle_a)
    bundle_b = _publish(tmp_path, draft, analysis, "b")
    activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id=bundle_b)
    bundle_c = _publish(tmp_path, draft, analysis, "c")
    return draft, analysis, bundle_a, bundle_b, bundle_c


def test_superseded_bundle_opens_by_name_only_with_inactive_option(
    tmp_path: Path,
) -> None:
    draft, analysis = _recording(tmp_path)
    bundle_a = _publish(tmp_path, draft, analysis, "a")
    activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id=bundle_a)
    active_a = _open(analysis)
    assert active_a.bundle_id == bundle_a and active_a.active is True
    bundle_b = _publish(tmp_path, draft, analysis, "b")
    activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id=bundle_b)
    bundle_c = _publish(tmp_path, draft, analysis, "c")
    # The supersession evidence the loader relies on, as activation leaves it.
    assert _readiness(analysis, bundle_a) is True
    assert _readiness(analysis, bundle_c) is False
    root_metadata_before = (analysis / "zarr.json").read_bytes()
    bundle_metadata_before = (analysis / _FAMILY / bundle_a / "zarr.json").read_bytes()

    superseded = _open(analysis, bundle_a, allow_inactive=True)
    assert superseded.bundle_id == bundle_a
    assert superseded.active is False
    assert superseded.authority_digest == active_a.authority_digest
    assert superseded.refined_run_path == active_a.refined_run_path

    with pytest.raises(SubjectMaskBundleCoordinateAuthorityError, match="allow_inactive"):
        _open(analysis, bundle_a)

    default = _open(analysis)
    assert default.bundle_id == bundle_b and default.active is True
    named_active = _open(analysis, bundle_b)
    assert named_active.active is True

    candidate = _open(analysis, bundle_c, allow_inactive=True)
    assert candidate.bundle_id == bundle_c and candidate.active is False
    with pytest.raises(SubjectMaskBundleCoordinateAuthorityError, match="allow_inactive"):
        _open(analysis, bundle_c)

    # Opening is read-only: no flag, authority, or generation was rewritten.
    assert (analysis / "zarr.json").read_bytes() == root_metadata_before
    assert (
        analysis / _FAMILY / bundle_a / "zarr.json"
    ).read_bytes() == bundle_metadata_before


def test_readiness_without_activation_evidence_is_refused(tmp_path: Path) -> None:
    draft, analysis = _recording(tmp_path)
    bundle_a = _publish(tmp_path, draft, analysis, "a")
    bundle_b = _publish(tmp_path, draft, analysis, "b")
    bundle_c = _publish(tmp_path, draft, analysis, "c")

    # No authority was ever committed.
    _set_readiness(analysis, bundle_c, True)
    with pytest.raises(
        SubjectMaskBundleCoordinateAuthorityError,
        match=f"{_NO_EVIDENCE}.*no committed subject-mask authority",
    ):
        _open(analysis, bundle_c, allow_inactive=True)
    _set_readiness(analysis, bundle_c, False)

    # Exactly one activation was committed, and it selected another bundle.
    activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id=bundle_a)
    _set_readiness(analysis, bundle_c, True)
    with pytest.raises(
        SubjectMaskBundleCoordinateAuthorityError,
        match=f"{_NO_EVIDENCE}.*only committed activation",
    ):
        _open(analysis, bundle_c, allow_inactive=True)
    _set_readiness(analysis, bundle_c, False)

    # A legitimately superseded, plus a flipped candidate: two ready inactive
    # bundles but only one earlier commit.  The evidence cannot say which is
    # genuine, so both are refused until the stray flag is gone.
    activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id=bundle_b)
    assert _open(analysis, bundle_a, allow_inactive=True).active is False
    _set_readiness(analysis, bundle_c, True)
    for bundle_id in (bundle_c, bundle_a):
        with pytest.raises(
            SubjectMaskBundleCoordinateAuthorityError,
            match=f"{_NO_EVIDENCE}.*2 inactive bundles carry readiness.*only 1",
        ):
            _open(analysis, bundle_id, allow_inactive=True)
    assert _open(analysis).bundle_id == bundle_b
    _set_readiness(analysis, bundle_c, False)
    assert _open(analysis, bundle_a, allow_inactive=True).active is False

    # A non-boolean flag keeps the original refusal.
    root = zarr.open_group(str(analysis), mode="a", use_consolidated=False)
    root[f"{_FAMILY}/{bundle_c}"].attrs[SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR] = 1
    consolidate_metadata_capture_expected_warnings(analysis)
    with pytest.raises(
        SubjectMaskBundleCoordinateAuthorityError,
        match="unexpectedly became selector eligible",
    ):
        _open(analysis, bundle_c, allow_inactive=True)


def test_tampered_authority_chain_refuses_superseded_bundle(tmp_path: Path) -> None:
    _draft_path, analysis, bundle_a, bundle_b, _bundle_c = _superseded_store(tmp_path)
    root = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    authority = dict(root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR])
    generation = root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR]
    assert generation == authority["generation"] == 2

    tampered: list[tuple[dict[str, Any], str]] = [
        (
            {SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR: 7},
            "authority chain is inconsistent",
        ),
        (
            {SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR: "2"},
            "authority chain is inconsistent",
        ),
        (
            {SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR: {**authority, "generation": 3}},
            "authority chain is inconsistent",
        ),
        (
            {
                SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR: {
                    **authority,
                    "bundle_path": f"{_FAMILY}/{bundle_a}",
                }
            },
            "authority chain is inconsistent",
        ),
        (
            {SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR: {**authority, "bundle_id": bundle_a}},
            # Naming A makes A "active"; its bundle_path still names B.
            "Activated bundle authority binds another manifest|bundle path",
        ),
        (
            {SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR: {**authority, "schema_version": 9}},
            "authority chain is malformed",
        ),
        (
            {SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR: ["not", "a", "mapping"]},
            "authority chain is malformed",
        ),
    ]
    for changes, message in tampered:
        _set_root_attrs(analysis, **changes)
        with pytest.raises(SubjectMaskBundleCoordinateAuthorityError, match=message):
            _open(analysis, bundle_a, allow_inactive=True)
        _set_root_attrs(
            analysis,
            **{
                SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR: authority,
                SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR: generation,
            },
        )
        assert _open(analysis, bundle_a, allow_inactive=True).active is False
    assert _open(analysis).bundle_id == bundle_b


def test_interrupted_activation_lease_and_its_recovery(tmp_path: Path) -> None:
    _draft_path, analysis, bundle_a, bundle_b, bundle_c = _superseded_store(tmp_path)
    root = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    manifest = root[f"{_FAMILY}/{bundle_c}"].attrs[SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE]
    # State left by a process that died after marking C's members ready and
    # before committing (or rolling back) the root authority.
    _set_readiness(analysis, bundle_c, True)
    _set_root_attrs(
        analysis,
        **{
            SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR: {
                "owner_uuid": "00000000-0000-4000-8000-000000000000",
                "bundle_id": bundle_c,
                "bundle_manifest_digest": manifest["payload_digest"],
                "next_generation": 3,
                "policy": SUBJECT_MASK_BUNDLE_ACTIVATION_POLICY,
            }
        },
    )
    with pytest.raises(SubjectMaskBundleCoordinateAuthorityError, match="activation lease"):
        _open(analysis, bundle_c, allow_inactive=True)
    # The lease does not concern A, which stays openable; B stays the default.
    assert _open(analysis, bundle_a, allow_inactive=True).active is False
    assert _open(analysis).bundle_id == bundle_b

    bundle_publication._recover_stale_activation_lease(analysis.resolve())

    assert _readiness(analysis, bundle_c) is False
    assert _open(analysis, bundle_c, allow_inactive=True).active is False
    assert _open(analysis, bundle_a, allow_inactive=True).active is False
    assert _open(analysis).bundle_id == bundle_b


def test_failed_activation_rollback_keeps_every_bundle_openable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _draft_path, analysis, bundle_a, bundle_b, bundle_c = _superseded_store(tmp_path)
    original = bundle_publication._validate_live_bundle
    calls = 0

    def fail_after_readiness(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:  # post-readiness validation inside activation
            raise RuntimeError("injected post-readiness validation failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(bundle_publication, "_validate_live_bundle", fail_after_readiness)
    with pytest.raises(RuntimeError, match="injected"):
        activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id=bundle_c)
    monkeypatch.setattr(bundle_publication, "_validate_live_bundle", original)

    root = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    assert SUBJECT_MASK_BUNDLE_AUTHORITY_LEASE_ATTR not in root.attrs
    assert root.attrs[SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR] == 2
    assert _readiness(analysis, bundle_c) is False
    assert _open(analysis, bundle_c, allow_inactive=True).active is False
    assert _open(analysis, bundle_a, allow_inactive=True).active is False
    assert _open(analysis).bundle_id == bundle_b


def test_subject_shape_consumers_accept_superseded_bundle(tmp_path: Path) -> None:
    draft, analysis = _recording(tmp_path)
    bundle_a = _publish(tmp_path, draft, analysis, "a")
    activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id=bundle_a)
    shape_run = "shape_from_a"
    shape_path = f"analysis/subject_shape_runs/{shape_run}"
    result = materialize_subject_shape(
        analysis,
        scratch_root=tmp_path / "shape_from_a_scratch",
        refined_run=None,
        subject_mask_bundle_id=bundle_a,
        run_name=shape_run,
        storage_profile=SUBJECT_SHAPE_ACCESS_AWARE_SUPPORTED_PROFILE_ID,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **_SHAPE_KWARGS,
    )
    assert result["status"] == "complete"
    sealed_root = zarr.open_group(str(analysis), mode="r", use_consolidated=True)
    sealed = load_persisted_subject_shape_coordinate_publication(sealed_root, shape_path)
    assert sealed_root[shape_path].attrs["source_subject_mask_bundle_id"] == bundle_a
    assert (
        sealed_root[shape_path].attrs["source_subject_mask_bundle_active_at_derivation"]
        is True
    )

    bundle_b = _publish(tmp_path, draft, analysis, "b")
    activate_subject_mask_bundle(analysis_zarr=analysis, bundle_id=bundle_b)
    assert _open(analysis).bundle_id == bundle_b

    # The persisted run sealed to A re-verifies through the unpatched
    # exact-source path (load_exact_subject_shape_source, allow_inactive=True).
    reopened_root = zarr.open_group(str(analysis), mode="r", use_consolidated=True)
    reverified = load_persisted_subject_shape_coordinate_publication(
        reopened_root, shape_path
    )
    assert reverified.source_binding is not None
    assert (
        reverified.source_binding.record_sha256 == sealed.source_binding.record_sha256
    )

    # A candidate plan against superseded A succeeds under the inactive option.
    plan = build_subject_shape_materialization_plan(
        analysis,
        scratch_root=tmp_path / "plan_against_superseded_a",
        refined_run=None,
        subject_mask_bundle_id=bundle_a,
        allow_inactive_subject_mask_bundle=True,
        run_name="shape_candidate_from_superseded_a",
        storage_profile=SUBJECT_SHAPE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
        **_SHAPE_KWARGS,
    )
    assert plan is not None
    # ... and is still refused without it.
    with pytest.raises(SubjectMaskBundleCoordinateAuthorityError, match="allow_inactive"):
        build_subject_shape_materialization_plan(
            analysis,
            scratch_root=tmp_path / "plan_against_superseded_a_refused",
            refined_run=None,
            subject_mask_bundle_id=bundle_a,
            run_name="shape_must_not_plan",
            storage_profile=SUBJECT_SHAPE_ACCESS_AWARE_CANDIDATE_PROFILE_ID,
            **_SHAPE_KWARGS,
        )
