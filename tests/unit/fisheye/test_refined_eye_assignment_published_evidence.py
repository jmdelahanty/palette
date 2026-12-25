"""Eye-assignment evidence read from a production-published refined run.

A refined run published by the recording bundle carries its eye-assignment
method only in the recording-common scientific authority inside the
manifest-bound ``source_validation_receipt.json`` sidecar.  Version-2 evidence
verifies that chain link by link; version-1 (attribute) evidence is unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import zarr

from fisheye.shared import eye_geometry_source as egs
from fisheye.shared.zarr.manifest_digest import (
    canonical_json_bytes,
    canonical_json_sha256,
)
from tests.unit.fisheye import test_subject_mask_recording_bundle_publication as tb

COMPONENT_METHOD = "subject_eyes_union_component_assignment_v1"
KEYPOINT_METHOD = "subject_eyes_union_keypoint_assignment_v1"
COMPONENT_PARAMETERS = {"minimum_pair_area_ratio": 0.3}
RUN = "refined_001"
RUN_PATH = f"refined_subject_masks_runs/{RUN}"


def _publish(
    tmp_path: Path,
    monkeypatch,
    *,
    eye_left: tuple[str, object],
    eye_right: tuple[str, object] | None = None,
    refined_run: str = RUN,
    analysis: Path | None = None,
) -> Path:
    """Publish one recording bundle through the real bundle/core publishers.

    Only the refined workers' scientific identity is changed: its inference
    contract names the per-eye assignment policy, exactly where the clip-package
    finalizer records it (component_sources_and_policies.eye_*).
    """

    right = eye_right or eye_left
    original = tb.build_subject_mask_scientific_identity

    def with_eye_policy(**kwargs):
        if kwargs.get("stage_kind") == "refined_subject_mask":
            contract = dict(kwargs["inference_contract"])
            contract["component_sources_and_policies"] = {
                "eye_left": {
                    "assignment_method": eye_left[0],
                    "assignment_parameters": eye_left[1],
                    "assignment_summary": {"worker_local": True},
                },
                "eye_right": {
                    "assignment_method": right[0],
                    "assignment_parameters": right[1],
                    "assignment_summary": {"worker_local": True},
                },
            }
            kwargs["inference_contract"] = contract
        return original(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(tb, "build_subject_mask_scientific_identity", with_eye_policy)
        draft = tb._draft(
            tmp_path,
            raw_parent="subject_mask_shard_runs",
            raw_slices={"raw_clip_a": slice(0, 2), "raw_clip_b": slice(2, 4)},
            refined_slices={
                "refined_clip_a": slice(0, 2),
                "refined_clip_b": slice(2, 4),
            },
        )
    target = analysis or tmp_path / "analysis.zarr"
    if analysis is None:
        root = zarr.open_group(str(target), mode="w", zarr_format=3)
        root.attrs["recording_id"] = "recording_001"
    result = tb.publish_recording_subject_mask_bundle(
        analysis_zarr=target,
        draft_zarr=draft,
        crop_run="crop_001",
        raw_draft_parent="subject_mask_shard_runs",
        raw_draft_run="raw_clip_a",
        raw_draft_runs=("raw_clip_a", "raw_clip_b"),
        refined_draft_run="refined_clip_a",
        refined_draft_runs=("refined_clip_a", "refined_clip_b"),
        raw_run="raw_001",
        refined_run=refined_run,
        quality_run="quality_001",
        bundle_id="bundle_001",
        local_output_root=tmp_path / "local_outputs",
        quality_scratch_root=tmp_path / "quality_scratch",
        coordinate_contract_policy="legacy_allow_missing",
    )
    assert result["status"] == "complete"
    return target


def _root(path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _manifest(path: Path) -> dict:
    return json.loads(json.dumps(dict(_root(path)[RUN_PATH].attrs["run_manifest"])))


def _sidecar(path: Path, manifest: dict) -> Path:
    return path / manifest["payload"]["source"]["validation_receipt"]["relative_path"]


def _reseal_manifest(path: Path, manifest: dict) -> None:
    manifest["payload_digest"] = canonical_json_sha256(manifest["payload"])
    _root(path, "a")[RUN_PATH].attrs["run_manifest"] = manifest


def _rewrite_sidecar_and_rebind(path: Path, receipt: dict) -> None:
    """Write a changed receipt and re-seal every digest above it but the producer's."""

    receipt["payload_digest"] = canonical_json_sha256(receipt["payload"])
    manifest = _manifest(path)
    data = canonical_json_bytes(receipt)
    _sidecar(path, manifest).write_bytes(data)
    binding = manifest["payload"]["source"]["validation_receipt"]
    binding["payload_digest"] = receipt["payload_digest"]
    binding["document_sha256"] = hashlib.sha256(data).hexdigest()
    _reseal_manifest(path, manifest)


@pytest.fixture
def component_run(tmp_path, monkeypatch) -> Path:
    return _publish(
        tmp_path, monkeypatch, eye_left=(COMPONENT_METHOD, COMPONENT_PARAMETERS)
    )


@pytest.fixture
def keypoint_run(tmp_path, monkeypatch) -> Path:
    return _publish(tmp_path, monkeypatch, eye_left=(KEYPOINT_METHOD, None))


# ---------------------------------------------------------------------------
# Version-1 (attribute) evidence: golden digests captured at fb4f18847.
# ---------------------------------------------------------------------------

_V1_GOLDENS = {
    "component_with_identity": (
        COMPONENT_METHOD,
        True,
        "a529f671fc827d19a0b44bf7a0b35d8db5e2095b8512c7e9a9c5c9b0e60dfb98",
    ),
    "keypoint_with_identity": (
        KEYPOINT_METHOD,
        True,
        "236e955e8309cf5d0e7ab512f45470ae2072124a42c16f9442fa87bf133d277d",
    ),
    "component_no_identity": (
        COMPONENT_METHOD,
        False,
        "a27b2f6a8aa1ba0f579c1633f0926d38b49a577dd87982061df8ab89d6fcf26c",
    ),
    "no_summary_no_identity": (
        None,
        False,
        "7ae3096aee44e1009aaf83d65c512512d3108eada1ac99408a05da5365babcad",
    ),
}


@pytest.mark.parametrize("case", sorted(_V1_GOLDENS))
def test_attribute_evidence_record_is_unchanged(case: str) -> None:
    method, with_identity, golden = _V1_GOLDENS[case]
    root = zarr.open_group(store=zarr.storage.MemoryStore(), mode="w", zarr_format=3)
    run = root.require_group("refined_subject_masks_runs").create_group(RUN)
    if method:
        run.attrs["eyes_union_assignment_summary"] = {
            "assignment_method": method,
            "assignment_parameters": COMPONENT_PARAMETERS,
        }
    if with_identity:
        run.attrs["subject_mask_scientific_identity"] = {
            "digest": "d" * 64,
            "payload": {
                "inference_contract": {
                    "component_sources_and_policies": {
                        "eye_left": {"assignment_method": method},
                        "eye_right": {"assignment_method": method},
                    }
                }
            },
        }
    record = egs.build_refined_eye_assignment_evidence(root, RUN)
    assert record["schema_version"] == 1
    assert record["record_sha256"] == golden
    assert egs._validated_refined_eye_assignment_evidence(
        record, expected_refined_run=RUN
    ) == record


# ---------------------------------------------------------------------------
# Version-2 (published receipt) evidence.
# ---------------------------------------------------------------------------


def test_published_component_run_yields_sealed_version_2_evidence(component_run) -> None:
    root = _root(component_run)
    group = root[RUN_PATH]
    assert "eyes_union_assignment_summary" not in group.attrs
    manifest = _manifest(component_run)
    binding = manifest["payload"]["source"]["validation_receipt"]
    record = egs.build_refined_eye_assignment_evidence(root, RUN)
    assert record["schema_version"] == 2
    assert record["evidence_source"] == "published_core_source_validation_receipt_v1"
    assert record["refined_subject_masks_run_ref"] == f"/{RUN_PATH}"
    assert record["eyes_union_assignment_method"] == COMPONENT_METHOD
    assert record["eyes_union_assignment_parameters"] == COMPONENT_PARAMETERS
    assert record["eyes_union_assignment_summary_sha256"] is None
    assert record["run_manifest_payload_digest"] == manifest["payload_digest"]
    assert record["source_validation_receipt_payload_digest"] == binding["payload_digest"]
    assert record["source_validation_receipt_document_sha256"] == (
        hashlib.sha256(_sidecar(component_run, manifest).read_bytes()).hexdigest()
    )
    assert record["producer_identity_digest"] == (
        manifest["payload"]["source"]["manifest"]["payload"]["producer_identity"][
            "digest"
        ]
    )
    assert egs._validated_refined_eye_assignment_evidence(
        record, expected_refined_run=RUN
    ) == record
    # Deterministic: a second resolve reproduces the same record.
    assert egs.build_refined_eye_assignment_evidence(root, RUN) == record

    from fisheye.analysis.eye_angle_analysis import require_component_eye_assignment_evidence

    assert require_component_eye_assignment_evidence(record)["record_sha256"] == (
        record["record_sha256"]
    )


def test_published_keypoint_run_is_refused_by_v6_naming_run_and_method(
    keypoint_run,
) -> None:
    from fisheye.analysis.eye_angle_analysis import require_component_eye_assignment_evidence

    record = egs.build_refined_eye_assignment_evidence(_root(keypoint_run), RUN)
    assert record["schema_version"] == 2
    assert record["eyes_union_assignment_method"] == KEYPOINT_METHOD
    # assignment_parameters is null for the keypoint method, as in production.
    assert record["eyes_union_assignment_parameters"] is None
    with pytest.raises(ValueError) as caught:
        require_component_eye_assignment_evidence(record)
    assert str(caught.value) == (
        f"eye_angle_analysis.v6 refuses {RUN_PATH}: its eye masks were assigned "
        f"with {KEYPOINT_METHOD!r}, not {COMPONENT_METHOD!r}; the subject-shape "
        "body frame would inherit keypoint-placed eye cuts. (method read from its "
        "published source-validation receipt (common scientific authority, "
        "eye_left/eye_right assignment_method).)"
    )


def test_public_component_assignment_requirement_accepts_and_refuses(
    component_run,
) -> None:
    """Pin the public requirement on the published component-run record."""

    from fisheye.analysis import eye_angle_analysis as eye_writer

    record = egs.build_refined_eye_assignment_evidence(_root(component_run), RUN)
    assert record["eyes_union_assignment_method"] == COMPONENT_METHOD
    # Accept: a canonical-JSON copy equal to the record, not the same object.
    admitted = eye_writer.require_component_eye_assignment_evidence(record)
    assert admitted == record
    assert admitted is not record

    # Refuse: no assignment method recorded.
    with pytest.raises(ValueError) as caught:
        eye_writer.require_component_eye_assignment_evidence(
            {**record, "eyes_union_assignment_method": None}
        )
    assert str(caught.value) == (
        f"eye_angle_analysis.v6 refuses {RUN_PATH}: it records no eyes_union "
        "assignment method (its published source-validation receipt (common "
        "scientific authority, eye_left/eye_right assignment_method))."
    )

    # Refuse: the scientific identity names another method for one eye.
    identity_methods = {"eye_left": COMPONENT_METHOD, "eye_right": KEYPOINT_METHOD}
    with pytest.raises(ValueError) as caught:
        eye_writer.require_component_eye_assignment_evidence(
            {
                **record,
                "scientific_identity_present": True,
                "scientific_identity_eye_assignment_methods": identity_methods,
            }
        )
    assert str(caught.value) == (
        f"eye_angle_analysis.v6 refuses {RUN_PATH}: its scientific identity "
        f"names eye assignment methods {identity_methods!r}."
    )
    # ...and the identity check is skipped when no identity is present.
    assert eye_writer.require_component_eye_assignment_evidence(
        {
            **record,
            "scientific_identity_present": False,
            "scientific_identity_eye_assignment_methods": identity_methods,
        }
    )["scientific_identity_eye_assignment_methods"] == identity_methods


def test_sidecar_is_read_once_per_resolve(component_run, monkeypatch) -> None:
    calls: list[Path] = []
    original = egs.read_persisted_subject_mask_core_source_receipt

    def counted(archive, manifest):
        calls.append(Path(archive))
        return original(archive, manifest)

    monkeypatch.setattr(egs, "read_persisted_subject_mask_core_source_receipt", counted)
    egs.build_refined_eye_assignment_evidence(_root(component_run), RUN)
    assert calls == [component_run.resolve()]


# ---------------------------------------------------------------------------
# Every broken link is refused.
# ---------------------------------------------------------------------------


def _refused(path: Path, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        egs.build_refined_eye_assignment_evidence(_root(path), RUN)


def test_altered_sidecar_bytes_are_refused(component_run) -> None:
    sidecar = _sidecar(component_run, _manifest(component_run))
    sidecar.write_bytes(sidecar.read_bytes() + b" ")
    _refused(component_run, "source-receipt document changed")


def test_missing_sidecar_is_refused(component_run) -> None:
    _sidecar(component_run, _manifest(component_run)).unlink()
    _refused(component_run, "source-validation sidecar is unusable")


def test_receipt_payload_digest_mismatch_is_refused(component_run) -> None:
    manifest = _manifest(component_run)
    manifest["payload"]["source"]["validation_receipt"]["payload_digest"] = "0" * 64
    _reseal_manifest(component_run, manifest)
    _refused(component_run, "source-receipt payload changed")


def test_producer_evidence_digest_mismatch_is_refused(keypoint_run) -> None:
    """Re-labelling the method in a re-sealed sidecar breaks the producer join."""

    manifest = _manifest(keypoint_run)
    receipt = json.loads(_sidecar(keypoint_run, manifest).read_bytes())
    policies = receipt["payload"]["producer_evidence"]["common_scientific_authority"][
        "inference_contract"
    ]["component_sources_and_policies"]
    for component in ("eye_left", "eye_right"):
        policies[component]["assignment_method"] = COMPONENT_METHOD
    _rewrite_sidecar_and_rebind(keypoint_run, receipt)
    _refused(keypoint_run, "producer evidence differs from the source manifest")


def test_invalid_run_manifest_is_refused(component_run) -> None:
    manifest = _manifest(component_run)
    manifest["payload"]["run_id"] = "another_run"  # payload digest now stale
    _root(component_run, "a")[RUN_PATH].attrs["run_manifest"] = manifest
    _refused(component_run, "core run_manifest is invalid")
    manifest["payload_digest"] = canonical_json_sha256(manifest["payload"])
    _root(component_run, "a")[RUN_PATH].attrs["run_manifest"] = manifest
    _refused(component_run, "names another run|core run_manifest is invalid")


def test_eyes_disagreeing_is_refused(tmp_path, monkeypatch) -> None:
    published = _publish(
        tmp_path,
        monkeypatch,
        eye_left=(COMPONENT_METHOD, COMPONENT_PARAMETERS),
        eye_right=(KEYPOINT_METHOD, None),
    )
    _refused(published, "the two eyes record different assignment methods")


def test_non_local_archive_is_refused(component_run) -> None:
    root = zarr.open_group(store=zarr.storage.MemoryStore(), mode="w", zarr_format=3)
    run = root.require_group("refined_subject_masks_runs").create_group(RUN)
    run.attrs["run_manifest"] = _manifest(component_run)
    with pytest.raises(ValueError, match="not a local filesystem store"):
        egs.build_refined_eye_assignment_evidence(root, RUN)


def test_staged_validator_refuses_tampered_version_2_record(component_run) -> None:
    record = egs.build_refined_eye_assignment_evidence(_root(component_run), RUN)
    for field, value in (
        ("producer_identity_digest", "not-a-digest"),
        ("evidence_source", "attribute"),
        ("run_manifest_payload_digest", None),
    ):
        body = {k: v for k, v in record.items() if k != "record_sha256"}
        body[field] = value
        resealed = {**body, "record_sha256": egs._canonical_sha256(body)}
        with pytest.raises(ValueError, match="malformed, stale"):
            egs._validated_refined_eye_assignment_evidence(
                resealed, expected_refined_run=RUN
            )
    with pytest.raises(ValueError, match="malformed, stale"):
        egs._validated_refined_eye_assignment_evidence(
            record, expected_refined_run="another_run"
        )


# ---------------------------------------------------------------------------
# Both sources present: they must agree.
# ---------------------------------------------------------------------------


def test_both_sources_agreeing_are_sealed_together(component_run) -> None:
    summary = {
        "assignment_method": COMPONENT_METHOD,
        "assignment_parameters": COMPONENT_PARAMETERS,
    }
    _root(component_run, "a")[RUN_PATH].attrs["eyes_union_assignment_summary"] = summary
    record = egs.build_refined_eye_assignment_evidence(_root(component_run), RUN)
    assert record["schema_version"] == 2
    assert record["eyes_union_assignment_method"] == COMPONENT_METHOD
    assert record["eyes_union_assignment_summary_sha256"] == egs._canonical_sha256(
        summary
    )


@pytest.mark.parametrize(
    "summary",
    [
        {"assignment_method": KEYPOINT_METHOD, "assignment_parameters": None},
        {"assignment_method": COMPONENT_METHOD, "assignment_parameters": {"other": 1}},
    ],
)
def test_both_sources_disagreeing_are_refused(component_run, summary) -> None:
    _root(component_run, "a")[RUN_PATH].attrs["eyes_union_assignment_summary"] = summary
    _refused(component_run, "refusing to choose between them")


# ---------------------------------------------------------------------------
# The v6 materializer: plan, apply (live recompute), runtime verification.
# ---------------------------------------------------------------------------


def _v6_source_with_published_refined_run(tmp_path: Path, monkeypatch) -> Path:
    from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6

    source = tmp_path / "source.zarr"
    tmv6.build_v6_source(monkeypatch, source, method=None)
    published = _publish(
        tmp_path / "publish",
        monkeypatch,
        eye_left=(COMPONENT_METHOD, COMPONENT_PARAMETERS),
        refined_run="refined_masks_1",
    )
    target = source / "refined_subject_masks_runs" / "refined_masks_1"
    shutil.rmtree(target)
    shutil.copytree(published / "refined_subject_masks_runs" / "refined_masks_1", target)
    zarr.consolidate_metadata(str(source))
    return source


def test_v6_materializer_plans_applies_and_verifies_published_evidence(
    tmp_path, monkeypatch
) -> None:
    from fisheye.analysis_workflows.materializers import eye_angles as mod
    from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6

    # v6 is selector-eligible: the production apply activates it and emits
    # one registry completion, exactly like v5.
    registry_runs: list[str] = []
    monkeypatch.setattr(
        mod,
        "emit_eye_angle_stage_completion",
        lambda *a, **k: registry_runs.append(k["run_name"]) or True,
    )
    monkeypatch.setattr(
        tmv6.eye_writer, "emit_eye_angle_stage_completion", lambda *a, **k: False
    )
    source = _v6_source_with_published_refined_run(tmp_path, monkeypatch)
    reads: list[str] = []
    original = egs.read_persisted_subject_mask_core_source_receipt

    def counted(archive, manifest):
        reads.append(str(manifest["payload"]["run_id"]))
        return original(archive, manifest)

    monkeypatch.setattr(egs, "read_persisted_subject_mask_core_source_receipt", counted)
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_v6",
        eye_angle_method_version=tmv6.V6,
        **tmv6._MATERIALIZE_ARGS,
    )
    planning_reads = len(reads)
    authority = plan.staged_input_integrity_receipt["subject_shape_authority"]
    evidence = authority["refined_eye_assignment_evidence"]
    assert evidence["schema_version"] == 2
    assert evidence["eyes_union_assignment_method"] == COMPONENT_METHOD
    assert evidence == egs.build_refined_eye_assignment_evidence(
        _root(source), "refined_masks_1"
    )
    reads.clear()

    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    result = mod.apply_eye_angle_materialization_plan(
        receipt, copy_backend="python", check_capacity=False
    )
    assert result["status"] == "complete"
    assert registry_runs == ["eye_v6"]
    apply_reads = len(reads)
    root = _root(source)
    published = root["analysis/eye_angle_runs/eye_v6"]
    contracts = published.attrs["eye_angle_source_contracts"]
    assert contracts["body_frame"]["source_eye_assignment"] == evidence

    # Runtime verification recomputes the evidence from the live archive.
    reads.clear()
    egs.validate_staged_subject_shape_eye_geometry_authority(
        root,
        run_name="shape_1",
        authority=contracts["eye_geometry"]["source_authority"],
        verify_payload=False,
        expected_selector_eligible=True,
    )
    assert len(reads) == 1
    print(f"sidecar reads: planning={planning_reads} apply={apply_reads} verify=1")
    assert planning_reads <= 2 and apply_reads <= 3

    # A changed sidecar is refused by the runtime recompute.
    sidecar = _sidecar(source, _manifest_at(source, "refined_masks_1"))
    sidecar.write_bytes(sidecar.read_bytes() + b" ")
    with pytest.raises(ValueError, match="source-receipt document changed"):
        egs.validate_staged_subject_shape_eye_geometry_authority(
            _root(source),
            run_name="shape_1",
            authority=contracts["eye_geometry"]["source_authority"],
            verify_payload=False,
            expected_selector_eligible=True,
        )


def test_v6_apply_refuses_when_published_sidecar_changed_after_planning(
    tmp_path, monkeypatch
) -> None:
    from fisheye.analysis_workflows.materializers import eye_angles as mod
    from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6

    source = _v6_source_with_published_refined_run(tmp_path, monkeypatch)
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_v6",
        eye_angle_method_version=tmv6.V6,
        **tmv6._MATERIALIZE_ARGS,
    )
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    sidecar = _sidecar(source, _manifest_at(source, "refined_masks_1"))
    sidecar.write_bytes(sidecar.read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="refined eye-assignment evidence"):
        mod.apply_eye_angle_materialization_plan(
            receipt, copy_backend="python", check_capacity=False
        )


def _manifest_at(path: Path, run: str) -> dict:
    return json.loads(
        json.dumps(
            dict(_root(path)[f"refined_subject_masks_runs/{run}"].attrs["run_manifest"])
        )
    )


def test_published_component_fixture_matches_real_sidecar_shape(component_run) -> None:
    """The fixture sidecar has the production nesting the reader relies on."""

    manifest = _manifest(component_run)
    receipt = json.loads(_sidecar(component_run, manifest).read_bytes())
    evidence = receipt["payload"]["producer_evidence"]
    assert set(evidence) >= {
        "common_scientific_authority",
        "workers",
        "source_run_path",
        "kind",
    }
    policy = evidence["common_scientific_authority"]["inference_contract"][
        "component_sources_and_policies"
    ]["eye_left"]
    assert policy == {
        "assignment_method": COMPONENT_METHOD,
        "assignment_parameters": COMPONENT_PARAMETERS,
    }
    assert np.asarray(len(evidence["workers"])) == 2
