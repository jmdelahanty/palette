"""The quality gate compares the quality run's dense masks_roi digest with the
refined member manifest's own masks_roi digest.

A quality run binds its refined member by the full run_manifest digest and
carries the dense pixel digest it was computed over
(``source.dense_array_values_sha256``, or a composable logical identity).
Admission must refuse a run whose dense digest contradicts the refined
manifest's ``masks_roi`` declaration when both use the same digest rule, and
record plainly when the two rules differ (the pixels are not re-hashed).

Fixtures are the gate test module's real refined, raw and quality members.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.benchmark_runtime import sha256_array
from fisheye.shared.zarr.subject_mask_final_layout_units import (
    SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
    SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_UNIT_ROWS,
)
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
)
from fisheye.shared.zarr.subject_mask_quality_producer import SUBJECT_V1_LR_COMPONENTS
from fisheye.shared.zarr.subject_mask_quality_publication import (
    publish_selector_ineligible_subject_mask_quality_snapshot,
)
from fisheye.shared.zarr.subject_mask_quality_raw_agreement import (
    SubjectV1LrRawAgreementQualityPolicy,
)
from fisheye.shared.zarr.subject_mask_quality_raw_source import (
    SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SubjectMaskQualityComposableSourceReference,
    SubjectMaskQualitySourceReference,
)
from fisheye.shared.zarr import subject_mask_quality_verdicts as verdicts_mod
from fisheye.shared.zarr.subject_mask_quality_verdicts import (
    REFINED_DENSE_DIGEST_EQUAL,
    REFINED_DENSE_DIGEST_NOT_COMPARED,
    build_subject_mask_quality_eye_verdict_record,
    validate_live_subject_mask_quality_eye_verdict_record,
    validate_subject_mask_quality_eye_verdict_record,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry
from tests.unit.fisheye import test_eye_angle_mask_quality_gate as gate
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

V6 = gate.V6
ROWS = gate.ROWS
OTHER_QUALITY_RUN = "quality_other_pixels"
_no_registry = gate._no_registry


def _refined_masks_declaration(refined) -> dict:
    return dict(
        refined.manifest["payload"]["logical_content"]["document"]["arrays"]["masks_roi"]
    )


def publish_quality_over_other_masks(root: Path, refined, raw, masks: np.ndarray):
    """The library publisher over ``masks`` while binding ``refined``'s manifest.

    Every row-identity array is the refined member's own; only the dense
    pixels differ.  The source reference carries the digest of the pixels the
    run was actually computed over.
    """

    refined_run = gate._refined_run(refined)
    arrays = {path: np.asarray(refined_run[path][...]) for path in gate._SOURCE_PATHS}
    arrays["masks_roi"] = masks
    source = SubjectMaskQualitySourceReference(
        run_name=refined.run_id,
        manifest_digest=canonical_json_sha256(refined.manifest),
        dense_array_values_sha256=sha256_array(masks),
        component_registry_digest=canonical_json_sha256(
            SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS).as_manifest()
        ),
        source_array_values_sha256={
            path: sha256_array(values) for path, values in arrays.items()
        },
    )
    shadow = root / "quality"
    raw_run = rb._open_run(raw, "subject_mask_runs")
    return publish_selector_ineligible_subject_mask_quality_snapshot(
        arrays,
        n_frames=ROWS,
        components=SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS),
        source=source,
        source_manifest=refined.manifest,
        destination=shadow / f"{OTHER_QUALITY_RUN}.zarr",
        run_id=OTHER_QUALITY_RUN,
        shadow_root=shadow,
        policy=SubjectV1LrRawAgreementQualityPolicy(),
        source_compute_block_bytes=4 * gate.H * gate.W,
        created_by="pytest",
        raw_source_arrays={
            path: raw_run[path] for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS
        },
        raw_source_manifest=raw.manifest,
    )


def _other_masks() -> np.ndarray:
    """The fixture masks with the CUT row's eyes made whole (other verdicts)."""

    masks, _ = gate._surfaces()
    masks = masks.copy()
    masks[gate.CUT, rb.LEFT] = rb._plane(rb.BLOB_A)
    masks[gate.CUT, rb.RIGHT] = rb._plane(rb.BLOB_B)
    return masks


def test_quality_run_computed_over_other_pixels_is_refused(tmp_path, monkeypatch) -> None:
    source, members = gate.build_gated_v6_source(tmp_path, monkeypatch)
    declaration = _refined_masks_declaration(members.refined)
    # Both sides use the same whole-array rule here, so they are comparable.
    assert declaration["digest_algorithm"] == SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM
    other = publish_quality_over_other_masks(
        tmp_path / "other", members.refined, members.raw, _other_masks()
    )
    assert other.source.manifest_digest == canonical_json_sha256(members.refined.manifest)
    assert other.source.dense_array_values_sha256 != declaration["sha256"]
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    with pytest.raises(ValueError, match="masks_roi digest.*differs from the refined"):
        build_subject_mask_quality_eye_verdict_record(
            root, OTHER_QUALITY_RUN, quality_store=str(other.output_path)
        )
    # Through the eye-angle writer's admission and the writer itself.
    with pytest.raises(ValueError, match="masks_roi digest.*differs from the refined"):
        gate._resolve(
            source,
            V6,
            mask_quality_run=OTHER_QUALITY_RUN,
            mask_quality_store=str(other.output_path),
        )
    with pytest.raises(ValueError, match="masks_roi digest.*differs from the refined"):
        gate.run_writer(
            source,
            "eye_gated_other",
            V6,
            "--mask-quality-run",
            OTHER_QUALITY_RUN,
            "--mask-quality-store",
            str(other.output_path),
        )
    # The normal run over the refined member's own pixels is admitted and
    # records the comparison it made.
    record = build_subject_mask_quality_eye_verdict_record(
        root, gate.QUALITY_RUN, quality_store=members.store
    )
    assert record["refined_dense_digest_comparison"] == {
        "quality_source_digest_algorithm": SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
        "quality_source_digest": declaration["sha256"],
        "refined_manifest_digest_algorithm": SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
        "refined_manifest_digest": declaration["sha256"],
        "outcome": REFINED_DENSE_DIGEST_EQUAL,
        "masks_roi_rehashed": False,
    }
    assert validate_subject_mask_quality_eye_verdict_record(record) == record


# ---------------------------------------------------------------------------
# The comparison rule, by digest rule on each side
# ---------------------------------------------------------------------------


def _units(masks: np.ndarray) -> list[dict]:
    unit_rows = SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_UNIT_ROWS
    units = []
    for start in range(0, masks.shape[0], unit_rows):
        stop = min(start + unit_rows, masks.shape[0])
        block = np.ascontiguousarray(masks[start:stop])
        units.append(
            {
                "start_row": start,
                "stop_row": stop,
                "decoded_bytes": int(block.nbytes),
                "sha256": sha256_array(block),
            }
        )
    return units


def _composable_declaration(masks: np.ndarray) -> dict:
    units = _units(masks)
    return {
        "shape": list(masks.shape),
        "dtype": "uint8",
        "digest_algorithm": SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
        "identity_unit_rows": SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_UNIT_ROWS,
        "unit_count": len(units),
        "units_digest": canonical_json_sha256(units),
        "units": units,
    }


def _whole_declaration(masks: np.ndarray) -> dict:
    return {
        "shape": list(masks.shape),
        "dtype": "uint8",
        "digest_algorithm": SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
        "sha256": sha256_array(masks),
    }


def _narrow_identities(rows: int) -> dict:
    values = {
        "instance_key": np.arange(1, rows + 1, dtype=np.uint64),
        "source_crop_row_ids": np.arange(rows, dtype=np.int64),
        "source_acquisition_frame_index": np.arange(rows, dtype=np.int64),
        "frame_row_offsets": np.arange(rows + 1, dtype=np.int64),
        "available_channels": np.ones((4,), dtype=bool),
    }
    return {
        path: {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "digest_algorithm": SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
            "sha256": sha256_array(array),
        }
        for path, array in values.items()
    }


def _masks(seed: int, rows: int = 300) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2, size=(rows, 4, 6, 6), dtype=np.uint8)


def _whole_source(masks: np.ndarray) -> SubjectMaskQualitySourceReference:
    narrow = _narrow_identities(masks.shape[0])
    return SubjectMaskQualitySourceReference(
        run_name="refined_masks_1",
        manifest_digest="a" * 64,
        dense_array_values_sha256=sha256_array(masks),
        component_registry_digest="b" * 64,
        source_array_values_sha256={
            "masks_roi": sha256_array(masks),
            **{path: record["sha256"] for path, record in narrow.items()},
        },
    )


def _composable_source(masks: np.ndarray) -> SubjectMaskQualityComposableSourceReference:
    return SubjectMaskQualityComposableSourceReference(
        run_name="refined_masks_1",
        manifest_digest="a" * 64,
        component_registry_digest="b" * 64,
        source_array_logical_identities={
            "masks_roi": _composable_declaration(masks),
            **_narrow_identities(masks.shape[0]),
        },
    )


def _manifest(declaration: dict | None) -> dict:
    arrays = {} if declaration is None else {"masks_roi": declaration}
    return {"payload": {"logical_content": {"document": {"arrays": arrays}}}}


def test_same_rule_digests_are_compared() -> None:
    masks, other = _masks(1), _masks(2)
    compare = verdicts_mod._refined_dense_digest_comparison
    whole = compare(_whole_source(masks), _manifest(_whole_declaration(masks)))
    assert whole["outcome"] == REFINED_DENSE_DIGEST_EQUAL
    assert whole["quality_source_digest"] == whole["refined_manifest_digest"]
    composable = compare(_composable_source(masks), _manifest(_composable_declaration(masks)))
    assert composable["outcome"] == REFINED_DENSE_DIGEST_EQUAL
    assert composable["quality_source_digest_algorithm"] == (
        SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM
    )
    assert composable["quality_source_digest"] == canonical_json_sha256(
        _composable_declaration(masks)
    )
    with pytest.raises(ValueError, match="masks_roi digest.*differs from the refined"):
        compare(_whole_source(other), _manifest(_whole_declaration(masks)))
    with pytest.raises(ValueError, match="masks_roi digest.*differs from the refined"):
        compare(_composable_source(other), _manifest(_composable_declaration(masks)))


def test_different_rules_are_recorded_as_not_compared() -> None:
    masks, other = _masks(1), _masks(2)
    compare = verdicts_mod._refined_dense_digest_comparison
    # A whole-array quality source over a composable refined manifest (what
    # the library publisher records for an inline composable expectation).
    # Even pixels that differ cannot be told apart without re-hashing them.
    for quality_masks in (masks, other):
        result = compare(_whole_source(quality_masks), _manifest(_composable_declaration(masks)))
        assert result == {
            "quality_source_digest_algorithm": SUBJECT_MASK_QUALITY_ARRAY_DIGEST_ALGORITHM,
            "quality_source_digest": sha256_array(quality_masks),
            "refined_manifest_digest_algorithm": (
                SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM
            ),
            "refined_manifest_digest": canonical_json_sha256(_composable_declaration(masks)),
            "outcome": REFINED_DENSE_DIGEST_NOT_COMPARED,
            "masks_roi_rehashed": False,
        }
    reverse = compare(_composable_source(masks), _manifest(_whole_declaration(masks)))
    assert reverse["outcome"] == REFINED_DENSE_DIGEST_NOT_COMPARED


def test_missing_or_unknown_refined_masks_digest_is_refused() -> None:
    masks = _masks(1)
    compare = verdicts_mod._refined_dense_digest_comparison
    with pytest.raises(ValueError, match="declares no masks_roi digest"):
        compare(_whole_source(masks), _manifest(None))
    unknown = dict(_whole_declaration(masks), digest_algorithm="md5_v0")
    with pytest.raises(ValueError, match="unsupported masks_roi digest rule"):
        compare(_whole_source(masks), _manifest(unknown))
    malformed = dict(_whole_declaration(masks), sha256="not-a-digest")
    with pytest.raises(ValueError, match="masks_roi"):
        compare(_whole_source(masks), _manifest(malformed))


def test_record_grammar_requires_a_consistent_comparison(tmp_path, monkeypatch) -> None:
    source, members = gate.build_gated_v6_source(tmp_path, monkeypatch)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    record = build_subject_mask_quality_eye_verdict_record(
        root, gate.QUALITY_RUN, quality_store=members.store
    )

    def resealed(edit) -> dict:
        value = copy.deepcopy(record)
        edit(value["refined_dense_digest_comparison"])
        body = {key: item for key, item in value.items() if key != "record_sha256"}
        return {**body, "record_sha256": canonical_json_sha256(body)}

    for edit in (
        # "equal" with digests that differ.
        lambda c: c.update(refined_manifest_digest="0" * 64),
        # "equal" across two rules.
        lambda c: c.update(
            refined_manifest_digest_algorithm=SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM
        ),
        # "not compared" under one rule.
        lambda c: c.update(outcome=REFINED_DENSE_DIGEST_NOT_COMPARED),
        lambda c: c.update(masks_roi_rehashed=True),
        lambda c: c.update(outcome="skipped"),
        lambda c: c.pop("outcome"),
    ):
        with pytest.raises(ValueError, match="dense digest comparison"):
            validate_subject_mask_quality_eye_verdict_record(resealed(edit))
    # The previous record form (a fixed statement, schema version 1) is refused.
    old = copy.deepcopy(record)
    old.pop("refined_dense_digest_comparison")
    old["refined_dense_digest_statement"] = "carried, not re-hashed"
    old["schema_version"] = 1
    body = {key: item for key, item in old.items() if key != "record_sha256"}
    with pytest.raises(ValueError, match="fields are not exact"):
        validate_subject_mask_quality_eye_verdict_record(
            {**body, "record_sha256": canonical_json_sha256(body)}
        )


def test_live_recheck_recomputes_the_comparison_from_metadata(tmp_path, monkeypatch) -> None:
    """A resealed record whose comparison block disagrees with the live
    manifests is refused by the metadata-level re-check (no array reads)."""

    source, members = gate.build_gated_v6_source(tmp_path, monkeypatch)
    gated = gate.run_writer(source, "eye_gated", V6, *gate.gate_args(members))
    record = dict(gated.attrs["eye_angle_source_contracts"]["mask_quality"]["quality_run"])
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert validate_live_subject_mask_quality_eye_verdict_record(root, record) == record

    forged = copy.deepcopy(record)
    forged["refined_dense_digest_comparison"].update(
        refined_manifest_digest_algorithm=SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
        refined_manifest_digest="c" * 64,
        outcome=REFINED_DENSE_DIGEST_NOT_COMPARED,
    )
    body = {key: item for key, item in forged.items() if key != "record_sha256"}
    forged = {**body, "record_sha256": canonical_json_sha256(body)}
    assert validate_subject_mask_quality_eye_verdict_record(forged) == forged
    with pytest.raises(ValueError, match="dense digest comparison differs from the sealed"):
        validate_live_subject_mask_quality_eye_verdict_record(root, forged)
