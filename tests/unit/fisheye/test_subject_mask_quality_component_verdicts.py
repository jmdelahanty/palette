"""Component-generic verdict records of a named subject-mask quality run.

Also pins the eye-verdict record (schema v2) the eye-angle gate seals: the
component-generic API must leave its bytes exactly as they are.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
)
from fisheye.shared.zarr.subject_mask_quality_eye_pair_connectivity import (
    SubjectV1LrEyePairConnectivityQualityPolicy,
)
from fisheye.shared.zarr.subject_mask_quality_body_containment import (
    SubjectV1LrBodyContainmentQualityPolicy,
)
from fisheye.shared.zarr.subject_mask_quality_verdicts import (
    SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_ID,
    SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_VERSION,
    build_subject_mask_quality_component_verdict_record,
    build_subject_mask_quality_eye_verdict_record,
    resolve_subject_mask_quality_component_verdicts,
    resolve_subject_mask_quality_eye_verdicts,
    validate_live_subject_mask_quality_component_verdict_record,
    validate_live_subject_mask_quality_eye_verdict_record,
    validate_subject_mask_quality_component_verdict_record,
    validate_subject_mask_quality_eye_verdict_record,
)
from fisheye.shared.zarr_run_completion import (
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
)
from tests.unit.fisheye import test_subject_mask_quality_body_containment as body
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

RUN = "quality_verdicts_001"

# The eye-verdict record fields that do not depend on where or when the
# fixture was published (manifest digests carry publication paths and are
# re-derived below instead).
GOLDEN_EYE_RECORD_STABLE_FIELDS = {
    "schema_id": "palette.subject_mask_quality_eye_verdict_record",
    "schema_version": 2,
    "run_name": RUN,
    "run_path": f"subject_mask_quality_runs/{RUN}",
    "run_completion_status": "complete",
    "manifest_schema_version": 2,
    "profile_id": "subject_v1_lr_eye_pair_connectivity_observation_local",
    "profile_version": 1,
    "profile_digest": "ef1cd4a74d12d89875202435fe1609a37ddf8597c95d1917f01b2a7c39c43397",
    "policy_digest": "00f38496bb11f31ec84eb2df45781c260ef0a698459332abf12f279c5bffc345",
    "raw_source": None,
    "row_count": 4,
    "component_labels": ["subject_body", "eye_left", "eye_right", "swim_bladder"],
    "eye_component_columns": {"eye_left": 1, "eye_right": 2},
    "arrays": {
        "proposed_component_usable": {
            "shape": [4, 4],
            "dtype": "bool",
            "digest_algorithm": "sha256_c_contiguous_bytes_v1",
            "sha256": "aba1cd38bbcf9cc96d56c0fcd17b9c9d7db3073e8dffede7918500da32f92330",
        },
        "instance_key": {
            "shape": [4],
            "dtype": "uint64",
            "digest_algorithm": "sha256_c_contiguous_bytes_v1",
            "sha256": "82984661133dca6209847ea4e962bfef00fbe5515b6da6dd56686dfb8a2c9742",
        },
        "source_acquisition_frame_index": {
            "shape": [4],
            "dtype": "int64",
            "digest_algorithm": "sha256_c_contiguous_bytes_v1",
            "sha256": "de2d8c6eb853dba0d58a47dfa57fdfdb14d9b66480736121877203a13e1cbfd2",
        },
        "source_mask_row_ids": {
            "shape": [4],
            "dtype": "int64",
            "digest_algorithm": "sha256_c_contiguous_bytes_v1",
            "sha256": "a1e03200f1f82ad2c1cec8795c271aaecf98f5aa2d151d2229ec5fa0c177cf77",
        },
    },
    "eye_unusable_row_counts": {
        "eye_left": 1,
        "eye_right": 1,
        "either_eye": 1,
        "both_eyes": 1,
    },
    "validation": (
        "validate_subject_mask_quality_publication: manifest envelope, decoded array "
        "digests, refined and raw source manifests, direct and consolidated metadata, "
        "physical storage plan"
    ),
    "refined_source_arrays_verified": [
        "instance_key",
        "source_crop_row_ids",
        "source_acquisition_frame_index",
        "frame_row_offsets",
        "available_channels",
    ],
    "refined_dense_digest_comparison": {
        "quality_source_digest_algorithm": "sha256_c_contiguous_bytes_v1",
        "quality_source_digest": (
            "a391aee238632d69d6ae885c2aab4b20f8432d8fae86aafaf652c1966c0efabf"
        ),
        "refined_manifest_digest_algorithm": "sha256_c_contiguous_bytes_v1",
        "refined_manifest_digest": (
            "a391aee238632d69d6ae885c2aab4b20f8432d8fae86aafaf652c1966c0efabf"
        ),
        "outcome": "equal",
        "masks_roi_rehashed": False,
    },
}


def _quality_fixture(tmp_path: Path, policy: Any) -> tuple[Any, Any, Any]:
    """(recording root, quality publication, refined publication)."""

    refined = rb._publish_refined(tmp_path / "recordings")  # noqa: SLF001
    quality = body._publish(tmp_path, refined, RUN, policy)  # noqa: SLF001
    root = zarr.open_group(str(refined.output_path), mode="r", use_consolidated=False)
    return root, quality, refined


def test_eye_verdict_record_bytes_are_pinned(tmp_path: Path) -> None:
    root, quality, _refined = _quality_fixture(
        tmp_path, SubjectV1LrEyePairConnectivityQualityPolicy()
    )
    record = build_subject_mask_quality_eye_verdict_record(
        root, RUN, quality_store=quality.output_path
    )
    quality_group = zarr.open_group(
        str(quality.output_path / "subject_mask_quality_runs" / RUN),
        mode="r",
        use_consolidated=False,
    )
    quality_manifest = dict(quality_group.attrs["run_manifest"])
    refined_manifest = dict(
        root["refined_subject_masks_runs/refined_001"].attrs[
            SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE
        ]
    )
    expected_body = {
        **GOLDEN_EYE_RECORD_STABLE_FIELDS,
        "manifest_payload_digest": quality_manifest["payload_digest"],
        "manifest_sha256": canonical_json_sha256(quality_manifest),
        "refined_source": {
            "run_name": "refined_001",
            "run_path": "refined_subject_masks_runs/refined_001",
            "manifest_sha256": canonical_json_sha256(refined_manifest),
            "manifest_payload_digest": refined_manifest["payload_digest"],
        },
        "quality_store": str(quality.output_path.resolve()),
    }
    assert {key: value for key, value in record.items() if key != "record_sha256"} == (
        expected_body
    )
    # Field order is part of the record bytes the gate seals.
    assert list(record) == [
        "schema_id",
        "schema_version",
        "run_name",
        "run_path",
        "run_completion_status",
        "manifest_schema_version",
        "manifest_payload_digest",
        "manifest_sha256",
        "profile_id",
        "profile_version",
        "profile_digest",
        "policy_digest",
        "refined_source",
        "raw_source",
        "row_count",
        "component_labels",
        "eye_component_columns",
        "arrays",
        "eye_unusable_row_counts",
        "validation",
        "quality_store",
        "refined_source_arrays_verified",
        "refined_dense_digest_comparison",
        "record_sha256",
    ]
    assert record["record_sha256"] == canonical_json_sha256(expected_body)
    assert validate_subject_mask_quality_eye_verdict_record(record) == record
    assert validate_live_subject_mask_quality_eye_verdict_record(root, record) == record
    reopened = resolve_subject_mask_quality_eye_verdicts(
        root, RUN, sealed_record=record, quality_store=quality.output_path
    )
    assert reopened.record == record
    assert reopened.eye_usable(0, 4).tolist() == [
        [True, True],
        [False, False],
        [True, True],
        [True, True],
    ]


# --- Component-generic verdict record ---------------------------------------

BODY_ID = "subject_v1_lr_eye_pair_connectivity_body_containment_observation_local"
BODY_DIGEST = "03a71a15048b83168422feaeb6372e8d970ea2b661060ddb6931c4f7f139d155"
CONN_ID = "subject_v1_lr_eye_pair_connectivity_observation_local"
CONN_DIGEST = GOLDEN_EYE_RECORD_STABLE_FIELDS["policy_digest"]
BODY_ADMITTED = frozenset({(BODY_ID, 1, BODY_DIGEST)})


def _sha256(values: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


@pytest.fixture()
def body_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A body-containment quality run over a refined member with a wall row."""

    monkeypatch.setattr(rb, "_surfaces", body._e2e_surfaces)  # noqa: SLF001
    root, quality, refined = _quality_fixture(
        tmp_path, SubjectV1LrBodyContainmentQualityPolicy()
    )
    return {
        "root": root,
        "store": quality.output_path,
        "refined": refined,
        "group_path": quality.output_path / "subject_mask_quality_runs" / RUN,
    }


def _build(case: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "component": "subject_body",
        "admitted_recipes": BODY_ADMITTED,
        "quality_store": case["store"],
    }
    kwargs.update(overrides)
    return build_subject_mask_quality_component_verdict_record(case["root"], RUN, **kwargs)


def test_component_record_accepts_a_body_containment_run(body_run: dict[str, Any]) -> None:
    record = _build(body_run)
    group = zarr.open_group(str(body_run["group_path"]), mode="r", use_consolidated=False)
    verdicts = np.asarray(group["proposed_component_usable"][...], dtype=bool)
    eye = build_subject_mask_quality_eye_verdict_record(
        body_run["root"], RUN, quality_store=body_run["store"]
    )

    assert record["schema_id"] == SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_ID
    assert record["schema_id"] == "palette.subject_mask_quality_component_verdict_record"
    assert record["schema_version"] == SUBJECT_MASK_QUALITY_COMPONENT_VERDICT_RECORD_SCHEMA_VERSION == 1
    assert record["component"] == "subject_body" and record["component_column"] == 0
    assert (record["profile_id"], record["profile_version"], record["policy_digest"]) == (
        BODY_ID,
        1,
        BODY_DIGEST,
    )
    assert record["run_completion_status"] == "complete"
    assert record["row_count"] == 4
    assert record["component_unusable_row_count"] == 1
    assert record["verdict_column"] == {
        "array": "proposed_component_usable",
        "component": "subject_body",
        "column": 0,
        "shape": [4],
        "dtype": "bool",
        "digest_algorithm": "sha256_c_contiguous_bytes_v1",
        "sha256": _sha256(verdicts[:, 0]),
    }
    for path in ("instance_key", "source_acquisition_frame_index", "source_mask_row_ids"):
        values = np.asarray(group[path][...])
        assert record["arrays"][path] == {
            "shape": [4],
            "dtype": str(values.dtype),
            "digest_algorithm": "sha256_c_contiguous_bytes_v1",
            "sha256": _sha256(values),
        }
    # Shared admission fields are the eye record's, byte for byte.
    for field in (
        "run_name",
        "run_path",
        "manifest_schema_version",
        "manifest_payload_digest",
        "manifest_sha256",
        "profile_digest",
        "refined_source",
        "raw_source",
        "component_labels",
        "arrays",
        "validation",
        "quality_store",
        "refined_source_arrays_verified",
        "refined_dense_digest_comparison",
    ):
        assert record[field] == eye[field], field
    assert record["record_sha256"] == canonical_json_sha256(
        {key: value for key, value in record.items() if key != "record_sha256"}
    )

    # Round trip: build -> validate -> validate-live -> resolve (live, sealed).
    assert validate_subject_mask_quality_component_verdict_record(
        record, component="subject_body", admitted_recipes=BODY_ADMITTED
    ) == record
    assert validate_live_subject_mask_quality_component_verdict_record(
        body_run["root"], record, admitted_recipes=BODY_ADMITTED
    ) == record
    live = resolve_subject_mask_quality_component_verdicts(
        body_run["root"],
        RUN,
        component="subject_body",
        admitted_recipes=BODY_ADMITTED,
        sealed_record=record,
        quality_store=body_run["store"],
    )
    sealed = resolve_subject_mask_quality_component_verdicts(
        body_run["root"],
        RUN,
        component="subject_body",
        admitted_recipes=BODY_ADMITTED,
        sealed_record=record,
        validate_live=False,
        quality_store=body_run["store"],
    )
    for reader in (live, sealed):
        assert reader.record == record
        assert reader.usable(0, 4).tolist() == [True, False, True, True]
        assert reader.usable(1, 3).tolist() == [False, True]
        reader.require_verdict_column_digest()
        refined = body_run["root"]["refined_subject_masks_runs/refined_001"]
        reader.require_row_identity(
            instance_key=np.asarray(refined["instance_key"][...]),
            source_acquisition_frame_index=np.asarray(
                refined["source_acquisition_frame_index"][...]
            ),
        )
    # The eye columns of the same run read through the generic reader too.
    left = _build(body_run, component="eye_left")
    assert left["component_column"] == 1
    assert left["verdict_column"]["sha256"] == _sha256(verdicts[:, 1])


def test_component_record_refusals(body_run: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="has no component 'tail'"):
        _build(body_run, component="tail")
    for bad in ("", None, 3):
        with pytest.raises(ValueError, match="one exact label"):
            _build(body_run, component=bad)
    conn_only = frozenset({(CONN_ID, 1, CONN_DIGEST)})
    with pytest.raises(ValueError, match="does not admit as a subject_body verdict"):
        _build(body_run, admitted_recipes=conn_only)
    other_digest = frozenset({(BODY_ID, 1, "0" * 64)})
    with pytest.raises(ValueError, match="does not admit"):
        _build(body_run, admitted_recipes=other_digest)
    for bad in (frozenset(), None, "x", [(BODY_ID, "1", BODY_DIGEST)], [(BODY_ID, 1)]):
        with pytest.raises(ValueError, match="admitted"):
            _build(body_run, admitted_recipes=bad)

    record = _build(body_run)
    # Grammar: tampered fields, wrong component, recipe no longer admitted.
    for key, value in (
        ("component_unusable_row_count", 0),
        ("component_column", 1),
        ("row_count", 5),
        ("profile_id", CONN_ID),
    ):
        with pytest.raises(ValueError, match="tampered|stale"):
            validate_subject_mask_quality_component_verdict_record(dict(record, **{key: value}))
    with pytest.raises(ValueError, match="not exact"):
        validate_subject_mask_quality_component_verdict_record(
            {k: v for k, v in record.items() if k != "verdict_column"}
        )
    with pytest.raises(ValueError, match="not 'eye_left'"):
        validate_subject_mask_quality_component_verdict_record(record, component="eye_left")
    with pytest.raises(ValueError, match="does not admit"):
        validate_subject_mask_quality_component_verdict_record(
            record, admitted_recipes=conn_only
        )
    with pytest.raises(ValueError, match="does not admit"):
        validate_live_subject_mask_quality_component_verdict_record(
            body_run["root"], record, admitted_recipes=conn_only
        )
    # An eye-verdict record is not a component record, nor the reverse.
    eye = build_subject_mask_quality_eye_verdict_record(
        body_run["root"], RUN, quality_store=body_run["store"]
    )
    with pytest.raises(ValueError, match="fields are not exact"):
        validate_subject_mask_quality_component_verdict_record(eye)
    with pytest.raises(ValueError, match="fields are not exact"):
        validate_subject_mask_quality_eye_verdict_record(record)

    # Row identity of another consumer.
    reader = resolve_subject_mask_quality_component_verdicts(
        body_run["root"],
        RUN,
        component="subject_body",
        admitted_recipes=BODY_ADMITTED,
        sealed_record=record,
        validate_live=False,
        quality_store=body_run["store"],
    )
    refined = body_run["root"]["refined_subject_masks_runs/refined_001"]
    keys = np.asarray(refined["instance_key"][...])
    frames = np.asarray(refined["source_acquisition_frame_index"][...])
    with pytest.raises(ValueError, match="instance_key differs"):
        reader.require_row_identity(
            instance_key=keys[::-1].copy(), source_acquisition_frame_index=frames
        )
    with pytest.raises(ValueError, match="source_acquisition_frame_index differs"):
        reader.require_row_identity(
            instance_key=keys, source_acquisition_frame_index=frames + 1
        )
    with pytest.raises(ValueError, match="has 4 rows"):
        reader.require_row_identity(
            instance_key=keys[:3], source_acquisition_frame_index=frames[:3]
        )
    with pytest.raises(ValueError, match="names another quality run"):
        resolve_subject_mask_quality_component_verdicts(
            body_run["root"],
            "quality_other",
            component="subject_body",
            admitted_recipes=BODY_ADMITTED,
            sealed_record=record,
            validate_live=False,
            quality_store=body_run["store"],
        )


def test_component_record_refuses_a_tampered_verdict_array(body_run: dict[str, Any]) -> None:
    record = _build(body_run)
    group = zarr.open_group(str(body_run["group_path"]), mode="r+", use_consolidated=False)
    verdicts = np.asarray(group["proposed_component_usable"][...], dtype=bool)
    verdicts[1, 0] = True  # the wall row's body verdict flipped to usable
    group["proposed_component_usable"][...] = verdicts

    reader = resolve_subject_mask_quality_component_verdicts(
        body_run["root"],
        RUN,
        component="subject_body",
        admitted_recipes=BODY_ADMITTED,
        sealed_record=record,
        validate_live=False,
        quality_store=body_run["store"],
    )
    with pytest.raises(ValueError, match="differs from its sealed digest"):
        reader.require_verdict_column_digest()
    with pytest.raises(ValueError, match="fails publication validation"):
        resolve_subject_mask_quality_component_verdicts(
            body_run["root"],
            RUN,
            component="subject_body",
            admitted_recipes=BODY_ADMITTED,
            sealed_record=record,
            quality_store=body_run["store"],
        )
    with pytest.raises(ValueError, match="fails publication validation"):
        _build(body_run)


def test_component_record_refuses_an_incomplete_or_changed_run(
    body_run: dict[str, Any],
) -> None:
    record = _build(body_run)
    group = zarr.open_group(str(body_run["group_path"]), mode="r+", use_consolidated=False)
    complete = group.attrs[RUN_COMPLETION_STATUS_ATTR]
    assert complete == RUN_STATUS_COMPLETE
    group.attrs[RUN_COMPLETION_STATUS_ATTR] = "pending"
    with pytest.raises(ValueError, match="is not complete"):
        _build(body_run)
    with pytest.raises(ValueError, match="sealed subject-mask quality run is no longer complete"):
        validate_live_subject_mask_quality_component_verdict_record(
            body_run["root"], record, admitted_recipes=BODY_ADMITTED
        )
    group.attrs[RUN_COMPLETION_STATUS_ATTR] = complete
    manifest = dict(group.attrs["run_manifest"])
    group.attrs["run_manifest"] = {**manifest, "extra": 1}
    with pytest.raises(ValueError, match="subject-mask quality run manifest changed"):
        validate_live_subject_mask_quality_component_verdict_record(
            body_run["root"], record, admitted_recipes=BODY_ADMITTED
        )
