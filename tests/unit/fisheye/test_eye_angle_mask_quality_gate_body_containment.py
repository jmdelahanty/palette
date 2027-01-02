"""The eye-mask quality gate admits the body-containment recipe.

One quality run of the body-containment recipe can serve both the eye gate
(per-eye verdicts, which are the connectivity recipe's) and a later
subject_body gate.  End to end: an existing recording, the real quality
driver (twice: the connectivity recipe and the body-containment recipe over
the same refined member), and the real v7 gate with nothing patched on the
admission path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.analysis import eye_angle_analysis as eye_writer
from fisheye.shared.zarr.subject_mask_quality_body_containment import (
    OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY,
    SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID,
)
from tests.unit.fisheye import test_eye_angle_mask_quality_gate as gate
from tests.unit.fisheye import test_eye_angle_method_v7 as tv7
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

BODY_ID = SUBJECT_V1_LR_BODY_CONTAINMENT_QUALITY_PROFILE_ID
BODY_POLICY_DIGEST = "03a71a15048b83168422feaeb6372e8d970ea2b661060ddb6931c4f7f139d155"
BODY_QUALITY_RUN = "quality_body_e2e_001"
E2E_WALL = 5  # the stored body is a wall line; eyes and swim bladder outside it


@pytest.fixture(autouse=True)
def _no_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    # The gate tests' own autouse guard: no stage-completion registry writes.
    monkeypatch.setattr(eye_writer, "emit_eye_angle_stage_completion", lambda *a, **k: False)
    monkeypatch.setattr(gate.mod, "emit_eye_angle_stage_completion", lambda *a, **k: False)


def test_body_containment_recipe_is_on_the_allow_list_with_its_default_policy() -> None:
    assert (BODY_ID, 1, BODY_POLICY_DIGEST) in (
        eye_writer.EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES
    )
    assert gate._default_policy_digest(BODY_ID) == BODY_POLICY_DIGEST  # noqa: SLF001
    # The two pre-existing entries are unchanged.
    assert (
        gate.CONNECTIVITY_ID,
        1,
        gate.CONNECTIVITY_POLICY_DIGEST,
    ) in eye_writer.EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES
    assert (
        "subject_v1_lr_raw_agreement_observation_local",
        1,
        "55fac4469ee194b4e5a74ae93e6c795637f9306e81fac4887eb07465be4d6384",
    ) in eye_writer.EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES
    # Plus body-containment version 2 (test_body_containment_v2_... below).
    assert len(eye_writer.EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES) == 4


def test_gated_v7_eye_verdicts_equal_the_connectivity_recipe_on_the_same_masks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.cluster.subject_masks import publish_refined_member_quality as driver
    from fisheye.shared import run_provenance

    original_masks = gate._e2e_masks  # noqa: SLF001

    def masks_with_a_wall_row() -> np.ndarray:
        masks = original_masks()
        masks[E2E_WALL, rb.BODY] = 0
        masks[E2E_WALL, rb.BODY, 23, :] = 1
        return masks

    monkeypatch.setattr(gate, "_e2e_masks", masks_with_a_wall_row)
    body_store = tmp_path / "shadow_body" / f"{BODY_QUALITY_RUN}.zarr"
    original_geometry = tv7.write_eye_geometry_run

    def body_quality_then_geometry(root, **kwargs):  # noqa: ANN001, ANN003
        # The body-containment run is made by the real driver over the same
        # refined member, right after the connectivity run and before the v7
        # eye-geometry fixture is written (as build_e2e_source does for it).
        scratch = tmp_path / "scratch_body"
        scratch.mkdir()

        def clean_identity(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
            return dict(gate.E2E_PRODUCER_IDENTITY)

        with monkeypatch.context() as pinned:
            pinned.setattr(driver, "git_identity", clean_identity)
            pinned.setattr(run_provenance, "git_identity", clean_identity)
            status = _apply_body_quality()
        assert status == 0
        return original_geometry(root, **kwargs)

    def _apply_body_quality() -> int:
        scratch = tmp_path / "scratch_body"
        return driver.main(
            [
                "apply",
                "--analysis-zarr",
                str(tmp_path / "source.zarr"),
                "--refined-run",
                gate.REFINED_RUN,
                "--quality-recipe",
                BODY_ID,
                "--output-run",
                BODY_QUALITY_RUN,
                "--output-root",
                str(tmp_path / "shadow_body"),
                "--scratch-root",
                str(scratch),
                "--json",
            ]
        )

    monkeypatch.setattr(tv7, "write_eye_geometry_run", body_quality_then_geometry)
    source, conn_store = gate.build_e2e_source(tmp_path, monkeypatch, gate.V7)
    assert body_store.is_dir()

    def quality(store: Path, run: str):  # noqa: ANN202
        group = zarr.open_group(
            str(store / "subject_mask_quality_runs" / run), mode="r", use_consolidated=False
        )
        return (
            np.asarray(group["proposed_component_usable"][:], dtype=bool),
            np.asarray(group["observation_quality_flags"][:]).astype(np.uint16),
        )

    conn_usable, conn_flags = quality(conn_store, gate.E2E_QUALITY_RUN)
    body_usable, body_flags = quality(body_store, BODY_QUALITY_RUN)
    # Per-eye and swim-bladder verdicts identical; only subject_body differs,
    # on the wall row alone.
    np.testing.assert_array_equal(body_usable[:, 1:], conn_usable[:, 1:])
    assert conn_usable[:, 0].all()
    assert np.flatnonzero(~body_usable[:, 0]).tolist() == [E2E_WALL]
    flag = OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY
    assert np.flatnonzero(body_flags & np.uint16(flag)).tolist() == [E2E_WALL]
    np.testing.assert_array_equal(body_flags & np.uint16(0x3FFF), conn_flags)
    # The wall row's eyes stay usable: the eye gate keeps its per-eye verdict.
    assert body_usable[E2E_WALL, 1] and body_usable[E2E_WALL, 2]

    zarr.consolidate_metadata(str(source))
    by_conn = gate.run_writer(
        source,
        "eye_gated_conn",
        gate.V7,
        "--mask-quality-run",
        gate.E2E_QUALITY_RUN,
        "--mask-quality-store",
        str(conn_store),
    )
    by_body = gate.run_writer(
        source,
        "eye_gated_body",
        gate.V7,
        "--mask-quality-run",
        BODY_QUALITY_RUN,
        "--mask-quality-store",
        str(body_store),
    )
    c, b = gate._decoded(by_conn), gate._decoded(by_body)  # noqa: SLF001
    assert c.keys() == b.keys()
    for key, values in c.items():
        np.testing.assert_array_equal(b[key], values, err_msg=key)
    reasons = b["roi_qa/reason_codes"].astype(np.uint16)
    assert reasons[gate.E2E_FUSED] & gate.LEFT_BIT and reasons[gate.E2E_FUSED] & gate.RIGHT_BIT
    assert not reasons[E2E_WALL] & (gate.LEFT_BIT | gate.RIGHT_BIT)

    attrs = dict(by_body.attrs)
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    block = attrs["eye_angle_source_contracts"]["mask_quality"]
    assert block["admitted_recipe"] == [BODY_ID, 1, BODY_POLICY_DIGEST]
    record = block["quality_run"]
    assert (record["profile_id"], record["profile_version"], record["policy_digest"]) == (
        BODY_ID,
        1,
        BODY_POLICY_DIGEST,
    )
    assert record["raw_source"] is None and record["manifest_schema_version"] == 2
    assert record["quality_store"] == str(body_store.resolve())
    gate_block = attrs["eye_angle_algorithm_contract"]["mask_quality_gate"]
    assert gate_block["recipe"] == {
        "profile_id": BODY_ID,
        "profile_version": 1,
        "policy_digest": BODY_POLICY_DIGEST,
    }
    conn_attrs = dict(by_conn.attrs)
    assert (
        gate_block["gated_row_counts"]
        == conn_attrs["eye_angle_algorithm_contract"]["mask_quality_gate"]["gated_row_counts"]
    )
    # The connectivity-gated run records only its own recipe, as before.
    assert conn_attrs["eye_angle_source_contracts"]["mask_quality"]["admitted_recipe"] == [
        gate.CONNECTIVITY_ID,
        1,
        gate.CONNECTIVITY_POLICY_DIGEST,
    ]
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(conn_attrs) == ()


# --- Body-containment version 2 ----------------------------------------------

BODY_V2_POLICY_DIGEST = "d707b645c54e3cc28788c95ca3adf0c5e95b36f3298f74fe120a995eab68b1c6"
BODY_V2_QUALITY_RUN = "quality_body_v2_e2e_001"
JUDGED = 9  # present_organs_mostly_outside_subject_body_count


def test_body_containment_v2_is_on_the_allow_list_with_its_default_policy() -> None:
    assert (BODY_ID, 2, BODY_V2_POLICY_DIGEST) in (
        eye_writer.EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES
    )
    assert gate._default_policy_digest(BODY_ID, 2) == BODY_V2_POLICY_DIGEST  # noqa: SLF001
    assert (BODY_ID, 1, BODY_POLICY_DIGEST) in (
        eye_writer.EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES
    )


def test_gated_v7_eye_verdicts_of_body_containment_v2_equal_the_connectivity_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same end-to-end path as the version 1 test above, with the quality run
    made by the real driver with ``--quality-recipe-version 2``.  Rows: the
    gate fixture's rows plus a wall row (all three organs outside: judged,
    body unusable) and a row whose swim bladder alone is outside (judged,
    one of three: body usable in version 2)."""

    from fisheye.cluster.subject_masks import publish_refined_member_quality as driver
    from fisheye.shared import run_provenance

    original_masks = gate._e2e_masks  # noqa: SLF001
    bladder_row = E2E_WALL - 1
    assert bladder_row != gate.E2E_FUSED

    def masks_with_wall_and_bladder_rows() -> np.ndarray:
        masks = original_masks()
        masks[E2E_WALL, rb.BODY] = 0
        masks[E2E_WALL, rb.BODY, 23, :] = 1
        assert masks[bladder_row, rb.BLADDER].any()
        masks[bladder_row, rb.BODY][masks[bladder_row, rb.BLADDER] > 0] = 0
        return masks

    monkeypatch.setattr(gate, "_e2e_masks", masks_with_wall_and_bladder_rows)
    body_store = tmp_path / "shadow_body" / f"{BODY_V2_QUALITY_RUN}.zarr"
    original_geometry = tv7.write_eye_geometry_run

    def body_quality_then_geometry(root, **kwargs):  # noqa: ANN001, ANN003
        scratch = tmp_path / "scratch_body"
        scratch.mkdir()

        def clean_identity(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
            return dict(gate.E2E_PRODUCER_IDENTITY)

        with monkeypatch.context() as pinned:
            pinned.setattr(driver, "git_identity", clean_identity)
            pinned.setattr(run_provenance, "git_identity", clean_identity)
            status = driver.main(
                [
                    "apply",
                    "--analysis-zarr",
                    str(tmp_path / "source.zarr"),
                    "--refined-run",
                    gate.REFINED_RUN,
                    "--quality-recipe",
                    BODY_ID,
                    "--quality-recipe-version",
                    "2",
                    "--output-run",
                    BODY_V2_QUALITY_RUN,
                    "--output-root",
                    str(tmp_path / "shadow_body"),
                    "--scratch-root",
                    str(scratch),
                    "--json",
                ]
            )
        assert status == 0
        return original_geometry(root, **kwargs)

    monkeypatch.setattr(tv7, "write_eye_geometry_run", body_quality_then_geometry)
    source, conn_store = gate.build_e2e_source(tmp_path, monkeypatch, gate.V7)
    assert body_store.is_dir()

    def quality(store: Path, run: str):  # noqa: ANN202
        group = zarr.open_group(
            str(store / "subject_mask_quality_runs" / run), mode="r", use_consolidated=False
        )
        return (
            np.asarray(group["proposed_component_usable"][:], dtype=bool),
            np.asarray(group["observation_quality_flags"][:]).astype(np.uint16),
            np.asarray(group["observation_metric_valid"][:], dtype=bool),
        )

    conn_usable, conn_flags, _ = quality(conn_store, gate.E2E_QUALITY_RUN)
    body_usable, body_flags, body_valid = quality(body_store, BODY_V2_QUALITY_RUN)
    np.testing.assert_array_equal(body_usable[:, 1:], conn_usable[:, 1:])
    flag = OBSERVATION_FLAG_PRESENT_ORGAN_MOSTLY_OUTSIDE_SUBJECT_BODY
    np.testing.assert_array_equal(body_flags & np.uint16(0x3FFF), conn_flags)
    assert set(np.flatnonzero(body_flags & np.uint16(flag)).tolist()) == {
        bladder_row,
        E2E_WALL,
    }
    # Version 2: only the wall row's body is unusable; the bladder row (one
    # organ of three outside) is judged and its body stays usable.
    assert np.flatnonzero(~body_usable[:, 0]).tolist() == [E2E_WALL]
    assert body_valid[E2E_WALL, JUDGED] and body_valid[bladder_row, JUDGED]

    zarr.consolidate_metadata(str(source))
    by_conn = gate.run_writer(
        source,
        "eye_gated_conn",
        gate.V7,
        "--mask-quality-run",
        gate.E2E_QUALITY_RUN,
        "--mask-quality-store",
        str(conn_store),
    )
    by_body = gate.run_writer(
        source,
        "eye_gated_body_v2",
        gate.V7,
        "--mask-quality-run",
        BODY_V2_QUALITY_RUN,
        "--mask-quality-store",
        str(body_store),
    )
    c, b = gate._decoded(by_conn), gate._decoded(by_body)  # noqa: SLF001
    assert c.keys() == b.keys()
    for key, values in c.items():
        np.testing.assert_array_equal(b[key], values, err_msg=key)

    attrs = dict(by_body.attrs)
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    block = attrs["eye_angle_source_contracts"]["mask_quality"]
    assert block["admitted_recipe"] == [BODY_ID, 2, BODY_V2_POLICY_DIGEST]
    gate_block = attrs["eye_angle_algorithm_contract"]["mask_quality_gate"]
    assert gate_block["recipe"] == {
        "profile_id": BODY_ID,
        "profile_version": 2,
        "policy_digest": BODY_V2_POLICY_DIGEST,
    }
    conn_attrs = dict(by_conn.attrs)
    assert (
        gate_block["gated_row_counts"]
        == conn_attrs["eye_angle_algorithm_contract"]["mask_quality_gate"]["gated_row_counts"]
    )
