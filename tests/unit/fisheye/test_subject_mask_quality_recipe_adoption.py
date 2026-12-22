"""Adopted quality partitions must declare the publication's recipe.

Before recipes existed, the partition and assembly validators accepted only
the default profile and policy.  These tests pin that behaviour for default
runs (and the analogous rule for every other recipe) against a test-only
"foreign" recipe whose metric axes, flag registries and kernel output are
identical to the default's, so no shape check can be what refuses it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.shared.zarr import subject_mask_quality_recipes as recipes_mod
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_quality_manifest import (
    validate_subject_mask_quality_run_manifest,
)
from fisheye.shared.zarr.subject_mask_quality_partition import (
    build_subject_mask_quality_partition_assembly,
    load_subject_mask_quality_partition_arrays,
    validate_subject_mask_quality_partition,
    validate_subject_mask_quality_partition_assembly,
)
from fisheye.shared.zarr.subject_mask_quality_producer import (
    SubjectV1LrObservationQualityPolicy,
    compute_subject_mask_quality_block,
    quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_recipes import (
    SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_RECIPE,
    SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE,
    SubjectMaskQualityRecipe,
    default_subject_mask_quality_recipe,
)
from fisheye.shared.zarr.subject_mask_quality_schema import SubjectMaskQualityProfile
from tests.unit.fisheye import test_subject_mask_quality_eye_pair_connectivity as conn
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

FOREIGN_ID = "subject_v1_lr_test_foreign_observation_local"
PARTITION_REFUSAL = "^Quality partition component or quality contract differs.$"
ASSEMBLY_REFUSAL = "^Quality partition assembly is incomplete.$"


@dataclass(frozen=True)
class _ForeignPolicy:
    """Test-only policy: the default policy relabelled as another family."""

    base: SubjectV1LrObservationQualityPolicy = SubjectV1LrObservationQualityPolicy()

    def payload(self) -> dict[str, object]:
        return {**self.base.payload(), "policy_id": FOREIGN_ID}

    @property
    def policy_digest(self) -> str:
        return canonical_json_sha256(self.payload())

    def as_manifest(self) -> dict[str, object]:
        return {**self.payload(), "policy_digest": self.policy_digest}


def _foreign_profile(policy: _ForeignPolicy) -> SubjectMaskQualityProfile:
    base = quality_profile_for_policy(policy.base)
    return SubjectMaskQualityProfile(
        profile_id=FOREIGN_ID,
        profile_version=1,
        policy_digest=policy.policy_digest,
        component_metrics=base.component_metrics,
        observation_metrics=base.observation_metrics,
        component_flag_map=dict(base.component_flag_map),
        observation_flag_map=dict(base.observation_flag_map),
    )


def _foreign_block(masks, *, available_channels, components, policy):  # noqa: ANN001, ANN202
    return compute_subject_mask_quality_block(
        masks,
        available_channels=available_channels,
        components=components,
        policy=policy.base,
    )


FOREIGN_RECIPE = SubjectMaskQualityRecipe(
    profile_id=FOREIGN_ID,
    profile_version=1,
    policy_type=_ForeignPolicy,
    profile_for_policy=_foreign_profile,
    compute_block=_foreign_block,
)


@pytest.fixture()
def foreign_registered(monkeypatch: pytest.MonkeyPatch) -> SubjectMaskQualityRecipe:
    """Register the foreign recipe for one test (the registry is read-only)."""

    monkeypatch.setattr(
        recipes_mod,
        "SUBJECT_MASK_QUALITY_RECIPES",
        MappingProxyType(
            {**recipes_mod.SUBJECT_MASK_QUALITY_RECIPES, FOREIGN_RECIPE.key: FOREIGN_RECIPE}
        ),
    )
    return FOREIGN_RECIPE


def _same_shape_partitions(tmp_path: Path) -> dict[str, Any]:
    fixture = rb._worker_fixture()  # noqa: SLF001
    default = rb._partition(fixture, tmp_path / "default", recipe=None)  # noqa: SLF001
    foreign = rb._partition(fixture, tmp_path / "foreign", recipe=FOREIGN_ID)  # noqa: SLF001
    default_arrays = load_subject_mask_quality_partition_arrays(tmp_path / "default")
    foreign_arrays = load_subject_mask_quality_partition_arrays(tmp_path / "foreign")
    # Same shapes, dtypes and values: only the declared recipe differs.
    assert set(default_arrays) == set(foreign_arrays)
    for path in default_arrays:
        np.testing.assert_array_equal(
            np.asarray(default_arrays[path]), np.asarray(foreign_arrays[path])
        )
    assert foreign["payload"]["quality_profile"]["profile_id"] == FOREIGN_ID
    return {"fixture": fixture, "default": default, "foreign": foreign}


def test_single_partition_must_declare_the_expected_recipe(
    tmp_path: Path, foreign_registered: SubjectMaskQualityRecipe
) -> None:
    built = _same_shape_partitions(tmp_path)
    receipt = built["fixture"]["refined_receipt"]

    validate_subject_mask_quality_partition(
        tmp_path / "default", source_worker_receipt=receipt
    )
    with pytest.raises(ValueError, match=PARTITION_REFUSAL):
        validate_subject_mask_quality_partition(
            tmp_path / "foreign", source_worker_receipt=receipt
        )
    validate_subject_mask_quality_partition(
        tmp_path / "foreign",
        source_worker_receipt=receipt,
        quality_recipe=foreign_registered,
    )
    with pytest.raises(ValueError, match=PARTITION_REFUSAL):
        validate_subject_mask_quality_partition(
            tmp_path / "default",
            source_worker_receipt=receipt,
            quality_recipe=foreign_registered,
        )
    # Both registered non-default recipes keep their own partitions.
    rb._partition(  # noqa: SLF001
        built["fixture"], tmp_path / "conn", recipe=conn.CONN_ID
    )
    validate_subject_mask_quality_partition(
        tmp_path / "conn",
        source_worker_receipt=receipt,
        quality_recipe=SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_RECIPE,
    )
    with pytest.raises(ValueError, match=PARTITION_REFUSAL):
        validate_subject_mask_quality_partition(
            tmp_path / "conn", source_worker_receipt=receipt
        )
    rb._partition(built["fixture"], tmp_path / "raw")  # noqa: SLF001
    validate_subject_mask_quality_partition(
        tmp_path / "raw",
        source_worker_receipt=receipt,
        raw_worker_receipt=built["fixture"]["raw_receipt"],
        quality_recipe=SUBJECT_V1_LR_RAW_AGREEMENT_QUALITY_RECIPE,
    )
    with pytest.raises(ValueError, match=PARTITION_REFUSAL):
        validate_subject_mask_quality_partition(
            tmp_path / "raw", source_worker_receipt=receipt
        )


def test_assembly_must_declare_the_expected_recipe(
    tmp_path: Path, foreign_registered: SubjectMaskQualityRecipe
) -> None:
    built = _same_shape_partitions(tmp_path)
    evidence = rb._evidence([built["fixture"]], raw=False)  # noqa: SLF001
    default = build_subject_mask_quality_partition_assembly(
        [built["default"]],
        n_rois=4,
        producer_commit="c" * 40,
        source_producer_evidence=evidence,
    )
    foreign = build_subject_mask_quality_partition_assembly(
        [built["foreign"]],
        n_rois=4,
        producer_commit="c" * 40,
        source_producer_evidence=evidence,
    )
    validate_subject_mask_quality_partition_assembly(default, n_rois=4)
    with pytest.raises(ValueError, match=ASSEMBLY_REFUSAL):
        validate_subject_mask_quality_partition_assembly(foreign, n_rois=4)
    validate_subject_mask_quality_partition_assembly(
        foreign, n_rois=4, quality_recipe=foreign_registered
    )
    with pytest.raises(ValueError, match=ASSEMBLY_REFUSAL):
        validate_subject_mask_quality_partition_assembly(
            default, n_rois=4, quality_recipe=foreign_registered
        )
    assert default_subject_mask_quality_recipe().key != foreign_registered.key


def _forge_assembly_recipe(manifest: dict[str, Any]) -> dict[str, Any]:
    """Relabel a default manifest's assembly as the foreign recipe, resealed."""

    forged = copy.deepcopy(dict(manifest))
    assembly = forged["payload"]["write_receipt"]["worker_assembly"]
    policy = _ForeignPolicy()
    assembly["payload"]["quality_policy"] = policy.as_manifest()
    assembly["payload"]["quality_profile"] = _foreign_profile(policy).as_manifest()
    assembly["payload_digest"] = canonical_json_sha256(assembly["payload"])
    forged["payload_digest"] = canonical_json_sha256(forged["payload"])
    return forged


def test_default_publication_refuses_same_shaped_foreign_partitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    foreign_registered: SubjectMaskQualityRecipe,
) -> None:
    from fisheye.cluster.subject_masks import publish_recording_bundle as recording

    fixture = conn._recording_publisher_fixture(tmp_path)  # noqa: SLF001
    common = fixture["common"]
    foreign_roots = conn._install_connectivity_partitions(  # noqa: SLF001
        common["draft_zarr"], recipe=FOREIGN_ID
    )

    def publish(label: str, roots, **kwargs):  # noqa: ANN001, ANN202
        return recording.publish_recording_subject_mask_bundle(
            raw_run=f"raw_{label}",
            refined_run=f"refined_{label}",
            quality_run=f"quality_{label}",
            cache_run=f"cache_{label}",
            bundle_id=f"bundle_{label}",
            local_output_root=tmp_path / f"outputs_{label}",
            quality_scratch_root=tmp_path / f"scratch_{label}",
            quality_partition_roots=roots,
            **kwargs,
            **common,
        )

    # Gate 1: each adopted partition is validated against the default recipe.
    with pytest.raises(ValueError, match=PARTITION_REFUSAL):
        publish("refused_partition", foreign_roots)

    # Gate 2: with gate 1 bypassed, the publication's own assembly check
    # refuses the same-shaped foreign assembly before anything is written.
    original = recording.validate_subject_mask_quality_partition

    def lenient_partition_gate(root, **kwargs):  # noqa: ANN001, ANN202
        kwargs["quality_recipe"] = foreign_registered
        return original(root, **kwargs)

    monkeypatch.setattr(
        recording, "validate_subject_mask_quality_partition", lenient_partition_gate
    )
    with pytest.raises(ValueError, match=ASSEMBLY_REFUSAL):
        publish("refused_assembly", foreign_roots)
    monkeypatch.setattr(
        recording, "validate_subject_mask_quality_partition", original
    )
    published = zarr.open_group(
        str(fixture["analysis"]), mode="r", use_consolidated=False
    )
    assert "subject_mask_quality_runs" not in published

    # The legitimate default path still publishes, and its manifest validates.
    publish("default", fixture["default"])
    published = zarr.open_group(
        str(fixture["analysis"]), mode="r", use_consolidated=False
    )
    manifest = published["subject_mask_quality_runs/quality_default"].attrs[
        "run_manifest"
    ]
    assert manifest["payload"]["policy"]["policy_id"] == (
        "subject_v1_lr_observation_local"
    )
    assert validate_subject_mask_quality_run_manifest(manifest) == ()

    # A default-profile manifest whose assembly carries the same-shaped
    # foreign profile is refused by the manifest validator, although the
    # forged assembly is internally valid for the foreign recipe.
    forged = _forge_assembly_recipe(manifest)
    validate_subject_mask_quality_partition_assembly(
        forged["payload"]["write_receipt"]["worker_assembly"],
        n_rois=4,
        quality_recipe=foreign_registered,
    )
    assert validate_subject_mask_quality_run_manifest(forged) == (
        "subject-mask quality worker assembly is invalid: "
        "Quality partition assembly is incomplete.",
    )

    # Both non-default recipes still publish through their own partitions.
    publish("conn", fixture["connectivity"], quality_recipe=conn.CONN_ID)
    published = zarr.open_group(
        str(fixture["analysis"]), mode="r", use_consolidated=False
    )
    conn_manifest = published["subject_mask_quality_runs/quality_conn"].attrs[
        "run_manifest"
    ]
    assert validate_subject_mask_quality_run_manifest(conn_manifest) == ()
