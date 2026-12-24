"""``publish_refined_member_quality materialize``: compute, validate, import.

Real Zarr stores under ``tmp_path`` only, through the real producer, the real
atomic publisher and the real validators.  Patched: only the producing-code
identity (as in the driver's own tests) and, to inject failures, single
functions on the checked path.

The first section pins the reports of the existing verbs (``plan``, the
``import`` dry run, a refusal) so that the import-side refactoring behind the
new verb cannot change them unnoticed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from fisheye.cluster.subject_masks import publish_refined_member_quality as driver
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb
from tests.unit.fisheye.test_publish_refined_member_quality_import import (
    CLEAN_COMMIT,
    CONN_ID,
    _pin_identity,
)

FAMILY = "subject_mask_quality_runs"
RUN = "quality_conn_materialize"
SMALL_BLOCK = 4 * 24 * 24


@pytest.fixture(autouse=True)
def clean_producer(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin_identity(monkeypatch)


def _key_paths(value: Any, prefix: str = "") -> list[str]:
    """Every key path of a JSON document (list items collapsed to ``[]``)."""

    paths: list[str] = []
    if isinstance(value, dict):
        for key in sorted(value):
            path = f"{prefix}.{key}" if prefix else key
            paths.append(path)
            paths.extend(_key_paths(value[key], path))
    elif isinstance(value, list):
        for item in value:
            for path in _key_paths(item, f"{prefix}[]"):
                if path not in paths:
                    paths.append(path)
    return paths


@pytest.fixture()
def plain(tmp_path: Path) -> dict[str, Any]:
    base = tmp_path / "plain"
    recording = Path(
        rb._publish_refined(base / "recordings").output_path  # noqa: SLF001
    ).resolve()
    scratch = base / "scratch"
    scratch.mkdir(parents=True)
    return {
        "base": base,
        "recording": recording,
        "scratch": scratch,
        "shadow": base / "shadow",
        "staging": base / "staging",
        "refined_run": "refined_001",
    }


def _plan_argv(case: dict[str, Any], command: str = "plan") -> list[str]:
    return [
        command,
        "--analysis-zarr",
        str(case["recording"]),
        "--refined-run",
        case["refined_run"],
        "--output-run",
        RUN,
        "--output-root",
        str(case["shadow"]),
        "--quality-recipe",
        CONN_ID,
        "--scratch-root",
        str(case["scratch"]),
        "--source-compute-block-bytes",
        str(SMALL_BLOCK),
        "--json",
    ]


def _import_argv(case: dict[str, Any], *extra: str) -> list[str]:
    return [
        "import",
        "--analysis-zarr",
        str(case["recording"]),
        "--refined-run",
        case["refined_run"],
        "--output-run",
        RUN,
        "--output-root",
        str(case["shadow"]),
        "--json",
        *extra,
    ]


# --- pins on the existing verbs ---------------------------------------------

PLAN_REPORT_KEYS = [
    "command",
    "plan",
    "plan.active_authority_refined_run_informational",
    "plan.component_labels",
    "plan.compute",
    "plan.compute.compute_workers_requested",
    "plan.compute.execution",
    "plan.compute.source_compute_block_bytes",
    "plan.compute.source_compute_block_count",
    "plan.compute.source_compute_block_rows",
    "plan.decoded_read_bytes",
    "plan.decoded_read_bytes.formula",
    "plan.decoded_read_bytes.identity_arrays",
    "plan.decoded_read_bytes.masks_roi",
    "plan.decoded_read_bytes.total",
    "plan.destination",
    "plan.destination.output_root",
    "plan.destination.run_name",
    "plan.destination.run_path",
    "plan.destination.selector_eligible",
    "plan.destination.store",
    "plan.member_validation_bounded_sample_rows",
    "plan.member_validation_bounded_sample_rows.available_channels",
    "plan.member_validation_bounded_sample_rows.frame_row_offsets",
    "plan.member_validation_bounded_sample_rows.instance_key",
    "plan.member_validation_bounded_sample_rows.masks_roi",
    "plan.member_validation_bounded_sample_rows.source_acquisition_frame_index",
    "plan.member_validation_bounded_sample_rows.source_crop_row_ids",
    "plan.n_frames",
    "plan.n_rows",
    "plan.producer",
    "plan.producer.allow_dirty_producer",
    "plan.producer.code_identity_source",
    "plan.producer.producing_commit",
    "plan.producer.producing_commit_dirty",
    "plan.recipe",
    "plan.recipe.policy",
    "plan.recipe.policy_digest",
    "plan.recipe.profile_digest",
    "plan.recipe.profile_id",
    "plan.recipe.profile_version",
    "plan.recording",
    "plan.refined_manifest_digest",
    "plan.refined_manifest_payload_digest",
    "plan.refined_manifest_schema_version",
    "plan.refined_member_is_active_authority",
    "plan.refined_run",
    "plan.refined_run_path",
    "plan.scratch",
    "plan.scratch.bytes_estimate",
    "plan.scratch.root",
    "plan.source_arrays",
    "plan.source_arrays.available_channels",
    "plan.source_arrays.available_channels.dtype",
    "plan.source_arrays.available_channels.shape",
    "plan.source_arrays.frame_row_offsets",
    "plan.source_arrays.frame_row_offsets.dtype",
    "plan.source_arrays.frame_row_offsets.shape",
    "plan.source_arrays.instance_key",
    "plan.source_arrays.instance_key.dtype",
    "plan.source_arrays.instance_key.shape",
    "plan.source_arrays.masks_roi",
    "plan.source_arrays.masks_roi.dtype",
    "plan.source_arrays.masks_roi.shape",
    "plan.source_arrays.source_acquisition_frame_index",
    "plan.source_arrays.source_acquisition_frame_index.dtype",
    "plan.source_arrays.source_acquisition_frame_index.shape",
    "plan.source_arrays.source_crop_row_ids",
    "plan.source_arrays.source_crop_row_ids.dtype",
    "plan.source_arrays.source_crop_row_ids.shape",
    "plan.source_identity_kind",
    "schema_id",
    "schema_version",
    "status",
]

IMPORT_DRY_RUN_KEYS = [
    "apply_writes",
    "command",
    "content_sha256",
    "file_count",
    "manifest",
    "manifest.manifest_digest",
    "manifest.payload_digest",
    "manifest.schema_id",
    "manifest.schema_version",
    "mutates_recording",
    "parent_groups_to_create",
    "physical_bytes",
    "producer",
    "producer.allow_dirty_producer",
    "producer.binding",
    "producer.code_identity_source",
    "producer.environment_identity",
    "producer.fisheye_version",
    "producer.producing_commit",
    "producer.producing_commit_dirty",
    "producer.python_executable",
    "producer.python_version",
    "publication_lock",
    "recipe",
    "recipe.policy_digest",
    "recipe.profile_digest",
    "recipe.profile_id",
    "recipe.profile_version",
    "recording",
    "refined_run",
    "refined_run_path",
    "registry_touched",
    "run_name",
    "run_path",
    "schema_id",
    "schema_version",
    "selector_eligible",
    "selectors_touched",
    "source_bindings",
    "source_bindings.component_registry_digest",
    "source_bindings.coverage",
    "source_bindings.dense_array_values_sha256",
    "source_bindings.manifest_digest",
    "source_bindings.run_name",
    "source_bindings.run_path",
    "source_bindings.schema_id",
    "source_bindings.schema_version",
    "source_bindings.source_array_values_sha256",
    "source_bindings.source_array_values_sha256.available_channels",
    "source_bindings.source_array_values_sha256.frame_row_offsets",
    "source_bindings.source_array_values_sha256.instance_key",
    "source_bindings.source_array_values_sha256.masks_roi",
    "source_bindings.source_array_values_sha256.source_acquisition_frame_index",
    "source_bindings.source_array_values_sha256.source_crop_row_ids",
    "source_bindings.stage",
    "standalone_run_path",
    "standalone_store",
    "status",
    "target_run_path",
]


def test_pin_plan_report(plain: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    assert driver.main(_plan_argv(plain)) == 0
    report = json.loads(capsys.readouterr().out)
    assert _key_paths(report) == PLAN_REPORT_KEYS
    plan = report["plan"]
    assert (report["schema_id"], report["schema_version"]) == (
        driver.REPORT_SCHEMA_ID,
        1,
    )
    assert (report["command"], report["status"]) == ("plan", "planned")
    assert plan["recording"] == str(plain["recording"])
    assert plan["destination"] == {
        "output_root": str(plain["shadow"].resolve()),
        "store": str((plain["shadow"] / f"{RUN}.zarr").resolve()),
        "run_name": RUN,
        "run_path": f"{FAMILY}/{RUN}",
        "selector_eligible": False,
    }
    assert plan["producer"] == {
        "producing_commit": CLEAN_COMMIT,
        "producing_commit_dirty": False,
        "code_identity_source": "git",
        "allow_dirty_producer": False,
    }
    assert plan["compute"] == {
        "source_compute_block_bytes": SMALL_BLOCK,
        "source_compute_block_rows": 1,
        "source_compute_block_count": 4,
        "compute_workers_requested": 1,
        "execution": "one process, bounded thread pool, ordered single writer",
    }
    assert plan["scratch"]["root"] == str(plain["scratch"].resolve())
    assert plan["source_identity_kind"] == "whole_array_sha256"
    assert not plain["shadow"].exists()


def test_pin_import_dry_run_and_refusal_reports(
    plain: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert driver.main(_plan_argv(plain, "apply")) == 0
    applied = json.loads(capsys.readouterr().out)
    assert driver.main(_import_argv(plain)) == 0
    report = json.loads(capsys.readouterr().out)
    assert _key_paths(report) == IMPORT_DRY_RUN_KEYS
    assert (report["command"], report["status"]) == ("import", "planned")
    assert report["mutates_recording"] is False
    assert report["parent_groups_to_create"] == [FAMILY]
    assert report["apply_writes"] == [
        f"{FAMILY} (empty runs-parent group, completion epoch 1)",
        f"{FAMILY}/{RUN} (SHA-256-verified copy of the run group only, plus the "
        "publisher's 'atomic_publication_owner_uuid' attribute; published by "
        "atomic rename)",
        "zarr.json at the recording root (consolidated metadata only; final "
        "visibility step)",
    ]
    assert report["target_run_path"] == str(plain["recording"] / FAMILY / RUN)
    assert report["standalone_store"] == applied["destination"]["store"]
    assert report["manifest"] == applied["manifest"]
    assert report["selectors_touched"] == [] and report["registry_touched"] is False
    assert report["publication_lock"] == str(
        plain["recording"].parent / f".{plain['recording'].name}.archive-publication.lock"
    )

    # A name already in the recording: exit 2 and the exact refusal shape.
    (plain["recording"] / FAMILY / RUN).mkdir(parents=True)
    assert driver.main(_import_argv(plain)) == 2
    refused = json.loads(capsys.readouterr().err)
    assert sorted(refused) == [
        "command",
        "error",
        "schema_id",
        "schema_version",
        "status",
    ]
    assert (refused["command"], refused["status"]) == ("import", "refused")
    assert refused["error"] == (
        f"{FAMILY}/{RUN} already exists in {plain['recording']} "
        f"(directory {plain['recording'] / FAMILY / RUN}); an import never "
        "replaces a run."
    )
    assert driver.main(_import_argv(plain, "--apply")) == 2
    assert json.loads(capsys.readouterr().err) == {**refused}
