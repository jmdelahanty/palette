"""The eye-median cohort export profile.

``validated_core_behavior_bout_kinematics_frame_clock_eye_median_v1`` succeeds
the frame-clock v1 profile; only ``eye_trace_samples`` differs (eye-trace
contract version 2).  Older profiles are unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

import fisheye.analysis.eye_angle_analysis as eye_angle_analysis
from fisheye.analysis.eye_angle_io import (
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
)
from fisheye.analysis_workflows.core_behavior_cohort_adapter import (
    SUPPORTED_CORE_BEHAVIOR_EXPORT_PROFILE_IDS,
    core_behavior_capability_contract,
)
from fisheye.analytics_exports import validated_behavior_cohort as cohort
from fisheye.analytics_exports.contracts import EYE_TRACE_SAMPLES_TABLE
from fisheye.analytics_exports.eye_trace_samples import (
    EYE_TRACE_MEDIAN_CHANNELS,
    bind_eye_trace_source,
    eye_trace_projection_contract,
    iter_projected_eye_trace_batches,
)
from fisheye.analytics_exports.validated_behavior_bout_kinematics_contracts import (
    BOUT_EYE_GAZE_TABLE,
    BOUT_HEADING_TABLE,
    BOUT_MOVEMENT_TABLE,
)
from fisheye.analytics_exports.validated_behavior_cohort import (
    publish_validated_behavior_cohort,
    read_validated_behavior_export_manifest,
    write_validated_behavior_recording_shard,
)
from fisheye.analytics_exports.validated_behavior_dataset import (
    ValidatedBehaviorExportDataset,
)
from fisheye.analytics_exports.validated_behavior_eye_median_contracts import (
    EYE_MEDIAN_CAPABILITY_PROFILE_ID,
    EYE_MEDIAN_EXPORT_PROFILE_ID,
    EYE_MEDIAN_EXPORT_TABLE_SPECS,
)
from fisheye.analytics_exports.validated_behavior_frame_clock_contracts import (
    ACQUISITION_FRAME_CLOCK_SAMPLES_TABLE,
    FRAME_CLOCK_CAPABILITY_KEYS,
    FRAME_CLOCK_EXPORT_TABLE_SPECS,
    RECORDING_CLOCK_METADATA_TABLE,
)
from fisheye.analytics_exports.validated_behavior_profiles import (
    INSTALLED_VALIDATED_BEHAVIOR_PROFILES,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from tests.unit.fisheye import test_validated_behavior_core_behavior_export as core

PROCEDURE_COLUMNS = (
    "source_eye_angle_median_filter_sha256",
    "source_eye_angle_median_window_ms",
    "source_eye_angle_median_window_frames",
)
NINE = (*PROCEDURE_COLUMNS, *EYE_TRACE_MEDIAN_CHANNELS)
# Pinned at the profile's creation (on top of da6e13610).
EYE_MEDIAN_PROFILE_SPEC_SHA256 = "e8139a19360226db20df3831336e7869caadb228979324345d040a3d29797d41"


@pytest.fixture(autouse=True)
def _disable_registry_writes(monkeypatch):
    monkeypatch.setattr(
        eye_angle_analysis, "emit_eye_angle_stage_completion", lambda *a, **k: False
    )


def test_profile_is_installed_and_differs_from_frame_clock_only_in_eye_trace() -> None:
    profile = INSTALLED_VALIDATED_BEHAVIOR_PROFILES[EYE_MEDIAN_EXPORT_PROFILE_ID]
    assert profile.table_specs is EYE_MEDIAN_EXPORT_TABLE_SPECS
    assert set(EYE_MEDIAN_EXPORT_TABLE_SPECS) == set(FRAME_CLOCK_EXPORT_TABLE_SPECS)
    for name, spec in FRAME_CLOCK_EXPORT_TABLE_SPECS.items():
        if name != EYE_TRACE_SAMPLES_TABLE:
            assert EYE_MEDIAN_EXPORT_TABLE_SPECS[name] is spec
    old = [field.name for field in FRAME_CLOCK_EXPORT_TABLE_SPECS[EYE_TRACE_SAMPLES_TABLE].contract.fields]
    new_fields = EYE_MEDIAN_EXPORT_TABLE_SPECS[EYE_TRACE_SAMPLES_TABLE].contract.fields
    new = [field.name for field in new_fields]
    assert [name for name in new if name not in NINE] == old
    assert set(new) - set(old) == set(NINE)
    assert all(field.nullable for field in new_fields if field.name in NINE)
    assert EYE_MEDIAN_EXPORT_TABLE_SPECS[EYE_TRACE_SAMPLES_TABLE].contract.schema_version == 2
    assert canonical_json_sha256(cohort._spec_records(EYE_MEDIAN_EXPORT_TABLE_SPECS)) == (
        EYE_MEDIAN_PROFILE_SPEC_SHA256
    )


def test_capability_contract_and_cli_know_the_profile() -> None:
    import fisheye.utils.materialize_validated_behavior_bundle_cohort as bundle_cli

    assert EYE_MEDIAN_EXPORT_PROFILE_ID in SUPPORTED_CORE_BEHAVIOR_EXPORT_PROFILE_IDS
    contract = core_behavior_capability_contract(EYE_MEDIAN_EXPORT_PROFILE_ID)
    assert contract["profile_id"] == EYE_MEDIAN_CAPABILITY_PROFILE_ID
    assert set(contract["keys"]) == set(FRAME_CLOCK_CAPABILITY_KEYS)
    args = bundle_cli._parser().parse_args(  # noqa: SLF001
        [
            "bundle-set",
            "--membership", "/tmp/m.json",
            "--bundle-paths-json", "/tmp/r.json",
            "--bundle-set-id", "eye-median",
            "--bundle-root", "/tmp/reports",
            "--palette-commit", "a" * 40,
            "--output-json", "/tmp/b.json",
            "--export-profile", EYE_MEDIAN_EXPORT_PROFILE_ID,
        ]
    )
    assert args.export_profile == EYE_MEDIAN_EXPORT_PROFILE_ID


def _projected_eye_rows(tmp_path: Path, monkeypatch, *, method_version: str) -> list[dict]:
    """Real eye-trace projection rows from a real v5 or v6 eye-angle run.

    v6 runs are selector-ineligible; they are reached through the explicit
    canary profile, as the cohort adapter does for canary execution reports.
    """

    from tests.unit.fisheye.test_eye_angle_v6_median import _direct_v6_run

    source, _run = _direct_v6_run(tmp_path, monkeypatch, method_version=method_version)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    profile = (
        EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
        if method_version.endswith("v6")
        else EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1
    )
    binding = bind_eye_trace_source(
        root, zarr_path=source, eye_angle_run="eye_direct", authority_profile_id=profile
    )
    rows: list[dict] = []
    for batch in iter_projected_eye_trace_batches(
        root,
        source_binding=binding,
        projection=eye_trace_projection_contract(),
        row_group_rows=5,
    ):
        count = len(batch["source_acquisition_frame_index"])
        for index in range(count):
            row = {}
            for name, values in batch.items():
                value = values[index]
                row[name] = value.item() if isinstance(value, np.generic) else value
            rows.append(row)
    return rows


def _export(tmp_path: Path, eye_rows: list[dict]) -> tuple[Path, dict]:
    specs = EYE_MEDIAN_EXPORT_TABLE_SPECS
    tmp_path.mkdir(parents=True, exist_ok=True)
    plan_path, plan = core._core_profile_plan(
        tmp_path,
        table_specs=specs,
        export_profile_id=EYE_MEDIAN_EXPORT_PROFILE_ID,
        capability_contract=core_behavior_capability_contract(EYE_MEDIAN_EXPORT_PROFILE_ID),
    )

    def extractor(table_name: str) -> Any:
        def rows(plan_value, member, bundle_member):
            base = core._fixture_scientific_row(
                table_name=table_name,
                plan=plan_value,
                member=member,
                bundle_member=bundle_member,
                table_specs=specs,
            )
            if table_name == EYE_TRACE_SAMPLES_TABLE:
                fields = {field.name for field in specs[table_name].contract.fields}
                out = []
                for source_row in eye_rows:
                    row = dict(base)
                    row.update(
                        {
                            name: value
                            for name, value in source_row.items()
                            if name in fields
                            and name not in {"export_schema_version", "table_name", "recording_id"}
                        }
                    )
                    out.append(row)
                return out, None
            if table_name == BOUT_HEADING_TABLE:
                base["heading_level"] = "heading_raw"
            if table_name in {RECORDING_CLOCK_METADATA_TABLE, ACQUISITION_FRAME_CLOCK_SAMPLES_TABLE}:
                base["session_id"] = "session-a"
            if table_name == RECORDING_CLOCK_METADATA_TABLE:
                base["equal_frame_rate_alignment_valid"] = False
            return [base], None

        return rows

    scientific = set(core.SCIENTIFIC_TABLES) | {
        BOUT_MOVEMENT_TABLE,
        BOUT_HEADING_TABLE,
        BOUT_EYE_GAZE_TABLE,
        RECORDING_CLOCK_METADATA_TABLE,
        ACQUISITION_FRAME_CLOCK_SAMPLES_TABLE,
    }
    write_validated_behavior_recording_shard(
        plan_path=plan_path,
        member_ordinal=1,
        table_specs=specs,
        row_extractors={name: extractor(name) for name in scientific},
        created_at_utc="2026-12-20T12:01:00Z",
    )
    published = publish_validated_behavior_cohort(
        plan_path=plan_path,
        table_specs=specs,
        generation_id="eye-median-generation-v1",
        created_at_utc="2026-12-20T12:02:00Z",
    )
    assert published["status"] == "complete_selector_ineligible"
    return Path(plan["publication_root"]), plan


def _read_eye(root: Path, plan: dict) -> list[dict]:
    for mode in ("receipt", "full"):
        read_validated_behavior_export_manifest(
            root,
            plan["export_run_id"],
            table_specs=EYE_MEDIAN_EXPORT_TABLE_SPECS,
            validate_parts=mode,
        )
    dataset = ValidatedBehaviorExportDataset.open(root, plan["export_run_id"])
    assert dataset.manifest["export_profile"]["profile_id"] == EYE_MEDIAN_EXPORT_PROFILE_ID
    return dataset.table(EYE_TRACE_SAMPLES_TABLE).collect_bounded(max_rows=100).to_dicts()


def test_v5_source_exports_nulls_and_validates(tmp_path, monkeypatch) -> None:
    eye_rows = _projected_eye_rows(
        tmp_path / "src", monkeypatch, method_version="eye_angle_analysis.v5"
    )
    root, plan = _export(tmp_path / "export", eye_rows)
    rows = _read_eye(root, plan)
    assert len(rows) == len(eye_rows) > 0
    for row in rows:
        assert all(row[name] is None for name in NINE)
        assert row["source_eye_angle_method_version"] == "eye_angle_analysis.v5"


def test_v6_source_exports_medians_and_procedure_and_validates(tmp_path, monkeypatch) -> None:
    eye_rows = _projected_eye_rows(
        tmp_path / "src", monkeypatch, method_version="eye_angle_analysis.v6"
    )
    root, plan = _export(tmp_path / "export", eye_rows)
    rows = _read_eye(root, plan)
    assert {row["source_eye_angle_median_window_frames"] for row in rows} == {15}
    assert {row["source_eye_angle_median_window_ms"] for row in rows} == {150.0}
    for name in EYE_TRACE_MEDIAN_CHANNELS:
        exported = np.asarray([row[name] for row in rows], dtype=np.float32)
        expected = np.asarray([row[name] for row in eye_rows], dtype=np.float32)
        np.testing.assert_array_equal(exported, expected, err_msg=name)
        assert np.isfinite(exported).any()

    # Tampering with one published part is refused by the full rehash.
    parts = sorted(
        path for path in root.rglob("*.parquet") if EYE_TRACE_SAMPLES_TABLE in str(path)
    )
    assert parts, sorted(str(path) for path in root.rglob("*.parquet"))
    part = parts[0]
    data = bytearray(part.read_bytes())
    data[len(data) // 2] ^= 0xFF
    part.chmod(0o644)
    part.write_bytes(bytes(data))
    with pytest.raises(cohort.ValidatedBehaviorExportError):
        read_validated_behavior_export_manifest(
            root,
            plan["export_run_id"],
            table_specs=EYE_MEDIAN_EXPORT_TABLE_SPECS,
            validate_parts="full",
        )
