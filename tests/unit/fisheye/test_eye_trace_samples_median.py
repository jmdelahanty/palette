"""Eye-trace export version 2: the median-filtered columns.

Median columns are read from ``frame_angles_median`` through
``median_channel_index`` (``eye_angle_io.load_eye_angle_median_rows``).  A
source whose run stores no median filter (every eye_angle_analysis.v5 run)
exports the columns as Arrow nulls and records ``median_filter: null``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import zarr

import fisheye.analysis.eye_angle_analysis as eye_angle_analysis
from fisheye.analysis.eye_angle_io import (
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    load_eye_angle_median_rows,
)
from fisheye.analytics_exports.contracts import EYE_TRACE_SAMPLES_TABLE
from fisheye.analytics_exports.eye_trace_samples import (
    EYE_TRACE_EXPORT_SCHEMA_VERSION,
    EYE_TRACE_MEDIAN_CHANNELS,
    bind_eye_trace_source,
    export_eye_trace_samples,
    eye_trace_projection_contract,
    iter_projected_eye_trace_batches,
)
from fisheye.analytics_exports.validation import validate_export_run
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from tests.unit.fisheye import test_eye_trace_samples_export as fake

GOLDEN_V1 = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "eye_angle_numeric_goldens"
    / "eye_trace_export_v1_fake_source_c989efcef.npz"
)
PROCEDURE_COLUMNS = (
    "source_eye_angle_median_filter_sha256",
    "source_eye_angle_median_window_ms",
    "source_eye_angle_median_window_frames",
)


@pytest.fixture(autouse=True)
def _disable_registry_writes(monkeypatch):
    monkeypatch.setattr(
        eye_angle_analysis, "emit_eye_angle_stage_completion", lambda *a, **k: False
    )


def _part_table(result, output_root: Path):
    return pq.read_table(output_root / result["part_files_by_table"][EYE_TRACE_SAMPLES_TABLE][0])


def test_v5_source_values_are_unchanged_and_median_columns_are_null(tmp_path, monkeypatch) -> None:
    """The pre-median (version 1) export's values are unchanged; the new columns
    are present and null, and the source records no median filter."""

    fake._install_fake_source(monkeypatch, frame_count=7)
    result = export_eye_trace_samples(
        tmp_path / "recording_analysis.zarr",
        eye_angle_run="eye_1",
        output_root=tmp_path / "out",
        export_run_id="x",
        scratch_root=tmp_path / "s",
        row_group_rows=3,
    )
    assert result["eye_trace_export"]["schema_version"] == EYE_TRACE_EXPORT_SCHEMA_VERSION == 2
    assert result["eye_trace_export"]["source_binding"]["median_filter"] is None
    table = _part_table(result, tmp_path / "out")
    with np.load(GOLDEN_V1) as golden:
        v1_columns = [str(name) for name in golden["__order__"]]
        for name in golden.files:
            if name == "__order__":
                continue
            np.testing.assert_array_equal(
                np.asarray(table.column(name).to_pylist()), golden[name], err_msg=name
            )
    added = [name for name in table.column_names if name not in v1_columns]
    assert added == list(PROCEDURE_COLUMNS) + list(EYE_TRACE_MEDIAN_CHANNELS)
    for name in added:
        assert table.column(name).null_count == table.num_rows, name
    assert validate_export_run(tmp_path / "out", "x")["status"] == "valid"


def _sources(tmp_path: Path, monkeypatch):
    from tests.unit.fisheye.test_eye_angle_v6_median import _direct_v6_run

    v6_source, v6_run = _direct_v6_run(tmp_path / "v6", monkeypatch)
    v5_source, v5_run = _direct_v6_run(
        tmp_path / "v5", monkeypatch, method_version="eye_angle_analysis.v5"
    )
    return (v6_source, v6_run), (v5_source, v5_run)


def _frame_median(run: zarr.Group, name: str) -> np.ndarray:
    names = [
        bytes(row).rstrip(b"\0").decode()
        for row in np.asarray(run["median_channel_index/name"][:], dtype=np.uint8)
    ]
    return np.asarray(run["frame_angles_median"][:, names.index(name)])


def test_median_reader_reads_through_the_channel_index(tmp_path, monkeypatch) -> None:
    (v6_source, v6_run), (v5_source, _v5_run) = _sources(tmp_path, monkeypatch)
    root = zarr.open_group(str(v6_source), mode="r", use_consolidated=False)
    window = load_eye_angle_median_rows(
        root,
        run_name="eye_direct",
        start_row=2,
        stop_row=9,
        median_channels=EYE_TRACE_MEDIAN_CHANNELS,
        authority_profile_id=EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    )
    assert window.available
    assert window.procedure == dict(v6_run.attrs["eye_angle_median_filter"])
    for name in EYE_TRACE_MEDIAN_CHANNELS:
        np.testing.assert_array_equal(window.values[name], _frame_median(v6_run, name)[2:9])
    v5_root = zarr.open_group(str(v5_source), mode="r", use_consolidated=False)
    v5_window = load_eye_angle_median_rows(
        v5_root,
        run_name="eye_direct",
        start_row=0,
        stop_row=3,
        median_channels=EYE_TRACE_MEDIAN_CHANNELS,
    )
    assert not v5_window.available and v5_window.values == {}


def test_v6_canary_projection_carries_medians_and_procedure(tmp_path, monkeypatch) -> None:
    """v6 runs are selector-ineligible; the explicit canary profile reaches them
    (the same path the core-behaviour cohort adapter uses)."""

    (v6_source, v6_run), _v5 = _sources(tmp_path, monkeypatch)
    root = zarr.open_group(str(v6_source), mode="r", use_consolidated=False)
    binding = bind_eye_trace_source(
        root,
        zarr_path=v6_source,
        eye_angle_run="eye_direct",
        authority_profile_id=EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    )
    procedure = dict(v6_run.attrs["eye_angle_median_filter"])
    assert binding["median_filter"] == procedure
    batches = list(
        iter_projected_eye_trace_batches(
            root,
            source_binding=binding,
            projection=eye_trace_projection_contract(),
            row_group_rows=4,
        )
    )
    for name in EYE_TRACE_MEDIAN_CHANNELS:
        values = np.concatenate([np.asarray(batch[name]) for batch in batches])
        np.testing.assert_array_equal(values, _frame_median(v6_run, name))
    first = batches[0]
    assert first["source_eye_angle_median_filter_sha256"][0] == canonical_json_sha256(procedure)
    assert first["source_eye_angle_median_window_ms"][0] == procedure["window_ms"]
    assert first["source_eye_angle_median_window_frames"][0] == procedure["window_frames"]


def test_real_export_of_v6_and_v5_runs(tmp_path, monkeypatch) -> None:
    """Through ``export_eye_trace_samples``.  The exporter reaches only
    selector-eligible runs; this test makes the v6 fixture run reachable by
    marking that fixture run selector-eligible (the selector rules themselves
    are unchanged: real v6 runs stay ineligible)."""

    (v6_source, _v6_run), (v5_source, _v5_run) = _sources(tmp_path, monkeypatch)
    writable = zarr.open_group(str(v6_source), mode="a", use_consolidated=False)
    writable["analysis/eye_angle_runs/eye_direct"].attrs["stage_selector_eligible"] = True
    zarr.consolidate_metadata(str(v6_source))
    v6 = export_eye_trace_samples(
        v6_source,
        eye_angle_run="eye_direct",
        output_root=tmp_path / "out_v6",
        export_run_id="v6",
        scratch_root=tmp_path / "s6",
        row_group_rows=4,
    )
    table = _part_table(v6, tmp_path / "out_v6")
    root = zarr.open_group(str(v6_source), mode="r", use_consolidated=False)
    run = root["analysis/eye_angle_runs/eye_direct"]
    for name in EYE_TRACE_MEDIAN_CHANNELS:
        assert table.column(name).null_count == 0
        np.testing.assert_array_equal(
            np.asarray(table.column(name).to_pylist(), dtype=np.float32),
            _frame_median(run, name),
        )
    procedure = dict(run.attrs["eye_angle_median_filter"])
    assert set(table.column("source_eye_angle_median_window_frames").to_pylist()) == {15}
    assert set(table.column("source_eye_angle_median_window_ms").to_pylist()) == {150.0}
    assert v6["eye_trace_export"]["source_binding"]["median_filter"] == procedure
    assert validate_export_run(tmp_path / "out_v6", "v6")["status"] == "valid"

    v5 = export_eye_trace_samples(
        v5_source,
        eye_angle_run="eye_direct",
        output_root=tmp_path / "out_v5",
        export_run_id="v5",
        scratch_root=tmp_path / "s5",
        row_group_rows=4,
    )
    v5_table = _part_table(v5, tmp_path / "out_v5")
    for name in (*EYE_TRACE_MEDIAN_CHANNELS, *PROCEDURE_COLUMNS):
        assert v5_table.column(name).null_count == v5_table.num_rows
    assert v5["eye_trace_export"]["source_binding"]["median_filter"] is None
    assert validate_export_run(tmp_path / "out_v5", "v5")["status"] == "valid"


def test_validator_rejects_a_tampered_median_procedure_constant(tmp_path, monkeypatch) -> None:
    import json

    import pyarrow as pa

    from fisheye.analytics_exports.publication import sha256_file
    from fisheye.analytics_exports.validation import ExportValidationError, validate_export_payload

    fake._install_fake_source(monkeypatch, frame_count=5)
    result = export_eye_trace_samples(
        tmp_path / "recording_analysis.zarr",
        eye_angle_run="eye_1",
        output_root=tmp_path / "out",
        export_run_id="x",
        scratch_root=tmp_path / "s",
        row_group_rows=5,
    )
    part = tmp_path / "out" / result["part_files_by_table"][EYE_TRACE_SAMPLES_TABLE][0]
    table = pq.ParquetFile(part).read()
    column = table.schema.get_field_index("source_eye_angle_median_window_frames")
    table = table.set_column(
        column,
        table.schema.field(column),
        pa.array([7] * table.num_rows, type=pa.int32()),
    )
    pq.write_table(table, part, compression="zstd", compression_level=3)
    manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    inventory = manifest["publication"]["parts_by_table"][EYE_TRACE_SAMPLES_TABLE][0]
    inventory["sha256"] = sha256_file(part)
    inventory["size_bytes"] = part.stat().st_size
    with pytest.raises(
        ExportValidationError, match="field source_eye_angle_median_window_frames changed"
    ):
        validate_export_payload(tmp_path / "out", "x", manifest)


# ---------------------------------------------------------------------------
# Historical version-1 exports keep validating (frozen v1 contract).
# The fixture was written by the pre-change code (git archive of c989efcef,
# fake source, 7 frames, row groups of 3) and is never rewritten.
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

from fisheye.analytics_exports import eye_trace_samples as trace_mod  # noqa: E402
from fisheye.analytics_exports.arrow_contracts import (  # noqa: E402
    EYE_TRACE_SAMPLES_ARROW_CONTRACT_V1,
)
from fisheye.analytics_exports.contracts import (  # noqa: E402
    EYE_TRACE_SAMPLES_TABLE_CONTRACT_V1,
)
from fisheye.analytics_exports.validation import ExportValidationError  # noqa: E402

V1_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "eye_trace_export_v1_c989efcef"
V1_RUN = "eye_trace_v1_fixture"
V1_ENVELOPE_SHA256 = "cdbc067a8112e188fe450207a22cd32270145f5152efe65c4c72bc99fc8a0b55"
V1_PROJECTED_PAYLOAD_SHA256 = "095386cb205624a538999958f123112d84e7ea45b507af095bb9fb7221edec38"


def _v1_copy(tmp_path: Path) -> tuple[Path, Path, dict]:
    root = tmp_path / "v1_export"
    shutil.copytree(V1_FIXTURE, root)
    manifest_path = root / "v1" / "manifests" / f"export_run_id={V1_RUN}.json"
    return root, manifest_path, json.loads(manifest_path.read_text(encoding="utf-8"))


def _digests(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_frozen_v1_contracts_equal_what_the_v1_export_declared(tmp_path) -> None:
    _root, _path, manifest = _v1_copy(tmp_path)
    envelope = manifest["eye_trace_export"]
    assert envelope["schema_version"] == 1
    assert EYE_TRACE_SAMPLES_ARROW_CONTRACT_V1.to_dict() == (
        manifest["arrow_schema_contracts"]["exact_tables"][EYE_TRACE_SAMPLES_TABLE]
    )
    assert EYE_TRACE_SAMPLES_TABLE_CONTRACT_V1.to_dict() == (
        manifest["table_contracts"][EYE_TRACE_SAMPLES_TABLE]
    )
    assert trace_mod._eye_trace_projection_contract_v1() == envelope["projection_contract"]
    assert trace_mod._eye_trace_parquet_policy_v1(row_group_rows=3) == envelope["parquet_policy"]


def test_v1_export_validates_with_its_original_digests_and_is_not_rewritten(tmp_path) -> None:
    root, _path, manifest = _v1_copy(tmp_path)
    before = _digests(root)
    result = validate_export_run(root, V1_RUN)
    assert result["status"] == "valid" and result["row_count"] == 7
    trace = trace_mod.validate_eye_trace_export_payload(root, manifest)
    assert trace["projected_payload_sha256"] == V1_PROJECTED_PAYLOAD_SHA256
    assert manifest["eye_trace_export"]["payload_sha256"] == V1_ENVELOPE_SHA256
    assert _digests(root) == before


def _reseal_envelope(manifest: dict) -> None:
    envelope = manifest["eye_trace_export"]
    body = {key: value for key, value in envelope.items() if key != "payload_sha256"}
    envelope["payload_sha256"] = canonical_json_sha256(body)


@pytest.mark.parametrize("version", [2, 3, 0, "1"])
def test_declared_version_must_match_structure(tmp_path, version) -> None:
    root, _path, manifest = _v1_copy(tmp_path)
    manifest["eye_trace_export"]["schema_version"] = version
    _reseal_envelope(manifest)
    with pytest.raises(ExportValidationError, match="eye_trace_samples"):
        from fisheye.analytics_exports.validation import validate_export_payload

        validate_export_payload(root, V1_RUN, manifest)


def test_v1_export_tampering_is_still_refused(tmp_path) -> None:
    import pyarrow as pa

    from fisheye.analytics_exports.publication import sha256_file
    from fisheye.analytics_exports.validation import validate_export_payload

    root, _path, manifest = _v1_copy(tmp_path)
    part = root / manifest["part_files_by_table"][EYE_TRACE_SAMPLES_TABLE][0]
    table = pq.ParquetFile(part).read()
    index = table.schema.get_field_index("left_eye_angle_deg")
    values = np.asarray(table.column(index).to_pylist(), dtype=np.float32)
    values[0] += np.float32(1.0)
    table = table.set_column(index, table.schema.field(index), pa.array(values, type=pa.float32()))
    pq.write_table(table, part, compression="zstd", compression_level=3)
    inventory = manifest["publication"]["parts_by_table"][EYE_TRACE_SAMPLES_TABLE][0]
    inventory["sha256"] = sha256_file(part)
    inventory["size_bytes"] = int(part.stat().st_size)
    with pytest.raises(ExportValidationError, match="decoded payload differs"):
        validate_export_payload(root, V1_RUN, manifest)


def test_v1_envelope_over_a_v2_table_contract_is_refused(tmp_path) -> None:
    from fisheye.analytics_exports.contracts import TABLE_CONTRACTS
    from fisheye.analytics_exports.validation import validate_export_payload

    root, _path, manifest = _v1_copy(tmp_path)
    manifest["table_contracts"][EYE_TRACE_SAMPLES_TABLE] = TABLE_CONTRACTS[
        EYE_TRACE_SAMPLES_TABLE
    ].to_dict()
    with pytest.raises(ExportValidationError):
        validate_export_payload(root, V1_RUN, manifest)


def test_installed_validated_behaviour_profiles_are_unchanged() -> None:
    """Existing cohort exports keep validating: every installed profile's table
    specs equal those at c989efcef (the median columns are standalone-only)."""

    from fisheye.analytics_exports import validated_behavior_cohort as cohort
    from fisheye.analytics_exports.validated_behavior_profiles import (
        INSTALLED_VALIDATED_BEHAVIOR_PROFILES,
    )

    expected = {
        "validated_behavior_core_metadata_v1": "4a8c7bd6e5482b4f6fa701981c97ec7e4ae6d77f4851200e61861ab93f432dd7",
        "validated_core_behavior_five_grain_v2": "acd4f254a87fdb90f99f06670a04be9dd3148396a04a8b175122947d9bb2a8b7",
        "validated_core_behavior_five_grain_v1": "bbb9ababe1000bca3d19d1f4cca18403a422c20a019fd9b288dc52b89fc3b98d",
        "validated_core_behavior_bout_kinematics_v1": "8c981291721c659fa877ebaa27060b6e5d9748fe3e6f11b1ca7a63d0c9c58072",
        "validated_core_behavior_bout_kinematics_frame_clock_v1": "1e9ce743009f709f7bc04ddaafaf3a8ec909d66749001dd1197e0ec1d385e212",
        "validated_core_behavior_chaser_v1": "66d45a73ef986626f95e0cdcead82b50d9b3bdd4561b17fe367df5734f72658c",
        "validated_recording_behavior_phase_a_v1": "8bdb98de33d33d844840e0634113e303e7f5a98746c7618d8b4f940d9d5b43d9",
        "validated_recording_behavior_phase_b_v1": "9bc9f3584115e236b1dcfdf04a66371e577e5089347021572b0728810722b455",
        "validated_recording_behavior_phase_c_v1": "3c8bc783cd3f334db2c269231f4246b77d717598e072f23149c4e2b368b747aa",
    }
    observed = {
        profile_id: canonical_json_sha256(cohort._spec_records(profile.table_specs))
        for profile_id, profile in INSTALLED_VALIDATED_BEHAVIOR_PROFILES.items()
    }
    # The nine pins are unchanged; the only added profile is the eye-median
    # successor (pinned in test_validated_behavior_eye_median_profile.py).
    assert {profile_id: observed[profile_id] for profile_id in expected} == expected
    assert set(observed) - set(expected) == {
        "validated_core_behavior_bout_kinematics_frame_clock_eye_median_v1"
    }
