"""A candidate eye-angle run can feed a candidate bout-kinematics run, and only that.

The default path is unchanged: bout kinematics reads a selector-eligible
eye-angle run and the compute materializer promotes its output.  The added
path reads one exact named selector-ineligible eye-angle run and publishes the
bout run as a named candidate, leaving ``latest`` and ``latest_complete``
alone.  A candidate input must never reach a promoted output.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.analysis import bout_kinematics as bout_writer_module
from fisheye.analysis import eye_angle_io
from fisheye.analysis.bout_kinematics import (
    LAYOUT_COMPACT_TABULAR_V2,
    compute_and_save_bout_kinematics,
)
from fisheye.analysis.bout_kinematics_schema import (
    write_bout_kinematics_array_manifest,
)
from fisheye.analysis.eye_angle_io import (
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    EyeAngleIOError,
    load_eye_angle_run_tables,
    load_eye_gaze_frame_series,
)
from fisheye.analysis_workflows.materializers import bout_kinematics as materializer_mod
from fisheye.analysis_workflows.materializers.bout_kinematics import (
    build_bout_kinematics_compute_plan,
    materialize_bout_kinematics_compute,
    publish_computed_bout_kinematics_candidate,
)
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr_run_completion import (
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)
from fisheye.shared.zarr_sharded_copy import SHARD_POLICY_MULTI_CHUNK_CAPPED
from tests.unit.fisheye import test_bout_kinematics as bout_fixture
from tests.unit.fisheye import test_bout_kinematics_materializer as materializer_fixture
from tests.unit.fisheye import test_eye_angle_io as eye_io_fixture
from tests.unit.fisheye import test_eye_angle_materializer as tm
from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6
from tests.unit.fisheye import test_eye_angle_method_v7 as tv7
from tests.unit.fisheye.test_bout_kinematics import (  # noqa: F401
    _verified_track_reader,
)
from tests.unit.fisheye.test_eye_angle_method_v7 import (  # noqa: F401
    _no_registry,
)

CANDIDATE = EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
SELECTED = EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1


# ---------------------------------------------------------------------------
# Reader


def test_candidate_profile_requires_one_explicit_run_and_no_legacy() -> None:
    root = eye_io_fixture._make_eye_angle_selection_root()

    for run_name in (None, "latest", ""):
        with pytest.raises(EyeAngleIOError, match="explicit run"):
            load_eye_angle_run_tables(
                root, run_name=run_name, authority_profile_id=CANDIDATE
            )
    with pytest.raises(EyeAngleIOError, match="legacy compatibility"):
        load_eye_angle_run_tables(
            root,
            run_name="eye_angle_1",
            legacy_compatibility=True,
            authority_profile_id=CANDIDATE,
        )
    with pytest.raises(EyeAngleIOError, match="Unsupported eye-angle authority profile"):
        load_eye_angle_run_tables(
            root, run_name="eye_angle_1", authority_profile_id="anything_else"
        )


def test_candidate_profile_refuses_a_selected_run() -> None:
    root = eye_io_fixture._make_eye_angle_selection_root()

    with pytest.raises(EyeAngleIOError, match="not selector-ineligible"):
        load_eye_angle_run_tables(
            root, run_name="eye_angle_1", authority_profile_id=CANDIDATE
        )


def test_default_profile_still_refuses_a_candidate_run() -> None:
    root = eye_io_fixture._make_eye_angle_selection_root()
    root["analysis/eye_angle_runs"]["eye_angle_1"].attrs[
        "stage_selector_eligible"
    ] = False

    with pytest.raises(EyeAngleIOError, match="not selector-eligible"):
        load_eye_angle_run_tables(root, run_name="eye_angle_1")
    with pytest.raises(EyeAngleIOError, match="not selector-eligible"):
        load_eye_angle_run_tables(
            root, run_name="eye_angle_1", authority_profile_id=SELECTED
        )


def test_default_profile_gaze_source_refs_keep_their_field_set(tmp_path: Path) -> None:
    root = eye_io_fixture._make_eye_angle_archive(tmp_path)

    _series, source_refs = load_eye_gaze_frame_series(
        root,
        eye_angle_run="latest",
        eye_angle_family="gaze",
        frames=np.asarray([0, 2, 3], dtype=np.int64),
        allowed_families=("gaze",),
        legacy_compatibility=True,
    )

    assert set(source_refs) == {
        "source_eye_angle_run",
        "source_eye_angle_path",
        "source_eye_angle_schema_version",
        "source_eye_angle_family",
        "source_eye_angle_arrays",
    }


def _publish_v7_candidate(tmp_path: Path, monkeypatch) -> Path:
    source = tmp_path / "source.zarr"
    tv7.build_v7_source(monkeypatch, source)
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_v7",
        eye_angle_method_version=tv7.V7,
        eye_geometry_run=tv7.GEOMETRY_RUN,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )
    assert result["status"] == "complete"
    return source


def test_real_candidate_eye_run_is_read_only_under_the_candidate_profile(
    tmp_path: Path, monkeypatch
) -> None:
    source = _publish_v7_candidate(tmp_path, monkeypatch)
    root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    frames = np.asarray([0], dtype=np.int64)

    with pytest.raises(EyeAngleIOError, match="not selector-eligible"):
        load_eye_gaze_frame_series(
            root,
            eye_angle_run="eye_v7",
            eye_angle_family="gaze",
            frames=frames,
            allowed_families=("gaze",),
        )

    series, source_refs = load_eye_gaze_frame_series(
        root,
        eye_angle_run="eye_v7",
        eye_angle_family="gaze",
        frames=frames,
        allowed_families=("gaze",),
        authority_profile_id=CANDIDATE,
    )

    assert series["left_gaze_deg"].shape == (1,)
    assert source_refs["source_eye_angle_run"] == "eye_v7"
    assert source_refs["source_eye_angle_path"] == "analysis/eye_angle_runs/eye_v7"
    assert source_refs["source_eye_angle_authority_profile"] == CANDIDATE
    assert source_refs["source_eye_angle_selector_eligible"] is False
    run_attrs = dict(root["analysis/eye_angle_runs/eye_v7"].attrs)
    assert source_refs["source_eye_angle_publication_owner_uuid"] == (
        run_attrs["atomic_publication_owner_uuid"]
    )
    assert source_refs["source_eye_angle_method_version"] == tv7.V7
    assert source_refs["source_eye_angle_publication_physical_content_sha256"] == (
        run_attrs["cluster_output_staging"]["physical_copy"]["content_sha256"]
    )


@pytest.mark.parametrize(
    "missing",
    [
        "atomic_publication_owner_uuid",
        "method_version",
        "cluster_output_staging",
    ],
)
def test_candidate_eye_run_without_its_publication_identity_is_refused(
    tmp_path: Path, monkeypatch, missing: str
) -> None:
    source = _publish_v7_candidate(tmp_path, monkeypatch)
    root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    tables = load_eye_angle_run_tables(
        root, run_name="eye_v7", authority_profile_id=CANDIDATE
    )
    attrs = dict(tables.attrs)
    del attrs[missing]

    with pytest.raises(EyeAngleIOError, match="publication identity cannot be bound"):
        eye_angle_io._candidate_eye_angle_source_identity(
            dataclasses.replace(tables, attrs=attrs)
        )


def test_candidate_eye_run_with_a_malformed_content_digest_is_refused(
    tmp_path: Path, monkeypatch
) -> None:
    source = _publish_v7_candidate(tmp_path, monkeypatch)
    root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    tables = load_eye_angle_run_tables(
        root, run_name="eye_v7", authority_profile_id=CANDIDATE
    )
    attrs = dict(tables.attrs)
    attrs["cluster_output_staging"] = {"physical_copy": {"content_sha256": "not-a-digest"}}

    with pytest.raises(EyeAngleIOError, match="malformed publication content digest"):
        eye_angle_io._candidate_eye_angle_source_identity(
            dataclasses.replace(tables, attrs=attrs)
        )


# ---------------------------------------------------------------------------
# Writer


def _writer_kwargs() -> dict[str, object]:
    return {
        "track_kinematics_run": "tk_1",
        "track_id": 0,
        "swim_bout_run": "bouts_1",
        "speed_level": "filtered",
        "heading_levels": ("heading_smoothed",),
        "pre_window_s": 0.2,
        "post_window_s": 0.2,
        "include_eye_gaze": True,
        "write_visualizations": False,
    }


def test_writer_refuses_a_candidate_eye_run_for_an_in_place_run(tmp_path: Path) -> None:
    zarr_path = bout_fixture._make_archive(tmp_path)

    with pytest.raises(ValueError, match="cannot feed an in-place"):
        compute_and_save_bout_kinematics(
            zarr_path,
            run_name="bout_candidate",
            eye_angle_run="eye_1",
            eye_angle_authority_profile=CANDIDATE,
            **_writer_kwargs(),
        )

    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    assert "bout_kinematics_runs" not in root["analysis"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"eye_angle_run": "latest"}, "explicit --eye-angle-run"),
        ({"legacy_eye_angle_compatibility": True}, "legacy"),
        ({"include_eye_gaze": False}, "include_eye_gaze=True"),
    ],
)
def test_writer_refuses_candidate_profile_misuse(
    tmp_path: Path, overrides: dict[str, object], message: str
) -> None:
    zarr_path = bout_fixture._make_archive(tmp_path)
    kwargs = {**_writer_kwargs(), "eye_angle_run": "eye_1", **overrides}

    with pytest.raises(ValueError, match=message):
        compute_and_save_bout_kinematics(
            zarr_path,
            output_zarr_path=tmp_path / "node-local-output.zarr",
            run_name="bout_candidate",
            eye_angle_authority_profile=CANDIDATE,
            **kwargs,
        )
    assert not (tmp_path / "node-local-output.zarr").exists()


def test_writer_refuses_an_unknown_eye_profile(tmp_path: Path) -> None:
    zarr_path = bout_fixture._make_archive(tmp_path)

    with pytest.raises(ValueError, match="Unsupported eye_angle_authority_profile"):
        compute_and_save_bout_kinematics(
            zarr_path,
            output_zarr_path=tmp_path / "node-local-output.zarr",
            run_name="bout_candidate",
            eye_angle_run="eye_1",
            eye_angle_authority_profile="anything_else",
            **_writer_kwargs(),
        )


def _fake_gaze_loader(captured: dict[str, object]):
    def loader(_root: object, **kwargs: object):
        captured.update(kwargs)
        frames = np.asarray(kwargs["frames"])
        values = np.arange(frames.shape[0], dtype=np.float64)
        series = {
            "left_gaze_deg": values,
            "right_gaze_deg": values * 2.0,
            "vergence_gaze_deg": values * 3.0,
            "vergence_gaze_signed_deg": values * 4.0,
            "valid_frame": np.ones(frames.shape[0], dtype=bool),
        }
        refs: dict[str, object] = {
            "source_eye_angle_run": "eye_1",
            "source_eye_angle_path": "analysis/eye_angle_runs/eye_1",
            "source_eye_angle_schema_version": 7,
            "source_eye_angle_family": "gaze",
            "source_eye_angle_arrays": {},
        }
        if kwargs.get("authority_profile_id") == CANDIDATE:
            refs["source_eye_angle_authority_profile"] = CANDIDATE
            refs["source_eye_angle_selector_eligible"] = False
        return series, refs

    return loader


def test_writer_records_the_candidate_eye_source_on_a_node_local_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr_path = bout_fixture._make_archive(tmp_path)
    output_zarr = tmp_path / "node-local-output.zarr"
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        bout_writer_module, "load_eye_gaze_frame_series", _fake_gaze_loader(captured)
    )

    run_name = compute_and_save_bout_kinematics(
        zarr_path,
        output_zarr_path=output_zarr,
        run_name="bout_candidate",
        eye_angle_run="eye_1",
        eye_angle_authority_profile=CANDIDATE,
        **_writer_kwargs(),
    )

    assert captured["authority_profile_id"] == CANDIDATE
    assert captured["legacy_compatibility"] is False
    source = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    assert "bout_kinematics_runs" not in source["analysis"]
    run = zarr.open_group(str(output_zarr), mode="r", use_consolidated=False)[
        "analysis/bout_kinematics_runs"
    ][run_name]
    assert run.attrs["parameters"]["eye_gaze"]["eye_angle_authority_profile"] == CANDIDATE
    refs = run.attrs["source_refs"]
    assert refs["source_eye_angle_run"] == "eye_1"
    assert refs["source_eye_angle_authority_profile"] == CANDIDATE
    assert refs["source_eye_angle_selector_eligible"] is False
    assert run.attrs["run_provenance"]["input_run_ids"] == refs


def test_writer_default_profile_call_and_parameters_are_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr_path = bout_fixture._make_archive(tmp_path)
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        bout_writer_module, "load_eye_gaze_frame_series", _fake_gaze_loader(captured)
    )

    run_name = compute_and_save_bout_kinematics(
        zarr_path,
        run_name="bout_selected",
        eye_angle_run="eye_1",
        **_writer_kwargs(),
    )

    assert "authority_profile_id" not in captured
    run = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)[
        "analysis/bout_kinematics_runs"
    ][run_name]
    assert set(run.attrs["parameters"]["eye_gaze"]) == {
        "enabled",
        "eye_angle_run",
        "eye_angle_family",
        "legacy_eye_angle_compatibility",
        "eye_validity_min_fraction",
        "vergence_threshold_deg",
    }
    assert "source_eye_angle_authority_profile" not in run.attrs["source_refs"]


def test_writer_cli_exposes_the_eye_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_compute(*_args: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "run"

    monkeypatch.setattr(
        bout_writer_module, "compute_and_save_bout_kinematics", fake_compute
    )

    bout_writer_module.main(["archive.zarr", "--eye-angle-run", "eye_1"])
    assert captured["eye_angle_authority_profile"] == SELECTED

    bout_writer_module.main(
        [
            "archive.zarr",
            "--eye-angle-run",
            "eye_1",
            "--eye-angle-authority-profile",
            CANDIDATE,
        ]
    )
    assert captured["eye_angle_authority_profile"] == CANDIDATE


# ---------------------------------------------------------------------------
# Materializer


_EYE_IDENTITY = {
    "source_eye_angle_publication_owner_uuid": "owner-uuid-1",
    "source_eye_angle_method_version": "eye_angle_analysis.v7",
    "source_eye_angle_publication_physical_content_sha256": "a" * 64,
}
_CANDIDATE_EYE_SOURCE_REFS = {
    "source_eye_angle_run": "eye_v7",
    "source_eye_angle_path": "analysis/eye_angle_runs/eye_v7",
    "source_eye_angle_authority_profile": CANDIDATE,
    "source_eye_angle_selector_eligible": False,
    **_EYE_IDENTITY,
}


def _fake_bout_writer_main(
    argv: list[str], *, extra_source_refs: dict[str, object] | None = None
) -> int:
    output_zarr = Path(argv[argv.index("--output-zarr-path") + 1])
    run_name = argv[argv.index("--run-name") + 1]
    root = zarr.open_group(str(output_zarr), mode="w", zarr_format=3)
    parent = require_runs_parent(root.require_group("analysis"), "bout_kinematics_runs")
    group = parent.create_group(run_name)
    mark_run_started(group, run_name=run_name, stage="bout_kinematics")
    group.attrs.update(
        {
            "status": "complete",
            "schema_id": "analysis.bout_kinematics_runs",
            "schema_version": 7,
            "method": "linked_per_bout_heading_kinematics",
            "method_version": "bout_kinematics.v7",
            "layout": LAYOUT_COMPACT_TABULAR_V2,
            "heading_levels": ["heading_smoothed"],
            "analysis_levels": ["movement", "heading_smoothed"],
            "default_heading_level": "heading_smoothed",
            "parameters": {"fixture": True},
            "source_refs": {
                "source_swim_bout_run": "bouts_fixture",
                **(extra_source_refs or {}),
            },
            "physical_storage_layout": {"shard_policy": SHARD_POLICY_MULTI_CHUNK_CAPPED},
        }
    )
    rows = 5_000
    movement = np.zeros(rows, dtype=bout_writer_module._movement_metrics_dtype())
    movement["bout_id"] = np.arange(rows, dtype=np.int32)
    heading = np.zeros(rows, dtype=bout_writer_module._metrics_dtype())
    heading["bout_id"] = np.arange(rows, dtype=np.int32)
    bout_writer_module._write_compact_bout_kinematics_tables(
        group,
        movement_metrics=movement,
        movement_attrs={},
        metrics_by_level={"heading_smoothed": heading},
        heading_levels=["heading_smoothed"],
        default_heading_level="heading_smoothed",
        heading_table_attrs={},
        eye_gaze_metrics=None,
        eye_gaze_attrs=None,
        output_shard_rows=8_192,
    )
    write_bout_kinematics_array_manifest(group)
    provenance = build_writer_run_provenance(
        command="fixture",
        params={"fixture": True},
        input_run_ids={"source": "fixture"},
    )
    group.attrs["run_provenance"] = provenance
    mark_run_complete(
        group, parent_group=parent, run_name=run_name, run_provenance=provenance
    )
    return 0


def test_promoting_compute_plan_keeps_its_recorded_fields(tmp_path: Path) -> None:
    source = materializer_fixture._make_archive(tmp_path)

    plan = build_bout_kinematics_compute_plan(
        source,
        scratch_root=tmp_path / "compute-scratch",
        run_name="bout_fresh",
        writer_arguments=("--speed-level", "exponential"),
    )

    assert plan.selector_ineligible is False
    assert set(plan.to_json()) == {
        "schema_id",
        "source_zarr",
        "source_access",
        "scratch_root",
        "local_zarr",
        "local_run_path",
        "run_name",
        "target_run_path",
        "output_shard_rows",
        "writer_arguments",
        "publication_policy",
    }
    assert plan.to_json()["publication_policy"] == (
        "atomic_publish_then_complete_and_promote"
    )


@pytest.mark.parametrize(
    "writer_arguments",
    [
        ("--eye-angle-run", "eye_v7", "--eye-angle-authority-profile", CANDIDATE),
        ("--eye-angle-run", "eye_v7", f"--eye-angle-authority-profile={CANDIDATE}"),
    ],
)
def test_candidate_eye_run_cannot_feed_a_promoted_bout_run(
    tmp_path: Path, writer_arguments: tuple[str, ...]
) -> None:
    source = materializer_fixture._make_archive(tmp_path)
    before = sorted(path.relative_to(source) for path in source.rglob("*"))

    with pytest.raises(ValueError, match="cannot feed a promoted"):
        build_bout_kinematics_compute_plan(
            source,
            scratch_root=tmp_path / "compute-scratch",
            run_name="bout_fresh",
            writer_arguments=writer_arguments,
        )
    with pytest.raises(ValueError, match="cannot feed a promoted"):
        materialize_bout_kinematics_compute(
            source,
            scratch_root=tmp_path / "compute-scratch",
            run_name="bout_fresh",
            writer_arguments=writer_arguments,
            apply=True,
        )

    assert not (tmp_path / "compute-scratch").exists()
    assert before == sorted(path.relative_to(source) for path in source.rglob("*"))


def test_conflicting_eye_profiles_are_refused(tmp_path: Path) -> None:
    source = materializer_fixture._make_archive(tmp_path)

    with pytest.raises(ValueError, match="conflicting values"):
        build_bout_kinematics_compute_plan(
            source,
            scratch_root=tmp_path / "compute-scratch",
            run_name="bout_fresh",
            selector_ineligible=True,
            writer_arguments=(
                "--eye-angle-authority-profile",
                CANDIDATE,
                f"--eye-angle-authority-profile={SELECTED}",
            ),
        )


def test_candidate_compute_plan_records_pointers_and_is_read_only(tmp_path: Path) -> None:
    source = materializer_fixture._make_archive(tmp_path)
    before = sorted(path.relative_to(source) for path in source.rglob("*"))

    plan = build_bout_kinematics_compute_plan(
        source,
        scratch_root=tmp_path / "compute-scratch",
        run_name="bout_candidate",
        selector_ineligible=True,
        writer_arguments=(
            "--eye-angle-run",
            "eye_v7",
            "--eye-angle-authority-profile",
            CANDIDATE,
        ),
    )

    payload = plan.to_json()
    assert payload["publication_policy"] == (
        "atomic_publish_named_candidate_without_pointer_update"
    )
    assert payload["selector_eligible"] is False
    assert payload["latest_before"] == "bout_source"
    assert payload["latest_complete_before"] == "bout_source"
    assert not plan.scratch_root.exists()
    assert before == sorted(path.relative_to(source) for path in source.rglob("*"))


def test_compute_materializer_publishes_a_named_candidate_without_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = materializer_fixture._make_archive(tmp_path)
    source_run_attrs_before = dict(
        zarr.open_group(str(source), mode="r", use_consolidated=False)[
            "analysis/bout_kinematics_runs/bout_source"
        ].attrs
    )
    seen: dict[str, list[str]] = {}

    def fake_writer_main(argv: list[str]) -> int:
        seen["argv"] = list(argv)
        return _fake_bout_writer_main(
            argv, extra_source_refs=_CANDIDATE_EYE_SOURCE_REFS
        )

    monkeypatch.setattr(materializer_mod.bout_writer, "main", fake_writer_main)
    scratch = tmp_path / "compute-scratch"

    result = materialize_bout_kinematics_compute(
        source,
        scratch_root=scratch,
        run_name="bout_candidate",
        output_shard_rows=8_192,
        writer_arguments=(
            "--eye-angle-run",
            "eye_v7",
            "--eye-angle-authority-profile",
            CANDIDATE,
        ),
        copy_backend="python",
        apply=True,
        selector_ineligible=True,
    )

    assert result["status"] == "complete"
    assert result["promoted"] is False
    assert result["plan"]["selector_eligible"] is False
    assert result["publish"]["promotion_policy"] == (
        "named_candidate_only_parent_pointers_unchanged"
    )
    assert seen["argv"][-2:] == ["--eye-angle-authority-profile", CANDIDATE]
    assert not scratch.exists()
    for consolidated in (False, True):
        root = zarr.open_group(str(source), mode="r", use_consolidated=consolidated)
        parent = root["analysis/bout_kinematics_runs"]
        assert parent.attrs["latest"] == "bout_source"
        assert parent.attrs["latest_complete"] == "bout_source"
        candidate = parent["bout_candidate"]
        assert candidate.attrs["stage_selector_eligible"] is False
        assert candidate.attrs["palette_run_completion_status"] == "complete"
        assert candidate.attrs["atomic_publication_owner_uuid"]
        assert dict(parent["bout_source"].attrs) == source_run_attrs_before


def test_candidate_publisher_refuses_a_promoting_plan(tmp_path: Path) -> None:
    source = materializer_fixture._make_archive(tmp_path)
    plan = build_bout_kinematics_compute_plan(
        source,
        scratch_root=tmp_path / "compute-scratch",
        run_name="bout_fresh",
    )

    with pytest.raises(ValueError, match="selector-ineligible compute plan"):
        publish_computed_bout_kinematics_candidate(
            plan,
            logical_sha256="0" * 64,
            materialization_payload={},
            copy_backend="python",
        )


def test_materializer_cli_selector_ineligible_requires_compute(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = materializer_fixture._make_archive(tmp_path)

    with pytest.raises(SystemExit):
        materializer_mod.main(
            [str(source), "--run-name", "bout_candidate", "--selector-ineligible"]
        )
    assert "only with --compute" in capsys.readouterr().err


def test_materializer_cli_plans_a_candidate_compute(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = materializer_fixture._make_archive(tmp_path)

    assert (
        materializer_mod.main(
            [
                str(source),
                "--compute",
                "--selector-ineligible",
                "--run-name",
                "bout_candidate",
                "--scratch-root",
                str(tmp_path / "compute-scratch"),
                "--json",
                "--",
                "--eye-angle-run",
                "eye_v7",
                "--eye-angle-authority-profile",
                CANDIDATE,
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert '"mutates_archive": false' in out
    assert '"publication_policy": "atomic_publish_named_candidate_without_pointer_update"' in out


# ---------------------------------------------------------------------------
# A candidate eye-angle run must not end up behind a selected bout run


def _add_eye_run(source: Path, *, selector_eligible: bool, **overrides: object) -> None:
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    parent = root["analysis"].require_group("eye_angle_runs")
    run = parent.require_group("eye_v7")
    run.attrs.update(
        {
            "palette_run_completion_status": "complete",
            "stage_selector_eligible": selector_eligible,
            "atomic_publication_owner_uuid": _EYE_IDENTITY[
                "source_eye_angle_publication_owner_uuid"
            ],
            "method_version": _EYE_IDENTITY["source_eye_angle_method_version"],
            "cluster_output_staging": {
                "physical_copy": {
                    "content_sha256": _EYE_IDENTITY[
                        "source_eye_angle_publication_physical_content_sha256"
                    ]
                }
            },
            **overrides,
        }
    )
    zarr.consolidate_metadata(str(source))


def _publish_candidate_bout_run(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        materializer_mod.bout_writer,
        "main",
        lambda argv: _fake_bout_writer_main(
            argv, extra_source_refs=_CANDIDATE_EYE_SOURCE_REFS
        ),
    )
    result = materialize_bout_kinematics_compute(
        source,
        scratch_root=tmp_path / "compute-scratch",
        run_name="bout_candidate",
        output_shard_rows=8_192,
        writer_arguments=(
            "--eye-angle-run",
            "eye_v7",
            "--eye-angle-authority-profile",
            CANDIDATE,
        ),
        copy_backend="python",
        apply=True,
        selector_ineligible=True,
    )
    assert result["promoted"] is False


def _bout_parent_state(source: Path) -> tuple[dict[str, object], list[str]]:
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/bout_kinematics_runs"]
    return dict(parent.attrs), sorted(parent.group_keys())


@pytest.mark.parametrize(
    "writer_arguments",
    [
        # argparse accepts any unique prefix of a writer option, so the
        # plan-time guard cannot see this one.  The computed run's own record
        # must stop the promotion.
        ("--eye-angle-run", "eye_v7", "--eye-angle-authority-prof", CANDIDATE),
        ("--eye-angle-run", "eye_v7", "--eye-angle-a", CANDIDATE),
        (),
    ],
)
def test_promoting_compute_refuses_a_run_that_records_a_candidate_eye_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writer_arguments: tuple[str, ...],
) -> None:
    source = materializer_fixture._make_archive(tmp_path)
    before = _bout_parent_state(source)
    monkeypatch.setattr(
        materializer_mod.bout_writer,
        "main",
        lambda argv: _fake_bout_writer_main(
            argv, extra_source_refs=_CANDIDATE_EYE_SOURCE_REFS
        ),
    )

    with pytest.raises(ValueError, match="cannot be promoted"):
        materialize_bout_kinematics_compute(
            source,
            scratch_root=tmp_path / "compute-scratch",
            run_name="bout_fresh",
            output_shard_rows=8_192,
            writer_arguments=writer_arguments,
            copy_backend="python",
            apply=True,
        )

    assert _bout_parent_state(source) == before


def test_writer_parser_accepts_an_abbreviated_eye_profile_option() -> None:
    """Pin the reason the plan-time argument guard is not sufficient."""

    captured: dict[str, object] = {}

    def fake_compute(*_args: object, **kwargs: object) -> str:
        captured.update(kwargs)
        return "run"

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            bout_writer_module, "compute_and_save_bout_kinematics", fake_compute
        )
        bout_writer_module.main(
            ["archive.zarr", "--eye-angle-run", "eye_v7", "--eye-angle-a", CANDIDATE]
        )
    assert captured["eye_angle_authority_profile"] == CANDIDATE
    assert (
        materializer_mod._forwarded_eye_angle_authority_profile(
            ("--eye-angle-a", CANDIDATE)
        )
        is None
    )


def test_promotion_refuses_a_bout_run_whose_eye_source_is_still_a_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = materializer_fixture._make_archive(tmp_path)
    _publish_candidate_bout_run(source, tmp_path, monkeypatch)
    before = _bout_parent_state(source)

    with pytest.raises(RuntimeError, match="no longer present"):
        materializer_mod.promote_bout_kinematics_candidate(
            source, run_name="bout_candidate"
        )

    _add_eye_run(source, selector_eligible=False)
    for apply in (False, True):
        with pytest.raises(RuntimeError, match="still not complete and selector-eligible"):
            materializer_mod.promote_bout_kinematics_candidate(
                source, run_name="bout_candidate", apply=apply
            )

    assert _bout_parent_state(source) == before
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    candidate = root["analysis/bout_kinematics_runs/bout_candidate"]
    assert candidate.attrs["stage_selector_eligible"] is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"atomic_publication_owner_uuid": "owner-uuid-2"},
        {"method_version": "eye_angle_analysis.v6"},
        {"cluster_output_staging": {"physical_copy": {"content_sha256": "b" * 64}}},
        {"cluster_output_staging": {}},
    ],
)
def test_promotion_refuses_when_the_selected_eye_run_is_a_different_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, object]
) -> None:
    source = materializer_fixture._make_archive(tmp_path)
    _publish_candidate_bout_run(source, tmp_path, monkeypatch)
    _add_eye_run(source, selector_eligible=True, **overrides)

    with pytest.raises(RuntimeError, match="not the publication it read"):
        materializer_mod.promote_bout_kinematics_candidate(
            source, run_name="bout_candidate", apply=True
        )

    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/bout_kinematics_runs"]
    assert parent.attrs["latest"] == "bout_source"
    assert parent["bout_candidate"].attrs["stage_selector_eligible"] is False


def test_promotion_is_allowed_once_the_same_eye_publication_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = materializer_fixture._make_archive(tmp_path)
    _publish_candidate_bout_run(source, tmp_path, monkeypatch)
    _add_eye_run(source, selector_eligible=True)

    result = materializer_mod.promote_bout_kinematics_candidate(
        source, run_name="bout_candidate", apply=True
    )

    assert result["status"] == "complete"
    root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    parent = root["analysis/bout_kinematics_runs"]
    assert parent.attrs["latest"] == "bout_candidate"
    assert parent["bout_candidate"].attrs["stage_selector_eligible"] is True


def test_promotion_of_a_bout_run_from_a_selected_eye_run_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = materializer_fixture._make_archive(tmp_path)
    monkeypatch.setattr(materializer_mod.bout_writer, "main", _fake_bout_writer_main)
    materialize_bout_kinematics_compute(
        source,
        scratch_root=tmp_path / "compute-scratch",
        run_name="bout_candidate",
        output_shard_rows=8_192,
        copy_backend="python",
        apply=True,
        selector_ineligible=True,
    )

    result = materializer_mod.promote_bout_kinematics_candidate(
        source, run_name="bout_candidate", apply=True
    )

    assert result["status"] == "complete"
