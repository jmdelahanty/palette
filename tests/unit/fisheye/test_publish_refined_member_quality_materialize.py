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
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.cluster.subject_masks import publish_refined_member_quality as driver
from fisheye.shared import atomic_run_publisher as publisher
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    resolve_active_subject_mask_bundle_from_root,
    validate_subject_mask_bundle_admission,
)
from tests.unit.fisheye import test_publish_refined_member_quality_import as import_tests
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb
from tests.unit.fisheye.test_publish_refined_member_quality_import import (
    CLEAN_COMMIT,
    CONN_ID,
    _pin_identity,
)

# The import tests' activated-bundle recording (selectors, bundle quality
# member, root subject_mask_authority envelope), reused as fixtures.
bundle_template = import_tests.bundle_template
bundle = import_tests.bundle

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


# --- materialize ----------------------------------------------------------------

DEFAULT_ID = "subject_v1_lr_observation_local"


def _tree(root: Path) -> dict[str, str]:
    """Every file and directory below ``root`` with its content digest."""

    if not root.exists():
        return {}
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        result[relative + ("/" if path.is_dir() else "")] = (
            "dir" if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
        )
    return result


def _document(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text("utf-8"))


def _materialize_argv(
    case: dict[str, Any], *extra: str, output_run: str = RUN, recipe: str = CONN_ID
) -> list[str]:
    return [
        "materialize",
        "--analysis-zarr",
        str(case["recording"]),
        "--refined-run",
        case["refined_run"],
        "--quality-recipe",
        recipe,
        "--output-run",
        output_run,
        "--staging-root",
        str(case["staging"]),
        "--scratch-root",
        str(case["scratch"]),
        "--source-compute-block-bytes",
        str(case.get("block", SMALL_BLOCK)),
        "--json",
        *extra,
    ]


def _run(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int, dict[str, Any] | None, dict[str, Any] | None]:
    code = driver.main(argv)
    captured = capsys.readouterr()
    out = json.loads(captured.out) if captured.out.strip() else None
    err = json.loads(captured.err) if captured.err.strip() else None
    return code, out, err


def _valid_in_both_views(case: dict[str, Any], run: str = RUN) -> None:
    recording = case["recording"]
    _member, manifest, _dims, _components = driver._open_refined_member(  # noqa: SLF001
        recording, case["refined_run"]
    )
    for consolidated in (False, True):
        driver._require_valid_quality_run(  # noqa: SLF001
            recording,
            run,
            refined_name=case["refined_run"],
            source_manifest=manifest,
            quality_recipe=CONN_ID,
            quality_recipe_version=None,
            use_consolidated=consolidated,
        )


FAILURE_REPORT_KEYS = [
    "command",
    "error",
    "failed_step",
    "recording_state",
    "recording_state_evidence",
    "recording_tombstone",
    "run_name_in_recording",
    "schema_id",
    "schema_version",
    "staging_store",
    "staging_store_exists",
    "status",
]
# What the consumer reads: is the run name present anywhere in the recording?
NAME_IN_RECORDING = {
    "unchanged": False,
    "run_name_already_present": True,
    "run_name_spent": True,
    "run_published": True,
    "run_name_taken_by_another_writer": True,
    "unknown": None,
}


def _assert_failure(
    err: dict[str, Any] | None,
    *,
    status: str,
    step: str,
    state: str,
    staging_exists: bool,
    tombstone: str | None = None,
) -> dict[str, Any]:
    assert err is not None
    assert sorted(err) == FAILURE_REPORT_KEYS
    assert err["recording_tombstone"] == tombstone
    # A refusal (exit 2) is reported only before anything was computed.
    assert (err["status"] == "refused") == (
        step == "plan" and status == "refused"
    )
    assert err["schema_id"] == driver.REPORT_SCHEMA_ID
    assert (err["command"], err["status"]) == ("materialize", status)
    assert err["failed_step"] == step
    assert err["recording_state"] == state
    assert err["run_name_in_recording"] is NAME_IN_RECORDING[state]
    assert err["staging_store_exists"] is staging_exists
    if staging_exists:
        assert Path(err["staging_store"]).is_dir()
    elif err["staging_store"] is not None:
        assert not Path(err["staging_store"]).exists()
    if state in ("unchanged",):
        assert err["recording_state_evidence"] == []
    elif state != "unknown":
        assert err["recording_state_evidence"]
    assert isinstance(err["error"], str) and err["error"]
    return err


def test_read_only_form_creates_nothing(
    plain: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    # The staging root does not exist: a read-only write would create it.
    assert not plain["staging"].exists()
    root_before = (plain["recording"] / "zarr.json").read_bytes()
    recording_before = _tree(plain["recording"])
    siblings_before = sorted(p.name for p in plain["recording"].parent.iterdir())
    base_before = _tree(plain["base"])

    code, report, err = _run(_materialize_argv(plain), capsys)

    assert code == 0 and err is None and report is not None
    assert (plain["recording"] / "zarr.json").read_bytes() == root_before
    assert _tree(plain["recording"]) == recording_before
    assert sorted(p.name for p in plain["recording"].parent.iterdir()) == siblings_before
    assert not plain["staging"].exists()
    assert _tree(plain["base"]) == base_before
    assert (report["command"], report["status"]) == ("materialize", "planned")
    assert report["mutates_recording"] is False
    assert report["staging_store"] == str((plain["staging"] / f"{RUN}.zarr").resolve())
    assert report["target_run_path"] == str(plain["recording"] / FAMILY / RUN)
    assert report["run_path"] == f"{FAMILY}/{RUN}"
    assert report["apply_steps"] == list(driver.MATERIALIZE_STEPS)
    assert report["selectors_touched"] == [] and report["registry_touched"] is False
    assert report["admission_receipt"] is None
    # The plan block is the plan verb's own report over the staging root.
    assert report["plan"]["destination"]["output_root"] == str(
        plain["staging"].resolve()
    )


def _two_step_product(case: dict[str, Any]) -> dict[str, Any]:
    """The same run made by hand: ``apply`` then ``import --apply``."""

    applied = driver.apply_refined_member_quality(
        analysis_zarr=case["recording"],
        refined_run=case["refined_run"],
        quality_recipe=CONN_ID,
        quality_recipe_version=None,
        output_run=RUN,
        output_root=case["staging"],
        scratch_root=case["scratch"],
        compute_workers=1,
        source_compute_block_bytes=case.get("block", SMALL_BLOCK),
    )
    imported = driver.import_refined_member_quality(
        analysis_zarr=case["recording"],
        refined_run=case["refined_run"],
        output_run=RUN,
        output_root=case["staging"],
    )
    return {"applied": applied, "imported": imported}


def _run_files(recording: Path) -> dict[str, str]:
    """The imported run's files, except the run group's own ``zarr.json``."""

    tree = _tree(recording / FAMILY / RUN)
    return {name: digest for name, digest in tree.items() if name != "zarr.json"}


def _run_attrs(recording: Path) -> dict[str, Any]:
    return _document(recording / FAMILY / RUN / "zarr.json")["attributes"]


def test_materialize_equals_the_two_step_product(
    plain: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Both products are made at the same paths, one after the other, from
    # the same pristine inputs, so recorded paths cannot differ.
    pristine = tmp_path / "pristine"
    shutil.copytree(plain["base"], pristine, symlinks=True)
    two_step = _two_step_product(plain)
    twin_base = tmp_path / "two_step_result"
    plain["base"].rename(twin_base)
    shutil.copytree(pristine, plain["base"], symlinks=True)
    twin = dict(
        plain,
        recording=twin_base / plain["recording"].relative_to(plain["base"]),
        staging=twin_base / "staging",
    )

    code, report, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 0 and err is None and report is not None

    # Same arrays, byte for byte (every chunk and array declaration).
    files = _run_files(plain["recording"])
    assert files and files == _run_files(twin["recording"])
    for path in driver.SUBJECT_MASK_QUALITY_SCHEMA_V1.binding_paths:
        left = zarr.open_group(
            str(plain["recording"] / FAMILY / RUN), mode="r", use_consolidated=False
        )[path][...]
        right = zarr.open_group(
            str(twin["recording"] / FAMILY / RUN), mode="r", use_consolidated=False
        )[path][...]
        np.testing.assert_array_equal(left, right, err_msg=path)
    imported = two_step["imported"]
    assert report["recipe"] == imported["recipe"]
    assert report["source_bindings"] == imported["source_bindings"]
    assert report["summary"] == imported["summary"]
    assert report["import"]["standalone_content_sha256"] != ""

    # The manifests differ only in the metadata-declarations digest (and so
    # the payload digest): it binds the run group's attributes, which carry
    # the run's start/completion times and its run_provenance.
    left_manifest = _run_attrs(plain["recording"])["run_manifest"]
    right_manifest = _run_attrs(twin["recording"])["run_manifest"]
    differing = _differing_leaves(left_manifest, right_manifest)
    assert set(differing) <= {
        "payload.publication.metadata_declarations_digest",
        "payload_digest",
    }, differing
    left_attrs = _run_attrs(plain["recording"])
    right_attrs = _run_attrs(twin["recording"])
    attr_differences = sorted(
        name
        for name in set(left_attrs) | set(right_attrs)
        if left_attrs.get(name) != right_attrs.get(name)
    )
    # The publication owner is a fresh UUID per import; the run times are
    # wall-clock; run_provenance differs only as allowed below.
    assert publisher.ATOMIC_PUBLICATION_OWNER_ATTR in attr_differences
    assert set(attr_differences) <= {
        publisher.ATOMIC_PUBLICATION_OWNER_ATTR,
        "palette_run_completed_at_utc",
        "palette_run_started_at_utc",
        "run_manifest",
        "run_provenance",
    }, attr_differences
    # Within run_provenance only the process's imported-module snapshot may
    # differ (torch is imported by the first product in this process); the
    # command, parameters, inputs and producing code are equal.
    assert set(
        _differing_leaves(left_attrs["run_provenance"], right_attrs["run_provenance"])
    ) <= {"system.environment.imported_versions.torch"}
    left_provenance = left_attrs["run_provenance"]
    right_provenance = right_attrs["run_provenance"]
    assert left_provenance["params"] == right_provenance["params"]
    assert left_provenance["input_run_ids"] == right_provenance["input_run_ids"]
    assert left_provenance["git_sha"] == right_provenance["git_sha"]


def _differing_leaves(left: Any, right: Any, prefix: str = "") -> list[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        found: list[str] = []
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in left or key not in right:
                found.append(path)
            else:
                found.extend(_differing_leaves(left[key], right[key], path))
        return found
    return [] if left == right else [prefix]


def test_happy_path_on_an_activated_bundle_recording(
    bundle: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    case = dict(
        bundle,
        staging=bundle["base"] / "staging",
        scratch=bundle["base"] / "scratch",
        block=4 * 8 * 8,
    )
    recording = case["recording"]
    root_before = _document(recording / "zarr.json")
    family_before = (recording / FAMILY / "zarr.json").read_bytes()
    files_before = _tree(recording)
    admission_before = validate_subject_mask_bundle_admission(
        analysis_zarr=recording, bundle_id="bundle_member"
    )
    active_before = resolve_active_subject_mask_bundle_from_root(
        zarr.open_group(str(recording), mode="r", use_consolidated=True)
    )

    code, report, err = _run(_materialize_argv(case, "--apply"), capsys)

    assert code == 0 and err is None and report is not None
    assert (report["command"], report["status"]) == ("materialize", "imported")
    assert report["schema_id"] == driver.REPORT_SCHEMA_ID
    assert report["schema_version"] == 1
    for block in ("plan", "destination", "manifest", "recipe", "producer",
                  "source_bindings", "summary", "import"):
        assert isinstance(report[block], dict), block
    assert report["validated_in_recording"] == "valid"
    assert report["mutates_recording"] is True
    staging_store = (case["staging"] / f"{RUN}.zarr").resolve()
    assert report["staging_store"] == str(staging_store)
    assert report["destination"]["store"] == str(staging_store)
    block = report["import"]
    assert block["target_run_path"] == str(recording / FAMILY / RUN)
    assert block["run_path"] == f"{FAMILY}/{RUN}"
    assert block["selectors_touched"] == [] and block["registry_touched"] is False
    assert block["selector_eligible"] is False
    assert len(block["standalone_content_sha256"]) == 64
    assert block["file_count"] > 0
    assert block["publication_owner"]["attribute"] == (
        publisher.ATOMIC_PUBLICATION_OWNER_ATTR
    )
    assert block["publication_owner"]["value"] == _run_attrs(recording)[
        publisher.ATOMIC_PUBLICATION_OWNER_ATTR
    ]
    assert block["published_at_utc"]
    assert report["producer"]["producing_commit"] == CLEAN_COMMIT
    assert report["source_bindings"]["run_name"] == "refined_member"

    # Present and valid in both metadata views; the staging store is kept.
    _valid_in_both_views(case)
    assert (staging_store / FAMILY / RUN / "zarr.json").is_file()

    # Nothing about selectors, authority, bundle or root changed.
    root_after = _document(recording / "zarr.json")
    assert root_after["attributes"] == root_before["attributes"]
    assert (recording / FAMILY / "zarr.json").read_bytes() == family_before
    files_after = _tree(recording)
    changed = sorted(
        name
        for name in set(files_before) | set(files_after)
        if files_before.get(name) != files_after.get(name)
    )
    assert [n for n in changed if not n.startswith(f"{FAMILY}/{RUN}")] == ["zarr.json"]
    for consolidated in (False, True):
        view = zarr.open_group(str(recording), mode="r", use_consolidated=consolidated)
        assert view[f"{FAMILY}/{RUN}"].attrs["stage_selector_eligible"] is False
        assert not {
            "latest", "latest_complete", "latest_pending", "authoritative_run"
        } & {name for name, value in view[FAMILY].attrs.items() if value == RUN}
    assert (
        validate_subject_mask_bundle_admission(
            analysis_zarr=recording, bundle_id="bundle_member"
        )
        == admission_before
    )
    active_after = resolve_active_subject_mask_bundle_from_root(
        zarr.open_group(str(recording), mode="r", use_consolidated=True)
    )
    assert active_after == active_before

    # Re-running the same job refuses the spent name before computing.
    code, _out, err = _run(_materialize_argv(case, "--apply"), capsys)
    assert code == 2
    _assert_failure(
        err,
        status="refused",
        step="plan",
        state="run_name_already_present",
        staging_exists=True,
    )


# --- refusals -------------------------------------------------------------------


@pytest.mark.parametrize("where", ["disk", "direct", "consolidated"])
def test_run_name_already_in_the_recording_is_refused_read_only_and_apply(
    plain: dict[str, Any], capsys: pytest.CaptureFixture[str], where: str
) -> None:
    from fisheye.shared.zarr_helpers import (
        consolidate_metadata_capture_expected_warnings,
    )

    recording = plain["recording"]
    target = recording / FAMILY / RUN
    if where == "disk":
        target.mkdir(parents=True)
        expected = "directory"
    else:
        root = zarr.open_group(str(recording), mode="a", use_consolidated=False)
        root.require_group(FAMILY).create_group(RUN)
        expected = "direct metadata"
        if where == "consolidated":
            consolidate_metadata_capture_expected_warnings(recording)
            shutil.rmtree(target)
            expected = "consolidated metadata"
    before = _tree(recording)
    for extra in ((), ("--apply",)):
        code, out, err = _run(_materialize_argv(plain, *extra), capsys)
        assert code == 2 and out is None
        refused = _assert_failure(
            err,
            status="refused",
            step="plan",
            state="run_name_already_present",
            staging_exists=False,
        )
        assert "already exists" in refused["error"] and expected in refused["error"]
        assert any(expected in item for item in refused["recording_state_evidence"])
    assert _tree(recording) == before
    assert not plain["staging"].exists()


@pytest.mark.parametrize(
    "case_name", ["staging_exists", "dirty", "unknown_recipe", "selector_word"]
)
def test_plan_refusals_report_unchanged(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
) -> None:
    argv_kwargs: dict[str, Any] = {}
    case = dict(plain)
    expected = {
        "staging_exists": "already exists",
        "dirty": "dirty tree",
        "unknown_recipe": "Unknown",
        "selector_word": "selector word",
    }[case_name]
    if case_name == "staging_exists":
        (plain["staging"] / f"{RUN}.zarr").mkdir(parents=True)
    elif case_name == "dirty":
        _pin_identity(monkeypatch, dirty=True)
    elif case_name == "unknown_recipe":
        argv_kwargs["recipe"] = "no_such_recipe"
    else:
        case["refined_run"] = "latest"
    recording_before = _tree(plain["recording"])
    staging_before = _tree(plain["staging"])
    for extra in ((), ("--apply",)):
        code, out, err = _run(_materialize_argv(case, *extra, **argv_kwargs), capsys)
        assert code == 2 and out is None
        refused = _assert_failure(
            err,
            status="refused",
            step="plan",
            state="unchanged",
            staging_exists=case_name == "staging_exists",
        )
        assert expected in refused["error"]
    assert _tree(plain["recording"]) == recording_before
    assert _tree(plain["staging"]) == staging_before


def test_dirty_producer_is_allowed_with_the_flag_and_recorded(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_identity(monkeypatch, dirty=True)
    code, report, err = _run(
        _materialize_argv(plain, "--apply", "--allow-dirty-producer"), capsys
    )
    assert code == 0 and err is None and report is not None
    assert report["producer"]["producing_commit_dirty"] is True
    assert report["producer"]["allow_dirty_producer"] is True


# --- injected failures ----------------------------------------------------------


def test_failure_in_compute(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fisheye.shared.zarr import subject_mask_quality_publication as publication

    before = _tree(plain["recording"])
    monkeypatch.setattr(
        publication,
        "validate_subject_mask_quality_publication",
        lambda *args, **kwargs: ("forced gate failure",),
    )
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    failed = _assert_failure(
        err, status="failed", step="compute", state="unchanged", staging_exists=True
    )
    assert "forced gate failure" in failed["error"]
    assert failed["recording_state_evidence"] == []
    assert _tree(plain["recording"]) == before
    # The failed staging store is kept as evidence.
    assert failed["staging_store"] == str((plain["staging"] / f"{RUN}.zarr").resolve())
    assert (plain["staging"] / f"{RUN}.zarr").is_dir()


def test_failure_in_standalone_validation(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = driver.validate_refined_member_quality

    def failing(**kwargs: Any) -> Any:
        if kwargs.get("output_root") is not None:
            raise RuntimeError("injected standalone validation failure")
        return real(**kwargs)

    before = _tree(plain["recording"])
    monkeypatch.setattr(driver, "validate_refined_member_quality", failing)
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    failed = _assert_failure(
        err,
        status="failed",
        step="validate_standalone",
        state="unchanged",
        staging_exists=True,
    )
    assert "injected standalone validation failure" in failed["error"]
    assert _tree(plain["recording"]) == before
    assert not (plain["recording"] / FAMILY).exists()


def test_failure_in_import_before_the_rename(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = publisher._copy_tree  # noqa: SLF001

    def corrupting_copy(src: Path, dst: Path, *, backend: str) -> None:
        original(src, dst, backend=backend)
        victim = next(
            path
            for path in sorted(dst.rglob("*"))
            if path.is_file() and path.name != "zarr.json"
        )
        payload = bytearray(victim.read_bytes())
        payload[0] ^= 0xFF
        victim.write_bytes(bytes(payload))

    before = _tree(plain["recording"])
    siblings_before = sorted(p.name for p in plain["recording"].parent.iterdir())
    monkeypatch.setattr(publisher, "_copy_tree", corrupting_copy)
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    failed = _assert_failure(
        err, status="failed", step="import", state="unchanged", staging_exists=True
    )
    assert "content digest differs" in failed["error"]
    # Identical bytes, no hidden sibling, no family group left behind.
    assert _tree(plain["recording"]) == before
    assert not (plain["recording"] / FAMILY).exists()
    assert (
        sorted(p.name for p in plain["recording"].parent.iterdir()) == siblings_before
        or set(sorted(p.name for p in plain["recording"].parent.iterdir()))
        - set(siblings_before)
        <= {f".{plain['recording'].name}.archive-publication.lock"}
    )
    # The same name can be retried by hand from the kept staging store.
    monkeypatch.setattr(publisher, "_copy_tree", original)
    assert (
        driver.import_refined_member_quality(
            analysis_zarr=plain["recording"],
            refined_run=plain["refined_run"],
            output_run=RUN,
            output_root=plain["staging"],
        )["status"]
        == "imported"
    )


def test_failure_in_import_after_the_rename(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("injected visibility failure")

    root_attrs = _document(plain["recording"] / "zarr.json")["attributes"]
    monkeypatch.setattr(driver, "validate_direct_consolidated_subtree", broken)
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    failed = _assert_failure(
        err,
        status="failed",
        step="import",
        state="run_name_spent",
        staging_exists=True,
        tombstone="import_failed_publication",
    )
    assert "injected visibility failure" in failed["error"]
    assert any("directory" in item for item in failed["recording_state_evidence"])
    assert "consolidated metadata" in failed["recording_state_evidence"]
    for consolidated in (False, True):
        view = zarr.open_group(
            str(plain["recording"]), mode="r", use_consolidated=consolidated
        )
        run = view[f"{FAMILY}/{RUN}"]
        assert run.attrs["palette_run_completion_status"] == "failed"
        assert run.attrs["stage_selector_eligible"] is False
        assert publisher.ATOMIC_PUBLICATION_TOMBSTONE_ATTR in run.attrs
    assert _document(plain["recording"] / "zarr.json")["attributes"] == root_attrs
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="does not validate"):
        _valid_in_both_views(plain)


def test_read_error_in_the_final_validation_tombstones_the_run(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The final in-recording validation runs inside the import's guarded
    activation, so any failure there, a read error included, goes through
    the publisher's tombstone path: the run is not left marked complete."""

    real = driver.validate_refined_member_quality

    def failing(**kwargs: Any) -> Any:
        if kwargs.get("output_root") is None:
            raise OSError("injected in-recording read failure")
        return real(**kwargs)

    monkeypatch.setattr(driver, "validate_refined_member_quality", failing)
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    failed = _assert_failure(
        err,
        status="failed",
        step="validate_in_recording",
        state="run_name_spent",
        staging_exists=True,
        tombstone="final_validation_failed",
    )
    assert "injected in-recording read failure" in failed["error"]
    monkeypatch.undo()
    _pin_identity(monkeypatch)
    _assert_tombstoned_in_both_views(plain)


def _assert_tombstoned_in_both_views(case: dict[str, Any], run: str = RUN) -> None:
    for consolidated in (False, True):
        view = zarr.open_group(
            str(case["recording"]), mode="r", use_consolidated=consolidated
        )
        attrs = view[f"{FAMILY}/{run}"].attrs
        assert attrs["palette_run_completion_status"] == "failed"
        assert attrs["stage_selector_eligible"] is False
        assert publisher.ATOMIC_PUBLICATION_TOMBSTONE_ATTR in attrs
        assert "palette_run_completed_at_utc" not in attrs
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="does not validate"):
        driver.validate_refined_member_quality(
            analysis_zarr=case["recording"],
            refined_run=case["refined_run"],
            output_run=run,
            output_root=None,
        )


def test_corrupted_chunk_before_the_final_validation_is_tombstoned(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reviewer's V4: one byte of an imported chunk flips after the import's
    own in-place validation and before the final in-recording validation."""

    real = driver.validate_refined_member_quality
    flipped: list[Path] = []

    def flip_then_validate(**kwargs: Any) -> Any:
        if kwargs.get("output_root") is None and not flipped:
            run_dir = plain["recording"] / FAMILY / RUN
            victim = next(
                path
                for path in sorted(run_dir.rglob("*"))
                if path.is_file() and path.name != "zarr.json"
            )
            payload = bytearray(victim.read_bytes())
            payload[-1] ^= 0xFF
            victim.write_bytes(bytes(payload))
            flipped.append(victim)
        return real(**kwargs)

    monkeypatch.setattr(driver, "validate_refined_member_quality", flip_then_validate)
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert flipped
    assert code == 1 and out is None
    failed = _assert_failure(
        err,
        status="failed",
        step="validate_in_recording",
        state="run_name_spent",
        staging_exists=True,
        tombstone="final_validation_failed",
    )
    assert failed["error"].startswith(
        "RefinedMemberQualityFinalValidationFailure: RefinedMemberQualityRefusal:"
    )
    monkeypatch.undo()
    _pin_identity(monkeypatch)
    _assert_tombstoned_in_both_views(plain)
    tombstone = _run_attrs(plain["recording"])[
        publisher.ATOMIC_PUBLICATION_TOMBSTONE_ATTR
    ]
    assert tombstone["failure_type"] == "RefinedMemberQualityFinalValidationFailure"
    # A retry under the same name (fresh staging root) is refused at plan.
    retry = dict(plain, staging=plain["base"] / "staging_retry")
    code, out, err = _run(_materialize_argv(retry, "--apply"), capsys)
    assert code == 2 and out is None
    _assert_failure(
        err,
        status="refused",
        step="plan",
        state="run_name_already_present",
        staging_exists=False,
    )


def test_failure_after_a_validated_publication_reports_run_published(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The import's last check runs after the publisher returned (outside the
    guarded flow): a failure there leaves this job's valid run in place."""

    real_publish = driver.atomic_publish_run_group
    real_check = driver._transport_only_copy_check  # noqa: SLF001
    returned: list[bool] = []

    def publish(*args: Any, **kwargs: Any) -> Any:
        result = real_publish(*args, **kwargs)
        returned.append(True)
        return result

    def check(*args: Any, **kwargs: Any) -> Any:
        if returned:
            raise RuntimeError("injected failure after the publisher returned")
        return real_check(*args, **kwargs)

    monkeypatch.setattr(driver, "atomic_publish_run_group", publish)
    monkeypatch.setattr(driver, "_transport_only_copy_check", check)
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    _assert_failure(
        err, status="failed", step="import", state="run_published", staging_exists=True
    )
    monkeypatch.undo()
    _pin_identity(monkeypatch)
    _valid_in_both_views(plain)


# --- admission receipt ----------------------------------------------------------


def test_receipt_written_then_applied(
    plain: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = plain["base"] / "receipts" / "quality.json"
    recording_before = _tree(plain["recording"])
    code, report, err = _run(
        _materialize_argv(plain, "--write-admission-receipt", str(receipt)), capsys
    )
    assert code == 0 and err is None and report is not None
    assert _tree(plain["recording"]) == recording_before
    assert not plain["staging"].exists()
    document = _document(receipt)
    assert sorted(document) == ["payload", "payload_digest", "schema_id", "schema_version"]
    assert document["schema_id"] == driver.MATERIALIZE_ADMISSION_RECEIPT_SCHEMA_ID
    assert document["schema_version"] == 1
    payload = document["payload"]
    assert document["payload_digest"] == driver.canonical_json_sha256(payload)
    plan = report["plan"]
    assert payload == {
        "recording": str(plain["recording"]),
        "refined_run": "refined_001",
        "refined_manifest_digest": plan["refined_manifest_digest"],
        "refined_manifest_payload_digest": plan["refined_manifest_payload_digest"],
        "refined_manifest_schema_version": plan["refined_manifest_schema_version"],
        "source_identity_kind": "whole_array_sha256",
        "recipe_profile_id": CONN_ID,
        "recipe_profile_version": 1,
        "policy_digest": plan["recipe"]["policy_digest"],
        "profile_digest": plan["recipe"]["profile_digest"],
        "n_rows": 4,
        "n_frames": 4,
        "output_run": RUN,
        "target_run_path": str(plain["recording"] / FAMILY / RUN),
        "producing_commit": CLEAN_COMMIT,
        "producing_commit_dirty": False,
    }
    assert report["admission_receipt"] == {
        "mode": "written",
        "path": str(receipt),
        "payload_digest": document["payload_digest"],
    }
    # Create-only: the receipt is never replaced.
    receipt_bytes = receipt.read_bytes()
    code, _out, err = _run(
        _materialize_argv(plain, "--write-admission-receipt", str(receipt)), capsys
    )
    assert code == 2
    refused = _assert_failure(
        err, status="refused", step="plan", state="unchanged", staging_exists=False
    )
    assert "Refusing to replace admission receipt" in refused["error"]
    assert receipt.read_bytes() == receipt_bytes

    code, applied, err = _run(
        _materialize_argv(plain, "--apply", "--admission-receipt", str(receipt)), capsys
    )
    assert code == 0 and err is None and applied is not None
    assert applied["status"] == "imported"
    assert applied["admission_receipt"] == {
        "mode": "verified",
        "path": str(receipt),
        "payload_digest": document["payload_digest"],
    }


def _write_receipt(
    case: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    name: str,
    **argv_kwargs: Any,
) -> Path:
    receipt = case["base"] / "receipts" / name
    code, _report, err = _run(
        _materialize_argv(case, "--write-admission-receipt", str(receipt), **argv_kwargs),
        capsys,
    )
    assert code == 0, err
    return receipt


def _apply_refused_with(
    case: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    receipt: Path,
    **argv_kwargs: Any,
) -> dict[str, Any]:
    before = _tree(case["recording"])
    code, out, err = _run(
        _materialize_argv(case, "--apply", "--admission-receipt", str(receipt), **argv_kwargs),
        capsys,
    )
    assert code == 2 and out is None
    refused = _assert_failure(
        err, status="refused", step="plan", state="unchanged", staging_exists=False
    )
    assert _tree(case["recording"]) == before
    assert not (case["staging"] / f"{argv_kwargs.get('output_run', RUN)}.zarr").exists()
    return refused


def test_receipt_with_a_different_output_run_is_refused(
    plain: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = _write_receipt(plain, capsys, "run.json")
    refused = _apply_refused_with(plain, capsys, receipt, output_run=f"{RUN}_other")
    assert refused["error"].endswith("differing fields: output_run, target_run_path.")


def test_receipt_with_a_different_recipe_is_refused(
    plain: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    # Every registered driver recipe has only version 1; a different recipe
    # is the recipe-binding case that exists.
    receipt = _write_receipt(plain, capsys, "recipe.json", recipe=DEFAULT_ID)
    refused = _apply_refused_with(plain, capsys, receipt)
    assert "differing fields: recipe_profile_id, policy_digest, profile_digest" in (
        refused["error"]
    )


def test_receipt_over_a_changed_refined_member_is_refused(
    plain: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = _write_receipt(plain, capsys, "member.json")
    other = Path(
        rb._publish_refined(tmp_path / "other", run_id="refined_001").output_path  # noqa: SLF001
    ).resolve()
    shutil.rmtree(plain["recording"])
    shutil.copytree(other, plain["recording"])
    refused = _apply_refused_with(plain, capsys, receipt)
    assert "refined_manifest_digest" in refused["error"]


def test_tampered_receipt_is_refused(
    plain: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = _write_receipt(plain, capsys, "tampered.json")
    document = _document(receipt)
    document["payload"]["n_rows"] = 5
    receipt.write_text(json.dumps(document), "utf-8")
    refused = _apply_refused_with(plain, capsys, receipt)
    assert "payload digest differs" in refused["error"]
    document["schema_version"] = 2
    receipt.write_text(json.dumps(document), "utf-8")
    assert "schema" in _apply_refused_with(plain, capsys, receipt)["error"]
    receipt.write_text('{"schema_id": 1, "schema_id": 2}', "utf-8")
    assert "strict JSON" in _apply_refused_with(plain, capsys, receipt)["error"]


def test_receipt_flag_misuse_is_refused(
    plain: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = plain["base"] / "receipts" / "misuse.json"
    for argv, message in (
        (
            _materialize_argv(plain, "--apply", "--write-admission-receipt", str(receipt)),
            "--write-admission-receipt is available only on the read-only form",
        ),
        (
            _materialize_argv(plain, "--admission-receipt", str(receipt)),
            "--admission-receipt is an apply input",
        ),
    ):
        code, out, err = _run(argv, capsys)
        assert code == 2 and out is None
        refused = _assert_failure(
            err, status="refused", step="plan", state="unchanged", staging_exists=False
        )
        assert message in refused["error"]
    assert not receipt.exists()
    assert not plain["staging"].exists()


def test_receipt_inside_the_recording_or_a_zarr_store_is_refused(
    plain: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    recording_before = _tree(plain["recording"])
    for path, message in (
        (plain["recording"] / "receipt.json", "outside the recording"),
        (plain["base"] / "other.zarr" / "receipt.json", "inside a Zarr store"),
    ):
        code, out, err = _run(
            _materialize_argv(plain, "--write-admission-receipt", str(path)), capsys
        )
        assert code == 2 and out is None
        refused = _assert_failure(
            err, status="refused", step="plan", state="unchanged", staging_exists=False
        )
        assert message in refused["error"]
        assert not path.exists()
        code, out, err = _run(
            _materialize_argv(plain, "--apply", "--admission-receipt", str(path)), capsys
        )
        assert code == 2
        assert message in err["error"]
    assert _tree(plain["recording"]) == recording_before
    assert not (plain["base"] / "other.zarr").exists()


def test_materialize_cli_options(plain: dict[str, Any]) -> None:
    parser = driver.build_parser()
    parsed = parser.parse_args(_materialize_argv(plain))
    assert parsed.apply is False and parsed.copy_backend == "python"
    assert parsed.allow_dirty_producer is False
    assert parsed.admission_receipt is None and parsed.admission_receipt_output is None
    full = _materialize_argv(plain)
    for option in (
        "--analysis-zarr",
        "--refined-run",
        "--quality-recipe",
        "--output-run",
        "--staging-root",
        "--scratch-root",
    ):
        index = full.index(option)
        with pytest.raises(SystemExit):
            parser.parse_args(full[:index] + full[index + 2 :])
    with pytest.raises(SystemExit):  # the staging root has its own name here
        parser.parse_args([*full, "--output-root", "/x"])
    with pytest.raises(SystemExit):
        parser.parse_args([*full, "--copy-backend", "cp"])


# --- state from the post-failure inspection alone ------------------------------


def test_unreadable_pre_check_leaves_the_state_to_the_post_failure_inspection(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``present_before`` is None: the pre-check (the first presence call)
    could not read the recording; every later presence check works."""

    real = driver._run_name_presence  # noqa: SLF001
    calls: list[int] = []

    def first_call_unreadable(recording: Path, run_name: str) -> list[str]:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("injected unreadable recording (pre-check)")
        return real(recording, run_name)

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("injected visibility failure")

    monkeypatch.setattr(driver, "_run_name_presence", first_call_unreadable)
    monkeypatch.setattr(driver, "validate_direct_consolidated_subtree", broken)
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    # Not "already present": nothing was known before, so the tombstone this
    # invocation left is classified by inspection as a spent name.
    failed = _assert_failure(
        err,
        status="failed",
        step="import",
        state="run_name_spent",
        staging_exists=True,
        tombstone="import_failed_publication",
    )
    assert "injected visibility failure" in failed["error"]
    assert len(calls) > 1


def test_unreadable_recording_reports_unknown(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable(recording: Path, run_name: str) -> list[str]:
        raise OSError("injected unreadable recording")

    before = _tree(plain["recording"])
    monkeypatch.setattr(driver, "_run_name_presence", unreadable)
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    failed = _assert_failure(
        err, status="failed", step="plan", state="unknown", staging_exists=False
    )
    assert failed["run_name_in_recording"] is None
    assert failed["recording_state_evidence"] == [
        "presence check failed: injected unreadable recording"
    ]
    assert _tree(plain["recording"]) == before


# --- a name taken by another writer during the job ------------------------------


def _staging_digest(staging_root: Path, run: str = RUN) -> str:
    return _document(staging_root / f"{run}.zarr" / FAMILY / run / "zarr.json")[
        "attributes"
    ]["run_manifest"]["payload_digest"]


@pytest.mark.parametrize("other_dirty", [False, True])
def test_name_taken_by_another_writer_between_compute_and_import(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    other_dirty: bool,
) -> None:
    real = driver._import_refined_member_quality  # noqa: SLF001
    other_staging = plain["base"] / "other_staging"
    other_scratch = plain["base"] / "other_scratch"
    other_scratch.mkdir()
    snapshot: dict[str, Any] = {}

    def other_writer_first(**kwargs: Any) -> Any:
        # materialize's import passes its final check; the other writer's
        # plain import (below) passes None and goes straight through.
        if kwargs["in_recording_check"] is not None and not snapshot:
            with pytest.MonkeyPatch.context() as patch:
                if other_dirty:
                    _pin_identity(patch, dirty=True)
                driver.apply_refined_member_quality(
                    analysis_zarr=plain["recording"],
                    refined_run=plain["refined_run"],
                    quality_recipe=CONN_ID,
                    quality_recipe_version=None,
                    output_run=RUN,
                    output_root=other_staging,
                    scratch_root=other_scratch,
                    compute_workers=1,
                    source_compute_block_bytes=SMALL_BLOCK,
                    allow_dirty_producer=other_dirty,
                )
                driver.import_refined_member_quality(
                    analysis_zarr=plain["recording"],
                    refined_run=plain["refined_run"],
                    output_run=RUN,
                    output_root=other_staging,
                )
            snapshot["run"] = _tree(plain["recording"] / FAMILY / RUN)
            snapshot["root"] = (plain["recording"] / "zarr.json").read_bytes()
        return real(**kwargs)

    monkeypatch.setattr(driver, "_import_refined_member_quality", other_writer_first)
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert snapshot
    assert code == 1 and out is None
    failed = _assert_failure(
        err,
        status="failed",
        step="import",
        state="run_name_taken_by_another_writer",
        staging_exists=True,
    )
    assert "already exists" in failed["error"]
    own = _staging_digest(plain["staging"])
    theirs = _staging_digest(other_staging)
    assert own != theirs
    assert any(
        own[:12] in item and theirs[:12] in item
        for item in failed["recording_state_evidence"]
    )
    # The recording's run is the other writer's, untouched by this job.
    assert _tree(plain["recording"] / FAMILY / RUN) == snapshot["run"]
    assert (plain["recording"] / "zarr.json").read_bytes() == snapshot["root"]
    attrs = _run_attrs(plain["recording"])
    assert attrs["run_manifest"]["payload_digest"] == theirs
    assert attrs["run_provenance"]["git_dirty"] is other_dirty
    assert attrs["run_provenance"]["params"]["allow_dirty_producer"] is other_dirty
    _valid_in_both_views(plain)


def test_two_simultaneous_jobs_one_name_exactly_one_wins(
    plain: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    real = driver._import_refined_member_quality  # noqa: SLF001
    barrier = threading.Barrier(2, timeout=120)

    def meet_at_the_import(**kwargs: Any) -> Any:
        if kwargs["in_recording_check"] is not None:
            barrier.wait()
        return real(**kwargs)

    monkeypatch.setattr(driver, "_import_refined_member_quality", meet_at_the_import)
    outcomes: dict[str, Any] = {}

    def job(label: str) -> None:
        scratch = plain["base"] / f"scratch_{label}"
        scratch.mkdir()
        try:
            outcomes[label] = driver.materialize_refined_member_quality(
                analysis_zarr=plain["recording"],
                refined_run=plain["refined_run"],
                quality_recipe=CONN_ID,
                quality_recipe_version=None,
                output_run=RUN,
                staging_root=plain["base"] / f"staging_{label}",
                scratch_root=scratch,
                source_compute_block_bytes=SMALL_BLOCK,
                apply=True,
            )
        except BaseException as exc:  # noqa: BLE001 - examined below
            outcomes[label] = exc

    threads = [threading.Thread(target=job, args=(label,)) for label in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=300)
    assert not any(thread.is_alive() for thread in threads)

    winners = [k for k, v in outcomes.items() if isinstance(v, dict)]
    losers = [
        k
        for k, v in outcomes.items()
        if isinstance(v, driver.RefinedMemberQualityMaterializeFailure)
    ]
    assert len(winners) == 1 and len(losers) == 1, outcomes
    assert outcomes[winners[0]]["status"] == "imported"
    loss = outcomes[losers[0]]
    assert loss.failed_step == "import"
    assert loss.recording_state == "run_name_taken_by_another_writer"
    assert loss.run_name_in_recording is True
    assert loss.refused is False
    assert loss.recording_tombstone is None
    assert loss.staging_store_exists is True
    # Exactly one valid run, and it is the winner's staging run.
    assert sorted(p.name for p in (plain["recording"] / FAMILY).iterdir()) == [
        RUN,
        "zarr.json",
    ]
    _valid_in_both_views(plain)
    winner_staging = plain["base"] / f"staging_{winners[0]}"
    assert _run_attrs(plain["recording"])["run_manifest"]["payload_digest"] == (
        _staging_digest(winner_staging)
    )
    standalone = _tree(winner_staging / f"{RUN}.zarr" / FAMILY / RUN)
    imported = _tree(plain["recording"] / FAMILY / RUN)
    assert {k: v for k, v in imported.items() if k != "zarr.json"} == {
        k: v for k, v in standalone.items() if k != "zarr.json"
    }


def _other_job_materializes(
    case: dict[str, Any], *, staging_root: Path, label: str
) -> dict[str, Any]:
    """Another job publishes ``RUN`` through materialize, start to finish."""

    scratch = case["base"] / f"scratch_{label}"
    scratch.mkdir()
    return driver.materialize_refined_member_quality(
        analysis_zarr=case["recording"],
        refined_run=case["refined_run"],
        quality_recipe=CONN_ID,
        quality_recipe_version=None,
        output_run=RUN,
        staging_root=staging_root,
        scratch_root=scratch,
        source_compute_block_bytes=SMALL_BLOCK,
        apply=True,
    )


def test_compute_failure_while_another_job_publishes_reports_no_staging_run(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This job's compute fails before it sealed anything; meanwhile another
    job (its own staging root) published the name.  The run at the name is
    not this job's: it has no sealed staging run to compare."""

    other_staging = plain["base"] / "other_staging"
    real_publish = driver.publish_selector_ineligible_subject_mask_quality_snapshot
    calls: list[int] = []

    def other_job_then_fail(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            other = _other_job_materializes(
                plain, staging_root=other_staging, label="other"
            )
            assert other["status"] == "imported"
            raise OSError("injected compute failure before anything was written")
        return real_publish(*args, **kwargs)

    monkeypatch.setattr(
        driver,
        "publish_selector_ineligible_subject_mask_quality_snapshot",
        other_job_then_fail,
    )
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    failed = _assert_failure(
        err,
        status="failed",
        step="compute",
        state="run_name_taken_by_another_writer",
        staging_exists=False,
    )
    assert "injected compute failure" in failed["error"]
    theirs = _staging_digest(other_staging)
    assert any(
        "this job has no sealed staging run" in item and theirs[:12] in item
        for item in failed["recording_state_evidence"]
    ), failed["recording_state_evidence"]
    assert not (plain["staging"] / f"{RUN}.zarr").exists()
    monkeypatch.undo()
    _pin_identity(monkeypatch)
    _valid_in_both_views(plain)


def test_job_that_loses_a_shared_staging_root_does_not_claim_the_run(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two jobs share one --staging-root.  This job is delayed between plan
    and compute until the other job has computed into
    ``<staging-root>/<run>.zarr`` and published the run; this job's compute
    then fails on the existing destination.  The staging run and the
    recording's run are the other job's, so the report must not say
    ``run_published`` (this job's run is there)."""

    real_apply = driver._apply_planned_quality  # noqa: SLF001
    other: dict[str, Any] = {}

    def delayed_until_the_other_job_published(*args: Any, **kwargs: Any) -> Any:
        if not other:
            other["report"] = {}
            other["report"] = _other_job_materializes(
                plain, staging_root=plain["staging"], label="other"
            )
            other["staging"] = _tree(plain["staging"])
            other["run"] = _tree(plain["recording"] / FAMILY / RUN)
        return real_apply(*args, **kwargs)

    monkeypatch.setattr(
        driver, "_apply_planned_quality", delayed_until_the_other_job_published
    )
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert other["report"]["status"] == "imported"
    assert code == 1 and out is None
    failed = _assert_failure(
        err,
        status="failed",
        step="compute",
        state="run_name_taken_by_another_writer",
        staging_exists=True,
    )
    assert any(
        "this job has no sealed staging run" in item
        for item in failed["recording_state_evidence"]
    ), failed["recording_state_evidence"]
    # Report correction only: the other job's staging store and run are
    # untouched by this job.
    assert _tree(plain["staging"]) == other["staging"]
    assert _tree(plain["recording"] / FAMILY / RUN) == other["run"]
    monkeypatch.undo()
    _pin_identity(monkeypatch)
    _valid_in_both_views(plain)


def test_same_bytes_published_by_another_writer_is_not_this_jobs_run(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equal manifest payload digest, different publication owner.

    After this job's import published (and stamped its owner), an outside
    actor removes the run and another writer imports this job's own staging
    store under the same name: the bytes, and so the digest, are this job's,
    but the publication is not.  Only the owner comparison tells them apart.
    """

    from fisheye.shared.zarr_helpers import (
        consolidate_metadata_capture_expected_warnings,
    )

    real_publish = driver.atomic_publish_run_group
    real_check = driver._transport_only_copy_check  # noqa: SLF001
    returned: list[bool] = []
    owners: dict[str, Any] = {}

    def publish(*args: Any, **kwargs: Any) -> Any:
        result = real_publish(*args, **kwargs)
        returned.append(True)
        return result

    def replace_then_fail(*args: Any, **kwargs: Any) -> Any:
        if returned and not owners:
            returned.clear()
            target = plain["recording"] / FAMILY / RUN
            owners["ours"] = _run_attrs(plain["recording"])[
                publisher.ATOMIC_PUBLICATION_OWNER_ATTR
            ]
            shutil.rmtree(target)
            consolidate_metadata_capture_expected_warnings(plain["recording"])
            imported = driver.import_refined_member_quality(
                analysis_zarr=plain["recording"],
                refined_run=plain["refined_run"],
                output_run=RUN,
                output_root=plain["staging"],
            )
            owners["theirs"] = imported["publication_owner"]["value"]
            raise RuntimeError("injected failure after the publisher returned")
        return real_check(*args, **kwargs)

    monkeypatch.setattr(driver, "atomic_publish_run_group", publish)
    monkeypatch.setattr(driver, "_transport_only_copy_check", replace_then_fail)
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    assert owners["ours"] != owners["theirs"]
    failed = _assert_failure(
        err,
        status="failed",
        step="import",
        state="run_name_taken_by_another_writer",
        staging_exists=True,
    )
    evidence = failed["recording_state_evidence"]
    # Same digest: no digest difference is reported, only the owner.
    assert _run_attrs(plain["recording"])["run_manifest"]["payload_digest"] == (
        _staging_digest(plain["staging"])
    )
    assert not any("manifest payload digest" in item for item in evidence), evidence
    assert any(
        f"publication owner {owners['theirs']!r} at the name" in item
        and repr(owners["ours"]) in item
        for item in evidence
    ), evidence
    monkeypatch.undo()
    _pin_identity(monkeypatch)
    _valid_in_both_views(plain)


# --- outcome-table rows, each driven through the real driver ---------------------


def test_error_while_planning_reports_failed_plan_unchanged(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-refusal error while planning (an I/O error) is 1 / failed."""

    def unreadable(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("injected read error while planning")

    before = _tree(plain["recording"])
    monkeypatch.setattr(driver, "_source_shapes", unreadable)
    for extra in ((), ("--apply",)):
        code, out, err = _run(_materialize_argv(plain, *extra), capsys)
        assert code == 1 and out is None
        failed = _assert_failure(
            err, status="failed", step="plan", state="unchanged", staging_exists=False
        )
        assert failed["error"] == "OSError: injected read error while planning"
    assert _tree(plain["recording"]) == before
    assert not plain["staging"].exists()
    assert (
        "  1 / failed / plan / unchanged / false / false|true / null\n"
        in driver.MATERIALIZE_OUTCOMES
    )


def test_error_while_planning_with_the_name_present_reports_already_present(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("injected read error while planning")

    (plain["recording"] / FAMILY / RUN).mkdir(parents=True)
    before = _tree(plain["recording"])
    monkeypatch.setattr(driver, "_source_shapes", unreadable)
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    failed = _assert_failure(
        err,
        status="failed",
        step="plan",
        state="run_name_already_present",
        staging_exists=False,
    )
    assert failed["error"] == "OSError: injected read error while planning"
    assert _tree(plain["recording"]) == before
    assert not plain["staging"].exists()
    assert (
        "  1 / failed / plan / run_name_already_present / true / false|true / null\n"
        in driver.MATERIALIZE_OUTCOMES
    )


def test_compute_failure_before_the_staging_store_reports_no_staging_store(
    plain: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("injected compute failure before the store was created")

    before = _tree(plain["recording"])
    monkeypatch.setattr(
        driver, "publish_selector_ineligible_subject_mask_quality_snapshot", failing
    )
    code, out, err = _run(_materialize_argv(plain, "--apply"), capsys)
    assert code == 1 and out is None
    failed = _assert_failure(
        err, status="failed", step="compute", state="unchanged", staging_exists=False
    )
    assert "injected compute failure" in failed["error"]
    assert failed["staging_store"] == str((plain["staging"] / f"{RUN}.zarr").resolve())
    assert not (plain["staging"] / f"{RUN}.zarr").exists()
    assert _tree(plain["recording"]) == before
    assert (
        "  1 / failed / compute / unchanged / false / false / null\n"
        in driver.MATERIALIZE_OUTCOMES
    )


def test_command_line_error_exits_2_with_usage_and_no_json(
    plain: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """argparse exits 2, like a refusal, but prints usage text and no JSON."""

    full = _materialize_argv(plain, "--apply")
    index = full.index("--staging-root")
    for argv in (full[:index] + full[index + 2 :], [*full, "--no-such-option"]):
        with pytest.raises(SystemExit) as raised:
            driver.main(argv)
        assert raised.value.code == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err.startswith("usage: ")
        assert "error:" in captured.err
        for line in captured.err.splitlines():
            with pytest.raises(ValueError):
                json.loads(line)
    assert not plain["staging"].exists()
    assert (
        "  2 / no report: argparse usage text on stderr, no JSON\n"
        in driver.MATERIALIZE_OUTCOMES
    )


def test_outcome_table_is_the_same_in_the_docstring_and_the_help() -> None:
    table = driver.MATERIALIZE_OUTCOMES.split("\n\nNotes:")[0].strip()
    doc = "\n".join(
        line[4:] if line.startswith("    ") else line
        for line in (driver.__doc__ or "").splitlines()
    )
    assert table in doc
    commands = next(
        action
        for action in driver.build_parser()._actions  # noqa: SLF001
        if action.dest == "command"
    )
    description = commands.choices["materialize"].description
    assert driver.MATERIALIZE_OUTCOMES in description
    for state in (
        "unchanged",
        "run_name_already_present",
        "run_name_spent",
        "run_name_taken_by_another_writer",
        "run_published",
        "unknown",
        "import_failed_publication",
        "final_validation_failed",
    ):
        assert state in table, state
