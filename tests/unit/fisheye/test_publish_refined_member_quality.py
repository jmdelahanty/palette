"""Standalone quality run for one named published refined subject-mask member.

Real Zarr stores under ``tmp_path`` only.  Two synthetic recordings:

* a refined member published by the core publisher (whole-array identity),
  which is a member of no bundle and therefore not any authority;
* an analysis Zarr built by the whole-recording bundle publisher from the
  shared draft fixture (composable identity, imported members, default
  quality member), first inactive and then activated.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.cluster.subject_masks import activate_recording_bundle as activation
from fisheye.cluster.subject_masks import publish_refined_member_quality as driver
from fisheye.shared.run_provenance import git_identity as REAL_GIT_IDENTITY
from fisheye.shared.zarr.benchmark_runtime import sha256_array
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_quality_eye_pair_connectivity import (
    OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT,
    SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID,
    SubjectV1LrEyePairConnectivityQualityPolicy,
    compute_subject_mask_eye_pair_connectivity_quality_block,
    eye_pair_connectivity_quality_profile_for_policy,
)
from fisheye.shared.zarr.subject_mask_quality_producer import SUBJECT_V1_LR_COMPONENTS
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SUBJECT_MASK_QUALITY_SCHEMA_V1,
)
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskComponentRegistry
from tests.unit.fisheye import test_subject_mask_quality_eye_pair_connectivity as conn
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

CONN_ID = SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID
CLEAN_COMMIT = "c0ffee" + "0" * 34


def _code_identity(*, dirty: bool) -> dict[str, Any]:
    return {
        "git_sha": CLEAN_COMMIT,
        "git_short_sha": CLEAN_COMMIT[:7],
        "git_dirty": dirty,
        "code_identity_source": "git",
    }


@pytest.fixture(autouse=True)
def clean_producer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the producing-code identity: these tests must not depend on the
    state of the checkout that runs them."""

    from fisheye.shared import run_provenance

    def identity(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return _code_identity(dirty=False)

    monkeypatch.setattr(driver, "git_identity", identity)
    monkeypatch.setattr(run_provenance, "git_identity", identity)
DEFAULT_ID = "subject_v1_lr_observation_local"
FLAG = OBSERVATION_FLAG_EYE_PAIR_UNION_SINGLE_COMPONENT
SMALL_BLOCK = 4 * 24 * 24


def _tree_digest(root: Path) -> dict[str, str]:
    """Every file and directory below ``root`` with its content digest."""

    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root))
        if path.is_dir():
            result[relative + "/"] = "dir"
        else:
            result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _options(recording: Path, tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    options: dict[str, Any] = {
        "analysis_zarr": recording,
        "refined_run": "refined_001",
        "quality_recipe": CONN_ID,
        "quality_recipe_version": None,
        "output_run": "quality_conn_member_001",
        "output_root": tmp_path / "shadow",
        "scratch_root": scratch,
        "compute_workers": 2,
        "source_compute_block_bytes": SMALL_BLOCK,
    }
    options.update(overrides)
    return options


def _validate_options(options: dict[str, Any]) -> dict[str, Any]:
    return {
        key: options[key]
        for key in (
            "analysis_zarr",
            "refined_run",
            "output_run",
            "output_root",
            "quality_recipe",
            "quality_recipe_version",
        )
    }


def _quality_arrays(store: Path, run_name: str) -> dict[str, np.ndarray]:
    run = zarr.open_group(
        str(store / "subject_mask_quality_runs" / run_name),
        mode="r",
        use_consolidated=False,
    )
    return {
        path: np.asarray(run[path][...])
        for path in SUBJECT_MASK_QUALITY_SCHEMA_V1.binding_paths
    }


def _expected_summary(masks: np.ndarray) -> dict[str, Any]:
    """Counts from the pure kernel, independent of the publisher and driver."""

    payload = compute_subject_mask_eye_pair_connectivity_quality_block(
        masks,
        available_channels=np.ones((4,), dtype=bool),
        components=SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS),
    )
    arrays = payload.as_arrays()
    component_usable = np.asarray(arrays["proposed_component_usable"], dtype=bool)
    flags = np.asarray(arrays["observation_quality_flags"]).astype(np.uint64)
    profile = eye_pair_connectivity_quality_profile_for_policy(
        SubjectV1LrEyePairConnectivityQualityPolicy()
    )
    return {
        "eye_left": int(np.count_nonzero(~component_usable[:, 1])),
        "eye_right": int(np.count_nonzero(~component_usable[:, 2])),
        "observation_unusable": int(
            np.count_nonzero(~np.asarray(arrays["proposed_observation_usable"]))
        ),
        "flags": {
            int(bit): int(np.count_nonzero(flags & np.uint64(bit)))
            for bit in profile.observation_flag_map
        },
        "names": {int(bit): name for bit, name in profile.observation_flag_map.items()},
    }


@pytest.fixture()
def recording(tmp_path: Path) -> Path:
    """A refined member that belongs to no bundle (so it is not the authority)."""

    publication = rb._publish_refined(tmp_path / "recordings")  # noqa: SLF001
    return publication.output_path


# --- plan -----------------------------------------------------------------


def test_plan_creates_nothing_and_reports_the_member(
    recording: Path, tmp_path: Path
) -> None:
    options = _options(recording, tmp_path)
    before = _tree_digest(tmp_path)
    plan = driver.plan_refined_member_quality(**options)
    report = plan.as_report()
    assert _tree_digest(tmp_path) == before
    assert not (tmp_path / "shadow").exists()

    assert report["refined_run"] == "refined_001"
    assert report["refined_run_path"] == "refined_subject_masks_runs/refined_001"
    assert report["n_rows"] == 4 and report["n_frames"] == 4
    assert report["source_identity_kind"] == "whole_array_sha256"
    assert report["refined_member_is_active_authority"] is False
    assert report["source_arrays"]["masks_roi"] == {
        "shape": [4, 4, 24, 24],
        "dtype": "uint8",
    }
    assert report["decoded_read_bytes"]["masks_roi"] == 4 * 4 * 24 * 24
    assert report["decoded_read_bytes"]["identity_arrays"] == 8 * (3 * 4 + 5) + 4
    profile = eye_pair_connectivity_quality_profile_for_policy(
        SubjectV1LrEyePairConnectivityQualityPolicy()
    )
    assert report["recipe"] == {
        "profile_id": CONN_ID,
        "profile_version": 1,
        "policy_digest": profile.policy_digest,
        "profile_digest": profile.profile_digest,
        "policy": "registered default policy of the recipe",
    }
    assert report["destination"]["store"] == str(
        (tmp_path / "shadow" / "quality_conn_member_001.zarr").resolve()
    )
    assert report["compute"]["source_compute_block_rows"] == 1
    assert report["compute"]["source_compute_block_count"] == 4
    json.dumps(report)


# --- apply / validate on the whole-array member ---------------------------


def test_apply_seals_a_run_that_validate_accepts_and_binds_the_member(
    recording: Path, tmp_path: Path
) -> None:
    options = _options(recording, tmp_path)
    before = _tree_digest(recording)
    result = driver.apply_refined_member_quality(**options)
    assert _tree_digest(recording) == before

    store = tmp_path / "shadow" / "quality_conn_member_001.zarr"
    assert result["status"] == "sealed"
    assert result["destination"]["store"] == str(store.resolve())
    assert result["destination"]["selector_eligible"] is False
    assert result["recipe"]["profile_id"] == CONN_ID
    assert result["manifest"]["schema_version"] == 2

    member = zarr.open_group(
        str(recording / "refined_subject_masks_runs/refined_001"),
        mode="r",
        use_consolidated=False,
    )
    member_manifest = dict(member.attrs["run_manifest"])
    bindings = result["source_bindings"]
    assert bindings["run_name"] == "refined_001"
    assert bindings["run_path"] == "refined_subject_masks_runs/refined_001"
    assert bindings["manifest_digest"] == canonical_json_sha256(member_manifest)
    assert bindings["dense_array_values_sha256"] == sha256_array(
        np.asarray(member["masks_roi"][...])
    )
    assert bindings["source_array_values_sha256"] == {
        path: sha256_array(np.asarray(member[path][...]))
        for path in driver.QUALITY_SOURCE_PATHS
    }

    run_root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert run_root.attrs["selector_eligible"] is False
    run = run_root["subject_mask_quality_runs/quality_conn_member_001"]
    assert run.attrs["stage_selector_eligible"] is False
    assert run.attrs["status"] == "complete"

    validated = driver.validate_refined_member_quality(**_validate_options(options))
    assert validated["status"] == "valid"
    assert validated["summary"] == result["summary"]
    assert validated["manifest"] == result["manifest"]
    assert validated["source_bindings"] == bindings

    # Validation against another member's manifest is refused.
    other = rb._publish_refined(tmp_path / "other", run_id="refined_001")  # noqa: SLF001
    tampered = dict(_validate_options(options), analysis_zarr=other.output_path)
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="does not validate"):
        driver.validate_refined_member_quality(**tampered)
    # A recipe mismatch at validate is refused.
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="was made with"):
        driver.validate_refined_member_quality(
            **dict(_validate_options(options), quality_recipe=DEFAULT_ID)
        )


def test_summary_counts_match_the_kernel_on_a_fused_pair(
    recording: Path, tmp_path: Path
) -> None:
    result = driver.apply_refined_member_quality(**_options(recording, tmp_path))
    masks, _ = rb._surfaces()  # noqa: SLF001
    expected = _expected_summary(masks)
    summary = result["summary"]
    assert summary["n_rows"] == 4
    assert summary["rows_proposed_unusable_by_component"] == {
        "eye_left": expected["eye_left"],
        "eye_right": expected["eye_right"],
    }
    assert summary["rows_observation_unusable"] == expected["observation_unusable"]
    counts = {item["bit"]: item for item in summary["observation_flag_counts"]}
    assert set(counts) == set(expected["flags"])
    for bit, rows in expected["flags"].items():
        assert counts[bit]["rows"] == rows
        assert counts[bit]["name"] == expected["names"][bit]
    assert summary["observation_flag_rows_with_undeclared_bits"] == 0
    # The fused pair (one blob cut by a line, row CUT) is the one unusable row.
    assert counts[FLAG]["rows"] == 1
    assert summary["rows_observation_unusable"] == 1
    arrays = _quality_arrays(
        tmp_path / "shadow" / "quality_conn_member_001.zarr", "quality_conn_member_001"
    )
    assert arrays["observation_quality_flags"][rb.CUT] & FLAG
    assert not arrays["proposed_observation_usable"][rb.CUT]
    assert arrays["proposed_observation_usable"][[rb.CLEAN, rb.SHAVED, 3]].all()


def test_two_applies_with_different_run_names_give_identical_verdicts(
    recording: Path, tmp_path: Path
) -> None:
    first = driver.apply_refined_member_quality(**_options(recording, tmp_path))
    second = driver.apply_refined_member_quality(
        **_options(
            recording, tmp_path, output_run="quality_conn_member_002", compute_workers=1
        )
    )
    left = _quality_arrays(
        Path(first["destination"]["store"]), "quality_conn_member_001"
    )
    right = _quality_arrays(
        Path(second["destination"]["store"]), "quality_conn_member_002"
    )
    assert left.keys() == right.keys()
    for path in left:
        np.testing.assert_array_equal(left[path], right[path], err_msg=path)
    assert first["summary"] == second["summary"]
    assert first["source_bindings"] == second["source_bindings"]


def test_default_recipe_is_allowed(recording: Path, tmp_path: Path) -> None:
    result = driver.apply_refined_member_quality(
        **_options(recording, tmp_path, quality_recipe=DEFAULT_ID)
    )
    assert result["recipe"]["profile_id"] == DEFAULT_ID
    assert result["manifest"]["schema_version"] == 2


# --- refusals -------------------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("refined_run", ""),
        ("refined_run", "latest"),
        ("refined_run", "LATEST_COMPLETE"),
        ("refined_run", "authoritative_run"),
        ("refined_run", "active"),
        ("refined_run", " refined_001"),
        ("refined_run", "refined_subject_masks_runs/refined_001"),
        ("output_run", ""),
        ("output_run", "latest"),
        ("output_run", "a b"),
        ("output_run", ".hidden"),
    ],
)
def test_selector_words_and_bad_names_are_refused(
    recording: Path, tmp_path: Path, field: str, value: str
) -> None:
    options = _options(recording, tmp_path, **{field: value})
    before = _tree_digest(tmp_path)
    with pytest.raises(driver.RefinedMemberQualityRefusal):
        driver.plan_refined_member_quality(**options)
    with pytest.raises(driver.RefinedMemberQualityRefusal):
        driver.apply_refined_member_quality(**options)
    assert _tree_digest(tmp_path) == before


def test_missing_incomplete_and_manifestless_members_are_refused(
    recording: Path, tmp_path: Path
) -> None:
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="missing"):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, refined_run="refined_nope")
        )
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="not a Zarr v3 store"):
        driver.plan_refined_member_quality(
            **_options(tmp_path / "absent.zarr", tmp_path)
        )

    def edited_copy(name: str, edit) -> Path:
        copy = tmp_path / "edited" / f"{name}.zarr"
        shutil.copytree(recording, copy)
        metadata = copy / "refined_subject_masks_runs/refined_001/zarr.json"
        document = json.loads(metadata.read_text(encoding="utf-8"))
        edit(document["attributes"])
        metadata.write_text(json.dumps(document), encoding="utf-8")
        return copy

    incomplete = edited_copy(
        "incomplete",
        lambda attrs: attrs.update({"palette_run_completion_status": "running"}),
    )
    manifestless = edited_copy("manifestless", lambda attrs: attrs.pop("run_manifest"))

    def tamper(attrs: dict[str, Any]) -> None:
        attrs["run_manifest"]["payload"]["run_id"] = "someone_else"

    tampered = edited_copy("tampered", tamper)
    for path in (incomplete, manifestless, tampered):
        with pytest.raises(
            driver.RefinedMemberQualityRefusal,
            match="incomplete or lacks a valid run manifest",
        ):
            driver.plan_refined_member_quality(**_options(path, tmp_path))
    assert not (tmp_path / "shadow").exists()


def test_destination_refusals(recording: Path, tmp_path: Path) -> None:
    with pytest.raises(
        driver.RefinedMemberQualityRefusal, match="inside the recording"
    ):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, output_root=recording / "quality_shadow")
        )
    inside_other_store = tmp_path / "some_store.zarr" / "nested"
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="inside a Zarr store"):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, output_root=inside_other_store)
        )
    not_a_directory = tmp_path / "file_root"
    not_a_directory.write_text("x", encoding="utf-8")
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="not a directory"):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, output_root=not_a_directory)
        )
    assert not (recording / "quality_shadow").exists()
    assert not inside_other_store.exists()

    options = _options(recording, tmp_path)
    driver.apply_refined_member_quality(**options)
    for call in (
        driver.plan_refined_member_quality,
        driver.apply_refined_member_quality,
    ):
        with pytest.raises(driver.RefinedMemberQualityRefusal, match="already exists"):
            call(**options)


def test_recipe_refusals(recording: Path, tmp_path: Path) -> None:
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="Unknown"):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, quality_recipe="no_such_recipe")
        )
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="No subject-mask"):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, quality_recipe_version=2)
        )
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="raw-bound"):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, quality_recipe=rb.RAW_ID)
        )
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="raw-bound"):
        driver.apply_refined_member_quality(
            **_options(recording, tmp_path, quality_recipe=rb.RAW_ID)
        )
    assert not (tmp_path / "shadow").exists()
    # An explicit matching version is accepted.
    plan = driver.plan_refined_member_quality(
        **_options(recording, tmp_path, quality_recipe_version=1)
    )
    assert plan.recipe.key == (CONN_ID, 1)


# The node-local roots the scratch guard accepts, besides $TMPDIR (its
# refusal message names them).
_NODE_LOCAL_ROOTS = ("/tmp", "/nvme1", "/scratch", "/lscratch", "/local", "/dev/shm")


def _shared_writable_directory(candidates: tuple[Path, ...] | None = None) -> Path:
    """An existing, writable directory outside every node-local root.

    Chosen from candidates rather than taken to be this checkout, which may
    itself be below /tmp (a worktree under $TMPDIR).
    """

    local = {
        Path(tempfile.gettempdir()).expanduser().resolve(),
        *(Path(root) for root in _NODE_LOCAL_ROOTS),
    }
    if candidates is None:
        candidates = (Path(__file__).resolve().parents[3], Path.home(), Path("/var/tmp"))
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if (
            resolved.is_dir()
            and os.access(resolved, os.W_OK | os.X_OK)
            and not any(resolved == root or root in resolved.parents for root in local)
        ):
            return resolved
    pytest.skip("no writable directory outside the node-local roots on this host")


def test_shared_directory_is_chosen_outside_node_local_roots(tmp_path: Path) -> None:
    # A checkout below /tmp is passed over, not used as the "shared" mount.
    chosen = _shared_writable_directory((tmp_path, Path("/var/tmp"), Path.home()))
    assert chosen != tmp_path.resolve()
    assert tmp_path.resolve() not in (chosen, *chosen.parents)


def test_scratch_refusals(recording: Path, tmp_path: Path) -> None:
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="existing directory"):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, scratch_root=tmp_path / "no_scratch")
        )
    assert not (tmp_path / "no_scratch").exists()
    a_file = tmp_path / "scratch_file"
    a_file.write_text("x", encoding="utf-8")
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="existing directory"):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, scratch_root=a_file)
        )
    # An existing, writable directory on a shared (non node-local) mount.
    shared = _shared_writable_directory()
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="node-local"):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, scratch_root=shared)
        )
    with pytest.raises(
        driver.RefinedMemberQualityRefusal, match="inside the recording"
    ):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, scratch_root=recording)
        )
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="positive"):
        driver.plan_refined_member_quality(
            **_options(recording, tmp_path, compute_workers=0)
        )


def test_failed_apply_leaves_nothing_that_validates(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.shared.zarr import subject_mask_quality_publication as publication

    options = _options(recording, tmp_path)
    before = _tree_digest(recording)
    monkeypatch.setattr(
        publication,
        "validate_subject_mask_quality_publication",
        lambda *args, **kwargs: ("forced gate failure",),
    )
    with pytest.raises(RuntimeError, match="forced gate failure"):
        driver.apply_refined_member_quality(**options)
    monkeypatch.undo()
    assert _tree_digest(recording) == before
    store = tmp_path / "shadow" / "quality_conn_member_001.zarr"
    assert store.exists()  # the failed run is left as evidence, marked failed
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="does not validate"):
        driver.validate_refined_member_quality(**_validate_options(options))
    # Scratch is cleaned up.
    assert list((tmp_path / "scratch").iterdir()) == []


# --- CLI ------------------------------------------------------------------


def _argv(command: str, recording: Path, tmp_path: Path, *extra: str) -> list[str]:
    (tmp_path / "scratch").mkdir(exist_ok=True)
    argv = [
        command,
        "--analysis-zarr",
        str(recording),
        "--refined-run",
        "refined_001",
        "--output-run",
        "quality_cli_001",
        "--output-root",
        str(tmp_path / "shadow"),
        "--json",
    ]
    if command != "validate":
        argv += [
            "--quality-recipe",
            CONN_ID,
            "--scratch-root",
            str(tmp_path / "scratch"),
            "--compute-workers",
            "2",
            "--source-compute-block-bytes",
            str(SMALL_BLOCK),
        ]
    return [*argv, *extra]


def test_cli_parser_and_verbs(
    recording: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = driver.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])
    parsed = parser.parse_args(_argv("plan", recording, tmp_path))
    assert parsed.command == "plan"
    assert parsed.quality_recipe == CONN_ID
    assert parsed.compute_workers == 2
    assert parsed.quality_recipe_version is None
    full = _argv("plan", recording, tmp_path)
    for option in (
        "--quality-recipe",
        "--scratch-root",
        "--refined-run",
        "--output-run",
    ):
        index = full.index(option)
        with pytest.raises(SystemExit):  # every one of these is required
            parser.parse_args(full[:index] + full[index + 2 :])
    validate_args = parser.parse_args(_argv("validate", recording, tmp_path))
    assert validate_args.quality_recipe is None

    assert driver.main(_argv("plan", recording, tmp_path)) == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["command"] == "plan" and planned["status"] == "planned"
    assert not (tmp_path / "shadow").exists()

    assert driver.main(_argv("apply", recording, tmp_path)) == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["status"] == "sealed"

    assert driver.main(_argv("validate", recording, tmp_path)) == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated["status"] == "valid"
    assert validated["summary"] == applied["summary"]

    assert driver.main(_argv("apply", recording, tmp_path)) == 2
    refused = json.loads(capsys.readouterr().err)
    assert refused["status"] == "refused" and "already exists" in refused["error"]

    argv = _argv("plan", recording, tmp_path)
    argv[argv.index("refined_001")] = "latest"
    assert driver.main(argv) == 2
    assert "selector word" in json.loads(capsys.readouterr().err)["error"]


# --- bundle-published recording (composable member, authority or not) -----


def test_bundle_member_works_inactive_and_after_activation(tmp_path: Path) -> None:
    from fisheye.cluster.subject_masks.publish_recording_bundle import (
        publish_recording_subject_mask_bundle,
    )

    fixture = conn._recording_publisher_fixture(tmp_path)  # noqa: SLF001
    analysis = fixture["analysis"]
    publish_recording_subject_mask_bundle(
        raw_run="raw_member",
        refined_run="refined_member",
        quality_run="quality_default_member",
        cache_run="cache_member",
        bundle_id="bundle_member",
        local_output_root=tmp_path / "bundle_outputs",
        quality_scratch_root=tmp_path / "bundle_scratch",
        quality_partition_roots=fixture["default"],
        **fixture["common"],
    )
    options = _options(
        analysis,
        tmp_path,
        refined_run="refined_member",
        output_run="quality_conn_inactive",
        source_compute_block_bytes=4 * 8 * 8,
    )

    # Not the active authority: the bundle is imported but not activated.
    plan = driver.plan_refined_member_quality(**options)
    assert plan.as_report()["source_identity_kind"] == "composable_logical_units"
    assert plan.as_report()["refined_member_is_active_authority"] is False
    before = _tree_digest(analysis)
    inactive = driver.apply_refined_member_quality(**options)
    assert _tree_digest(analysis) == before

    archive = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    member_manifest = dict(
        archive["refined_subject_masks_runs/refined_member"].attrs["run_manifest"]
    )
    default_quality = archive["subject_mask_quality_runs/quality_default_member"].attrs[
        "run_manifest"
    ]
    bindings = inactive["source_bindings"]
    assert bindings["run_name"] == "refined_member"
    assert bindings["manifest_digest"] == canonical_json_sha256(member_manifest)
    assert (
        default_quality["payload"]["source_refined_subject_mask_snapshot"][
            "manifest_digest"
        ]
        == bindings["manifest_digest"]
    )
    member = archive["refined_subject_masks_runs/refined_member"]
    declared = member_manifest["payload"]["logical_content"]["document"]["arrays"]
    assert bindings["source_identity_kind"] == "composable_logical_arrays_v1"
    assert bindings["source_array_logical_identities"] == {
        path: declared[path] for path in driver.QUALITY_SOURCE_PATHS
    }
    masks = np.asarray(member["masks_roi"][...])
    expected = _expected_summary(masks)
    summary = inactive["summary"]
    assert summary["rows_observation_unusable"] == expected["observation_unusable"] == 1
    assert summary["rows_proposed_unusable_by_component"] == {
        "eye_left": expected["eye_left"],
        "eye_right": expected["eye_right"],
    }
    flags = {item["bit"]: item["rows"] for item in summary["observation_flag_counts"]}
    assert flags == expected["flags"] and flags[FLAG] == 1
    assert (
        driver.validate_refined_member_quality(**_validate_options(options))["status"]
        == "valid"
    )

    # The active authority: activation is a separate, explicit step.
    activated = activation.activate_recording_bundle(
        analysis_zarr=analysis, bundle_id="bundle_member", apply=True
    )
    assert activated["status"] == "activated"
    active_options = dict(options, output_run="quality_conn_active")
    assert (
        driver.plan_refined_member_quality(**active_options).as_report()[
            "refined_member_is_active_authority"
        ]
        is True
    )
    before = _tree_digest(analysis)
    active = driver.apply_refined_member_quality(**active_options)
    assert _tree_digest(analysis) == before
    left = _quality_arrays(
        Path(inactive["destination"]["store"]), "quality_conn_inactive"
    )
    right = _quality_arrays(Path(active["destination"]["store"]), "quality_conn_active")
    for path in left:
        np.testing.assert_array_equal(left[path], right[path], err_msg=path)
    assert active["source_bindings"] == bindings


def _bundle_recording(tmp_path: Path, *, worker_quality: bool = True) -> Path:
    """The shared composable bundle recording, inactive."""

    from fisheye.cluster.subject_masks.publish_recording_bundle import (
        publish_recording_subject_mask_bundle,
    )

    fixture = conn._recording_publisher_fixture(tmp_path)  # noqa: SLF001
    common = dict(fixture["common"])
    if not worker_quality:
        common["require_worker_quality"] = False
    publish_recording_subject_mask_bundle(
        raw_run="raw_member",
        refined_run="refined_member",
        quality_run="quality_default_member",
        cache_run="cache_member",
        bundle_id="bundle_member",
        local_output_root=tmp_path / "bundle_outputs",
        quality_scratch_root=tmp_path / "bundle_scratch",
        quality_partition_roots=fixture["default"] if worker_quality else None,
        **common,
    )
    return Path(fixture["analysis"])


def _member_manifest(analysis: Path) -> dict[str, Any]:
    archive = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    return dict(
        archive["refined_subject_masks_runs/refined_member"].attrs["run_manifest"]
    )


def test_driver_run_over_composable_member_seals_the_members_masks_roi_identity(
    tmp_path: Path,
) -> None:
    from fisheye.shared.zarr.subject_mask_final_layout_units import (
        SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM,
    )
    from fisheye.shared.zarr.subject_mask_quality_manifest import (
        quality_source_from_manifest,
    )

    analysis = _bundle_recording(tmp_path)
    options = _options(
        analysis,
        tmp_path,
        refined_run="refined_member",
        output_run="quality_conn_composable",
        source_compute_block_bytes=4 * 8 * 8,
    )
    result = driver.apply_refined_member_quality(**options)
    member_manifest = _member_manifest(analysis)
    declared = member_manifest["payload"]["logical_content"]["document"]["arrays"]
    assert (
        declared["masks_roi"]["digest_algorithm"]
        == SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_ALGORITHM
    )

    run = zarr.open_group(
        str(
            Path(result["destination"]["store"])
            / "subject_mask_quality_runs/quality_conn_composable"
        ),
        mode="r",
        use_consolidated=False,
    )
    manifest = run.attrs["run_manifest"]
    snapshot = manifest["payload"]["source_refined_subject_mask_snapshot"]
    source = quality_source_from_manifest(snapshot)
    # The owner's equality: the same rule on both sides, from metadata alone.
    assert (
        canonical_json_sha256(declared["masks_roi"])
        == snapshot["dense_array_logical_identity_digest"]
        == source.dense_array_logical_identity_digest
    )
    assert snapshot["source_identity_kind"] == "composable_logical_arrays_v1"
    assert snapshot["manifest_digest"] == canonical_json_sha256(member_manifest)
    assert snapshot["source_array_logical_identities"] == {
        path: declared[path] for path in driver.QUALITY_SOURCE_PATHS
    }
    assert "dense_array_values_sha256" not in snapshot
    assert "source_array_values_sha256" not in snapshot
    # The narrow arrays stay bound by their whole-array sha256, and those are
    # the member's actual bytes.
    member = zarr.open_group(
        str(analysis / "refined_subject_masks_runs/refined_member"),
        mode="r",
        use_consolidated=False,
    )
    for path in driver.QUALITY_SOURCE_PATHS:
        if path != "masks_roi":
            assert snapshot["source_array_logical_identities"][path]["sha256"] == (
                sha256_array(np.asarray(member[path][...]))
            ), path
    # Existing composable grammar; the inline receipt is unchanged.
    assert manifest["schema_version"] == 3
    assert manifest["payload"]["logical_content"]["document"]["schema_version"] == 2
    receipt = manifest["payload"]["write_receipt"]
    assert receipt["schema_version"] == 3
    assert receipt["source_mode"] == "inline_dense_quality_compute"
    assert receipt["source_compute_block_count"] > 0
    assert result["source_bindings"] == dict(snapshot)

    validated = driver.validate_refined_member_quality(**_validate_options(options))
    assert validated["status"] == "valid"
    assert validated["source_bindings"] == dict(snapshot)


def test_composable_source_differing_from_the_member_manifest_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run over other pixels that names the member (the old binding hole)."""

    from fisheye.shared.zarr import subject_mask_quality_publication as publication
    from fisheye.shared.zarr.subject_mask_final_layout_units import (
        SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_UNIT_ROWS,
    )

    analysis = _bundle_recording(tmp_path)
    options = _options(
        analysis,
        tmp_path,
        refined_run="refined_member",
        output_run="quality_conn_forged",
        source_compute_block_bytes=4 * 8 * 8,
    )
    plan = driver.plan_refined_member_quality(**options)
    member = zarr.open_group(
        str(plan.recording / plan.refined_run_path), mode="r", use_consolidated=False
    )
    arrays = {path: np.asarray(member[path][...]) for path in driver.QUALITY_SOURCE_PATHS}
    arrays["masks_roi"] = arrays["masks_roi"].copy()
    arrays["masks_roi"][0, 1, 0, 0] ^= np.uint8(1)
    masks = arrays["masks_roi"]
    identities = {
        path: dict(record)
        for path, record in plan.source.source_array_logical_identities.items()
    }
    units = []
    for start in range(0, masks.shape[0], SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_UNIT_ROWS):
        stop = min(start + SUBJECT_MASK_COMPOSABLE_LOGICAL_IDENTITY_UNIT_ROWS, masks.shape[0])
        units.append(
            {
                "start_row": start,
                "stop_row": stop,
                "decoded_bytes": int(masks[start:stop].nbytes),
                "sha256": sha256_array(masks[start:stop]),
            }
        )
    identities["masks_roi"] = {
        **identities["masks_roi"],
        "units": units,
        "units_digest": canonical_json_sha256(units),
    }
    forged = publication.SubjectMaskQualityComposableSourceExpectation(
        run_name=plan.source.run_name,
        manifest_digest=plan.source.manifest_digest,
        component_registry_digest=plan.source.component_registry_digest,
        source_array_logical_identities=identities,
    )
    common = dict(
        n_frames=plan.dimensions.n_frames,
        components=plan.components,
        source=forged,
        source_manifest=plan.source_manifest,
        destination=plan.destination,
        run_id=plan.output_run,
        shadow_root=plan.output_root,
        scratch_root=plan.scratch_root,
        policy=plan.policy,
        source_compute_block_bytes=plan.source_compute_block_bytes,
        created_by=driver.CREATED_BY,
        run_provenance=driver.build_quality_run_provenance(plan),
        seal_verified_composable_source=True,
    )
    with pytest.raises(ValueError, match="do not bind the published refined"):
        publication.publish_selector_ineligible_subject_mask_quality_snapshot(
            arrays, **common
        )
    assert not plan.destination.exists()
    # With the publisher's binding removed, such a run can be sealed; the
    # driver's validate still refuses it from metadata.
    monkeypatch.setattr(
        publication,
        "_composable_expectation_is_manifest_declaration",
        lambda *_args: True,
    )
    publication.publish_selector_ineligible_subject_mask_quality_snapshot(
        arrays, **common
    )
    with pytest.raises(
        driver.RefinedMemberQualityRefusal, match="differ from refined member"
    ):
        driver.validate_refined_member_quality(**_validate_options(options))


def test_bundle_inline_quality_and_cache_keep_the_whole_array_form(
    tmp_path: Path,
) -> None:
    """Preservation: the bundle's inline quality over a composable member.

    Its presentation cache is bound by the quality publication's whole-array
    masks_roi sha256 (cross-binding plus_quality_sha_v1), so the publisher's
    default stays the whole-array source.
    """

    analysis = _bundle_recording(tmp_path, worker_quality=False)
    archive = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    quality = archive["subject_mask_quality_runs/quality_default_member"].attrs[
        "run_manifest"
    ]
    snapshot = quality["payload"]["source_refined_subject_mask_snapshot"]
    assert "source_identity_kind" not in snapshot
    member = archive["refined_subject_masks_runs/refined_member"]
    assert snapshot["dense_array_values_sha256"] == sha256_array(
        np.asarray(member["masks_roi"][...])
    )
    assert quality["schema_version"] == 2
    bundle = archive["subject_mask_bundle_runs/bundle_member"].attrs["run_manifest"]
    assert bundle["payload"]["cross_binding"]["identity_policy"] == (
        "manifest_bound_composable_dense_identity_plus_quality_sha_v1"
    )


# --- Producing-code and environment binding ---------------------------------


def test_apply_seals_and_validate_reports_the_producing_code_binding(
    recording: Path, tmp_path: Path
) -> None:
    options = _options(recording, tmp_path)
    plan = driver.plan_refined_member_quality(**options).as_report()
    assert plan["producer"] == {
        "producing_commit": CLEAN_COMMIT,
        "producing_commit_dirty": False,
        "code_identity_source": "git",
        "allow_dirty_producer": False,
    }
    applied = driver.apply_refined_member_quality(**options)
    for result in (applied, driver.validate_refined_member_quality(
        **_validate_options(options)
    )):
        producer = result["producer"]
        assert producer["producing_commit"] == CLEAN_COMMIT
        assert producer["producing_commit_dirty"] is False
        assert producer["allow_dirty_producer"] is False
        assert producer["environment_identity"]
        assert producer["python_executable"]
    store = Path(applied["destination"]["store"])
    run = zarr.open_group(
        str(store / "subject_mask_quality_runs" / options["output_run"]),
        mode="r",
        use_consolidated=False,
    )
    provenance = run.attrs["run_provenance"]
    assert provenance["schema"] == "palette.run_provenance.v1"
    assert provenance["input_run_ids"] == {"refined_subject_masks_runs": "refined_001"}
    assert provenance["params"]["quality_recipe"]["profile_id"] == CONN_ID
    assert "environment" in provenance["system"]
    # The sealed manifest grammar is unchanged: no new manifest field.
    manifest = run.attrs["run_manifest"]
    assert manifest["schema_version"] == 2
    assert "run_provenance" not in manifest["payload"]


def _rewrite_run_attrs(store: Path, run_name: str, edit) -> None:  # noqa: ANN001
    path = store / "subject_mask_quality_runs" / run_name / "zarr.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    edit(document["attributes"])
    path.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize("reconsolidate", [False, True])
@pytest.mark.parametrize("change", ["remove", "edit"])
def test_removed_or_edited_binding_is_refused(
    recording: Path, tmp_path: Path, change: str, reconsolidate: bool
) -> None:
    options = _options(recording, tmp_path)
    applied = driver.apply_refined_member_quality(**options)
    store = Path(applied["destination"]["store"])

    def edit(attributes: dict[str, Any]) -> None:
        if change == "remove":
            del attributes["run_provenance"]
        else:
            attributes["run_provenance"]["git_sha"] = "f" * 40

    _rewrite_run_attrs(store, options["output_run"], edit)
    if reconsolidate:
        # A consistent rewrite (direct and consolidated metadata agree) is
        # still caught: the sealed manifest's declarations digest binds the
        # attribute.
        from fisheye.shared.zarr_helpers import (
            consolidate_metadata_capture_expected_warnings,
        )

        consolidate_metadata_capture_expected_warnings(store)
    message = (
        "subject-mask quality metadata digest mismatch"
        if reconsolidate
        else "Direct and consolidated metadata differ"
    )
    with pytest.raises(driver.RefinedMemberQualityRefusal, match=message):
        driver.validate_refined_member_quality(**_validate_options(options))


def test_run_without_the_binding_is_refused_by_validate(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A run sealed without run_provenance (as every non-driver publisher
    # does) passes the quality validator but not the driver's validate.
    monkeypatch.setattr(
        driver, "build_quality_run_provenance", lambda plan, **_kwargs: None
    )
    options = _options(recording, tmp_path)
    with pytest.raises(
        driver.RefinedMemberQualityRefusal,
        match="records no valid producing-code provenance",
    ):
        driver.apply_refined_member_quality(**options)
    with pytest.raises(
        driver.RefinedMemberQualityRefusal,
        match="records no valid producing-code provenance",
    ):
        driver.validate_refined_member_quality(**_validate_options(options))


def test_dirty_tree_is_refused_unless_explicitly_allowed(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fisheye.shared import run_provenance

    def dirty(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return _code_identity(dirty=True)

    monkeypatch.setattr(driver, "git_identity", dirty)
    monkeypatch.setattr(run_provenance, "git_identity", dirty)
    options = _options(recording, tmp_path)
    message = (
        "^publish_refined_member_quality refuses to publish a quality run from a "
        f"dirty tree at commit '{CLEAN_COMMIT}'. Re-run the producer from a clean "
        "commit, or pass --allow-dirty-producer"
    )
    for call in (driver.plan_refined_member_quality, driver.apply_refined_member_quality):
        with pytest.raises(driver.RefinedMemberQualityRefusal, match=message):
            call(**options)
    assert not Path(options["output_root"]).joinpath(
        f"{options['output_run']}.zarr"
    ).exists()
    assert driver.main(_argv("apply", recording, tmp_path)) == 2
    applied = driver.apply_refined_member_quality(
        **options, allow_dirty_producer=True
    )
    assert applied["producer"]["producing_commit_dirty"] is True
    assert applied["producer"]["allow_dirty_producer"] is True
    validated = driver.validate_refined_member_quality(**_validate_options(options))
    assert validated["producer"]["producing_commit_dirty"] is True


def test_unknown_producing_commit_is_refused(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        driver, "git_identity", lambda *_a, **_k: {"git_sha": None, "git_dirty": None}
    )
    with pytest.raises(
        driver.RefinedMemberQualityRefusal,
        match="producing commit and its dirty state must be known",
    ):
        driver.plan_refined_member_quality(**_options(recording, tmp_path))


def test_producing_code_identity_uses_the_long_git_bound_in_plan_and_apply(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plan and the apply-time provenance read both ask git with the 60 s bound."""

    from fisheye.shared import run_provenance

    bounds: list[Any] = []

    def identity(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        bounds.append(kwargs.get("git_timeout_seconds"))
        return _code_identity(dirty=False)

    monkeypatch.setattr(driver, "git_identity", identity)
    monkeypatch.setattr(run_provenance, "git_identity", identity)
    assert driver.PRODUCING_CODE_GIT_TIMEOUT_SECONDS == 60.0
    options = _options(recording, tmp_path)
    driver.plan_refined_member_quality(**options)
    assert bounds == [60.0]
    driver.apply_refined_member_quality(**options)
    assert bounds == [60.0, 60.0, 60.0]


def test_timed_out_git_status_is_refused_with_its_reason_before_any_output(
    recording: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from fisheye.shared import run_provenance

    timeouts: list[Any] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        timeouts.append(kwargs.get("timeout"))
        if command[1] == "status":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        stdout = CLEAN_COMMIT[:9] if "--short" in command else CLEAN_COMMIT
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    # The real ``git_identity`` (not the autouse pin), with git simulated.
    monkeypatch.setattr(driver, "git_identity", REAL_GIT_IDENTITY)
    monkeypatch.setattr(run_provenance, "git_identity", REAL_GIT_IDENTITY)
    monkeypatch.setattr(
        run_provenance.system_metadata, "image_identity_for", lambda _cwd: None
    )
    monkeypatch.setattr(run_provenance.subprocess, "run", fake_run)
    options = _options(recording, tmp_path)
    message = (
        r"^The producing commit and its dirty state must be known to publish a "
        rf"quality run \(commit '{CLEAN_COMMIT}', dirty None; "
        r"git_dirty_unavailable_reason: Command .*status.* timed out after 60\.0 "
        r"seconds; each git call is bounded by 60 s\)\.$"
    )
    for call in (driver.plan_refined_member_quality, driver.apply_refined_member_quality):
        timeouts.clear()
        with pytest.raises(driver.RefinedMemberQualityRefusal, match=message):
            call(**options)
        assert timeouts == [60.0, 60.0, 60.0]
    assert not Path(options["output_root"]).exists() or not any(
        Path(options["output_root"]).iterdir()
    )
    assert driver.main(_argv("apply", recording, tmp_path)) == 2
    assert not (tmp_path / "shadow" / "quality_cli_001.zarr").exists()


def test_default_publisher_call_writes_no_provenance_attribute(tmp_path: Path) -> None:
    refined = rb._publish_refined(tmp_path)  # noqa: SLF001
    quality = conn._publish_connectivity_quality(tmp_path, refined)  # noqa: SLF001
    run = zarr.open_group(
        str(quality.output_path / "subject_mask_quality_runs" / quality.run_id),
        mode="r",
        use_consolidated=False,
    )
    assert "run_provenance" not in run.attrs


def test_output_root_in_the_live_session_layout_and_reserved_names_are_refused(
    tmp_path: Path,
) -> None:
    session = tmp_path / "recordings" / "2026_01_01_00_00_00_cam1"
    publication = rb._publish_refined(session / "zarr")  # noqa: SLF001
    recording = publication.output_path
    assert recording.parent.name == "zarr"
    for root in (session, session / "zarr", session / "quality"):
        with pytest.raises(
            driver.RefinedMemberQualityRefusal,
            match="inside the recording's session directory",
        ):
            driver.plan_refined_member_quality(
                **_options(recording, tmp_path, output_root=root)
            )
    for name in ("quality_analysis", "quality_training"):
        with pytest.raises(
            driver.RefinedMemberQualityRefusal, match="purpose suffix"
        ):
            driver.plan_refined_member_quality(
                **_options(recording, tmp_path, output_run=name)
            )
    # A root outside the session (the conventional shadow root is one) plans.
    driver.plan_refined_member_quality(**_options(recording, tmp_path))


def test_apply_help_documents_that_a_failed_apply_needs_a_new_run_name() -> None:
    parser = driver.build_parser()
    commands = next(
        action for action in parser._actions  # noqa: SLF001
        if action.dest == "command"
    )
    assert "cannot be retried under the same --output-run" in (
        commands.choices["apply"].description
    )
    assert "cannot\n    be retried under the same ``--output-run``" in driver.__doc__
