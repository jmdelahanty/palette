"""``publish_refined_member_quality import``: a standalone run into its recording.

Real Zarr stores under ``tmp_path`` only, through the real driver functions
and CLI.  Two synthetic recordings:

* an analysis Zarr built by the whole-recording bundle publisher and then
  activated, so it carries selectors, a bundle quality member and the root
  ``subject_mask_authority`` envelope;
* a refined member published by the core publisher alone, whose recording
  has no ``subject_mask_quality_runs`` family yet.

The standalone run is made by the driver's own ``apply``.  Patched on the
checked path: only the producing-code identity (as in the driver's own tests)
and, to inject failures, the atomic publisher's ``_copy_tree`` and the
driver's ``validate_direct_consolidated_subtree``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import zarr

from fisheye.cluster.subject_masks import activate_recording_bundle as activation
from fisheye.cluster.subject_masks import publish_refined_member_quality as driver
from fisheye.shared import atomic_run_publisher as publisher
from fisheye.shared.zarr.subject_mask_bundle_publication import (
    resolve_active_subject_mask_bundle_from_root,
    validate_subject_mask_bundle_admission,
)
from fisheye.shared.zarr.subject_mask_quality_eye_pair_connectivity import (
    SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID,
)
from tests.unit.fisheye import test_subject_mask_quality_eye_pair_connectivity as conn
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

CONN_ID = SUBJECT_V1_LR_EYE_PAIR_CONNECTIVITY_QUALITY_PROFILE_ID
CLEAN_COMMIT = "c0ffee" + "0" * 34
RUN = "quality_conn_import"
FAMILY = "subject_mask_quality_runs"
SHADOW_LABELS = ("benchmark_only", "canonical", "registry_registered", "selection_contract")


def _identity(*, dirty: bool) -> Any:
    def identity(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "git_sha": CLEAN_COMMIT,
            "git_short_sha": CLEAN_COMMIT[:7],
            "git_dirty": dirty,
            "code_identity_source": "git",
        }

    return identity


def _pin_identity(monkeypatch: pytest.MonkeyPatch, *, dirty: bool = False) -> None:
    from fisheye.shared import run_provenance

    monkeypatch.setattr(driver, "git_identity", _identity(dirty=dirty))
    monkeypatch.setattr(run_provenance, "git_identity", _identity(dirty=dirty))


@pytest.fixture(autouse=True)
def clean_producer(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin_identity(monkeypatch)


def _produce(
    recording: Path,
    base: Path,
    *,
    refined_run: str,
    output_run: str = RUN,
    block_bytes: int = 4 * 8 * 8,
    allow_dirty_producer: bool = False,
) -> Path:
    scratch = base / "scratch"
    scratch.mkdir(exist_ok=True)
    result = driver.apply_refined_member_quality(
        analysis_zarr=recording,
        refined_run=refined_run,
        quality_recipe=CONN_ID,
        quality_recipe_version=None,
        output_run=output_run,
        output_root=base / "shadow",
        scratch_root=scratch,
        compute_workers=1,
        source_compute_block_bytes=block_bytes,
        allow_dirty_producer=allow_dirty_producer,
    )
    return Path(result["destination"]["store"])


@pytest.fixture(scope="module")
def bundle_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An activated bundle recording plus a standalone run, built once."""

    from fisheye.cluster.subject_masks.publish_recording_bundle import (
        publish_recording_subject_mask_bundle,
    )

    base = tmp_path_factory.mktemp("bundle_template")
    with pytest.MonkeyPatch.context() as patch:
        _pin_identity(patch)
        fixture = conn._recording_publisher_fixture(base)  # noqa: SLF001
        publish_recording_subject_mask_bundle(
            raw_run="raw_member",
            refined_run="refined_member",
            quality_run="quality_default_member",
            cache_run="cache_member",
            bundle_id="bundle_member",
            local_output_root=base / "bundle_outputs",
            quality_scratch_root=base / "bundle_scratch",
            quality_partition_roots=fixture["default"],
            **fixture["common"],
        )
        activated = activation.activate_recording_bundle(
            analysis_zarr=fixture["analysis"], bundle_id="bundle_member", apply=True
        )
        assert activated["status"] == "activated"
        _produce(fixture["analysis"], base, refined_run="refined_member")
    (base / "analysis_path").write_text(
        str(Path(fixture["analysis"]).relative_to(base)), "utf-8"
    )
    return base


@pytest.fixture()
def bundle(bundle_template: Path, tmp_path: Path) -> dict[str, Any]:
    base = tmp_path / "case"
    shutil.copytree(bundle_template, base, symlinks=True)
    recording = base / (base / "analysis_path").read_text("utf-8")
    return {
        "base": base,
        "recording": recording.resolve(),
        "shadow": base / "shadow",
        "store": base / "shadow" / f"{RUN}.zarr",
        "refined_run": "refined_member",
    }


@pytest.fixture()
def plain(tmp_path: Path) -> dict[str, Any]:
    """A recording with a refined member and no quality family."""

    base = tmp_path / "plain"
    recording = rb._publish_refined(base / "recordings").output_path  # noqa: SLF001
    store = _produce(recording, base, refined_run="refined_001", block_bytes=4 * 24 * 24)
    return {
        "base": base,
        "recording": Path(recording).resolve(),
        "shadow": base / "shadow",
        "store": store,
        "refined_run": "refined_001",
    }


def _args(case: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    return {
        "analysis_zarr": case["recording"],
        "refined_run": case["refined_run"],
        "output_run": RUN,
        "output_root": case["shadow"],
        **overrides,
    }


def _digests(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        result[relative + ("/" if path.is_dir() else "")] = (
            "dir" if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
        )
    return result


def _document(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text("utf-8"))


def _cli(case: dict[str, Any], command: str, *extra: str) -> list[str]:
    argv = [
        command,
        "--analysis-zarr",
        str(case["recording"]),
        "--refined-run",
        case["refined_run"],
        "--output-run",
        RUN,
        "--json",
    ]
    return [*argv, *extra]


# --- dry run ----------------------------------------------------------------


def test_dry_run_changes_nothing_and_describes_the_write(bundle: dict[str, Any]) -> None:
    before = _digests(bundle["base"])
    lock_before = sorted(path.name for path in bundle["recording"].parent.iterdir())
    report = driver.plan_refined_member_quality_import(**_args(bundle))
    assert _digests(bundle["base"]) == before
    assert sorted(p.name for p in bundle["recording"].parent.iterdir()) == lock_before

    assert report["command"] == "import" and report["status"] == "planned"
    assert report["mutates_recording"] is False
    assert report["run_path"] == f"{FAMILY}/{RUN}"
    assert report["target_run_path"] == str(bundle["recording"] / FAMILY / RUN)
    assert report["standalone_store"] == str(bundle["store"].resolve())
    assert report["parent_groups_to_create"] == []
    assert report["selectors_touched"] == [] and report["registry_touched"] is False
    assert report["source_bindings"]["run_name"] == "refined_member"
    assert report["producer"]["producing_commit"] == CLEAN_COMMIT
    assert report["producer"]["producing_commit_dirty"] is False
    assert report["file_count"] > 0
    json.dumps(report)


# --- apply --------------------------------------------------------------------


def test_apply_publishes_the_run_group_only_and_validates_in_place(
    bundle: dict[str, Any],
) -> None:
    recording = bundle["recording"]
    store = bundle["store"]
    root_before = _document(recording / "zarr.json")
    files_before = _digests(recording)
    store_before = _digests(store)
    admission_before = validate_subject_mask_bundle_admission(
        analysis_zarr=recording, bundle_id="bundle_member"
    )
    active_before = resolve_active_subject_mask_bundle_from_root(
        zarr.open_group(str(recording), mode="r", use_consolidated=True)
    )
    planned = driver.plan_refined_member_quality_import(**_args(bundle))

    result = driver.import_refined_member_quality(**_args(bundle))

    assert result["status"] == "imported" and result["selector_eligible"] is False
    # Over the composable member the driver seals the composable source.
    assert result["manifest"]["schema_version"] == 3
    assert planned["source_bindings"]["source_identity_kind"] == (
        "composable_logical_arrays_v1"
    )
    assert result["family_created"] is False
    assert result["standalone_content_sha256"] == planned["content_sha256"]
    assert result["manifest"] == planned["manifest"]
    # The standalone store is unchanged.
    assert _digests(store) == store_before

    # Exactly the root zarr.json changed, and the run subtree appeared.
    files_after = _digests(recording)
    run_prefix = f"{FAMILY}/{RUN}/"
    changed = sorted(
        name
        for name in set(files_before) | set(files_after)
        if files_before.get(name) != files_after.get(name)
    )
    assert [name for name in changed if not name.startswith(run_prefix)] == [
        "zarr.json"
    ]
    assert f"{FAMILY}/{RUN}/" in files_after
    # Every pre-existing file (other run groups, the family group, selectors)
    # is byte-identical.
    for name, digest in files_before.items():
        if name != "zarr.json":
            assert files_after[name] == digest, name

    # Root zarr.json: attributes (including the bundle authority envelope)
    # identical; the consolidated map gained exactly the run's declarations.
    root_after = _document(recording / "zarr.json")
    assert root_after["attributes"] == root_before["attributes"]
    assert "subject_mask_authority" in root_after["attributes"]
    assert {k: v for k, v in root_after.items() if k != "consolidated_metadata"} == {
        k: v for k, v in root_before.items() if k != "consolidated_metadata"
    }
    before_map = root_before["consolidated_metadata"]["metadata"]
    after_map = root_after["consolidated_metadata"]["metadata"]
    added = sorted(set(after_map) - set(before_map))
    assert added and all(
        key == f"{FAMILY}/{RUN}" or key.startswith(f"{FAMILY}/{RUN}/") for key in added
    )
    assert {key: after_map[key] for key in before_map} == before_map
    assert {k: v for k, v in root_after["consolidated_metadata"].items() if k != "metadata"} == {
        k: v for k, v in root_before["consolidated_metadata"].items() if k != "metadata"
    }

    # The imported bytes are the standalone bytes, except the publisher's
    # owner stamp on the run group (a redacted transport attribute).
    standalone_run = store / FAMILY / RUN
    imported_run = recording / FAMILY / RUN
    for name, digest in _digests(standalone_run).items():
        if name != "zarr.json":
            assert _digests(imported_run)[name] == digest, name
    imported_attrs = _document(imported_run / "zarr.json")["attributes"]
    standalone_attrs = _document(standalone_run / "zarr.json")["attributes"]
    owner = imported_attrs.pop(publisher.ATOMIC_PUBLICATION_OWNER_ATTR)
    assert owner == result["publication_owner"]["value"]
    assert imported_attrs == standalone_attrs

    # Labels: the run group carries what the bundle's quality member carries;
    # the store-root and family shadow labels did not travel.
    for consolidated in (False, True):
        view = zarr.open_group(str(recording), mode="r", use_consolidated=consolidated)
        run = view[f"{FAMILY}/{RUN}"]
        member = view[f"{FAMILY}/quality_default_member"]
        for name in ("shadow_only", "stage_selector_eligible", "artifact_class"):
            assert run.attrs[name] == member.attrs[name], name
        assert not set(SHADOW_LABELS) & set(view.attrs)
        assert not set(SHADOW_LABELS) & set(view[FAMILY].attrs)
        assert "selector_eligible" not in view.attrs
        assert "selector_eligible" not in view[FAMILY].attrs
        assert not {"latest", "latest_complete", "latest_pending", "authoritative_run"} & {
            name for name, value in view[FAMILY].attrs.items() if value == RUN
        }

    # Validated in place through the consolidated view.
    validated = driver.validate_refined_member_quality(**_args(bundle, output_root=None))
    assert validated["status"] == "valid"
    assert validated["destination"]["in_recording"] is True
    assert validated["destination"]["metadata_view"] == "consolidated"
    assert validated["destination"]["store"] == str(recording)
    assert validated["manifest"] == result["manifest"]
    assert validated["summary"] == result["summary"]
    standalone = driver.validate_refined_member_quality(**_args(bundle))
    assert standalone["summary"] == validated["summary"]

    # Nothing on main admits it: the active bundle and its admission are
    # exactly what they were.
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
    assert active_after["members"]["quality"]["run_id"] == "quality_default_member"


def test_missing_family_is_created_like_the_bundle_publisher(
    plain: dict[str, Any],
) -> None:
    recording = plain["recording"]
    assert not (recording / FAMILY).exists()
    # This recording is itself a core-publisher test store whose root carries
    # its own labels; the import must leave them exactly as they were.
    root_before = _document(recording / "zarr.json")["attributes"]
    planned = driver.plan_refined_member_quality_import(**_args(plain))
    assert planned["parent_groups_to_create"] == [FAMILY]
    result = driver.import_refined_member_quality(**_args(plain))
    assert result["family_created"] is True
    family = _document(recording / FAMILY / "zarr.json")
    assert family["attributes"] == {"palette_completion_epoch": 1}
    standalone_family = _document(plain["store"] / FAMILY / "zarr.json")
    assert standalone_family["attributes"]["benchmark_only"] is True
    assert _document(recording / "zarr.json")["attributes"] == root_before
    assert (
        driver.validate_refined_member_quality(**_args(plain, output_root=None))[
            "status"
        ]
        == "valid"
    )


# --- refusals -----------------------------------------------------------------


@pytest.mark.parametrize("where", ["disk", "direct", "consolidated"])
def test_existing_name_is_refused(bundle: dict[str, Any], where: str) -> None:
    recording = bundle["recording"]
    target = recording / FAMILY / RUN
    if where == "disk":
        target.mkdir()  # a bare directory: no metadata at all
        expected = "directory"
    else:
        root = zarr.open_group(str(recording), mode="a", use_consolidated=False)
        root[FAMILY].create_group(RUN)
        if where == "consolidated":
            from fisheye.shared.zarr_helpers import (
                consolidate_metadata_capture_expected_warnings,
            )

            consolidate_metadata_capture_expected_warnings(recording)
            shutil.rmtree(target)
            expected = "consolidated metadata"
        else:
            expected = "direct metadata"
    before = _digests(recording)
    for call in (
        driver.plan_refined_member_quality_import,
        driver.import_refined_member_quality,
    ):
        with pytest.raises(
            driver.RefinedMemberQualityRefusal, match=f"already exists .*{expected}"
        ):
            call(**_args(bundle))
    assert _digests(recording) == before


def test_invalid_or_tampered_standalone_run_is_refused(bundle: dict[str, Any]) -> None:
    recording = bundle["recording"]
    before = _digests(recording)
    array = zarr.open_group(
        str(bundle["store"] / FAMILY / RUN), mode="a", use_consolidated=False
    )["proposed_observation_usable"]
    values = array[...]
    values[0] = not values[0]
    array[...] = values
    for call in (
        driver.plan_refined_member_quality_import,
        driver.import_refined_member_quality,
    ):
        with pytest.raises(driver.RefinedMemberQualityRefusal, match="does not validate"):
            call(**_args(bundle))
    assert _digests(recording) == before
    assert not (recording / FAMILY / RUN).exists()


def test_run_without_provenance_is_refused(bundle: dict[str, Any]) -> None:
    path = bundle["store"] / FAMILY / RUN / "zarr.json"
    document = _document(path)
    del document["attributes"]["run_provenance"]
    path.write_text(json.dumps(document), "utf-8")
    before = _digests(bundle["recording"])
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="does not validate"):
        driver.import_refined_member_quality(**_args(bundle))
    assert _digests(bundle["recording"]) == before


def test_run_bound_to_another_refined_member_is_refused(
    plain: dict[str, Any], tmp_path: Path
) -> None:
    # Another recording whose refined member has the same name but is not
    # the member the run was computed from.
    other = Path(
        rb._publish_refined(tmp_path / "other", run_id="refined_001").output_path  # noqa: SLF001
    ).resolve()
    before = _digests(other)
    for call in (
        driver.plan_refined_member_quality_import,
        driver.import_refined_member_quality,
    ):
        with pytest.raises(driver.RefinedMemberQualityRefusal, match="does not validate"):
            call(**_args(plain, analysis_zarr=other))
    assert _digests(other) == before
    # Naming a different refined member of its own recording is refused too.
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="missing"):
        driver.import_refined_member_quality(**_args(plain, refined_run="refined_002"))


def test_standalone_store_inside_or_around_the_recording_is_refused(
    plain: dict[str, Any],
) -> None:
    recording = plain["recording"]
    inside = recording / "nested_shadow"
    inside.mkdir()
    shutil.copytree(plain["store"], inside / f"{RUN}.zarr")
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="distinct, non-nested"):
        driver.plan_refined_member_quality_import(**_args(plain, output_root=inside))
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="distinct, non-nested"):
        driver.import_refined_member_quality(
            **_args(plain, output_root=recording.parent, output_run=recording.stem)
        )
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="not a Zarr v3 store"):
        driver.plan_refined_member_quality_import(
            **_args(plain, output_root=plain["base"] / "nowhere")
        )
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="selector word"):
        driver.plan_refined_member_quality_import(**_args(plain, output_run="latest"))


# --- failure, retry, re-import --------------------------------------------------


def test_failed_copy_leaves_the_recording_unchanged_and_retry_succeeds(
    plain: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = plain["recording"]
    before = _digests(recording)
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

    monkeypatch.setattr(publisher, "_copy_tree", corrupting_copy)
    with pytest.raises(RuntimeError, match="content digest differs"):
        driver.import_refined_member_quality(**_args(plain))
    # Nothing visible: identical bytes, no hidden sibling, no new family group.
    assert _digests(recording) == before
    assert not (recording / FAMILY).exists()
    monkeypatch.setattr(publisher, "_copy_tree", original)
    assert driver.import_refined_member_quality(**_args(plain))["status"] == "imported"
    assert (
        driver.validate_refined_member_quality(**_args(plain, output_root=None))[
            "status"
        ]
        == "valid"
    )


def test_failure_after_rename_leaves_a_refused_failed_tombstone(
    bundle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = bundle["recording"]
    root_attrs = _document(recording / "zarr.json")["attributes"]
    family_before = (recording / FAMILY / "zarr.json").read_bytes()

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("injected visibility failure")

    monkeypatch.setattr(driver, "validate_direct_consolidated_subtree", broken)
    with pytest.raises(RuntimeError, match="injected visibility failure"):
        driver.import_refined_member_quality(**_args(bundle))
    monkeypatch.undo()
    _pin_identity(monkeypatch)
    for consolidated in (False, True):
        view = zarr.open_group(str(recording), mode="r", use_consolidated=consolidated)
        run = view[f"{FAMILY}/{RUN}"]
        assert run.attrs["palette_run_completion_status"] == "failed"
        assert run.attrs["stage_selector_eligible"] is False
        assert publisher.ATOMIC_PUBLICATION_TOMBSTONE_ATTR in run.attrs
    assert _document(recording / "zarr.json")["attributes"] == root_attrs
    assert (recording / FAMILY / "zarr.json").read_bytes() == family_before
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="does not validate"):
        driver.validate_refined_member_quality(**_args(bundle, output_root=None))
    with pytest.raises(driver.RefinedMemberQualityRefusal, match="already exists"):
        driver.import_refined_member_quality(**_args(bundle))


def test_reimport_of_the_same_sealed_run_is_refused_and_changes_nothing(
    bundle: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    recording = bundle["recording"]
    # Through the command line: dry run, apply, in-recording validate.
    before = _digests(recording)
    assert driver.main(_cli(bundle, "import", "--output-root", str(bundle["shadow"]))) == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["status"] == "planned"
    assert _digests(recording) == before
    assert (
        driver.main(_cli(bundle, "import", "--output-root", str(bundle["shadow"]), "--apply"))
        == 0
    )
    imported = json.loads(capsys.readouterr().out)
    assert imported["status"] == "imported"
    assert driver.main(_cli(bundle, "validate")) == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated["status"] == "valid"
    assert validated["destination"]["in_recording"] is True
    after_first = _digests(recording)

    for extra in ((), ("--apply",)):
        assert (
            driver.main(
                _cli(bundle, "import", "--output-root", str(bundle["shadow"]), *extra)
            )
            == 2
        )
        refused = json.loads(capsys.readouterr().err)
        assert refused["status"] == "refused"
        assert "already exists" in refused["error"]
    assert _digests(recording) == after_first


def test_cli_options(bundle: dict[str, Any]) -> None:
    parser = driver.build_parser()
    parsed = parser.parse_args(_cli(bundle, "import", "--output-root", "/x"))
    assert parsed.apply is False and parsed.copy_backend == "python"
    assert parsed.quality_recipe is None
    with pytest.raises(SystemExit):  # the standalone store is required
        parser.parse_args(_cli(bundle, "import"))
    with pytest.raises(SystemExit):
        parser.parse_args(
            _cli(bundle, "import", "--output-root", "/x", "--copy-backend", "cp")
        )
    assert parser.parse_args(_cli(bundle, "validate")).output_root is None
    plan = [
        *_cli(bundle, "plan"),
        "--quality-recipe",
        CONN_ID,
        "--scratch-root",
        "/tmp",
    ]
    with pytest.raises(SystemExit):  # plan/apply still require --output-root
        parser.parse_args(plan)


def test_dirty_producer_run_imports_with_its_dirty_flag_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_identity(monkeypatch, dirty=True)
    base = tmp_path / "dirty"
    recording = Path(
        rb._publish_refined(base / "recordings").output_path  # noqa: SLF001
    ).resolve()
    _produce(
        recording,
        base,
        refined_run="refined_001",
        block_bytes=4 * 24 * 24,
        allow_dirty_producer=True,
    )
    case = {
        "recording": recording,
        "refined_run": "refined_001",
        "shadow": base / "shadow",
    }
    result = driver.import_refined_member_quality(**_args(case))
    assert result["producer"]["producing_commit_dirty"] is True
    assert result["producer"]["allow_dirty_producer"] is True


def test_run_sealed_before_the_composable_seal_still_validates_and_imports(
    bundle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compatibility: a whole-array source over the composable member.

    Every driver run made before the composable seal carries this form; it
    is reproduced here by the publisher's default (the option off).
    """

    real_publisher = driver.publish_selector_ineligible_subject_mask_quality_snapshot

    def old_driver_publisher(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("seal_verified_composable_source")
        return real_publisher(*args, **kwargs)

    monkeypatch.setattr(
        driver,
        "publish_selector_ineligible_subject_mask_quality_snapshot",
        old_driver_publisher,
    )
    old_run = "quality_conn_whole_array"
    _produce(bundle["recording"], bundle["base"], refined_run="refined_member", output_run=old_run)
    case_args = _args(bundle, output_run=old_run)

    standalone = driver.validate_refined_member_quality(**case_args)
    assert standalone["status"] == "valid"
    bindings = standalone["source_bindings"]
    assert "source_identity_kind" not in bindings
    member = zarr.open_group(
        str(bundle["recording"] / "refined_subject_masks_runs/refined_member"),
        mode="r",
        use_consolidated=False,
    )
    assert bindings["dense_array_values_sha256"] == hashlib.sha256(
        member["masks_roi"][...].tobytes()
    ).hexdigest()
    assert standalone["manifest"]["schema_version"] == 2

    result = driver.import_refined_member_quality(**case_args)
    assert result["status"] == "imported"
    in_recording = driver.validate_refined_member_quality(
        **dict(case_args, output_root=None)
    )
    assert in_recording["status"] == "valid"
    assert in_recording["source_bindings"] == bindings
