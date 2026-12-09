"""fisheye.intake.supersede: re-import a retired delivery at another commit.

The delivery is the sealed ``encoded_rolling`` transfer imported through the
real organizer and recording import owner, as in test_fisheye_intake. Only
the producing-code identity is stubbed: the first import runs "at" OLD_SHA,
the supersession and registration "at" NEW_SHA.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fisheye.intake import (
    EXIT_DONE,
    EXIT_REFUSED,
    IntakeRefused,
    import_delivery,
    probe_import,
    register_delivery,
)
from fisheye.intake.outcomes import RegistrarCommitMismatch
from fisheye.intake.supersede import (
    SET_ASIDE_INFIX,
    SUPERSESSION_SCHEMA,
    SUPERSESSIONS_KEY,
    supersede_imports,
)
from fisheye.utils import organize_transfer_recordings as organizer
from tests.unit.fisheye import test_fisheye_intake as intake

OLD_SHA = intake.GIT_SHA
NEW_SHA = "a" * 40
THIRD_SHA = "b" * 40

pytestmark = intake.needs_media_tools


def _at(monkeypatch: pytest.MonkeyPatch, sha: str, *, dirty: bool = False) -> None:
    from fisheye.shared import run_provenance
    from fisheye.utils import import_recording_analysis as importer

    identity = lambda **_: {"git_sha": sha, "git_dirty": dirty}  # noqa: E731
    monkeypatch.setattr(importer, "git_identity", identity)
    monkeypatch.setattr(run_provenance, "git_identity", identity)


def _state(destination: Path, sha: str) -> dict:
    return json.loads(
        (destination / ".transfer_intake" / sha / "organization_state.json").read_text()
    )


def _producers(zarr_path: Path) -> set[str]:
    from fisheye.intake.supersede import _receipt_producers

    return _receipt_producers(zarr_path)


@pytest.fixture
def retired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A complete delivery imported at OLD_SHA, plus an empty isolated registry."""

    _session, sha, destination, imported = intake._import(tmp_path, monkeypatch)
    registry = intake._registry(tmp_path)
    return {"sha": sha, "destination": destination, "registry": registry, "imported": imported,
            "zarrs": [Path(z) for z in imported.zarr_paths], "tmp": tmp_path}


def _supersede(world: dict, run: str, **kwargs):
    return supersede_imports(
        world["sha"], world["tmp"] / "supersede" / run, reason="stranded by a re-pin (test)",
        destination_root=world["destination"], registry=world["registry"], **kwargs,
    )


def _register(world: dict):
    return register_delivery(
        world["sha"], writer=intake._writer(world["tmp"], world["registry"]),
        destination_root=world["destination"], allow_synthetic=True,
    )


def test_a_stranded_delivery_is_superseded_and_then_registers(retired, monkeypatch) -> None:
    world = retired
    old_receipts = _state(world["destination"], world["sha"])["import_receipts"]
    _at(monkeypatch, NEW_SHA)
    with pytest.raises(RegistrarCommitMismatch):
        _register(world)

    # Dry run: the plan, and not one byte written anywhere.
    before = intake._tree(world["destination"])
    plan = _supersede(world, "dry", dry_run=True)
    assert plan["status"] == "dry_run" and plan["resuming"] is False
    record = plan["supersession"]
    assert (record["superseded_producer_git_sha"], record["producer_git_sha"]) == (OLD_SHA, NEW_SHA)
    # The recorded admission contract travels with the supersession.
    contract = _state(world["destination"], world["sha"])["admission_contract"]
    assert record["require_stimulus"] is contract["require_stimulus"] is False
    assert [Path(e["zarr_path"]) for e in record["set_aside"]] == world["zarrs"]
    assert all(f"{SET_ASIDE_INFIX}{OLD_SHA[:12]}-" in e["set_aside_path"] for e in record["set_aside"])
    assert intake._tree(world["destination"]) == before
    assert not (world["tmp"] / "supersede" / "dry").exists()

    status = _supersede(world, "run-1")
    assert status["status"] == "complete" and status["probe_import"]["verdict"] is True
    state = _state(world["destination"], world["sha"])
    [record] = state[SUPERSESSIONS_KEY]
    assert record["schema_id"] == SUPERSESSION_SCHEMA and record["status"] == "complete"
    assert record["superseded_import_receipts"] == old_receipts
    assert record["import_receipts"] == state["import_receipts"] != old_receipts
    assert record["reason"] == "stranded by a re-pin (test)"
    for entry, zarr in zip(record["set_aside"], world["zarrs"]):
        aside = Path(entry["set_aside_path"])
        assert aside.is_dir() and not aside.name.endswith(".zarr")
        assert _producers(aside) == {OLD_SHA}  # the superseded evidence is kept
        assert _producers(zarr) == {NEW_SHA}
    assert state["status"] == "complete" and state["staging_finalized"] is True

    imported = probe_import(world["sha"], destination_root=world["destination"])
    assert imported.verdict and imported.producer_git_sha == NEW_SHA
    registered = _register(world)
    assert registered.verdict and len(registered.bindings) == 2
    assert {b["receipt_sha256"] for b in registered.bindings} == set(state["import_receipts"].values())
    # The retirement journal replays against the new receipts.
    replay = import_delivery(world["sha"], world["tmp"] / "runs" / "replay",
                             destination_root=world["destination"])
    assert replay.verdict and replay.producer_git_sha == NEW_SHA

    # A registered delivery is never superseded again.
    _at(monkeypatch, THIRD_SHA)
    with pytest.raises(IntakeRefused) as refused:
        _supersede(world, "run-2")
    assert refused.value.code == "supersede_delivery_registered"


def test_a_second_supersession_keeps_the_first_record(retired, monkeypatch) -> None:
    world = retired
    _at(monkeypatch, NEW_SHA)
    _supersede(world, "run-1")
    first = _state(world["destination"], world["sha"])[SUPERSESSIONS_KEY][0]
    _at(monkeypatch, THIRD_SHA)
    _supersede(world, "run-2")
    records = _state(world["destination"], world["sha"])[SUPERSESSIONS_KEY]
    assert len(records) == 2 and records[0] == first
    assert records[1]["superseded_producer_git_sha"] == NEW_SHA
    assert records[1]["superseded_import_receipts"] == first["import_receipts"]
    for zarr in world["zarrs"]:
        asides = sorted(zarr.parent.glob(f"{zarr.name}{SET_ASIDE_INFIX}*"))
        assert sorted(frozenset(_producers(a)) for a in asides) == sorted(
            [frozenset({OLD_SHA}), frozenset({NEW_SHA})]
        )
        assert _producers(zarr) == {THIRD_SHA}


def test_a_failed_parent_leaves_the_set_aside_and_a_retry_resumes(retired, monkeypatch) -> None:
    from fisheye.utils import import_recording_analysis as importer

    world = retired
    _at(monkeypatch, NEW_SHA)
    real = importer.process_recording_import
    calls = []

    def second_parent_fails(plan, options, **kwargs):
        calls.append(plan.zarr_path)
        if len(calls) == 2:
            return importer.RecordingImportResult(ok=False, failed_step="ensure_analysis_archive",
                                                  error="node lost")
        return real(plan, options, **kwargs)

    monkeypatch.setattr(importer, "process_recording_import", second_parent_fails)
    with pytest.raises(RuntimeError, match="node lost"):
        _supersede(world, "run-1")
    state = _state(world["destination"], world["sha"])
    [record] = state[SUPERSESSIONS_KEY]
    assert record["status"] == "started" and record["attempts"][0]["error"]
    assert state["import_receipts"] == record["superseded_import_receipts"]  # unchanged until done
    asides = [Path(e["set_aside_path"]) for e in record["set_aside"]]
    assert all(a.is_dir() and _producers(a) == {OLD_SHA} for a in asides)
    assert not probe_import(world["sha"], destination_root=world["destination"]).verdict

    # Another commit may not finish a supersession it did not start.
    _at(monkeypatch, THIRD_SHA)
    with pytest.raises(IntakeRefused) as refused:
        _supersede(world, "run-x")
    assert refused.value.code == "supersede_started_by_another_commit"

    _at(monkeypatch, NEW_SHA)
    monkeypatch.setattr(importer, "process_recording_import", real)
    status = _supersede(world, "run-2")
    assert status["status"] == "complete" and status["resuming"] is True
    [record] = _state(world["destination"], world["sha"])[SUPERSESSIONS_KEY]
    outcomes = sorted(p["outcome"] for p in record["attempts"][-1]["parents"])
    assert outcomes == ["already_imported", "imported"]
    assert [Path(e["set_aside_path"]) for e in record["set_aside"]] == asides
    assert all(a.is_dir() and _producers(a) == {OLD_SHA} for a in asides)  # never deleted
    assert _register(world).verdict


def test_the_same_commit_is_refused_and_nothing_is_written(retired, monkeypatch) -> None:
    world = retired
    before = intake._tree(world["destination"])
    with pytest.raises(IntakeRefused) as refused:
        _supersede(world, "run-1")  # still "at" OLD_SHA
    assert refused.value.code == "supersede_same_commit"
    assert intake._tree(world["destination"]) == before


def test_a_dirty_checkout_is_refused(retired, monkeypatch) -> None:
    _at(monkeypatch, NEW_SHA, dirty=True)
    with pytest.raises(IntakeRefused) as refused:
        _supersede(retired, "run-1")
    assert refused.value.code == "supersede_dirty_checkout"


def test_receipts_from_two_commits_are_refused(retired, monkeypatch) -> None:
    from fisheye.intake import probes

    world = retired
    first = str(world["zarrs"][0])
    monkeypatch.setattr(probes, "receipt_producer_git_sha",
                        lambda zarr, receipt: OLD_SHA if str(zarr) == first else THIRD_SHA)
    _at(monkeypatch, NEW_SHA)
    with pytest.raises(IntakeRefused) as refused:
        _supersede(world, "run-1")
    assert refused.value.code == "receipt_producer_commits_disagree"
    assert all(z.is_dir() for z in world["zarrs"])


def test_an_incomplete_delivery_is_refused(retired, monkeypatch) -> None:
    world = retired
    path = world["destination"] / ".transfer_intake" / world["sha"] / "organization_state.json"
    state = json.loads(path.read_text())
    state["status"] = "retiring"
    path.write_text(json.dumps(state))
    _at(monkeypatch, NEW_SHA)
    with pytest.raises(IntakeRefused) as refused:
        _supersede(world, "run-1")
    assert refused.value.code == "supersede_requires_complete_delivery"


def test_an_already_registered_delivery_is_refused(retired, monkeypatch) -> None:
    world = retired
    assert _register(world).verdict  # registered at OLD_SHA, its producer
    _at(monkeypatch, NEW_SHA)
    with pytest.raises(IntakeRefused) as refused:
        _supersede(world, "run-1")
    assert refused.value.code == "supersede_delivery_registered"
    assert all(_producers(z) == {OLD_SHA} for z in world["zarrs"])


def test_a_missing_recording_directory_is_refused(retired, monkeypatch) -> None:
    world = retired
    directory = world["zarrs"][0].parent.parent
    directory.rename(directory.with_name(directory.name + ".moved"))
    _at(monkeypatch, NEW_SHA)
    with pytest.raises(IntakeRefused) as refused:
        _supersede(world, "run-1")
    assert refused.value.code == "supersede_recording_missing"


def test_a_changed_organized_file_refuses_before_anything_is_set_aside(retired, monkeypatch) -> None:
    world = retired
    state = _state(world["destination"], world["sha"])
    plan = state["plan"]
    item = next(i for i in plan["files"] if i["source"]["path"].endswith(".json"))
    target = item["destinations"][0]
    path = organizer._parent_directory(plan, target["recording_id"]) / target["relative_path"]
    path.chmod(0o644)
    path.write_bytes(path.read_bytes() + b" ")
    _at(monkeypatch, NEW_SHA)
    with pytest.raises(IntakeRefused) as refused:
        _supersede(world, "run-1")
    assert refused.value.code == "intake_invariant_violation"
    assert "organized/source artifact differs" in str(refused.value)
    assert all(_producers(z) == {OLD_SHA} for z in world["zarrs"])
    assert SUPERSESSIONS_KEY not in _state(world["destination"], world["sha"])


def test_cli_dry_run_and_usage(retired, tmp_path) -> None:
    world = retired
    env = intake._stub_environment(tmp_path, NEW_SHA)
    result = intake._cli(
        "supersede-imports", world["sha"], "--run-dir", str(tmp_path / "cli-run"),
        "--reason", "test", "--dry-run", "--destination-root", str(world["destination"]),
        "--registry", str(world["registry"]), env=env,
    )
    assert result.returncode == EXIT_DONE, result.stderr
    document = json.loads(result.stdout)
    assert document["status"] == "dry_run"
    assert document["supersession"]["producer_git_sha"] == NEW_SHA
    assert not (tmp_path / "cli-run").exists()

    missing_reason = intake._cli("supersede-imports", world["sha"], "--run-dir", str(tmp_path / "r"))
    assert missing_reason.returncode == 2

    same = intake._cli(
        "supersede-imports", world["sha"], "--run-dir", str(tmp_path / "same"), "--reason", "t",
        "--destination-root", str(world["destination"]), "--registry", str(world["registry"]),
        env=intake._stub_environment(tmp_path, OLD_SHA),
    )
    assert same.returncode == EXIT_REFUSED, same.stderr
    assert json.loads(same.stdout)["error"] == "supersede_same_commit"
