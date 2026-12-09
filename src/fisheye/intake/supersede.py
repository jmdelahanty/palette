"""``supersede_imports``: re-import a retired delivery at this checkout.

A delivery that is ``complete`` (staging retired) but was imported by another
commit than the registrar's deployment can never register: the identity
authority binds a receipt only from its producing checkout
(``registrar_commit_mismatch``), and ``import_delivery`` only replays a
complete delivery's retirement journal (it never re-imports an immutable
publication). This operation is the explicit, recorded recovery:

1. under the delivery's workflow lock, refuse unless the durable state is
   ``complete`` in workstation mode, the checkout is clean, the organized
   copies and the current receipts still verify, every parent's receipts come
   from ONE producer commit other than this checkout, and the registry binds
   none of them;
2. append a supersession record to the organizer's durable state (status
   ``started``) naming the exact set-aside path of every parent's analysis
   Zarr. History is never rewritten: earlier records are kept as they are;
3. set each analysis Zarr aside by ``rename`` to a sibling
   ``<name>_analysis.zarr.superseded-<old commit[:12]>-<UTC>`` (never deleted;
   the name does not end in ``.zarr``, so store scans do not mistake it for a
   live archive);
4. re-import every parent through the recording import owner, exactly as
   ``import_delivery`` does (``importing.import_parents``), reading the
   organized recording directories (the retired staging is not needed), then
   run the delivery's distinct-fish check;
5. verify the new imports with the organizer's retirement gate
   (``_verify_parent_imports``) and the organized copies again, then record
   the new receipts in the supersession record and as the state's current
   ``import_receipts``.

``probe_import`` and the retirement replay compare against the state's
current ``import_receipts``, so afterwards both are true for the new receipts
and ``register_delivery`` from a deployment at this commit registers the
delivery. Nothing else binds the receipts (the state carries no digest).

Failure partway leaves every set-aside Zarr in place and the record
``started``; a retry from the same commit resumes it (a parent already
re-imported here is verified, not re-imported; an incomplete new Zarr is
resumed by the import owner). A started supersession from another commit is
refused. A new Zarr is never deleted to "restore" the old one.

Where it runs: wherever ``import_delivery`` runs (an LSF node for full-size
deliveries; ws1 only for small ones), from a clean deployment at the commit
the registrar will run. It never opens the registry for writing; the
already-registered check reads it ``mode=ro``. After it completes, a delivery
whose state marker is ``<key>.registration_refused`` needs that marker removed
so the registrar retries it (``fisheye.intake`` "Rollout"). Design:
docs/design/2026-12-08-intake-supersede-retired-imports.
"""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import getpass
import os
from pathlib import Path
import socket
import sys
from typing import Any, Mapping

from fisheye.intake.delivery import (
    CANONICAL_REGISTRY,
    IMPORT_LOCK_KIND,
    claim,
    default_destination_root,
    load_durable_state,
    plan_recording_only,
    require_workstation_admission,
    validate_snapshot_sha,
)
from fisheye.intake.outcomes import (
    IntakeRefused,
    IntakeTransient,
    classify_organizer_failure,
)
from fisheye.shared.json_safety import write_json_atomic

SUPERSESSION_SCHEMA = "palette.intake_import_supersession.v1"
STATUS_SCHEMA = "palette.intake_supersede_imports.status.v1"
STATUS_NAME = "supersede_imports.status.json"
SUPERSESSIONS_KEY = "import_receipt_supersessions"
SET_ASIDE_INFIX = ".superseded-"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def set_aside_path(zarr_path: Path, old_producer_git_sha: str, started: datetime) -> Path:
    """The sibling a superseded analysis Zarr is renamed to (never ``*.zarr``)."""

    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    return zarr_path.with_name(f"{zarr_path.name}{SET_ASIDE_INFIX}{old_producer_git_sha[:12]}-{stamp}")


def _receipt_producers(zarr_path: Path) -> set[str]:
    """Producer commits of every import receipt in ``zarr_path`` (empty when none)."""

    from fisheye.intake.probes import receipt_producer_git_sha
    from fisheye.shared.recording_import_receipt import recording_import_receipt_paths

    if not zarr_path.exists():
        return set()
    return {
        receipt_producer_git_sha(zarr_path, receipt_path.stem)
        for receipt_path in recording_import_receipt_paths(zarr_path)
    }


def _current_checkout() -> str:
    from fisheye.intake.importing import _importer_checkout

    code = _importer_checkout()
    current, dirty = code.get("git_sha"), code.get("git_dirty")
    if current is None or dirty is None:
        raise IntakeTransient("the importer checkout's git identity is unavailable; retry")
    if dirty:
        raise IntakeRefused(
            "supersede-imports requires a clean commit-pinned checkout",
            code="supersede_dirty_checkout",
            details={"importer_git_sha": current},
        )
    return str(current)


def _pending(state: Mapping[str, Any]) -> dict | None:
    records = state.get(SUPERSESSIONS_KEY) or []
    if records and records[-1].get("status") != "complete":
        return records[-1]
    return None


def _require_unregistered(state: Mapping[str, Any], registry: Path) -> None:
    from fisheye.intake.discovery import _recorded_bindings

    receipts = sorted((state.get("import_receipts") or {}).values())
    bound, error = _recorded_bindings(Path(registry), receipts)
    if bound is None:
        raise IntakeTransient(f"cannot confirm the delivery is unregistered: {error}")
    if bound:
        raise IntakeRefused(
            "the registry already binds receipts of this delivery; superseding them would "
            "orphan registered evidence",
            code="supersede_delivery_registered",
            details={"bound_receipt_sha256s": sorted(bound)},
        )


def _new_record(
    plan: Mapping[str, Any],
    state: Mapping[str, Any],
    *,
    current: str,
    reason: str,
    run_dir: Path,
    require_stimulus: bool,
) -> dict:
    from fisheye.utils.organize_transfer_recordings import parent_zarr_paths

    producers: dict[str, list[str]] = {}
    for zarr_path in parent_zarr_paths(plan):
        found = _receipt_producers(zarr_path)
        if not found:
            raise IntakeRefused(
                f"{zarr_path} has no import receipt to supersede",
                code="supersede_receipt_missing",
            )
        for sha in found:
            producers.setdefault(sha, []).append(str(zarr_path))
    if len(producers) != 1:
        raise IntakeRefused(
            f"the delivery's receipts disagree on their producer commit: {sorted(producers)}",
            code="receipt_producer_commits_disagree",
            details={"receipt_producer_git_shas": sorted(producers)},
        )
    [old] = producers
    if old == current:
        raise IntakeRefused(
            f"the delivery was imported by this checkout ({current}); register it from here, "
            "there is nothing to supersede",
            code="supersede_same_commit",
        )
    started = _utc_now()
    return {
        "schema_id": SUPERSESSION_SCHEMA,
        "status": "started",
        "reason": reason,
        "started_utc": started.isoformat(),
        "completed_utc": None,
        "operator": {
            "host": socket.gethostname(),
            "user": getpass.getuser(),
            "pid": os.getpid(),
            "lsf_job_id": os.environ.get("LSB_JOBID"),
        },
        "run_dir": str(run_dir),
        # The delivery's recorded admission contract: a stimulus delivery's
        # re-import runs the stimulus importer and is verified for it.
        "require_stimulus": require_stimulus,
        "superseded_producer_git_sha": old,
        "producer_git_sha": current,
        "superseded_import_receipts": dict(state["import_receipts"]),
        "import_receipts": None,
        "set_aside": [
            {
                "recording_id": parent["identity"]["recording_id"],
                "zarr_path": str(zarr_path),
                "set_aside_path": str(set_aside_path(zarr_path, old, started)),
                "set_aside_utc": None,
            }
            for parent, zarr_path in zip(plan["parents"], parent_zarr_paths(plan))
        ],
        "attempts": [],
    }


def _preflight(
    sha: str, destination: Path, *, registry: Path, reason: str, run_dir: Path
) -> tuple[dict, dict, dict, bool, bool]:
    """``(plan, state, record, resuming, recording_only)``; refuses before any write."""

    from fisheye.utils.organize_transfer_recordings import (
        _verify_materialized_files,
        _verify_parent_imports,
    )

    state = load_durable_state(destination, sha)
    if state is None:
        raise IntakeRefused("no durable intake state for this delivery", code="supersede_no_state")
    plan = state["plan"]
    recording_only = plan_recording_only(plan)
    require_workstation_admission(state, require_stimulus=not recording_only)
    if state.get("status") != "complete":
        raise IntakeRefused(
            f"only a complete (retired) delivery is superseded; this one is {state.get('status')!r}: "
            "finish it with import-delivery",
            code="supersede_requires_complete_delivery",
        )
    current = _current_checkout()
    pending = _pending(state)
    if pending is not None:
        if pending.get("producer_git_sha") != current:
            raise IntakeRefused(
                f"a supersession started by {pending.get('producer_git_sha')} is unfinished; "
                "resume it from a deployment at that commit",
                code="supersede_started_by_another_commit",
            )
        return plan, state, pending, True, recording_only
    for parent in plan["parents"]:
        if not Path(parent["destination_dir"]).is_dir():
            raise IntakeRefused(
                f"organized recording directory is missing: {parent['destination_dir']}",
                code="supersede_recording_missing",
            )
    _require_unregistered(state, registry)
    _verify_materialized_files(plan, state)
    receipts = _verify_parent_imports(plan, registry_path=None, require_stimulus=not recording_only)
    if receipts != state.get("import_receipts"):
        raise IntakeRefused(
            "the delivery's current receipts differ from its retired ones",
            code="supersede_receipts_differ",
        )
    record = _new_record(
        plan, state, current=current, reason=reason, run_dir=run_dir,
        require_stimulus=not recording_only,
    )
    return plan, state, record, False, recording_only


def _save_record(plan: dict, record: dict, *, append: bool) -> None:
    """Write ``record`` into the organizer's state through its own transaction."""

    from fisheye.utils.organize_transfer_recordings import _organization_state

    with _organization_state(plan) as (state, save):
        if state.get("status") != "complete":
            raise IntakeRefused("the delivery is no longer complete", code="supersede_state_changed")
        records = state.setdefault(SUPERSESSIONS_KEY, [])
        if append:
            if records and records[-1].get("status") != "complete":
                raise IntakeRefused("another supersession is unfinished", code="supersede_state_changed")
            records.append(record)
        else:
            if not records or records[-1].get("started_utc") != record["started_utc"]:
                raise IntakeRefused("the supersession record changed", code="supersede_state_changed")
            records[-1] = record
        if state["import_receipts"] != record["superseded_import_receipts"] and record["status"] != "complete":
            raise IntakeRefused("the delivery's receipts changed", code="supersede_state_changed")
        if record["status"] == "complete":
            state["import_receipts"] = dict(record["import_receipts"])
        save()


def _set_aside(plan: dict, record: dict) -> None:
    old = record["superseded_producer_git_sha"]
    current = record["producer_git_sha"]
    for entry in record["set_aside"]:
        zarr_path, aside = Path(entry["zarr_path"]), Path(entry["set_aside_path"])
        if aside.exists() or aside.is_symlink():
            # Already set aside: the live path may hold this checkout's
            # (possibly incomplete) re-import, never the superseded one.
            if _receipt_producers(zarr_path) - {current}:
                raise IntakeRefused(
                    f"{zarr_path} and its set-aside copy both exist and the live one was not "
                    "produced here; an operator must look",
                    code="supersede_set_aside_conflict",
                )
            if entry["set_aside_utc"] is None:
                entry["set_aside_utc"] = _utc_now().isoformat()
                _save_record(plan, record, append=False)
            continue
        if not zarr_path.exists():
            raise IntakeRefused(
                f"{zarr_path} is missing and was never set aside; its evidence is lost",
                code="supersede_zarr_missing",
            )
        if _receipt_producers(zarr_path) != {old}:
            raise IntakeRefused(
                f"{zarr_path} no longer holds only {old}'s receipts",
                code="supersede_receipts_differ",
            )
        os.rename(zarr_path, aside)
        fd = os.open(zarr_path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        entry["set_aside_utc"] = _utc_now().isoformat()
        _save_record(plan, record, append=False)


def _reimport(plan: dict, record: dict, *, recording_only: bool, lock_fd: int, parent_workers: int) -> dict:
    from fisheye.intake.importing import (
        _deterministic,
        _require_distinct_individual_fish,
        _require_one_producer_commit,
        import_parents,
    )
    from fisheye.intake.probes import receipt_producer_git_sha
    from fisheye.utils.organize_transfer_recordings import (
        _verify_parent_imports,
        parent_zarr_paths,
    )

    _require_one_producer_commit(plan)  # a stray foreign receipt refuses before importing
    parents = import_parents(plan, recording_only=recording_only, lease_fd=lock_fd, parent_workers=parent_workers)
    attempt = {"at_utc": _utc_now().isoformat(), "parents": [parent.to_json() for parent in parents]}
    record["attempts"].append(attempt)
    failed = [parent for parent in parents if parent.outcome == "failed"]
    if failed:
        message = "parent import failed: " + "; ".join(
            f"{p.recording_dir}: {p.failed_step}: {p.error}" for p in failed
        )
        attempt["error"] = message
        _save_record(plan, record, append=False)
        if all(_deterministic(parent) for parent in failed):
            raise IntakeRefused(message, code="parent_import_refused")
        raise RuntimeError(message)
    fish = _require_distinct_individual_fish(plan)
    receipts = _verify_parent_imports(plan, registry_path=None, require_stimulus=not recording_only)
    producers = {
        receipt_producer_git_sha(zarr_path, receipts[parent["identity"]["recording_id"]])
        for parent, zarr_path in zip(plan["parents"], parent_zarr_paths(plan))
    }
    if producers != {record["producer_git_sha"]}:
        raise IntakeRefused(
            f"re-imported receipts name producers {sorted(producers)}, not this checkout",
            code="supersede_receipts_differ",
        )
    attempt["fish_resolution"] = fish
    return receipts


def supersede_imports(
    snapshot_sha: str,
    run_dir: Path,
    *,
    reason: str,
    destination_root: Path | None = None,
    registry: Path = CANONICAL_REGISTRY,
    dry_run: bool = False,
    parent_workers: int | None = None,
) -> dict[str, Any]:
    """Re-import one retired delivery at this checkout; see the module docstring.

    Returns the status document (``dry_run``: the plan, nothing written).
    Raises :class:`IntakeRefused` (65), ``IntakeHeld`` (75) or anything else
    (1, retryable).
    """

    from fisheye.intake.importing import DEFAULT_PARENT_WORKERS
    from fisheye.intake.probes import probe_import
    from fisheye.utils.organize_transfer_recordings import _verify_materialized_files

    sha = validate_snapshot_sha(snapshot_sha)
    reason = str(reason or "").strip()
    if not reason:
        raise IntakeRefused("supersede-imports needs an operator --reason", code="supersede_reason_missing")
    workers = int(parent_workers if parent_workers is not None else DEFAULT_PARENT_WORKERS)
    if workers < 1:
        raise IntakeRefused(f"parent_workers must be at least 1, not {workers}")
    destination = Path(destination_root) if destination_root is not None else default_destination_root()
    run_dir = Path(run_dir)
    if dry_run:
        plan, _state, record, resuming, _ = _preflight(
            sha, destination, registry=registry, reason=reason, run_dir=run_dir
        )
        return {"schema_id": STATUS_SCHEMA, "status": "dry_run", "snapshot_sha": sha,
                "resuming": resuming, "supersession": record}

    status: dict[str, Any] = {"schema_id": STATUS_SCHEMA, "status": "failed", "snapshot_sha": sha}
    with ExitStack() as resources:
        load = load_durable_state(destination, sha)
        if load is None:
            raise IntakeRefused("no durable intake state for this delivery", code="supersede_no_state")
        verify_lock, lock_fd = resources.enter_context(claim(load["plan"], kind=IMPORT_LOCK_KIND))
        if run_dir.exists():
            raise IntakeRefused(f"run directory already exists: {run_dir}")
        run_dir.mkdir(parents=True)
        status_path = run_dir / STATUS_NAME
        try:
            try:
                plan, state, record, resuming, recording_only = _preflight(
                    sha, destination, registry=registry, reason=reason, run_dir=run_dir
                )
                status.update(resuming=resuming, supersession=record)
                if not resuming:
                    _save_record(plan, record, append=True)
                _set_aside(plan, record)
                verify_lock()
                receipts = _reimport(
                    plan, record, recording_only=recording_only, lock_fd=lock_fd, parent_workers=workers
                )
                verify_lock()
                current = load_durable_state(destination, sha)
                _verify_materialized_files(plan, current)
                record.update(status="complete", completed_utc=_utc_now().isoformat(), import_receipts=receipts)
                _save_record(plan, record, append=False)
            except Exception as exc:
                classified = classify_organizer_failure(exc)
                if classified is exc:
                    raise
                raise classified from exc
            result = probe_import(sha, destination_root=destination)
            if not result.verdict:
                raise RuntimeError(f"superseded delivery does not probe as imported: {result.reason}")
            status.update(status="complete", supersession=record, probe_import=result.to_json())
            return status
        except BaseException as exc:
            status["error"] = str(exc)
            raise
        finally:
            try:
                write_json_atomic(status_path, status)
            except Exception as status_exc:  # the durable state is the record; this is the run log
                print(f"Status not written: {status_exc}", file=sys.stderr)


__all__ = [
    "SET_ASIDE_INFIX",
    "STATUS_SCHEMA",
    "SUPERSESSION_SCHEMA",
    "SUPERSESSIONS_KEY",
    "set_aside_path",
    "supersede_imports",
]
