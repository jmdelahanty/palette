"""``scripts/py -m fisheye.intake <subcommand>``: the runner's only interface.

stdout carries exactly one JSON document; everything else (including output
of the import owners and their children) goes to stderr. Exit codes: 0 done
(probe true), 65 refused, 75 held by another live job, 1 retryable failure;
probes exit 0 for a true verdict and 1 for a false one. A usage error exits
2 (argparse), never 1, so a typo is never retried as transient.
``inspect-external`` is read-only and outside the runner's contract: it exits
0 when the folder fits the chosen producer profile and 65 when it does not,
with its report on stdout in both cases. Its 0 means "fits", not the runner's
"done": a fit admits nothing.
``import-external`` is started by a person for one folder and follows the
contract's exit codes: 0 imported (or already imported), 65 refused, 75 held,
1 failed. It registers nothing.
``register-external`` registers recordings that ``import-external`` wrote, on
the registry writer host, through the same gateway as ``register-delivery``:
0 registered (or already registered), 65 refused, 75 held, 1 failed.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import sys
import traceback
from typing import Any, Callable, Iterator

from fisheye.intake.delivery import (
    CANONICAL_REGISTRY,
    default_destination_root,
    require_live_destination_root,
    validate_snapshot_sha,
)
from fisheye.intake.outcomes import (
    EXIT_DONE,
    EXIT_FAILED,
    EXIT_REFUSED,
    IntakeHeld,
    IntakeRefused,
    exit_code_for,
)

HELD_SCHEMA = "palette.intake.held.v1"
ERROR_SCHEMA = "palette.intake.error.v1"


@contextmanager
def _stdout_reserved_for_json() -> Iterator[Callable[[dict], None]]:
    """Point fd 1 (and sys.stdout) at stderr; yield a writer for the real stdout."""

    sys.stdout.flush()
    saved = os.dup(1)
    previous = sys.stdout
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        def emit(document: dict) -> None:
            os.write(saved, (json.dumps(document, indent=2, sort_keys=True) + "\n").encode())

        yield emit
    finally:
        # Flush anything buffered for the original stdout while fd 1 still
        # points at stderr, so it can never land after the JSON document.
        for stream in {id(s): s for s in (previous, sys.__stdout__, sys.stderr) if s is not None}.values():
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
        os.dup2(saved, 1)
        os.close(saved)
        sys.stdout = previous


def _writer(args: argparse.Namespace):
    from fisheye.intake.registration import RegistryWriter

    config: dict[str, Any] = {}
    if args.config is not None:
        try:
            loaded = json.loads(Path(args.config).read_text())
        except (OSError, ValueError) as exc:
            raise IntakeRefused(f"unreadable config {args.config}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise IntakeRefused("config must be a JSON object")
        config.update(loaded)
    for key in ("registry", "writer_host", "writer_lock_path", "shadow_temp_root", "shadow_backup_dir"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    return RegistryWriter.from_config(config)


def _sha_argument(value: str) -> str:
    try:
        return validate_snapshot_sha(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


class _Terminated(BaseException):
    """SIGTERM (LSF bkill, runner cancel) inside the work: report and retry."""


def _terminate(signum, _frame):
    raise _Terminated(f"terminated by signal {signum}")


# Named here for --help only, so the parser needs nothing from the inspection's
# modules; a test keeps this list equal to the profiles that exist.
_KNOWN_PRODUCER_PROFILES = ("orange_rob_minimal_v1",)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m fisheye.intake", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def destination(sub):
        sub.add_argument(
            "--destination-root", type=Path, default=None,
            help="Organized recordings root (default: $PALETTE_RECORDINGS_ROOT or the /groups store).",
        )

    sub = commands.add_parser("discover", help="List deliveries with intake work left.")
    sub.add_argument("--staging-dir", type=Path, required=True)
    destination(sub)
    sub.add_argument("--registry", type=Path, default=CANONICAL_REGISTRY,
                     help="Registry read (mode=ro) to drop retired deliveries whose receipts are bound "
                          "(default: the canonical registry).")
    sub.add_argument("--json", action="store_true", help="Accepted for symmetry; output is always JSON.")

    sub = commands.add_parser("import-delivery", help="Organize, import and retire one delivery (LSF).")
    sub.add_argument("snapshot_sha", type=_sha_argument)
    sub.add_argument("--run-dir", type=Path, required=True)
    sub.add_argument("--resume-plan", type=Path, default=None)
    sub.add_argument("--session-dir", type=Path, default=None)
    sub.add_argument("--staging-dir", type=Path, default=None)
    sub.add_argument("--parent-workers", type=int, default=None,
                     help="Independent parents indexed and imported at a time (default: the intake owner's).")
    destination(sub)
    sub.add_argument("--json", action="store_true")

    sub = commands.add_parser("register-delivery", help="Register one delivery (writer host only).")
    sub.add_argument("snapshot_sha", type=_sha_argument)
    destination(sub)
    sub.add_argument("--config", type=Path, default=None,
                     help="Poller/registrar JSON config holding the registry writer settings.")
    for key in ("registry", "writer_lock_path", "shadow_temp_root", "shadow_backup_dir"):
        sub.add_argument(f"--{key.replace('_', '-')}", dest=key, type=Path, default=None)
    sub.add_argument("--writer-host", dest="writer_host", default=None)
    sub.add_argument("--allow-synthetic-isolated-registry", action="store_true",
                     help="Admit producer-declared synthetic data into a non-canonical registry.")
    sub.add_argument("--json", action="store_true")

    sub = commands.add_parser(
        "supersede-imports",
        help="Re-import a retired delivery imported by another commit (operator recovery).",
    )
    sub.add_argument("snapshot_sha", type=_sha_argument)
    sub.add_argument("--run-dir", type=Path, required=True)
    sub.add_argument("--reason", required=True, help="Why the imports are superseded (recorded).")
    sub.add_argument("--registry", type=Path, default=CANONICAL_REGISTRY,
                     help="Registry read (mode=ro) to refuse a delivery it already binds.")
    sub.add_argument("--parent-workers", type=int, default=None)
    sub.add_argument("--dry-run", action="store_true", help="Print the supersession plan; write nothing.")
    destination(sub)
    sub.add_argument("--json", action="store_true")

    sub = commands.add_parser(
        "inspect-external",
        help="Print what Palette would record about a recording made with another "
             "Orange version. Reads only; writes nothing in the inspected folder.",
        description="Print what Palette would record about a recording made with another "
                    "Orange version, and whether the folder fits the chosen producer profile. "
                    "Reads only; writes nothing in the inspected folder. A fit is not an "
                    "admission: nothing is imported or registered.",
    )
    sub.add_argument("source_dir", type=Path, help="The folder that holds the camera files.")
    sub.add_argument("--producer-profile", required=True,
                     help="Which Orange version wrote the folder. There is no default. "
                          f"Known: {', '.join(_KNOWN_PRODUCER_PROFILES)}. An unknown name is "
                          "refused.")
    sub.add_argument("--hash-video", action="store_true",
                     help="Also measure each video's checksum (reads every video once).")
    sub.add_argument("--json", action="store_true", help="Accepted for symmetry; output is always JSON.")

    sub = commands.add_parser(
        "import-external",
        help="Import one folder recorded with another Orange version into a named "
             "store root. Registers nothing (see register-external).",
        description="Import one folder recorded with another Orange version: each camera's "
                    "video and frame table become one recording in the named store root. "
                    "The folder must fit the chosen producer profile. Nothing is registered: "
                    "the result says registered=false, and register-external registers "
                    "the recordings afterwards. "
                    "The source files are removed from the folder only after every camera's "
                    "import receipt is verified.",
    )
    sub.add_argument("source_dir", type=Path, help="The folder that holds the camera files.")
    sub.add_argument("--producer-profile", required=True,
                     help="Which Orange version wrote the folder. There is no default. "
                          f"Known: {', '.join(_KNOWN_PRODUCER_PROFILES)}. An unknown name is "
                          "refused.")
    sub.add_argument("--store-root", type=Path, required=True,
                     help="The recording store root to import into. There is no default, and "
                          "it must exist.")
    sub.add_argument("--run-dir", type=Path, required=True,
                     help="A new folder for this attempt's status file; it must not exist.")
    sub.add_argument("--status-path", type=Path, default=None)
    sub.add_argument("--json", action="store_true", help="Accepted for symmetry; output is always JSON.")

    sub = commands.add_parser(
        "register-external",
        help="Register recordings that import-external wrote (writer host only).",
        description="Register recordings that import-external wrote, in one registry "
                    "publication, with the intake class external_unsealed_v1. Each "
                    "recording is verified in its store first; the video is not read "
                    "again. Runs on the registry writer host only. A sealed delivery is "
                    "registered with register-delivery, not with this command.",
    )
    sub.add_argument("zarr_paths", type=Path, nargs="+", metavar="ZARR_PATH",
                     help="The analysis Zarr of each recording (zarr_path in the "
                          "import-external result). Name every camera of one folder to "
                          "register them together.")
    sub.add_argument("--config", type=Path, default=None,
                     help="Poller/registrar JSON config holding the registry writer settings.")
    for key in ("registry", "writer_lock_path", "shadow_temp_root", "shadow_backup_dir"):
        sub.add_argument(f"--{key.replace('_', '-')}", dest=key, type=Path, default=None)
    sub.add_argument("--writer-host", dest="writer_host", default=None)
    sub.add_argument("--json", action="store_true", help="Accepted for symmetry; output is always JSON.")

    for name in ("probe-import", "probe-register"):
        sub = commands.add_parser(name, help="Read-only verdict from durable evidence.")
        sub.add_argument("snapshot_sha", type=_sha_argument)
        destination(sub)
        if name == "probe-register":
            sub.add_argument("--registry", type=Path, default=CANONICAL_REGISTRY)
        sub.add_argument("--json", action="store_true")
    return parser


def _run(args: argparse.Namespace) -> tuple[int, dict]:
    from fisheye.intake import (
        discover,
        import_delivery,
        probe_import,
        probe_register,
        register_delivery,
    )

    if args.command == "inspect-external":
        # No destination: this command reads one folder and writes nothing.
        # Loaded here, not at the top: an error in this read-only command's
        # modules must not stop the sealed route's subcommands.
        from fisheye.intake.external import inspect_external
        from fisheye.shared.external_producer_profiles import UnknownProducerProfile

        try:
            inspection = inspect_external(
                args.source_dir, args.producer_profile, hash_video=args.hash_video
            )
        except UnknownProducerProfile as exc:
            raise IntakeRefused(str(exc), code="unknown_producer_profile") from exc
        return (EXIT_DONE if inspection.fits_profile else EXIT_REFUSED), inspection.to_json()
    if args.command == "import-external":
        # The store root is named on the command line; there is no default.
        # Loaded here for the same reason as the inspection above.
        from fisheye.intake.external_import import import_external

        result = import_external(
            args.source_dir,
            args.producer_profile,
            store_root=args.store_root,
            run_dir=args.run_dir,
            status_path=args.status_path,
        )
        return EXIT_DONE, result.to_json()
    if args.command == "register-external":
        # The recordings are named by path; there is no destination root.
        # Loaded here: the function reaches the external route's names only
        # when this command runs.
        from fisheye.intake.registration import register_external

        return EXIT_DONE, register_external(args.zarr_paths, writer=_writer(args))
    destination = require_live_destination_root(
        args.destination_root or default_destination_root()
    )
    if args.command == "discover":
        found = discover(args.staging_dir, destination, registry=args.registry)
        return EXIT_DONE, found.to_json()
    if args.command == "probe-import":
        result = probe_import(args.snapshot_sha, destination_root=destination)
        return (EXIT_DONE if result.verdict else EXIT_FAILED), result.to_json()
    if args.command == "probe-register":
        result = probe_register(args.snapshot_sha, destination_root=destination, registry=args.registry)
        return (EXIT_DONE if result.verdict else EXIT_FAILED), result.to_json()
    if args.command == "import-delivery":
        execution = {}
        if args.parent_workers is not None:
            execution["parent_workers"] = args.parent_workers
        result = import_delivery(
            args.snapshot_sha,
            args.run_dir,
            args.resume_plan,
            destination_root=destination,
            session_dir=args.session_dir,
            staging_dir=args.staging_dir,
            **execution,
        )
        return EXIT_DONE, result.to_json()
    if args.command == "supersede-imports":
        from fisheye.intake.supersede import supersede_imports

        document = supersede_imports(
            args.snapshot_sha,
            args.run_dir,
            reason=args.reason,
            destination_root=destination,
            registry=args.registry,
            dry_run=args.dry_run,
            parent_workers=args.parent_workers,
        )
        return EXIT_DONE, document
    result = register_delivery(
        args.snapshot_sha,
        writer=_writer(args),
        destination_root=destination,
        allow_synthetic=args.allow_synthetic_isolated_registry,
    )
    return EXIT_DONE, result.to_json()


def _error_document(args: argparse.Namespace, exc: BaseException, code: int) -> dict:
    document = {
        "schema": ERROR_SCHEMA,
        "command": args.command,
        "snapshot_sha": getattr(args, "snapshot_sha", None),
        "exit_code": code,
        "error": str(exc),
        "error_type": type(exc).__name__,
    }
    reason = getattr(exc, "code", None)
    if isinstance(exc, IntakeRefused) and reason:
        document.update(error=reason, message=str(exc))
    document.update(getattr(exc, "details", None) or {})
    return document


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)  # usage errors exit 2 here
    previous_handler = signal.signal(signal.SIGTERM, _terminate)
    try:
        return _main(args)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


def _main(args: argparse.Namespace) -> int:
    with _stdout_reserved_for_json() as emit:
        try:
            code, document = _run(args)
        except IntakeHeld as exc:
            print(f"held: {exc}", file=sys.stderr)
            code, document = exit_code_for(exc), {
                "schema": HELD_SCHEMA,
                "command": args.command,
                "snapshot_sha": getattr(args, "snapshot_sha", None),
                "lock_path": exc.lock_path,
                "holder": exc.holder,
                "error": str(exc),
            }
        except Exception as exc:
            code = exit_code_for(exc)
            label = "refused" if code == EXIT_REFUSED else "failed"
            print(f"{label}: {exc}", file=sys.stderr)
            if code != EXIT_REFUSED:
                traceback.print_exc(file=sys.stderr)
            document = _error_document(args, exc, code)
        except (SystemExit, KeyboardInterrupt, _Terminated) as exc:
            # Interrupted or exited from inside the work: still one JSON
            # document, and a retryable exit code.
            print(f"interrupted: {exc!r}", file=sys.stderr)
            code = EXIT_FAILED
            document = _error_document(args, exc, code)
            document["error"] = f"interrupted: {type(exc).__name__}: {exc}"
        # A SIGTERM now would truncate the one document the runner parses:
        # ignore it while emitting (main restores the previous handler).
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        emit(document)
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
