"""``register_delivery``: admit one imported delivery into the registry.

Runs only on the designated registry writer host (ws1). All of the
delivery's Zarrs are synchronized in ONE shadow publication
(``shadow_synchronize_recording_imports``), so the registry receives the
whole delivery or none of it. Idempotent: a delivery whose register probe is
already true is not published again (no new backup, registry bytes
unchanged).

Operator note: the identity authority binds an import receipt only from a
checkout at the receipt's producer commit. A delivery imported by another
commit than this registrar's deployment is refused (65,
``registrar_commit_mismatch``) before any backup is made; the refusal JSON
names ``receipt_producer_git_sha``. Register that stranded delivery from a
deployment at that commit (``~/.palette/deployments/ops-<sha>``), e.g.
``scripts/py -m fisheye.intake register-delivery <snapshot_sha> --config ...``
run inside it. Retrying from the current deployment can never succeed.

A delivery whose parents were imported by *different* commits cannot be
registered by any one deployment (``import_delivery`` now refuses to start
importing the remaining parents from another commit,
``delivery_producer_commit_mismatch``, so this only arises from older code).
The probe reports ``receipt_producer_commits_disagree``. Recovery needs
explicit operator authorization because it moves an immutable publication:
while the delivery is not yet retired, set the minority-commit parent's
analysis Zarr aside (rename it, never delete it), re-run ``import-delivery``
from the deployment at the majority commit so that parent is imported again,
then register from that deployment. A retired (``complete``) mixed delivery
is not resumable by intake at all and must be escalated.

``register_external`` is the same registration for recordings that
``import-external`` wrote (docs/design/2026-12-24-external-orange-intake,
rollout step 4b). It uses the same writer host rule, the same register
claim and the same gateway call, and it gives the registry row the intake
class ``external_unsealed_v1``. It is a separate command, as
``register-delivery`` is separate from ``import-delivery``; importing never
registers.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import socket
from typing import Any, Iterator, Mapping, Sequence

from fisheye.intake.delivery import (
    CANONICAL_REGISTRY,
    DEFAULT_DESTINATION_ROOT,
    REGISTER_LOCK_KIND,
    claim,
    default_destination_root,
    load_durable_state,
    plan_recording_only,
    refuse_synthetic_registration,
    require_workstation_admission,
    same_file,
    validate_snapshot_sha,
)
from fisheye.intake.outcomes import IntakeHeld, IntakeRefused, RegistrarCommitMismatch
from fisheye.intake.probes import ProbeResult, probe_import, probe_register

DECIDED_BY = "fisheye.intake.register_delivery"
EXTERNAL_DECIDED_BY = "fisheye.intake.register_external"
EXTERNAL_REGISTRATION_SCHEMA = "palette.intake.external_registration.v1"


def normalize_host(name: str) -> str:
    """Lowercase, without a trailing root dot. The one host-identity rule."""

    return str(name).strip().rstrip(".").lower()


def is_writer_host(configured: str, current: str | None = None) -> bool:
    """Whether ``current`` (default: this host) is the configured writer.

    Hosts compare equal by full name when both are fully qualified, and by
    their first label when either is a short name, so ``delahantyj-ws1`` and
    ``delahantyj-ws1.hhmi.org`` name the same writer. This is the only place
    intake decides host identity.
    """

    expected = normalize_host(configured)
    actual = normalize_host(current if current is not None else socket.gethostname())
    if not expected or not actual:
        return False
    if "." in expected and "." in actual:
        return expected == actual
    return expected.split(".", 1)[0] == actual.split(".", 1)[0]


@dataclass(frozen=True)
class RegistryWriter:
    """Where and as whom the single-writer gateway publishes."""

    registry: Path
    writer_host: str
    writer_lock_path: Path
    shadow_temp_root: Path
    shadow_backup_dir: Path

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> "RegistryWriter":
        missing = [
            key
            for key in ("registry", "writer_host", "writer_lock_path", "shadow_temp_root", "shadow_backup_dir")
            if not config.get(key)
        ]
        if missing:
            raise IntakeRefused(f"registry writer configuration is missing: {', '.join(missing)}")
        return cls(
            registry=Path(str(config["registry"])),
            writer_host=str(config["writer_host"]),
            writer_lock_path=Path(str(config["writer_lock_path"])),
            shadow_temp_root=Path(str(config["shadow_temp_root"])),
            shadow_backup_dir=Path(str(config["shadow_backup_dir"])),
        )

    def require_this_host(self) -> None:
        if not is_writer_host(self.writer_host):
            raise IntakeRefused(
                f"this host {socket.gethostname()!r} is not the registry writer {self.writer_host!r}"
            )


@contextmanager
def _gateway_environment(writer: RegistryWriter) -> Iterator[None]:
    """The gateway reads its single-writer configuration from the environment.

    Its own host check is an exact comparison, so it receives this host's
    exact name once :func:`is_writer_host` has accepted it.
    """

    from fisheye.registry.shadow_publish import (
        REGISTRY_SHADOW_BACKUP_DIR_ENV,
        REGISTRY_SHADOW_TEMP_ROOT_ENV,
        REGISTRY_WRITER_HOST_ENV,
        REGISTRY_WRITER_LOCK_PATH_ENV,
    )

    values = {
        REGISTRY_WRITER_HOST_ENV: socket.gethostname(),
        REGISTRY_WRITER_LOCK_PATH_ENV: str(writer.writer_lock_path),
        REGISTRY_SHADOW_TEMP_ROOT_ENV: str(writer.shadow_temp_root),
        REGISTRY_SHADOW_BACKUP_DIR_ENV: str(writer.shadow_backup_dir),
    }
    previous = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def register_delivery(
    snapshot_sha: str,
    *,
    writer: RegistryWriter,
    destination_root: Path | None = None,
    allow_synthetic: bool = False,
) -> ProbeResult:
    """Register every Zarr of one retired delivery in one publication.

    Refuses (65) off the writer host, for a synthetic ``data_origin`` in the
    stored plan (unless ``allow_synthetic`` and an isolated registry), and
    for a delivery recorded under the retired job-mode admission. Raises
    :class:`IntakeHeld` (75) when another registration of this delivery is
    live. Returns the true register probe.
    """

    from fisheye.registry.shadow_publish import (
        RegistryProducerCommitMismatch,
        RegistrySchemaNewerThanCode,
        shadow_synchronize_recording_imports,
    )
    from fisheye.shared.recording_import_receipt import (
        RecordingImportReceipt,
        recording_import_receipt_path,
    )

    sha = validate_snapshot_sha(snapshot_sha)
    writer.require_this_host()
    destination = Path(destination_root) if destination_root is not None else default_destination_root()
    state = load_durable_state(destination, sha)
    if state is None:
        raise RuntimeError(f"delivery sha256:{sha} has no durable intake state yet")
    plan = state["plan"]
    try:
        recording_only = plan_recording_only(plan)
        require_workstation_admission(state, require_stimulus=not recording_only)
        refuse_synthetic_registration(plan, registry=writer.registry, allow_synthetic=allow_synthetic)
    except (KeyError, TypeError) as exc:
        raise IntakeRefused(f"invalid stored plan: {exc}") from exc

    with claim(plan, kind=REGISTER_LOCK_KIND):
        # One live verification of the delivery per run, taken inside the
        # register claim and reused only inside it. The identity authority
        # still re-verifies each zarr when it synchronizes and again in the
        # post-publication register probe.
        imported = probe_import(sha, destination_root=destination)
        registered = probe_register(
            sha, destination_root=destination, registry=writer.registry, imported=imported
        )
        if registered.verdict:
            return registered
        if not imported.verdict:
            raise RuntimeError(f"delivery is not imported: {imported.reason}")
        imports = [
            (
                Path(zarr_path),
                RecordingImportReceipt.from_path(
                    recording_import_receipt_path(Path(zarr_path), receipt_sha256)
                ),
            )
            for zarr_path, receipt_sha256 in zip(imported.zarr_paths, imported.receipt_sha256s)
        ]
        try:
            with _gateway_environment(writer):
                # The gateway's preflight checks every receipt's producing
                # commit against this checkout before any backup is copied.
                shadow_synchronize_recording_imports(
                    canonical_registry=writer.registry, imports=imports, decided_by=DECIDED_BY
                )
        except RegistryProducerCommitMismatch as exc:
            raise RegistrarCommitMismatch(
                str(exc),
                code="registrar_commit_mismatch",
                details={
                    "receipt_producer_git_sha": exc.receipt_producer_git_sha,
                    "registrar_git_sha": exc.registrar_git_sha,
                    "registrar_git_dirty": exc.registrar_git_dirty,
                    "zarr_path": exc.zarr_path,
                },
            ) from exc
        except RegistrySchemaNewerThanCode as exc:
            # Deterministic: this deployment's code is older than the registry.
            raise IntakeRefused(
                str(exc),
                code="registry_schema_newer_than_code",
                details={
                    "registry_schema_version": exc.registry_schema_version,
                    "code_schema_version": exc.code_schema_version,
                    "blocking_migrations": exc.blocking_migrations,
                },
            ) from exc
        registered = probe_register(
            sha, destination_root=destination, registry=writer.registry, imported=imported
        )
        if not registered.verdict:
            raise RuntimeError(f"published, but the register probe is false: {registered.reason}")
        return registered


def _read_failure(exc: BaseException) -> OSError | None:
    """The file-system error an exception was raised from, if there is one."""

    cause: BaseException | None = exc
    while cause is not None and not isinstance(cause, OSError):
        cause = cause.__cause__
    return cause


def _refuse_external_outside_the_lab_store(recording_dir: Path, registry: Path) -> None:
    """The canonical registry takes recordings of the lab's recording store only.

    ``import-external`` writes into whichever store root the caller names. An
    external recording imported into another store root (a scratch store, a
    rehearsal) is registered only into a registry other than the canonical one.
    """

    if not same_file(Path(registry), CANONICAL_REGISTRY):
        return
    # Resolved paths on both sides: the registry stores the resolved
    # recording path, so a name that reaches a recording kept elsewhere
    # through a symbolic link inside the lab's store is outside it.
    live = Path(os.path.realpath(DEFAULT_DESTINATION_ROOT))
    if live not in Path(os.path.realpath(recording_dir)).parents:
        raise IntakeRefused(
            f"external recording {recording_dir} is not in the lab's recording store "
            f"{live}; the canonical registry {CANONICAL_REGISTRY} registers recordings "
            "of that store only. Name another registry for a recording kept elsewhere.",
            code="external_recording_outside_the_lab_store",
        )


def _require_finished_external_import(target: Path, recording_id: str) -> None:
    """Every file of the store recording by checksum, each under one name."""

    from fisheye.registry.recording_identity_authority import (
        RecordingIdentityAuthorityError,
        verify_external_recording_import,
    )

    try:
        _claim, _receipt, recording_dir, record = verify_external_recording_import(
            target, hash_files=True
        )
        named_twice = sorted(
            item["relative_path"]
            for item in record["files"].values()
            if "relative_path" in item
            and (Path(recording_dir) / item["relative_path"]).lstat().st_nlink != 1
        )
    except (RecordingIdentityAuthorityError, OSError, ValueError) as exc:
        if _read_failure(exc) is not None:
            raise RuntimeError(f"{target} could not be read: {exc}") from exc
        raise IntakeRefused(
            f"{target} does not verify with every file read in full: {exc}",
            code="external_recording_fails_verification",
        ) from exc
    if named_twice:
        raise IntakeRefused(
            f"external recording {recording_id} has store files with another name "
            f"outside the store ({', '.join(named_twice)}): its import did not retire "
            "every source name, or a hard link was made since. Run import-external on "
            "the source folder again to finish it, or remove the other name",
            code="external_store_file_has_another_name",
            details={"files": named_twice},
        )


def register_external(
    zarr_paths: Sequence[Path | str],
    *,
    writer: RegistryWriter,
) -> dict[str, Any]:
    """Register recordings that ``import-external`` wrote, in one publication.

    ``zarr_paths`` are the analysis Zarrs of the recordings (the import's
    result names one per camera as ``zarr_path``); the cameras of one
    delivered folder are registered together, so the registry receives all of
    them or none.

    Each recording is first verified, read-only, by the registry's replay
    verifier (``load_verified_recording_import_receipt``): identity, receipt,
    acquisition authority, the ``external_intake`` record, the files (size,
    read-only mode and modification time; the video is not read again) and
    the clock rebuilt from the stored frame table. Only an import that its
    identity claim and its receipt both mark as external is accepted; a
    sealed import is refused here and belongs to ``register_delivery``.

    The registry row is written by the identity authority, through the
    single-writer gateway, with the intake class ``external_unsealed_v1``.
    Idempotent: when the registry already binds every recording's receipt
    under that class, nothing is published (no backup, registry bytes
    unchanged).

    Refuses (65) off the writer host, for a store that does not verify, for a
    sealed import, for the canonical registry and a recording outside the
    lab's store, and for whatever the identity authority refuses (the same
    frame table under another recording id, another class on an existing
    row). Raises :class:`IntakeHeld` (75) when another registration of one
    of the recordings is live.
    """

    from contextlib import ExitStack

    from fisheye.registry.recording_identity_authority import (
        RecordingIdentityAuthorityError,
        collect_regular_source_recording_identity,
        import_intake_class,
        load_verified_recording_import_receipt,
        load_verified_registry_recording_import,
        recording_directory_for_source_target,
    )
    from fisheye.registry.recording_intake_class import registered_intake_class
    from fisheye.registry.shadow_publish import (
        RegistryProducerCommitMismatch,
        RegistrySchemaNewerThanCode,
        shadow_synchronize_recording_imports,
    )
    from fisheye.shared.intake_class import INTAKE_CLASS_EXTERNAL

    writer.require_this_host()
    targets = [Path(os.path.abspath(Path(path))) for path in zarr_paths]
    if not targets:
        raise IntakeRefused(
            "register-external needs at least one analysis Zarr path",
            code="external_registration_names_no_recording",
        )
    if len(set(targets)) != len(targets):
        raise IntakeRefused(
            "register-external was given one analysis Zarr path twice",
            code="external_registration_names_a_recording_twice",
        )

    def verified(target: Path):
        try:
            receipt = load_verified_recording_import_receipt(target)
            evidence = collect_regular_source_recording_identity(target)
            intake_class = import_intake_class(evidence, receipt)
        except (RecordingIdentityAuthorityError, OSError, ValueError) as exc:
            if _read_failure(exc) is not None:
                raise RuntimeError(f"{target} could not be read: {exc}") from exc
            raise IntakeRefused(
                f"{target} does not verify as an imported recording: {exc}",
                code="external_recording_fails_verification",
            ) from exc
        if intake_class != INTAKE_CLASS_EXTERNAL:
            raise IntakeRefused(
                f"{target} is a sealed import, not an external one; a sealed delivery is "
                "registered with register-delivery",
                code="not_an_external_import",
            )
        return receipt, evidence.identity

    def bound(target: Path, receipt, identity) -> dict[str, Any] | None:
        """The registry's binding of this import, or None when it has none."""

        if not Path(writer.registry).is_file():
            return None
        try:
            found = load_verified_registry_recording_import(
                registry_path=Path(writer.registry), zarr_path=target
            )
        except RecordingIdentityAuthorityError:
            return None
        stored_class = registered_intake_class(Path(writer.registry), identity.recording_id)
        if (
            found.receipt.receipt_sha256 != receipt.receipt_sha256
            or stored_class != INTAKE_CLASS_EXTERNAL
        ):
            return None
        return {
            "zarr_path": str(target),
            "recording_id": identity.recording_id,
            "session_uuid": identity.session_uuid,
            "camera_id": identity.camera_id,
            "receipt_sha256": receipt.receipt_sha256,
            "intake_class": stored_class,
            "dataset_id": found.identity.dataset_id,
            "identity_scope_id": found.identity.identity_scope_id,
            "identity_snapshot_id": found.identity.identity_snapshot_id,
        }

    def document(state: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "schema": EXTERNAL_REGISTRATION_SCHEMA,
            "status": state,
            "registered": True,
            "registry": str(writer.registry),
            "intake_class": INTAKE_CLASS_EXTERNAL,
            "recordings": rows,
        }

    with ExitStack() as claims:
        imports = []
        for target in targets:
            receipt, identity = verified(target)
            recording_dir = recording_directory_for_source_target(target)
            _refuse_external_outside_the_lab_store(recording_dir, writer.registry)
            # The same lock file naming as the import's claim for this
            # recording (a recording id ends in a sha256), with the register
            # kind: an import and a registration do not exclude each other,
            # two registrations of one recording do.
            plan = {
                "destination_root": str(recording_dir.parent),
                "snapshot_id": "sha256:" + identity.recording_id.rsplit("_", 1)[-1],
            }
            try:
                claims.enter_context(claim(plan, kind=REGISTER_LOCK_KIND))
            except IntakeHeld as exc:
                raise IntakeHeld(
                    f"external recording {identity.recording_id} is held by another "
                    "live registration",
                    lock_path=exc.lock_path,
                    holder=exc.holder,
                ) from exc
            imports.append((target, receipt, identity))

        rows = [bound(target, receipt, identity) for target, receipt, identity in imports]
        if all(row is not None for row in rows):
            return document("already_registered", rows)
        # A recording the registry does not hold yet is read in full once
        # before it is registered. The import's own last check can fail after
        # its receipt is published (a file changed since the receipt, an
        # attempt killed before the check, a copy on another filesystem), and
        # the receipt then still stands in the store: size and modification
        # time alone would register that recording. Every store file must
        # also have one name by now: a second one is a source name the import
        # did not retire, or a hard link made since, and the file could be
        # changed through it.
        for (target, _receipt, identity), row in zip(imports, rows):
            if row is None:
                _require_finished_external_import(target, identity.recording_id)
        try:
            with _gateway_environment(writer):
                shadow_synchronize_recording_imports(
                    canonical_registry=writer.registry,
                    imports=[(target, receipt) for target, receipt, _identity in imports],
                    decided_by=EXTERNAL_DECIDED_BY,
                )
        except RegistryProducerCommitMismatch as exc:
            raise RegistrarCommitMismatch(
                str(exc),
                code="registrar_commit_mismatch",
                details={
                    "receipt_producer_git_sha": exc.receipt_producer_git_sha,
                    "registrar_git_sha": exc.registrar_git_sha,
                    "registrar_git_dirty": exc.registrar_git_dirty,
                    "zarr_path": exc.zarr_path,
                },
            ) from exc
        except RegistrySchemaNewerThanCode as exc:
            raise IntakeRefused(
                str(exc),
                code="registry_schema_newer_than_code",
                details={
                    "registry_schema_version": exc.registry_schema_version,
                    "code_schema_version": exc.code_schema_version,
                    "blocking_migrations": exc.blocking_migrations,
                },
            ) from exc
        except RecordingIdentityAuthorityError as exc:
            # The identity authority refused the registration (for example the
            # same frame table under another recording id). Nothing was
            # published: the gateway discards the candidate.
            if _read_failure(exc) is not None:
                raise
            raise IntakeRefused(
                f"the registry refused the registration: {exc}",
                code="external_registration_refused",
            ) from exc
        rows = [bound(target, receipt, identity) for target, receipt, identity in imports]
        if not all(row is not None for row in rows):
            missing = [str(target) for (target, _r, _i), row in zip(imports, rows) if row is None]
            raise RuntimeError(
                "published, but the registry does not bind these recordings under "
                f"{INTAKE_CLASS_EXTERNAL}: {missing}"
            )
        return document("registered", rows)


__all__ = [
    "DECIDED_BY",
    "EXTERNAL_DECIDED_BY",
    "EXTERNAL_REGISTRATION_SCHEMA",
    "RegistryWriter",
    "is_writer_host",
    "normalize_host",
    "register_delivery",
    "register_external",
]
