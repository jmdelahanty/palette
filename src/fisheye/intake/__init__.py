"""Transfer-v2 intake: the one path by which new recordings enter Palette.

Five public entry points (docs/design/2026-10-07-intake-single-writer,
"Intake module and the runner contract"), also exposed as
``scripts/py -m fisheye.intake <subcommand>``:

- :func:`discover` - deliveries with intake work left, from live sealed
  markers and durable ``.transfer_intake`` states;
- :func:`import_delivery` - LSF side: organize, import, retire; no registry;
- :func:`register_delivery` - writer host only: one registry publication
  for all of a delivery's Zarrs;
- :func:`probe_import` / :func:`probe_register` - the only definition of
  done, from durable evidence, with replay-stable evidence digests.

One more entry point is read-only and takes nothing in:

- :func:`inspect_external` - what Palette would record about a recording made
  with another Orange version (a video and a frame table, no sealed marker),
  and whether the folder fits the chosen producer profile
  (docs/design/2026-12-24-external-orange-intake, rollout step 1).

And one takes in a recording of that kind, started by a person for one folder:

- :func:`import_external` - each camera's video and frame table become one
  recording in a store root the caller names, with the intake class
  ``external_unsealed_v1``; nothing is registered (same design, rollout
  step 3);
- :func:`register_external` - writer host only: one registry publication for
  the recordings ``import_external`` wrote, each with that intake class
  (rollout step 4b).

The organizer, the recording import owner, the identity authority and the
shadow-publication gateway stay the owners of what they write; this package
sequences them and owns only the claims and the exit-code contract.

Rollout (deployments)
---------------------
Registration binds a receipt only from a checkout at the receipt's producer
commit, so the LSF import deployment (the poller's ``submit.repo``) and the
ws1 registrar deployment (the cron's ``~/.palette/deployments/ops-<sha>``)
must be the same commit. Move both in ONE step, and only when no
``<state_dir>/<key>.submitted`` lacks a terminal ``.registered``,
``.registration_refused`` or ``.import_failed``: otherwise deliveries
imported by the old commit would be refused (``registrar_commit_mismatch``)
by the new registrar. Recovery for a delivery refused that way: delete its
``<key>.registration_refused`` and re-run ``register_completed_imports`` (or
``python -m fisheye.intake register-delivery <sha> --config ...``) from a
deployment at the receipts' producer commit; the refusal JSON names it
(``receipt_producer_git_sha``).
"""

from fisheye.intake.discovery import discover
from fisheye.intake.importing import import_delivery
from fisheye.intake.outcomes import (
    EXIT_DONE,
    EXIT_FAILED,
    EXIT_HELD,
    EXIT_REFUSED,
    IntakeHeld,
    IntakeRefused,
)
from fisheye.intake.probes import ProbeResult, probe_import, probe_register
from fisheye.intake.registration import RegistryWriter, register_delivery, register_external


def __getattr__(name: str):
    # The external route is loaded on first use, so nothing in it can stop the
    # sealed route's entry points from importing.
    if name in {"ExternalInspection", "inspect_external"}:
        from fisheye.intake import external

        return getattr(external, name)
    if name in {"ExternalImportResult", "import_external"}:
        from fisheye.intake import external_import

        return getattr(external_import, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "EXIT_DONE",
    "EXIT_FAILED",
    "EXIT_HELD",
    "EXIT_REFUSED",
    "ExternalImportResult",
    "ExternalInspection",
    "IntakeHeld",
    "IntakeRefused",
    "ProbeResult",
    "RegistryWriter",
    "discover",
    "import_delivery",
    "import_external",
    "inspect_external",
    "probe_import",
    "probe_register",
    "register_delivery",
    "register_external",
]
