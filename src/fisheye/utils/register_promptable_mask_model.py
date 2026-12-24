#!/usr/bin/env python3
"""Register one promptable mask model (a fine-tuned SAM 3) from a JSON manifest.

``python -m fisheye.utils.register_promptable_mask_model --registry PATH --manifest FILE --dry-run``

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md ("Model identity").
The manifest (schema ``palette.promptable_mask_model_registration.v1``) names
the fine-tuned weights, the base checkpoint, the resolved trainer config, the
``sam3`` commit and local patch, the environment identity, the prompt recipe,
the eye-assignment method, the held-out recordings, the crop sizes and pixel
contracts trained on, the training lineage segment by segment, and one input
per dataset id of the model's (already registered) training set plus the
base weights. ``fisheye.registry.promptable_mask_models`` checks all of it,
re-hashes every named file and computes each present input's digest now.

``--registry`` is required and nothing defaults to the live registry. The
registry is never opened through ``Registry()``, so it is never migrated.

- ``--dry-run`` opens it read-only (SQLite ``mode=ro``) and prints the rows
  that would be inserted. Nothing is written.
- Otherwise ``--backup`` and ``--receipt-dir`` are required. The rows are
  written in one transaction on a shadow copy through
  ``publish_registry_shadow`` (backup, local candidate, publish only if the
  registry did not change meanwhile), and a receipt is left in
  ``--receipt-dir``. Refused inside an LSF job.

Exit codes: 0 done, 65 refused, 2 usage.

Manifest (every key required except ``metrics`` and ``final_metrics``)::

    {
      "schema": "palette.promptable_mask_model_registration.v1",
      "run_id": "subject_masks_promptable_<run>",
      "set_id": "<training set, task type subject_masks_promptable>",
      # Optional. Defines the set so that it is registered WITH the model, in the
      # same transaction and publication, when the registry does not hold it yet.
      # A set already registered must have exactly these dataset ids.
      "training_set": {"name": "<name>", "dataset_ids": ["<dataset id>", "..."]},
      "status": "awaiting_promotion",  # the only status registration creates; see "Promotion" below
      "model": {"path": "/abs/finetuned_state.pt", "sha256": "<64 hex>"},
      "base_weights": {"path": "/abs/sam3.pt", "sha256": "<64 hex>"},
      "trainer_config": {"path": "/abs/resolved_config.yaml", "sha256": "<64 hex>"},
      "metrics": {"path": "/abs/metrics.json", "sha256": "<64 hex>"},
      "final_metrics": {"val_iou": 0.93},       # never subject_mask_model_summary
      "sam3": {"commit": "<40 hex>", "local_patch_sha256": "<64 hex>"},
      "environment": {"identity_path": "/abs/env/IDENTITY.json", "identity_sha256": "<64 hex>",
                      "python": "/abs/env/env/bin/python", "pythonpath": "/abs/env/sam3"},
      "prompt_recipe_id": "sam3_text_prompts_v1",
      "eye_assignment_method": "subject_eye_instances_mask_heading_assignment_v2",
      "held_out_recordings": ["<recording>"],
      "trained_on_crops": [{"roi_height": 384, "roi_width": 384,
                            "pixel_contract": "orange_mono_pynvvc_luma_uint8_v1"}],
      "training_lineage": [
        {"job_id": "<lsf job>", "launcher_sha256": "<64 hex>", "first_epoch": 0,
         "last_epoch": 9, "resumed_from_sha256": null},
        {"job_id": "<lsf job>", "launcher_sha256": "<64 hex>", "first_epoch": 10,
         "last_epoch": 19, "resumed_from_sha256": "<checkpoint 64 hex>"}
      ],
      "inputs": [
        {"role": "base_weights", "input_key": "sam3_base", "presence": "present",
         "current_path": "/abs/sam3.pt"},
        # A store with its training-time digest (palette.training_selection_sha256.v2)
        # and what it covers, from the export receipt.
        {"role": "training_store", "input_key": "<dataset id>", "presence": "present",
         "current_path": "/abs/<rec>_training.zarr",
         "recorded_digest": {"digest_schema_id": "palette.training_selection_sha256.v2",
                             "tree_sha256": "<64 hex>", "file_count": 6, "byte_count": 123456},
         "coverage": {"dataset_id": "<dataset id>",
                      "runs": [{"refined_run": "<refined run>", "rows": [0, 1, 2]}]},
         # The palette.training_export_selection_receipt.v2 file the export wrote;
         # re-hashed, and it must hold this digest and coverage. Evidence only:
         # a receipt named here does not make the model promotable.
         "evidence": {"export_receipt": {"path": "/abs/export_receipt.json", "sha256": "<64 hex>"}}},
        # A store whose export recorded no such digest: said explicitly; never promotable.
        {"role": "training_store", "input_key": "<dataset id>", "presence": "present",
         "current_path": "/abs/<rec>_training.zarr", "training_time_digest": "not_recorded"},
        {"role": "training_store", "input_key": "<dataset id>", "presence": "absent",
         "recorded_path": "/old/path.zarr",
         "recorded_digest": {"digest_schema_id": "palette.tree_sha256.path_size_content.v1",
                             "tree_sha256": "<64 hex>", "file_count": 10, "byte_count": 1000}},
        {"role": "training_data_export", "input_key": "<name>", "presence": "present",
         "current_path": "/abs/coco_export", "evidence": {"exporter_commit": "<sha>"}}
      ]
    }

The trained inputs are ``training_store`` inputs (one per dataset id) and/or
``merged_training_zarr`` inputs (``input_key`` the merged dataset id, with the
export-time ``palette.tree_sha256.path_size_content.v1`` as ``recorded_digest``,
which is re-hashed and must match, or ``"training_time_digest": "not_recorded"``;
its sources and their digests are read from the export itself). The training set's dataset ids
must be exactly those keys plus the merged exports' recorded sources. Without
``training_set`` the set must be registered already; no other command registers
a set of this task type, so a new model's manifest normally carries it. Exactly
one ``base_weights`` input. A training store is never hashed here. A
``training_data_export`` input (data that is not a registered per-recording
store, such as a scratch COCO export) is digested now, says so in its
evidence, and keeps the model at ``awaiting_promotion``; if it carries
``recorded_digest`` that must equal the digest now. ``held_out_recordings``
must not name the recording behind any training dataset.

Promotion. Registration only ever creates ``awaiting_promotion``; a manifest
asking for ``success`` is refused. ``success`` is reached only through
``fisheye.registry.promptable_mask_models.promote_promptable_mask_model``,
a separate step that re-checks promotability against the registry. In this
version no promptable model can be promoted
(``promptable_mask_models.NO_PROMOTION_YET``): a merged export input must be
named by its declared, verified COCO conversion, and a declared conversion
blocks promotion until its content is compared with the export. A
``training_store`` input whose digest was checked against an operator-named
receipt is never promotable.

The receipt. Before the registry is published, an intent record
(``register_<run>_<stamp>.intent.json``) is written in ``--receipt-dir`` with
the plan; after the publication the receipt is written beside it. A crash
between the two leaves the intent record as evidence of an attempted
registration.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Mapping, Optional, Sequence

from fisheye.registry import promptable_mask_models as models

TOOL = "fisheye.utils.register_promptable_mask_model"
RECEIPT_SCHEMA = "palette.promptable_mask_model_registration_receipt.v1"
INTENT_SCHEMA = "palette.promptable_mask_model_registration_intent.v1"
EXIT_DONE = 0
EXIT_USAGE = 2
EXIT_REFUSED = 65


def _read_manifest(path: Path) -> tuple[dict[str, Any], str]:
    data = path.read_bytes()
    document = json.loads(data.decode("utf-8"))
    if not isinstance(document, dict):
        raise models.PromptableMaskModelError(f"manifest {path} is not a JSON object")
    return document, hashlib.sha256(data).hexdigest()


def _read_only(registry: Path) -> sqlite3.Connection:
    if not registry.is_file():
        raise models.PromptableMaskModelError(f"registry does not exist: {registry}")
    return sqlite3.connect(f"file:{registry}?mode=ro", uri=True)


def plan_from_manifest(registry: Path, manifest: Path, *, recorded_utc: Optional[str] = None) -> models.RegistrationPlan:
    """Plan against the registry opened read-only. Writes nothing."""

    document, manifest_sha256 = _read_manifest(manifest)
    conn = _read_only(registry)
    try:
        return models.plan_registration(
            conn, document, manifest_path=manifest, manifest_sha256=manifest_sha256,
            recorded_by=TOOL, recorded_utc=recorded_utc,
        )
    finally:
        conn.close()


def apply_plan(candidate: Path, plan: models.RegistrationPlan) -> Mapping[str, Any]:
    conn = sqlite3.connect(str(candidate))
    try:
        return models.register_promptable_mask_model(conn, plan)
    finally:
        conn.close()


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    if path.exists():
        raise FileExistsError(f"receipt already exists: {path}")
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--registry", type=Path, required=True,
                        help="Registry SQLite file. Required; there is no default.")
    parser.add_argument("--manifest", type=Path, required=True,
                        help="palette.promptable_mask_model_registration.v1 document.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Open the registry read-only and print what would be inserted.")
    parser.add_argument("--backup", type=Path, help="Registry backup path (required to write).")
    parser.add_argument("--receipt-dir", type=Path, help="Receipt directory (required to write).")
    args = parser.parse_args(argv)
    if not str(args.registry).strip():
        parser.error("--registry must name a registry file")
    registry = args.registry.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve()
    if not args.dry_run and (args.backup is None or args.receipt_dir is None):
        parser.error("writing needs --backup and --receipt-dir (or use --dry-run)")

    recorded_utc = datetime.now(timezone.utc).isoformat()
    try:
        plan = plan_from_manifest(registry, manifest, recorded_utc=recorded_utc)
    except (models.PromptableMaskModelError, OSError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    report = {"tool": TOOL, "registry": str(registry), "manifest": str(manifest),
              "dry_run": bool(args.dry_run), "would_insert": plan.summary()}
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    if args.dry_run:
        return EXIT_DONE

    from fisheye.registry.write_policy import running_inside_lsf_job

    if running_inside_lsf_job():
        print("refused: the registry is not written from inside an LSF job", file=sys.stderr)
        return EXIT_REFUSED

    from fisheye.registry.shadow_publish import publish_registry_shadow
    from fisheye.shared.system_metadata import get_git_info

    stamp = recorded_utc.replace(":", "").replace("-", "").split(".")[0]
    receipt_dir = args.receipt_dir.expanduser().resolve()
    intent = {
        "schema_id": INTENT_SCHEMA,
        "tool": TOOL,
        "planned_utc": recorded_utc,
        "registry": str(registry),
        "manifest_path": str(manifest),
        "manifest_sha256": plan.manifest_sha256,
        "code": get_git_info(),
        "would_insert": plan.summary(),
        "note": "written before the registry publication; the receipt beside it is written after",
    }
    try:
        _write_json(receipt_dir / f"register_{plan.manifest.run_id}_{stamp}.intent.json", intent)
    except (OSError, FileExistsError) as exc:
        print(f"refused: cannot write the intent record: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        publication = publish_registry_shadow(
            canonical_registry=registry,
            backup_path=args.backup,
            mutate=lambda candidate: apply_plan(candidate, plan),
        )
    except models.PromptableMaskModelError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    receipt = {
        "schema_id": RECEIPT_SCHEMA,
        "tool": TOOL,
        "applied_utc": recorded_utc,
        "registry": str(registry),
        "manifest_path": str(manifest),
        "manifest_sha256": plan.manifest_sha256,
        "code": get_git_info(),
        "registered": plan.summary(),
        "publication": publication.to_json(),
    }
    digest = _write_json(receipt_dir / f"register_{plan.manifest.run_id}_{stamp}.json", receipt)
    print(json.dumps({"registered": plan.manifest.run_id, "status": plan.manifest.status,
                      "receipt_sha256": digest}, sort_keys=True), file=sys.stderr)
    return EXIT_DONE


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
