# Supersede a retired delivery's imports

Date: 2026-12-08. Owner: intake-workflow. Status: implemented, not run on live data.

## Problem

Registration binds an import receipt only from the checkout that produced it
(`registrar_commit_mismatch`). A delivery that is imported and retired at one
commit, but not yet registered when live intake is re-pinned, can then never
register:

- the new deployment refuses it, because the commits differ;
- the old deployment may refuse it for the very reason the re-pin fixed. The
  2026-12-07 S1/S2 sessions were imported at 6d11a845, which refuses their
  stale `palm1` rim labels; the #517 correction exists only at 3ac5a2c8.

`import_delivery` only replays a complete delivery's retirement journal and
never re-imports an immutable publication. The recording importer refuses a
Zarr that already has receipts (`recording_import_sealed`), and `probe_import`
requires the verified receipts to equal the journal's `import_receipts`. Until
this change, intake offered no supported recovery.

## Classification

A new, enforcement-preserving recovery operation. It is an explicit operator
command, never run by the poller or registrar. It adds no scientific, schema or
registry change.

## What it does

`python -m fisheye.intake supersede-imports <snapshot_sha> --destination-root D --run-dir R --reason TEXT [--registry PATH] [--dry-run]`
(`fisheye.intake.supersede.supersede_imports`):

1. It takes the delivery's workflow lock, the same claim `import_delivery` takes.
2. It refuses, before writing anything, when any of these holds:
   - there is no durable state, or the state is not `complete`;
   - the delivery was started in job mode, or its admission contract conflicts;
   - the checkout is dirty, or its identity is unreadable (that case is retried, not refused);
   - an organized recording directory is missing;
   - the registry (read `mode=ro`) binds any of the delivery's receipts, or cannot be read (retried);
   - the organized copies (`_verify_materialized_files`) or the current receipts (`_verify_parent_imports`) no longer verify, or the receipts differ from the journal;
   - the receipts come from more than one producer commit, or from this checkout;
   - an unfinished supersession was started by another commit.
3. It appends a supersession record (status `started`) to the organizer's
   `organization_state.json` through the organizer's own state transaction
   (`_organization_state`).
4. It renames each analysis Zarr to the sibling
   `<name>_analysis.zarr.superseded-<old commit[:12]>-<UTC>`. Nothing is
   deleted. The name does not end in `.zarr`, so store scans that glob
   `*.zarr` or `*_analysis.zarr` do not take it for a live archive.
5. It re-imports every parent through the recording import owner, using the
   same call `import_delivery` makes (`importing.import_parents`), from the
   organized recording directories. It then runs the delivery's distinct-fish
   check (`_require_distinct_individual_fish`).
6. It verifies the new receipts with `_verify_parent_imports` and checks that
   they name this checkout as their producer. It re-verifies the organized
   copies, then marks the record `complete` and sets the state's
   `import_receipts` to the new receipts in one atomic save.
7. It runs `probe_import`, which must be true.

Afterwards, `register_delivery` from a deployment at this commit registers the
delivery normally. A runner state marker `<key>.registration_refused` must
first be removed so the registrar retries it (see the `fisheye.intake` docstring,
"Rollout").

### Supersession record (`state["import_receipt_supersessions"]`, appended, never rewritten once complete)

```json
{
  "schema_id": "palette.intake_import_supersession.v1",
  "status": "started | complete",
  "reason": "operator text",
  "started_utc": "ISO-8601",
  "completed_utc": "ISO-8601 | null",
  "operator": {"host": "...", "user": "...", "pid": 0, "lsf_job_id": "... | null"},
  "run_dir": "...",
  "require_stimulus": true,
  "superseded_producer_git_sha": "<old commit>",
  "producer_git_sha": "<this checkout>",
  "superseded_import_receipts": {"<recording_id>": "<receipt sha256>"},
  "import_receipts": {"<recording_id>": "<receipt sha256>"} ,
  "set_aside": [{"recording_id": "...", "zarr_path": "...", "set_aside_path": "...", "set_aside_utc": "ISO-8601 | null"}],
  "attempts": [{"at_utc": "...", "parents": [ParentImportResult...], "error": "...", "fish_resolution": {}}]
}
```

`import_receipts` is null until the record is complete.

## What stays identical

- The organizer, the plan, its digest, the retirement journal (`retirement_files`, `retired_files`) and the admission contract are unchanged.
- No staging file is read or written.
- Every import goes through the recording import owner unpatched, with the same options as `import_delivery` (the stimulus import follows the producer's recording intent).
- `probe_import`, `probe_register`, `register_delivery`, the gateway's producer-commit preflight and the retirement replay are unchanged. They already compare against the state's current `import_receipts`, and nothing else binds the receipts: the state carries no digest of itself.
- No registry is written. The registered check is a read-only lookup of `recording_import_receipt_bindings`.

## Failure and retry

A failure after the set-aside leaves the set-aside Zarrs and the `started`
record in place, with the attempt's per-parent results. The state's
`import_receipts` still names the superseded receipts, so `probe_import` is
false and nothing can register half a supersession.

A retry from the same commit resumes the started record:
- a parent already re-imported here is reported `already_imported` and verified;
- an incomplete new Zarr is resumed by the import owner;
- an entry whose set-aside exists while the live path holds another commit's
  receipts is refused for an operator to inspect.

A new Zarr is never deleted to restore an old one. A supersession started by
another commit is refused.

## Residual risks

- **Staging is gone, so the raw files are proven only by the organized copies.**
  Small files are re-hashed against the plan. Sealer-attested large media
  (video, H5) is proven by the inode, size and mtime the retirement recorded.
  A same-inode, same-size, mtime-restoring rewrite of an organized video
  would go undetected, as it would for the existing retirement replay.
- **The re-import is a new computation at a new commit.** Analysis Zarr bytes
  can differ wherever the importer's code changed between the two commits;
  that is the point of the operation. The superseded Zarr is kept for
  comparison.
- **The distinct-fish check calls MetaZebrobot again.** Corrections made since
  the first import apply to the new import.
- **Disk:** a set-aside Zarr stays until an operator removes it. Removing it
  is a separate, explicit decision.

## Stimulus deliveries (S1/S2): what is and is not proven

The 2026-12-07 S1/S2 deliveries record `admission_contract.require_stimulus = true`,
four parents and four receipts each. The record carries `require_stimulus`, and
the dry run shows it.

Verified by reading the code at this commit:

- **The stimulus importer runs exactly as `import_delivery` runs it.**
  `importing.import_parents` receives `recording_only=plan_recording_only(plan)`,
  so a stimulus delivery's re-import runs the stimulus importer.
  `require_workstation_admission` refuses a contract that disagrees with that
  intent.
- **The new imports are verified for stimulus.** They are checked with
  `_verify_parent_imports(require_stimulus=True)` (`stimulus_runs_present`).
- **The stimulus child reads only the recording directory and the new Zarr.**
  `run_stimulus_import` passes the child exactly:
  - the H5 path resolved inside the organized recording directory;
  - the new analysis Zarr;
  - the unified profile;
  - the finalization receipt named by the recording manifest's
    `h5_finalization_receipt_relative_path`, resolved inside the recording
    directory.

  Neither the child (`fisheye.analysis.import_stimulus_to_zarr`,
  `fisheye.analysis.unified_stimulus_import`) nor `fisheye.shared.unified_h5`
  reads staging, the transfer marker, `_citrus_transfer/`, the intake state or
  the settle window (`wait_until_settled`). The workflow lock is lent to the
  child (`PALETTE_RECORDING_IMPORT_LEASE_FD`), as in `import_delivery`.

Not proven by any test: a real unified-H5 stimulus re-import. The repository
has no sealed unified-H5 stimulus delivery fixture:

- the parent-intake canary's `--stimulus` generator still writes a legacy H5,
  which intake has refused since 2026-10-07 (its README says so);
- the `recording_transfer_v3_*` fixtures carry fake media;
- no existing test imports a stimulus delivery end to end.

The tests above exercise the `recording_only` path only.

**Required before running on S1/S2:** a scratch rehearsal on copies.

1. Copy the S1/S2 organized recording directories and their
   `.transfer_intake/<sha>` state into a scratch `recordings` root. Leave the
   live files untouched.
2. Run `supersede-imports --dry-run`, then the real run, from the
   live-commit deployment.
3. Register into an isolated registry and check the import probe.

This exercises the real stimulus importer on the real H5s at the live commit.
It needs Jeremy's word and scratch space for the copies.

## Where it runs

Run it wherever `import_delivery` runs: an LSF node for full-size deliveries,
ws1 only for small ones. Use a clean deployment at the commit the registrar
will run (`palette-worktrees/intake-<sha>` on the cluster). It needs
`--reason`. Run `--dry-run` first: it prints the parents, the old commit and
the set-aside names, and writes nothing.

## Not decided here

Running this on the 2026-12-07 S1/S2 deliveries (keys 6e849001…, 09e16e59…)
and removing their `registration_refused` markers are separate decisions for
Jeremy, in the intake-workflow session.

## Tests

`tests/unit/fisheye/test_intake_supersede.py`. Each test uses the real sealed
`encoded_rolling` delivery, the real organizer and import owner, and an
isolated registry:
- a stranded delivery is refused at the new commit, superseded, then registers;
- the dry run writes nothing;
- the retirement replay passes at the new commit;
- a registered delivery is refused;
- a second supersession keeps the first record;
- a failed parent leaves the set-aside and the `started` record; another
  commit is refused; a retry resumes with `already_imported`;
- refusals: same commit, dirty checkout, two producer commits, an incomplete
  delivery, already registered, a missing recording directory;
- a changed organized file refuses before anything is set aside;
- the CLI dry run, a usage error (2) and a refusal (65).
