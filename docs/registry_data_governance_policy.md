# Registry Data Governance Policy

## Scope

This policy defines:
- immutable vs mutable registry fields
- deletion policy for source vs derived artifacts

It applies to the palette registry database and its filesystem-linked artifacts.

## Authority Model

The registry is the fast searchable index for available datasets, recording
metadata, run status, quality summaries, freshness/staleness, and operational
state. It is expected to make queries fast enough that analysis code does not
need to scan every Zarr archive for routine cohort construction.

The registry is not the scientific source of truth for raw/refined/derived
analysis values. Recording analysis Zarrs remain authoritative for
per-recording artifacts, virtual collection manifests freeze cross-recording
source selections, and Parquet/DuckDB exports are rebuildable products derived
from those manifests.

The registry is, however, the right place to maintain current and alternate
storage locators for datasets that move between hot compute storage, networked
storage, and cold archive/object storage. Immutable manifests should store the
stable dataset identity plus a `locator_at_selection` audit snapshot. They
should not duplicate every future alternate locator. When a source archive is
moved, update the registry locator state; the manifest remains scientifically
valid because its identity and source run selections did not change.

This means registry rows may be repaired, rebuilt, normalized, or refreshed as
indexes. Those changes must not silently change the meaning of an already
materialized analysis export, because exports should point to immutable
collection manifests with concrete source run IDs and source fingerprints.

### Index hygiene: scratch and unowned analysis stores

Durable registry databases must not index Zarr stores under temporary roots.
Dataset registration refuses a temporary store path when the registry database
itself is not also under a temporary root. This preserves ordinary test behavior
where both the registry and store live in a temp directory, while preventing
ephemeral test/dev stores from becoming durable locators. The explicit emergency
override is `PALETTE_REGISTRY_ALLOW_TEMP_STORES=1`.

Durable registries also reject unmistakable scratch paths such as
`in-memory.zarr` and agent-worktree stores. The separate emergency override is
`PALETTE_REGISTRY_ALLOW_SCRATCH_STORES=1`; it does not waive recording identity
requirements.

Every dataset registered with `zarr_use='analysis'` in a durable registry must
have a non-empty normalized `recording_id`. This is the ownership boundary that
prevents ad hoc derived Zarrs from inflating recording-level cohorts. The
emergency override is `PALETTE_REGISTRY_ALLOW_UNOWNED_ANALYSIS=1`. Group-level
analytics exports belong in analytics manifest tables rather than masquerading
as recording analysis datasets. Training merges may remain recording-agnostic.

Registries beneath temporary roots remain isolated test/development registries
and are exempt from these production guardrails.

### Field ownership

Each recording fact has one registry owner (restored from the archived
`docs/archive/registry_metadata_ownership_refactor_design.md`):

- Recording context (rig, arena, camera id, canvas, protocol, dish design)
  belongs to `recordings`. The matching `provenance` columns are legacy
  compatibility copies, written only for datasets without a `recordings` row.
- Camera technical settings (camera model and serial, exposure in µs, raw
  gain, frame rate, pixel format) belong to `provenance`. Legacy imports fill
  them from the zarr `analysis_metadata.camera_metadata` blob; current-source
  (Orange/Citrus v2) imports fill them from the camera's
  `orange.camera.config` block in the sealed start snapshot, with the same
  meanings and units (`src/fisheye/registry/extractors/snapshot_camera.py`).
- Encoder settings belong to `acquisition_video_stream_encoders`. The legacy
  `provenance.encoder_*` columns are read from zarr attrs only; nothing copies
  the encoder table into them.

## Immutable vs Mutable

### Immutable (must not be updated in normal operations)

Identity and provenance fields:
- `datasets.dataset_id`
- `datasets.session_uuid`
- `datasets.path_hash`
- `datasets.recording_id` for `artifact_kind='source_recording'`
- `acquisition_batches.*` entity identity/provenance
- `recording_acquisition_batch_assignments.*` append-only revisions
- `dataset_lineage.*` edge identity:
  - `child_dataset_id`
  - `parent_dataset_id`
  - `relationship_type`
  - `source_set_id` (as originally recorded/backfilled)
- `training_runs.run_id`
- `training_sets.set_id`
- content hashes when present (`*_sha256`)

Rule:
- If an immutable value is wrong, create a corrective migration/repair entry path.
- Do not silently mutate immutable values during routine backfill/rescan.

Current source-recording dataset-ID policy:
- For source-recording zarrs under `/recordings/`, the canonical dataset ID is
  path-disambiguated: `<session_uuid>:z<path_hash_prefix>`.
- `session_uuid` remains the acquisition-surface identity, but it is not
  sufficient as either the registry primary key or a cross-recording technical
  grouping. Simultaneous arenas may have distinct `session_uuid` values.
- `subject_id` is the biological experimental-unit identity for the current
  single-subject analytics contract.
- `acquisition_batch_id` is an optional explicit identity for recordings made
  together under shared technical conditions. It may be used as a nuisance block
  only when an analysis declares that adjustment. It is assigned only through the
  versioned registry contract in `acquisition_batch_registry_contract.md`;
  timestamps and names never infer it.
- `recording_acquisition_batch_current` is mutable only as an audited
  authority pointer. A correction must append an immutable assignment revision
  and compare-and-swap the pointer against its expected current snapshot ID.
- Live stage completion and full registry scans should both resolve to the same
  effective dataset ID before writing dependent rows.
- If a legacy duplicate `dataset_id == session_uuid` row points to the same
  `zarr_path`/`path_hash` as a canonical `:z...` row, remove it only through an
  explicit duplicate-repair transaction that first moves or drops dependent rows
  deterministically and creates a registry backup.

### Mutable (can change as workflows progress)

Operational/state fields:
- `datasets.zarr_path` (path mobility / storage moves)
- `datasets.status` (`active`, `missing`, etc.)
- `datasets.last_seen_utc`
- `datasets.zarr_origin`, `datasets.zarr_use` (normalization/backfill refinement)
- quality tables current rows (`keypoint_quality`, `detect_quality`)
- run status/progress (`training_runs.status`)
- derived metadata and summary fields in `metadata_json` columns

Rule:
- Mutable updates must be idempotent and safe to replay.
- Maintenance commands should support `--dry-run` where destructive.

Current `zarr_use` semantics:
- Primary active uses: `training`, `analysis`
- `inference` is not currently used as a standalone dataset artifact in behavior workflows
  (inference outputs are kept inside analysis artifacts/runs)
- `export` is reserved for standalone collated/packaged outputs

## Deletion Policy

### Never delete by default

Source recording datasets:
- `datasets.artifact_kind='source_recording'`
- associated recording entities (`recordings`, `recording_artifacts`)

Default behavior:
- mark missing/stale state, do not hard-delete.

### Allowed deletions (explicit only)

Derived artifacts may be deleted with explicit commands:
- merged training datasets
- model exports and run-linked derived outputs
- training set / training run rows when user requests deletion

Requirements:
- command must be explicit (`--delete-run-id`, `--delete-set-id`, etc.)
- preview via dry-run where available
- filesystem delete must stay scoped to safe derived roots
- source recording paths must never be deleted by maintenance file-delete logic

### Cascades

Expected cascade behavior is allowed for dependent derived rows:
- deleting `training_runs` may cascade to `training_models`, `onnx_models`, `tensorrt_models`
- deleting derived dataset rows may cascade to lineage/quality rows

Source provenance should remain auditable after derived cleanup.

## Operational Guardrails

- Always create a DB backup before bulk mutation/deletion.
- Prefer:
  1. `--dry-run`
  2. apply
  3. `--check-integrity`
- For path/name migrations:
  1. rescan
  2. remap training-set dataset IDs
  3. backfill lineage
  4. integrity check

See `docs/registry_repair_playbook.md`.

## Registry Identity

Migration 71 mints one immutable `registry_identity.registry_uuid` for the logical
registry. Cohort manifests bind this UUID and consumers compare it before using a
registry. A SQLite backup made after migration 71 intentionally preserves the UUID:
it is a replica of the same logical registry, not a newly minted registry. An
unversioned database first opened through the legacy bootstrap path is labeled
`legacy_bootstrap_unverified` rather than being presented as migration-verified.

The canonical live registry is:
`/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite`.

## Scheduled Backups

Palette owns its registry backup script:

```bash
scripts/backup_palette_registry.sh
```

Default behavior:
- source registry:
  `/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite`
- backup directory: `/groups/ahrens/ahrenslab/jeremy/zebrobot/backups`
- retention: delete `palette_registry_*.sqlite` files older than 7 days only
  after a new backup has been created and verified

Recommended cron entry:

```cron
0 2 * * * cd /home/delahantyj@hhmi.org/gitrepos/palette && scripts/backup_palette_registry.sh >> /home/delahantyj@hhmi.org/palette_registry_backup.log 2>&1
```

The backup script delegates to `scripts/py -m fisheye.utils.registry_backup`.
The Python SQLite backup API and the complete `PRAGMA integrity_check` and
`PRAGMA foreign_key_check` acceptance gates therefore use the same SQLite
runtime as Palette's registry writers. The receipt records the SQLite engine
version, Python sqlite module version, interpreter path, source and backup
hashes, and both validations. The command refuses active SQLite sidecars,
coordinates through the registry writer lock, rejects a source byte change
during backup, and refuses to report success for a missing or zero-byte backup.
`quick_check` is insufficient here: on 2026-08-13 it returned `ok` for a
registry whose secondary indexes failed the complete integrity check.

Independent registry acceptance uses the same runtime-bound validator:

```bash
scripts/py -m fisheye.utils.registry_integrity \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --result-json /durable/operations/registry_integrity.json
```

A separately installed `sqlite3` command-line binary may be used only for
supplementary diagnostics. Its verdict is not Palette acceptance evidence and
must never override the `scripts/py` runtime that performs registry writes.

Shared-filesystem mutation must use a local shadow copy and atomic publication,
not in-place SQLite writes from an LSF compute node. The safe rescan form is:

```bash
scripts/py -m fisheye.utils.registry_rescan \
  --registry /groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite \
  --safe-shadow-publish \
  --backup-path /durable/operations/registry_before_OPERATION.sqlite \
  --fail-on-error \
  --reconcile-step-status \
  /path/to/canonical.analysis.zarr
```

That mode validates the source fully, creates an immutable SQLite backup,
mutates and validates a node-local candidate, rejects a concurrent source
change, validates the staged shared-filesystem copy, and atomically replaces
the canonical file. Its lock coordinates callers using this publication path;
it is not permission for unrelated legacy writers to mutate the NFS-hosted
registry concurrently.
