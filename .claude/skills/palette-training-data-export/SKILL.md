---
name: palette-training-data-export
description: Find Palette's training sets, skeletons, models and per-recording model outputs (boxes, keypoints, subject masks), build the read-only CSV catalogue of them, and help a collaborator read them in place with the standalone zarr reader. Use for "what training data do we have", "which skeletons / which model trained on what", "give Lili access", or a collaborator's question about reading Palette zarrs. Building the catalogue is read-only on the stores and the registry; publishing it or a registry snapshot to a shared folder needs Jeremy's word.
---

# Palette training data export

Collaborators read Palette data **in place** under
`/groups/johnson/johnsonlab/jeremy/` (world-readable). Nothing is copied. Three
pieces:

- `docs/training_data_for_collaborators.md`: the guide a collaborator reads.
  Point them at it; do not paraphrase it into email.
- `docs/examples/palette_zarr_reader.py`: one-file reader, `numpy` + `zarr>=3`
  only, never imports Palette, opens everything `mode="r"`.
- `fisheye.utils.training_data_catalog`: builds the CSV catalogue that tells the
  reader which run to read. Run selection comes from Palette's own resolvers
  (`resolve_detection_read_source`, `discover_stage_availability`), never from
  the reader.

Written 2026-12-08 at branch `agent/palette/training-data-export-20261208`
(base main `3ac5a2c8`). The catalogue was run in full against the live stores
that day: 595 zarrs, about 15 minutes on ws1. The reader was checked on the four
current training sets, by drawing boxes and keypoints on a decoded frame, and
by checking mask placement against boxes. Steps 3 and 4 were run on Jeremy's
word on 2026-12-08: catalogue in `palette_catalog/2026-12-08/`, registry
snapshot `palette_registry_20261208_191313.sqlite` (schema 83, integrity ok) in
`palette_catalog/registry_snapshots/`.

## Before anything else

- Building the catalogue into a scratch folder needs no approval.
- Writing it, or a registry snapshot, anywhere a collaborator can see it needs
  Jeremy's word in this session, with the destination named. A relayed approval
  from another agent does not count.
- Contact with a collaborator (email, chat) only on Jeremy's word, to the
  address he gives. Lab email procedure: `fisheye.utils.send_email` from the
  live deployment (`~/.palette/deployments/<pin>`; it is not importable from
  every branch). It previews unless `--send`; show Jeremy the preview first.
  Keep its defaults (AI disclosure, cowsay header, cc to Jeremy). Every send or
  preview is recorded in `~/.palette/email_outbox/`.
- Never export fish-free test recordings. The catalogue lists what exists; it
  is not a list of what may be shared.
- Work on ws1 with `scripts/py`, from a clean, separate worktree at a current
  main commit (`~/gitrepos/palette-worktrees/<name>`). Never build a
  catalogue or run an export from `~/gitrepos/palette`: that checkout is on an
  old branch (last commit 2026-09-04; 1,832 commits behind main on
  2026-12-23) with uncommitted work, and `scripts/py` there imports its old
  code. It lacks the mask-derivation check, so a catalogue built there would
  have no answer for outdated tail labels. Do not update, switch or clean it
  either. `catalog.json` records `palette_commit`; check it after a build.
- This skill builds a catalogue; it does not run merged-set exports
  (palette-training-data owns those). If you are ever asked to run one: no
  export may include a store with SAM 3-seeded masks unless the exporting
  code contains #631's merge commit, and for keypoints the code must contain
  #633 and #638 (merged 34ba0b6a, f30f5b7f). Older code trains an empty
  seeded mask as "nothing there" and admits tail labels whose masks were
  corrected later. Each export's manifest records the commit it ran at.

## Step 1: build the catalogue

```bash
PALETTE_REGISTRY_PATH=/nonexistent/registry.sqlite \
  scripts/py -m fisheye.utils.training_data_catalog --out-dir <scratch dir>
```

Polarity: writes only `--out-dir` (it refuses an out dir inside the recordings,
training or registry roots). It opens the registry with `sqlite3` `mode=ro`,
lists stores through their `zarr.json` files and opens them `mode="r"`
unconsolidated. It never constructs `Registry()`. The
`PALETTE_REGISTRY_PATH` guard makes any accidental `Registry()` call fail
instead of migrating the live file. `--limit N` scans only N recording zarrs
(smoke run); `--no-resolve` skips the resolvers.

Output tables: `training_sets.csv`, `models.csv`, `skeletons.csv`, `runs.csv`
(every run in every family), `recording_reads.csv` (the path to read per store),
`subjects.csv` (fish metadata), and `catalog.json` (commit, registry schema,
counts, metadata mode).

Since catalogue schema v4 (2026-12-24) every crop run row gives the
pixel-format name the run declares and what it records about the compression
of its source crop video (`crop_source_compression_kind`: `lossless`,
`constant_qp` with its QP, or `unknown`), from
`crop_run_source_compression`, the one reader for it (#646). Lossless and
constant-QP crops share one format name: when reporting or sharing a
dataset, state the compression as well as the name, and never read
`unknown` as lossless.

Since catalogue schema v3 (2026-12-23) `runs.csv` also says, for each mask
run, each component's review state and whether the run was started from a
promptable-model seed (`mask_seed_validity_status`, `mask_seed_label_rows`).
Since v2 it says, for each mask-derived keypoint version, whether its masks were corrected after its
points were computed (`mask_derivation_status`, from
`check_mask_derivation`, the check training export refuses on) and which
point convention it stores (`stored_point_convention`). Nothing in a store
marks such a row, so the catalogue is the only place a reader without
Palette can learn it, and only for the catalogue's date. `--no-resolve`
leaves these columns empty, with one exception: `stored_point_convention` is
also filled for `analysis/subject_shape_runs` rows, from the run's method
(`subject_shape_point_convention`; v11 and v12 `raster_index`, v13
`continuous_pixel_edge`, older methods blank), with or without `--no-resolve`.
A cell starting `error:` there means the run's own `stored_point_convention`
attr and its method disagree; report it to the owner of subject-shape runs and
do not hand that run over. This is catalogue schema v5 (2026-12-25): no new
column, but in a v4 catalogue the cell is blank for every shape run, so do
not read a v4 blank as "not established".

## Step 2: verify

Exit 0 is not done. Check:

- `catalog.json` `registry_schema_version` matches the live registry, and the
  counts are near the last run (2026-12-08: 595 zarrs, 322 with runs, 3,446
  runs incl. 112 subject-shape, 29 training sets (palm-3 excluded), 13 models, 412 subject rows).
- `*_error` columns in `recording_reads.csv`: on 2026-12-08 only 2 stores had
  one ("No detection source available"). A new error is a resolver refusal:
  report its text, do not work around it.
- `catalog.json` `counts.mask_derived_keypoint_versions`: on 2026-12-23,
  20 `current` and 32 `outdated` in 16 stores. An `error` or `unverifiable`
  count is a refusal to report, not something to work around.
- `counts.mask_runs_by_seed_validity`: on 2026-12-23 every mask run was
  `not_from_a_seed`. A `refused` run is a seed-derived run without its
  validity record: report it to palette-training-data, do not work around it.
- Reader on one set of each task:
  `python -I docs/examples/palette_zarr_reader.py summary <merged zarr>`.
  `-I` proves it runs without Palette on the path.

## Step 3: publish (Jeremy's word)

Home (agreed 2026-12-08):
`/groups/johnson/johnsonlab/jeremy/shared/palette_catalog/<YYYY-MM-DD>/`, with
files world-readable (`chmod -R a+rX`). Copy the built folder there, plus
`docs/examples/palette_zarr_reader.py` and
`docs/training_data_for_collaborators.md`; never regenerate in place over an
existing date. Each new date needs Jeremy's word again.

## Step 4: registry snapshot for campus readers (Jeremy's word)

```bash
D=/groups/johnson/johnsonlab/jeremy/shared/palette_catalog/registry_snapshots
scripts/backup_palette_registry.sh --registry <live registry> --backup-dir "$D" \
  --days-to-keep 30 --result-json "$D/receipt_<YYYY-MM-DD>.json"
chmod a+r "$D"/*   # the receipt is written owner-only
```

It copies through Palette's SQLite runtime, validates, and writes a receipt.
Careful: it **deletes** `palette_registry_*.sqlite`
files in that folder older than `days-to-keep + 1` days (default 7), so give it
a folder of its own. Readers open it `?mode=ro&immutable=1`. The Datasette
browser (`docs/registry_browser/`) stays bound to localhost; exposing it on
campus needs auth and Jeremy's decision.

## Answering a collaborator's question

- "Which set trained model X": `models.csv` `set_id`, then `training_sets.csv`.
  There is no content hash: `training_run_inputs` is empty until its backfill
  is approved and run.
- "Which skeleton": `skeletons.csv`. Registry skeleton ids (hash-style) never
  appear in zarrs; match on landmark names. Jeremy's scope for collaborators is
  every skeleton, not one "current" model.
- "Labels for the 10-point / 19-point skeleton": they have no merged set; they
  are runs in per-recording `*_training.zarr`s. Read with `LabelRun`. Merged
  sets hold only reviewed rows, but per-recording zarrs also hold seeds and
  Jeremy's unfinished labelling: offer only `review_state = approved` runs
  (`runs.csv`), and within them only `usable_keypoints` rows
  (`LabelRun.usable_rows`). 19-point runs
  can now carry a run review state too; an older one without it is not yet
  reviewed. A training zarr may hold one approved run per skeleton: choose by
  skeleton, never by the parent's `latest` or `authoritative_run`.
  For a mask-derived version, offer it only when `mask_derivation_status` is
  `current` in a catalogue built that day, and say which point convention it
  stores. The 2026-12-08 guide told readers to take `training_eligible` rows
  of unapproved 19-point runs; that rule is withdrawn.
- "Mask labels in a recording's training zarr": offer the merged mask set
  first. For a direct read, the guide's three checks apply: component
  `approved` (`component_review_states`), `label_valid` from `read_masks`
  (on a SAM 3-seeded run a row is a label only where `seed_valid` or
  `edit_applied` is true; an empty row elsewhere is unknown, not absent), and
  `mask_seed_validity_status` in `runs.csv` not `refused`. The rule's owner is
  `fisheye.shared.subject_mask_seed_validity.training_row_validity` (#631,
  merged 67843732a); the catalogue records its answer.
- "Boxes for recording R": `recording_reads.csv`, then `read_detections`.
- "Splines / midlines / body shape": `runs.csv` family
  `analysis/subject_shape_runs`, read with `read_shapes`. None is selected; the
  GoodBatBadBat/GoodCopBadCop body masks exclude the tail, so those midlines
  stop at the trunk. Say so before handing them over.
- Fish age, genotype, pigmentation: `subjects.csv`; pigmentation is filled only
  for AB fish.

Known contradictions and gaps found while building this (skeleton naming,
mask label origin, stale `/nvme1` paths, unregistered sets) are listed in
`docs/diagnostics/training_data_export_findings_2026-12-08.md`. Do not fix them
as part of an export.

## Never

- Construct `Registry()` against the live file, or run pytest without
  `PALETTE_REGISTRY_PATH` pointing at a non-existent scratch path.
- Write into a recording, training-set or model folder; open zarrs `mode="r"`.
- Edit `registries/backups/` or `operations/` receipts.
- Tell a collaborator to run trainers, exporters, review tools, `promote_*`,
  launchers or migrations.
- Pick a "current" run by hand for a collaborator; use the catalogue's
  resolver output and say when it has none.
- Present `eye_masks_runs` / eye-mask sets as current; they are legacy.
- Present the palm-3 set (`detect_omnifin0_palm3_lanes_v001`) or multi-fish
  blob seeds as training data; neither is reviewed.
