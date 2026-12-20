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
- Work on ws1 with `scripts/py`.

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

## Step 2: verify

Exit 0 is not done. Check:

- `catalog.json` `registry_schema_version` matches the live registry, and the
  counts are near the last run (2026-12-08: 595 zarrs, 322 with runs, 3,446
  runs incl. 112 subject-shape, 29 training sets (palm-3 excluded), 13 models, 412 subject rows).
- `*_error` columns in `recording_reads.csv`: on 2026-12-08 only 2 stores had
  one ("No detection source available"). A new error is a resolver refusal:
  report its text, do not work around it.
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
  (`runs.csv`), and within them only `usable_keypoints` rows. 19-point runs
  can now carry a run review state too; an older one without it is not yet
  reviewed. A training zarr may hold one approved run per skeleton: choose by
  skeleton, never by the parent's `latest` or `authoritative_run`.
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
