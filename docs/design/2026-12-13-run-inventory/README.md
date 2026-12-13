# Run inventory: per-run tables in the registry, and a "find recordings + how processed" demo

- **Status:** draft.
- **Owner:** palette-registry-api-service session, for the user. Last reviewed 2026-12-13.
- **Requested by:** the user, 2026-12-13, for a talk on Tuesday 2026-12-15. The talk should show a query such as "show me all 7 dpf AB fish that had a chaser protocol", with each recording's stage completion. A stretch goal is a link that opens the recording in Fileglancer.
- **Builds on:**
  - PR #545, migration 085: the `recording_discovery` view and `protocol_assay_assignments`. This design is migration **086**, stacked on 085.
  - `src/fisheye/registry/stage_catalog.py`: `STAGE_SPECS`, 44 stages, each with `artifact_families`.
  - `src/fisheye/shared/zarr_run_completion.py`: run completion and selector semantics.
  - The read-only census of 2026-12-11 for hmm-glm. It is in `/groups/johnson/johnsonlab/jeremy/scratch/bout_glm_hmm_20261202/recording_census/bout_census.py`, and it proved the scan: 515 analysis zarrs in 30 s, reading only `zarr.json` files.

## Problem

The registry can say which recordings exist, but not what has been computed from them.

- **No per-run record.** Runs exist only inside each zarr, and nothing in the registry lists them.
- **`recording_step_status`** has one graded row per dataset and stage.
  - It was last written 2026-09-26, and nothing refreshes it.
  - It has no row for October–December recordings.
  - It has no body-frame stage.
  - It records one status per stage, not the runs behind it.
- **`palette status <recording>`** is live, but it works on one recording at a time. It grades stages through the dependency graph, so existing products can show as "blocked". Example: goodbatbadbat 08-11 arena_1 has keypoints, masks and swim bouts, but `status` shows them blocked or missing.
- **`palette artifacts <recording>`** lists the physical runs correctly, but also only for one recording. It cannot answer a query across recordings.

Every cross-recording question about processing therefore needs an ad hoc disk scan. The hmm-glm census is the latest example.

## Goals

1. **One row per run** in the registry, for every analysis zarr. Each row gives the run's family, its stage (where the catalog maps one), its completion state as `zarr_run_completion` defines it, whether the family selects it, and when it was scanned.
2. **One row per recording** that shows, for each pipeline stage, whether a complete run exists and which run is selected. It joins to `recording_discovery`.
3. **A visible scan time.** The tables are a projection of the zarrs, which remain the source of truth. A reader can always see how old the projection is.
4. **A Fileglancer link** per recording, to the recording folder and to its analysis zarr.
5. **The demo:** a Datasette form, with species, line, dpf, assay family and role filled in, returns recordings, stage completion and links. An agent with the `palette-find-recording` skill answers the same question in plain language.

## Not goals

- **Changing what "complete" or "selected" means.** The scanner reuses the owner module. It adds no sorted-last fallback, and it does not re-grade stages through dependencies.
- **Any write to a zarr.** The scanner opens nothing for writing.
- **Replacing `recording_step_status` or `palette status` in this change.** How they relate is listed under "Later".
- **Activating or authorising anything.** "Selected" here means "the family selector names this run". It is not a scientific acceptance claim (AGENTS.md: canonical vs authoritative).

## Design

### Tables (migration 086, additive)

**`zarr_run_scans`**: one row per dataset per scan, the receipt.

| column | meaning |
|---|---|
| `dataset_id` PK | registry dataset |
| `zarr_path` | path scanned |
| `scan_status` | `ok`, `zarr_missing` or `root_unreadable` |
| `scanned_utc` | when the scan finished |
| `scanner_version` | code commit of the scanner |
| `family_count`, `run_count` | totals |
| `error` | text, for non-ok scans |

**`zarr_run_families`**: one row per (dataset, family).

| column | meaning |
|---|---|
| `dataset_id`, `family_path` PK | e.g. `detect_runs`, `analysis/body_frame_runs` |
| `stage_id` | from `STAGE_SPECS[*].artifact_families`; NULL for analysis-only families (e.g. `analysis/chaser_*`, `analysis/body_frame_runs`) |
| `latest`, `latest_complete`, `latest_pending`, `authoritative_run` | family attributes, verbatim |
| `completion_epoch` | `palette_completion_epoch` |
| `selected_run`, `selected_by` | `authoritative_run`, else `latest_complete`, else `latest`; NULL when the family has none. **No sorted fallback.** |
| `run_count`, `complete_run_count` | |
| `scanned_utc` | |

**`zarr_runs`**: one row per run.

| column | meaning |
|---|---|
| `dataset_id`, `family_path`, `run_name` PK | |
| `completion_status` | `palette_run_completion_status`, or `unmarked` |
| `counts_as_complete` | 0 or 1, using the owner rule (a strict epoch needs the marker; an unstamped legacy parent accepts unmarked runs) |
| `is_selected` | equals the family's `selected_run` |
| `started_utc`, `completed_utc` | completion attributes |
| `stage_selector_eligible`, `production_candidate` | verbatim, NULL if absent |
| `attrs_json` | a short allowlist per family, e.g. swim bouts: method, tau, signal; body frame: `heading_recipe` |
| `scanned_utc` | |

**Write rule.** Each dataset is replaced whole: `DELETE` its rows in all three tables, then `INSERT`, in one transaction. A crash leaves the previous scan intact, and other datasets are never touched. The only writer is `RegistryRunInventoryMixin.replace_dataset_run_inventory(...)` in a new `src/fisheye/registry/run_inventory.py`, the same pattern as `replace_protocol_assay_assignments`.

### Scanner

`python -m fisheye.registry.run_inventory scan`

| option | meaning |
|---|---|
| `--all` or `--recording NAME` or `--dataset ID` | which datasets to scan |
| `--registry PATH` | defaults to the live registry |
| `--apply` | write the result; without it the command is a dry run that prints a diff |

- **What it reads:** only `zarr.json` files and directory listings. It discovers root `*_runs`, `analysis/*_runs`, and the catalog's other families, such as `analysis/arena_geometry_selection`, `background` and `raw_video/images_ds`.
- **Completion:** decided by importing `zarr_run_completion`. The constants and the epoch rule come from the owner module, never copied.
- **Which datasets:** every `datasets` row with `zarr_use='analysis'` whose path exists. Training zarrs come later.
- **Schema check:** `--apply` refuses when the registry's `user_version` differs from the code's, as `protocol_assays --apply` does. Scanning never migrates the registry.
- **Cost:** about 30 s for all 515 zarrs, measured.

### Views

**`recording_stage_runs`** (long form): one row per recording × family, from the acquisition dataset (`recording_overview.acquisition_dataset_id`).

**`recording_processing`** (wide form): one row per recording.
- For each demo stage, one column holding the selected run name, `complete (no selector)`, or NULL. The demo stages are detect, refined_detect, keypoints, refined_keypoints, subject_masks, refined_subject_masks, subject_shape, body_frame, tracks, track_kinematics, swim_bouts, stimulus, stimulus_epochs and arena_geometry_selection.
- Also `stages_with_complete_run` and `inventory_scanned_utc`.
- Plus `fileglancer_recording_url` and `fileglancer_zarr_url`; see below.

It joins to `recording_discovery` on `recording_id`.

### Fileglancer links

Fileglancer's browse route is `<host>/browse/<file-share name>/<subpath>`, from `frontend/src/App.tsx` (`browse/:fspName/*`).
- File-share names come from Janelia's file-share configuration, so Palette cannot derive them.
- Proposal: a two-row config, the host plus a `mount_path → fsp_name` mapping for `/groups/johnson/johnsonlab`. It lives in a tracked JSON file read by a SQL view helper, or as a tiny table filled by the same CLI.
- The URL is built in SQL by stripping the mount prefix.
- Datasette shows it as a link through the existing `render_cell` plugin.
- **Needed from the user:** one Fileglancer URL for any folder under `/groups/johnson/johnsonlab`, copied from the browser. That gives both the host and the share name.

### Demo surface

**Datasette.** A new canned query, `find_recordings_with_processing`.
- Filters: species, line (`LIKE`), dpf, assay_family, assay_role. A blank field is ignored.
- Output: recording, date, protocol, role, fish id, the stage columns, and the two Fileglancer links.
- The existing `find_recordings` and `recordings_of_a_fish` stay.

**Agent.** Update `palette-find-recording` to query `recording_processing`, and to answer "how has recording X been processed?" from `recording_stage_runs`. That route needs migration 086 on the registry being queried.

**Today's numbers** (live registry, 2026-12-13): AB + 7 dpf + a chaser protocol = 120 recordings.

| protocol | recordings |
|---|---|
| Batman | 28 |
| GoodCopBadCop | 4 |
| RedScare | 28 |
| goodbatbadbat | 28 |
| chaser_contrast_pilot dot0, dot20, dot27, sham | 8 each |

### Freshness

The user has not decided this yet; it is open question 1.

| option | how | cost and risk |
|---|---|---|
| A. Scheduled rescan | cron on ws1 runs `scan --all --apply`, e.g. hourly | 30 s per run, one writer, no change to stage code. The view can be up to an hour stale. |
| B. Rescan at stage completion | the stage-completion path rescans its dataset | always current, but touches every stage's publish path, and a scan failure must never fail a stage |
| C. Both | B for freshness, A as the backstop | most work |

**Recommendation: A now, B later.** A gives a live view of a running pipeline within the hour, adds no new failure mode to stage code, and can be built and observed separately.

## Plan for Tuesday

Migrations 085 and 086 will not be on the live registry by Tuesday. 085 is a draft awaiting review, CI and PR-monitor, and merging deploys it through auto-repin. So:

1. **Demo on a snapshot, not live.**
   - Take a backup with `scripts/backup_palette_registry.sh`.
   - Copy it to `/groups/johnson/johnsonlab/jeremy/scratch/registry_demo_20261215/`.
   - Open it with `Registry()`, which migrates 084 → 086 on the copy.
   - Apply the reviewed assignment file to the copy.
   - Run `run_inventory scan --all --apply --registry <copy>`.
   - Serve Datasette `--immutable` on the copy.

   The live registry is not touched. The page shows the snapshot time.
2. **Split the work.**
   - **Parallel agent:** the migration-086 tables, the mixin, the scanner CLI and its tests, on a branch stacked on #545, in its own worktree.
   - **This session:** the two views, the Fileglancer link, the canned query, the snapshot build, and the skill update.
   - The interface between them is the column lists above.
3. **Rehearse** on the snapshot on Monday: the form, one recording drill-down, one agent question.

## Tests the build must include

- **Completion parity** with `zarr_run_completion` for epoch 0 (unmarked accepted), epoch 1 and 2 (marker required), and `running`/`failed` runs.
- **Selector rule:** authoritative over latest_complete over latest; no selector gives NULL, never a sorted guess.
- **Read-only:** zarr mtimes and bytes are unchanged after a scan.
- **Failure cases:** a missing zarr and an unreadable root produce `zarr_run_scans` rows, not exceptions.
- **Whole-dataset replace:** a removed run disappears, and other datasets' rows survive.
- **Migration:** 085 → 086 is additive and keeps row counts. `--apply` refuses a schema mismatch.
- **Guards:** the source-scanning guard tests and `lint-imports`, since the change adds new src files.

## Later, not in this change

- **`recording_step_status`:** decide whether its stage rows become a view over `zarr_run_families`, removing a status authority, or stay as the graded projection. It needs a census of its callers first.
- **`palette status`:** show "exists but upstream incomplete" separately from "blocked".
- **Coverage:** training zarrs, and the unified v2 recordings' stimulus extraction (they have no `stimulus_runs` today).

## Open questions for the user

1. **Freshness:** A (hourly cron), B (at stage completion), or C (both)?
2. **Fileglancer:** paste one Fileglancer URL for any folder under `/groups/johnson/johnsonlab`.
3. **Demo:** is a snapshot of the registry acceptable for Tuesday, rather than the live one?
4. **Stage columns:** are the 14 listed under "Views" the right set for the talk?

## Decision log

- 2026-12-13: drafted. The demo uses AB, not Casper. Casper fish appear only in the 2026-01-28 recordings, as the user confirmed.
