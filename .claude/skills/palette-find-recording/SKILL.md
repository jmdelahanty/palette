---
name: palette-find-recording
description: Find which Palette recordings exist for a species, age (dpf), genotype or line, protocol or assay, rig or date, or a single fish, and give the paths to their videos, H5 and zarrs. Use for "do we have Danionella recordings", "all zebrafish with a chaser assay at 7 dpf", "which recordings is fish X in", "where is the video for recording Y", or any colleague's request for paths. Read-only on the registry and the recording store.
---

# Palette find recording

The registry answers "what exists and where" in a few joins, but the facts are
spread over several tables and views, and some questions (assay, life stage)
have no single column. This skill says which column answers which question,
gives queries that were run against the live registry, and lists the traps.

Written 2026-12-09 against registry schema 84, main `37f458db`. Every query
below was run read-only against the live registry that day.

**Check `pragma user_version` first.** From schema 85 the view
`recording_discovery` answers recipes 1–3 in one row per recording (species,
dpf, line, fish ids, protocol, assay family and role, video or clip-index
paths). From schema 86, `recording_processing` and `recording_stage_runs`
answer "how has this recording been processed" (recipe 6). From schema 88,
`recording_overview` and `recording_discovery` end with `intake_class` and the
never-null `intake_class_label`, which says which intake route admitted the
recording (see "Recordings from another intake route" in recipe 6). On an
older schema, use the recipes below as written; a query that names a column
the live schema does not have yet fails, so check the version before adding
one.

## Rules

- **Registry:** `/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite`.
  Never use `/nvme1/palette_registry.sqlite`; it is stale and under-selects.
- **Open it read-only** with the SQLite library loaded by `scripts/py`:
  `sqlite3.connect("file:<path>?mode=ro", uri=True)`. Do not use the system
  `sqlite3` binary.
- **Do not use `Registry(...)`, `python -m fisheye.registry.query`, the TUI, or
  any planner `--dry-run` to answer a lookup.** They open the registry
  read-write and apply pending migrations. A lookup must never change the live
  registry.
- **Recording store:** `/groups/johnson/johnsonlab/jeremy/recordings/` is the
  only live store. Recordings held in `staging/` or `staging_hold/` are not
  registered and do not appear in any query here.
- **Before you send paths to anyone,** check them on disk. Sending, emailing or
  copying data to a collaborator needs Jeremy's word.

Query harness (paste the SQL in place of the `SELECT`):

```bash
cd ~/gitrepos/palette   # any checkout; scripts/py only supplies the Python
scripts/py - <<'EOF'
import sqlite3
con = sqlite3.connect(
    "file:/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite?mode=ro",
    uri=True)
print(con.execute("pragma user_version").fetchone())  # schema version
cur = con.execute("""SELECT ...""")
print([d[0] for d in cur.description])
for row in cur: print(row)
EOF
```

## Where each fact lives

Start from `dataset_context_current`. It has one row per registered zarr with
recording, subject, protocol, rig and path columns already joined.

| Question | Column | Notes |
|---|---|---|
| One row per recording | `zarr_use = 'analysis'` | Most recordings also have a `training` zarr row. Without this filter every recording is counted twice. |
| Species | `species_effective` | Free text. Today only `Danio rerio` and `Danionella cerebrum`. 71 rows are NULL. |
| Age | `dpf_at_acquisition_effective` | Integer dpf. Multi-fish recordings: `dpf_values_json`. |
| Line / genotype | `line_strain_effective`, `genotype_effective` | Both hold the **line name** (e.g. `AB [AB IC] SEPT25`, `Tg(gfap:b-ARK)`, `Casper_HHMI`, `EXPERIMENTAL`). They are identical on every row today; there is no allele-level genotype. |
| The fish | `subject_id` | Stable fish id. The same fish recorded twice has the same `subject_id` (e.g. RedScare 06-23 sessions). Ids shaped `<recording>:subject_0` are placeholders made at intake when no fish id was declared; they do not identify a fish across recordings. Multi-fish: `subject_ids_json`. |
| Fish count | `subject_count_effective` | 1 for almost all; 16 recordings have 10 fish, 4 have 5. |
| Protocol | `protocol_name` | Exact name of the protocol that ran. See "Assays" for chaser. |
| Rig, camera | `rig_id`, `arena_id`, `camera_id`, `canvas_name` | |
| When recorded | `recording_started_utc` | Two formats: `2026-07-01T14-32-13Z` and `2026-07-29T18:43:19Z`. Compare `substr(recording_started_utc,1,10)` only. Do not use `datasets.created_utc`; that is registration time. |
| Recording folder | `recording_path` | |
| Zarr | `zarr_path` | |
| Videos | `acquisition_video_streams.video_path` | Relative to `recording_path`. Join on `dataset_id`. See "Paths". |

Other subject tables, for questions the view does not answer:

- `recording_subject_overview`: one row per (recording, fish) with dish, cross,
  species, dpf, sex, protocol, rig. Use it for per-fish questions.
- `crosses`: `cross_id`, line, and `parents_json` (parent fish ids and sex).
- `dishes`: `dish_id` → `cross_id`, species.
- `recording_subject_trait_resolved`: pigmentation traits
  (`pigmentation_phenotype`, `melanophore_status`, ...). Only 308 fish have
  traits, all `wild_type` / `normal` today.
- `recording_fish_resolutions` / `recording_subjects_effective`: MZB fish-id
  corrections. None of the 440 rows is corrected today, but the discovery view
  above does **not** apply corrections. If a correction exists, prefer
  `effective_subject_id` from `recording_subjects_effective`.

There is **no life-stage column**. Every registered zebrafish is 5 to 12 dpf,
so "larval zebrafish" today means `species_effective = 'Danio rerio'` plus a
dpf range. Say which range you used.

## Recipe 1: species, age, protocol → recordings and paths

```sql
SELECT c.recording_name, substr(c.recording_started_utc,1,10) AS day,
       c.dpf_at_acquisition_effective AS dpf, c.line_strain_effective AS line,
       c.protocol_name, c.rig_id, c.camera_id, c.subject_id,
       c.recording_path, c.zarr_path
FROM dataset_context_current c
WHERE c.zarr_use = 'analysis'
  AND c.species_effective = 'Danionella cerebrum'      -- or 'Danio rerio'
  -- AND c.dpf_at_acquisition_effective BETWEEN 5 AND 7
  -- AND c.protocol_name = 'DefaultScreen'
  -- AND c.line_strain_effective LIKE '%gfap%'
ORDER BY c.recording_started_utc, c.recording_name;
```

To see what values exist before filtering:

```sql
SELECT protocol_name, species_effective, dpf_at_acquisition_effective AS dpf,
       count(*) AS recordings
FROM dataset_context_current WHERE zarr_use = 'analysis'
GROUP BY 1,2,3 ORDER BY 1,2,3;
```

## Recipe 2: paths to the video files

```sql
SELECT c.recording_name, v.output_kind, v.video_exists,
       c.recording_path || '/' || v.video_path AS video,
       json_extract(v.files_json, '$.video.size_bytes') AS bytes
FROM dataset_context_current c
JOIN acquisition_video_streams v ON v.dataset_id = c.dataset_id
WHERE c.zarr_use = 'analysis' AND c.species_effective = 'Danionella cerebrum'
ORDER BY c.recording_name, v.output_kind;
```

- `output_kind = 'full'` is the full-frame camera video (`cams/Cam<serial>_*.mp4`).
  `'crop'` is the rig's live 384×384 crop video
  (`derived/external_crop_recorder/*_crop_external.mp4`, black frames when the
  rig detected nothing).
- About 90 older recordings have no `acquisition_video_streams` row (e.g.
  GoodCopBadCop 2026-05-29). For those, list the folder:
  `ls <recording_path>/cams/*.mp4`.
- Other files in a recording folder: `raw/<name>.h5` (Citrus stimulus/rig H5,
  old layout), `raw/<name>.mp4` (small, not the fish video), `zarr/`
  (analysis and training zarrs), `recording_manifest.json`.
- Full videos are large: 7 to 12 GB each. Say the total size when you hand a
  list to someone.

## Recipe 3: assays (the chaser example)

The assay is not a column. "Chaser" shows up in three places, and they
disagree:

| Signal | Covers |
|---|---|
| `recording_chaser_runs` (chaser contents extracted from the stimulus record) | GoodCopBadCop, RedScare, goodbatbadbat only |
| Stimulus mode `CHASER` in `recording_stimulus_mode_counts.stimulus_mode` | the three above **plus Batman** |
| Protocol name only (no stimulus extraction for unified recordings) | `chaser_contrast_pilot_*`, `chaser_2025_repeat_*` |

So a query on `recording_chaser_runs` alone misses about half the chaser
recordings. Use the protocol list, and show it to the person so they can say
what counts:

```sql
SELECT c.protocol_name, count(DISTINCT c.recording_id) AS recordings,
       count(DISTINCT c.subject_id) AS fish,
       min(substr(c.recording_started_utc,1,10)) AS first_day,
       max(substr(c.recording_started_utc,1,10)) AS last_day,
       group_concat(DISTINCT c.line_strain_effective) AS lines
FROM dataset_context_current c
WHERE c.zarr_use = 'analysis'
  AND c.species_effective = 'Danio rerio'
  AND c.dpf_at_acquisition_effective = 7
  AND (c.protocol_name IN ('GoodCopBadCop','RedScare','goodbatbadbat','Batman')
       OR c.protocol_name LIKE 'chaser\_%' ESCAPE '\')
GROUP BY 1 ORDER BY 1;
```

On 2026-12-09 this returned: Batman 28, GoodCopBadCop 4, RedScare 28,
goodbatbadbat 28, and `chaser_contrast_pilot_bg30_dot0/dot20/dot27/sham` 8
each (120 recordings). A query on `recording_chaser_runs` alone finds only 60.

Things to ask or state:

- **Controls:** `chaser_contrast_pilot_bg30_sham` and
  `chaser_2025_repeat_r3_v25_bg30_no_chase` are sham/no-chase controls, and
  every extracted run pairs an `aggressive` chaser with an `inert` one. Ask
  whether the person wants controls included.
- **Not chaser:** `dot_contrast_corners_*` and `kenji_darkening_*` are
  other dot or darkening assays. Do not include them without asking.
- New protocols arrive often. Re-run the "what values exist" query above
  rather than trusting this list.

## Recipe 4: one fish, or everything about a fish

```sql
-- every recording of one fish
SELECT o.recording_id, o.protocol_name, o.dpf_at_acquisition, o.recording_started_utc
FROM recording_subject_overview o WHERE o.subject_id = :subject_id
ORDER BY o.recording_started_utc;

-- fish recorded more than once
SELECT subject_id, count(DISTINCT recording_id) AS n,
       group_concat(recording_id, ', ') AS recordings
FROM recording_subject_overview GROUP BY 1 HAVING n > 1;

-- a fish's cross, parents and traits
SELECT DISTINCT o.subject_id, o.dish_id, x.cross_id, x.line_strain, x.parents_json
FROM recording_subject_overview o LEFT JOIN crosses x ON x.cross_id = o.cross_id
WHERE o.subject_id = :subject_id;
SELECT DISTINCT trait_name, trait_value, vocabulary_id
FROM recording_subject_trait_resolved WHERE subject_id = :subject_id;
```

## Recipe 5: what the registry cannot see

A registry answer is only as complete as registration. Always compare against
the folders on disk:

```bash
scripts/py - <<'EOF'
import os, sqlite3
R = "/groups/johnson/johnsonlab/jeremy/recordings"
con = sqlite3.connect("file:/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite?mode=ro", uri=True)
names = {r[0] for r in con.execute("select recording_name from recordings")}
print([d for d in sorted(os.listdir(R)) if d not in names and not d.startswith(("_", "."))])
EOF
```

The list also shows non-recording folders such as `logs`. On 2026-12-09, 27 recording folders were unregistered (Blindfish_OMR 07-20
and 07-30, Batman 07-22, DefaultScreen 2026-07-29T19-05-08Z, the 2026-12-07
free-swim set). For an unregistered folder, the species and dpf live in its
zarr root attrs:

```bash
grep -oE '"(species|dpf_at_acquisition|line_strain|protocol_name)"\s*:\s*[^,}]{0,60}' \
  <recording_path>/zarr/*_analysis.zarr/zarr.json
```

If a folder declares no species, say so. Do not guess it from the date or rig.

## Recipe 6: how has a recording been processed (schema 86+)

The run inventory projects every analysis zarr's run metadata into
`zarr_run_scans`, `zarr_run_families` and `zarr_runs`. A recording is
rescanned when a stage completes through `stage_complete`; nothing rescans
everything on a timer. So **always report `inventory_scanned_utc`**, and if
work may have landed since then without the hook (analysis campaigns, cluster
jobs with registry writes disabled), say so. Do not run the scanner yourself:
`--apply` writes the registry and needs Jeremy's word. The dry run is
read-only: `scripts/py -m fisheye.registry.run_inventory scan --recording NAME`.

One row per recording, one column per stage:

```sql
SELECT d.recording_name, d.protocol_name, d.assay_role,
       p.stages_with_complete_run, p.detect, p.keypoints, p.subject_masks,
       p.subject_shape, p.body_frame, p.track_kinematics, p.swim_bouts,
       p.inventory_scanned_utc
FROM recording_discovery d
JOIN recording_processing p ON p.recording_id = d.recording_id
WHERE d.line_strain LIKE 'AB%' AND d.dpf_at_acquisition = 7
  AND d.assay_family = 'chaser'
  AND d.intake_class_label <> 'external_unsealed_v1';   -- schema 88+ only; see the end of this recipe
```

Reading a stage column:

| value | meaning |
|---|---|
| a run name | the family selector names this run (`authoritative_run`, else `latest_complete`, else `latest`) |
| `<run> (complete, not selected)` | the only complete run; no selector names it |
| `<n> complete runs, none selected` | several complete runs and no selector: say which one a consumer would use is undecided |
| `no complete run` | runs exist, none complete |
| NULL | no runs for that stage |

"Selected" is the family selector, **not** a scientific acceptance or
authority claim. Never pick a run for the user from several unselected ones.

Every run of one recording (families with no pipeline stage, such as the
chaser analyses, have `stage_key` NULL):

```sql
SELECT family_path, stage_key, selected_run, complete_run_count, run_count
FROM recording_stage_runs WHERE recording_name = :name ORDER BY family_path;
-- run names and completion: zarr_runs WHERE dataset_id = <dataset_id>
```

"Which recordings have tail splines" is `p.subject_shape IS NOT NULL`;
"masks" is `p.refined_subject_masks` or `p.subject_masks`.

### Recordings from another intake route (schema 88+)

`recordings.intake_class` is `'sealed_transfer_v2'`, `'external_unsealed_v1'`,
or NULL for a recording admitted before the label existed. The views show it
as `intake_class_label`, which is `'not_recorded'` for NULL.

An `'external_unsealed_v1'` recording was made with another Orange version and
admitted without the lab's sealed H5. The registry records for it:

- no protocol, rig, arena, canvas or dish geometry; `assay_family` reads
  `'no_protocol'`;
- no subject: species, age, line and every other subject field are NULL
  (`subject_identity_status = 'missing'`), so a species filter never matches
  it, whatever the animal is;
- no date: `started_utc`, `started_utc_iso` and `recording_date` are NULL by
  design, because the epoch of its camera clock is not established. Date
  filters drop it and date sorts misplace it;
- no video row: `full_video_path`, `full_video_bytes` and `full_video_exists`
  are NULL and `full_stream_rows` is 0, because `acquisition_video_streams` is
  filled only from sealed stream declarations. `recording_path` and
  `analysis_zarr_path` are filled, and the video is under
  `<recording_path>/cams/`. Report its video from `recording_path`. Never
  read "no video row" as "video lost".

It still gets a `recording_processing` row, with `stages_with_complete_run` 0
and every stage column NULL. **That NULL does not mean work to do.** No lab
pipeline step is run on such a recording by default, and its pixels are under
their own contract.

- When the question is "what still needs processing" or "which recordings
  should this stage run on", keep the
  `d.intake_class_label <> 'external_unsealed_v1'` line, whatever else you
  change in the `WHERE`. `recording_processing` and `recording_stage_runs`
  have no class column, so the join to `recording_discovery` (or
  `recording_overview`) is what carries it.
- On schema 86 or 87 the column does not exist and the query fails with
  `no such column: d.intake_class_label`. Delete that one line there: an
  external recording cannot be registered before schema 88, so nothing is
  missed.
- Filter on `intake_class_label`, not `intake_class`. `intake_class` is NULL
  on most lab recordings, and `intake_class <> 'external_unsealed_v1'` drops
  every NULL row.
- When the question is "what exists", do not leave external recordings out,
  and do not expect recipes 1–5 to find them: those filter on species, date
  or protocol. List them with
  `SELECT recording_name, recording_path, analysis_zarr_path FROM recording_discovery WHERE intake_class_label = 'external_unsealed_v1';`
  and report them apart from the lab recordings, saying that the registry
  records no species or date for them.
- Include one in a processing plan only when Jeremy names it.

## Answering a colleague

Give:

1. The query you ran, and the registry schema version.
2. One line per recording: name, day, species, dpf, line, protocol, and the
   full video path.
3. The total video size.
4. What you excluded or could not decide (controls, unregistered folders,
   NULL species, missing video rows, recordings from another intake route),
   as a separate list.

Known gaps, for whoever improves this: before schema 85 there is no discovery
view joining subject, assay and video paths in one row; `query.py` has no `--species`
filter and opens the registry read-write; species is free text with no index;
the discovery view ignores MZB corrections; stimulus/chaser extraction does
not run for unified recordings.
