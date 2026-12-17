# Slice 01: Intake of newly arrived recordings

- Code snapshot: `origin/main` @ 8d5d7809 (the scratchpad `palette-main`). All `src/...`, `scripts/...`, `workflows/...` and `docs/...` paths are relative to that snapshot.
- Live state was inspected read-only on 2026-11-17: crontab, `~/.palette/*`, logs, the staging ledger and the flow root.
- Legend: **[V]** means verified in code or on disk. **[I]** means inferred.

---

## 0. Summary

- **Trigger.** A cron line on ws1 runs every 5 minutes. It runs the poller (`citrus_transfer_v2_poller`), then the registrar (`register_completed_imports`), both from the commit-pinned ws1 worktree `~/.palette/deployments/ops-80e4f2fb`.
- **Poller.** Finds sealed transfer-v2 markers in `/groups/.../jeremy/staging/<delivery>/` and SSHes to `login1-citrus-poller`. There it runs `scripts/submit_citrus_session_import_bsub.sh` inside the pinned `/groups` worktree `palette-worktrees/intake-80e4f2fb`, which submits one `bsub` job.
- **LSF job.** Runs `fisheye.utils.run_citrus_session_import` → `fisheye.intake.import_delivery`. It organizes the delivery into `recordings/<session>_Cam<serial>/`, imports one `*_analysis.zarr` per camera with a sealed import receipt, and retires (empties) staging. It never writes the registry.
- **Registrar.** On the next cron tick after the job's status JSON says `complete`, it calls `fisheye.intake.register_delivery`. That publishes all of the delivery's Zarrs into the canonical SQLite registry in one shadow publication. It then `rmdir`s the empty staging folder.
- **Where it stops.** Nothing triggers anything after registration. No hook, sentinel consumer or planner selects newly registered recordings. Every downstream planner needs an operator-built `--manifest` plus model IDs.
- **Snakemake.** The runner (`workflows/intake.smk`, `fisheye.flow.*`, `scripts/palette_flow.sh`) is implemented for intake only. It runs as a **dry-run shadow** on cron from a stale pin (`ops-0c7c4823`, 2026-10-11) and has never taken over. The handover (`adopt-ledger --apply`, then switching the cron line from dry-run to run) is still pending.

---

## 1. The end-to-end sequence as it runs today

### 1.0 Hosts and deployments [V]

| Role | Host | Deployment |
|---|---|---|
| Cron, poller, registrar, registry writer | `delahantyj-ws1.hhmi.org`. **No `bsub`/`bjobs` here** (`command -v bsub` finds nothing). | `~/.palette/deployments/ops-80e4f2fb`: a locked, detached git worktree of the workstation repo, labelled "live intake ops 80e4f2fb". |
| LSF submit | `login1-citrus-poller`, an SSH alias to `login1` with `BatchMode yes` (`~/.ssh/config`) | — |
| LSF compute | any node (the last job ran on `h06u31`) | `/groups/johnson/johnsonlab/jeremy/gitrepos/palette-worktrees/intake-80e4f2fb` |
| Canonical registry | NFS | `/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite` |
| Recordings store | NFS | `/groups/johnson/johnsonlab/jeremy/recordings` (`src/fisheye/intake/delivery.py:58-61`; `/nvme1` is refused at `:70-86`) |

**Live crontab line** [V]:

```
*/5 * * * * cd ~/.palette/deployments/ops-80e4f2fb && scripts/py -m fisheye.utils.citrus_transfer_v2_poller --config ~/.palette/citrus_v2_poller.json >> ~/.palette/logs/citrus_v2_poller.log 2>&1; scripts/py -m fisheye.utils.register_completed_imports --config ~/.palette/citrus_v2_poller.json >> ~/.palette/logs/citrus_v2_registrar.log 2>&1 # palette_citrus_v2_intake
```

**Config `~/.palette/citrus_v2_poller.json`** [V]:

- `staging_dir=/groups/.../jeremy/staging`
- `state_dir=staging/.processing_state_v2`
- `log_dir=staging/.processing_logs_v2`
- `submit={transport: ssh, host: login1-citrus-poller, repo: .../palette-worktrees/intake-80e4f2fb}`
- `registration=workstation`
- `writer_host=delahantyj-ws1.hhmi.org`
- `registry=<canonical>`
- `writer_lock_path=/tmp/palette-registry-writer.lock`
- `shadow_temp_root=/tmp/palette-registry-shadows`
- `shadow_backup_dir=/groups/.../registries/backups`

### Step A: producer seals a delivery (outside Palette) [V for the contract, I for the producer side]

- The Citrus/Orange sealer writes `staging/<YYYY_MM_DD_HH_MM_SS>/` containing:
  - the payload;
  - `_citrus_transfer/snapshot.json`;
  - last, the marker `_citrus_transfer_complete.json` (`src/fisheye/shared/recording_transfer_snapshot.py:115-131`).
- Accepted marker schemas are `citrus.transfer_completion_marker.v2`, `.v3` and `.v4`. Consumer profile is `parent_recording_intake_v2`.

### Step B: poller (ws1, cron) [V]

- **Entry point:** `scripts/py -m fisheye.utils.citrus_transfer_v2_poller --config ~/.palette/citrus_v2_poller.json [--dry-run]` (`src/fisheye/utils/citrus_transfer_v2_poller.py:169-191`).
- **Lock:** `state_dir/poller.lock` (`fcntl.flock` non-blocking). An overlapping tick logs and exits 0 (`:182-187`).
- **Scan:** only one level deep, `staging/*/_citrus_transfer_complete.json`. Hidden dirs are skipped (`src/fisheye/intake/discovery.py:45-59`).
- **Marker validation** (`check_marker`, `discovery.py:66-98`):
  - Legacy v1 markers return `None` and are counted. The log currently says "legacy v1 markers ignored: 65" every tick.
  - A v2+ marker must have `status=transfer_complete`, the right consumer profile and `recording_payload_kind ∈ {citrus_h5, video_only}`.
  - The snapshot's sha256 must equal the marker binding.
  - A malformed marker is logged as `refused marker=...` and skipped every tick.
- **Claim key:** `sha256(marker_path \0 marker_sha256)` (`poller.py:91-94`). A rewritten marker gets a new key.
- **State files**, all in `state_dir/<key>.*` (`poller.py:139-162`):
  - `.submitted` exists: skip.
  - Otherwise write `.claimed` (marker, marker_sha256, snapshot_id, command), then run `ssh login1-citrus-poller 'cd <submit.repo> && scripts/submit_citrus_session_import_bsub.sh --session-dir <dir> --marker-key <key> --log-dir <log_dir>/bsub_submissions --no-register'` (`:97-113`).
  - On rc 0, write the launcher's stdout to `.submitted`. It contains `job_id=...`.
  - On failure, unlink `.claimed`, write `.failed`, and retry next tick.

### Step C: launcher (login node, via SSH) [V]

`scripts/submit_citrus_session_import_bsub.sh`:

- **Submit-once gate.** If `log_dir/bsub_submissions/by_marker/<key>.job` is non-empty, it prints `already_submitted=1` and the old `job_id`, then exits 0 (`:116-136`). Otherwise `bjobs -a -J citrus_import_<key>` checks for a live job; if one exists, the launcher records it and exits (`:137-182`). An unparseable `bjobs` result exits 1 so the poller retries.
- **Run dir and job script.** Creates `RUN_DIR=log_dir/bsub_submissions/citrus_import_<UTC>_<session>_<key>/` and writes the job script `run_citrus_session_import.sh` (`:184-274`).
- **Submission.** `bsub -J citrus_import_<key> -n 1 -W 4:00 -R rusage[mem=16G] -oo RUN_DIR/%J.out -eo RUN_DIR/%J.err bash <job script>` (`:277-319`; defaults at `:8-10`). It records `by_marker/<key>.job`.
- **Retired flags.** `--register`, `--registry` and `--writer-host` exit 2 (`:64-67`). `--no-register` is a no-op (`:63`).

### Step D: LSF import job (compute node) [V]

- **Job script command:** `<repo>/scripts/py -m fisheye.utils.run_citrus_session_import <session_dir> --dest-root /groups/.../recordings --run-dir RUN_DIR/workflow-<job>-<attempt> --apply`.
- **What the job script writes:**
  - stdout/stderr go to `<session>.<job>.<attempt>.payload.{out,err}`;
  - then `<session>.<job>.status.txt` with `payload_returncode=` and paths (`launcher :201-274`);
  - exit code = payload rc.
- `run_citrus_session_import` → `fisheye.utils.citrus_transfer_parent_workflow.run_transfer_parent_workflow` → `fisheye.intake.import_delivery` (`src/fisheye/utils/run_citrus_session_import.py:33-65`; `src/fisheye/intake/importing.py:500-675`).

**Order of operations inside `import_delivery`** (`importing.py:1-26, 540-675`):

1. **Resolve the exact plan without writing** (`_resolve_plan`, `:393-438`). Sources, in order:
   - the durable `recordings/.transfer_intake/<sha>/organization_state.json` plan;
   - an explicit resume plan;
   - a fresh `build_transfer_organization_plan(session_dir)`.

   Layout must be `rolling_clips` or `single_video`. Other inputs are refused.
2. **Check intent and admission.** `plan_recording_only` requires one `recording_intent` per transfer (`delivery.py:198-206`). `require_workstation_admission` refuses the retired job mode or a contract conflict (`delivery.py:176-195`).
3. **Take the delivery lock** `recordings/.transfer_intake/<sha>.workflow.lock` (NFSv4 flock) **before any side effect**, or raise `IntakeHeld` (exit 75) (`delivery.py:295-332`; `importing.py:579`).
4. **Reserve outputs.** Create the run dir, reserve `citrus_session_import.status.json` with O_EXCL, and write `organization_plan.json` (`:581-585`).
5. **Organize.** `prepare_transfer_parent_recordings` hard-links staging into `recordings/<session>_Cam<serial>/{cams,raw,derived,zarr,recording_manifest.json}` and writes durable state (`reserved` → `materialized`).
6. **Producer-commit check.** `_require_one_producer_commit` refuses mixed producer commits (`:251-289`).
7. **Import each parent.** `import_parents` runs up to 4 parents in parallel through `import_recording_analysis.process_recording_import` (`:111-209`). The per-parent steps, with their `failed_step` names (`src/fisheye/utils/import_recording_analysis.py:1508-1790`), are:
   - `preflight_gate`
   - `recording_import_preflight` / `recording_import_sealed`
   - `ensure_analysis_archive`
   - `import_video_metadata`
   - `import_acquisition_frame_clock`
   - `import_experiment_setup`
   - `import_stimulus_to_zarr` (unified native H5 reference)
   - `unified_h5_recording_identity`
   - `zebrobot_subject_reference`
   - `consolidate_current_source_publication`
   - `recording_import_receipt`
8. **Duplicate-fish check.** `_require_distinct_individual_fish` refuses one fish in two arenas (`:347-377`).
9. **Retire staging.** `finalize_transfer_staging` (state `retiring` → `complete`) unlinks the staged files, which leaves the staging folder empty. The status JSON is published with `status=complete`, `import_complete`, `zarr_paths`, `import_receipts` and `probe_import` (`:596-675`).

**Outputs** (example: delivery `2026_11_06_14_17_17`):

- `recordings/<session>_Cam20100{93..96}/zarr/<session>_Cam<serial>_analysis.zarr`, one per camera;
- `recordings/.transfer_intake/<sha>/organization_state.json`;
- `.transfer_intake/<sha>.{lock,workflow.lock,register.lock}`.

**Completion markers:**

- durable state `status=complete`;
- the import receipts inside each Zarr;
- the status JSON. The poller ledger itself does not change at this step.

**Measured cost** (from the memos and status files): about 17–20 min per 4-camera delivery at `-n 1`/16 GB. Most of it is verification hashing of unattested CSV/JSONL files (`docs/design/2026-11-05-intake-verify-once-memo/README.md:8-28`; `docs/design/2026-11-06-.../README.md:8-13`).

### Step E: registrar (ws1, same cron line) [V]

- **Entry point:** `scripts/py -m fisheye.utils.register_completed_imports --config ~/.palette/citrus_v2_poller.json [--dry-run]` (`src/fisheye/utils/register_completed_imports.py:424-445`).
- **Preconditions:**
  - `writer_host` must equal this host (`intake/registration.py:63-78, 108-112`);
  - it then takes `state_dir/registrar.lock`.
- **Per `*.submitted` key** (`:290-355`):
  - **Terminal files present** (`.registered`, `.import_failed`, `.registration_refused`, `.attached_unresolved`): skip. For `.registered`, try the staging `rmdir`.
  - **No status JSON yet:**
    - job not ended: log `pending`;
    - job ended (`*.status.txt` exists, or the `<job>.out` "Resource usage summary" footer) with payload rc 75: resolve as attached (`:204-263`);
    - job ended otherwise: write `.import_failed`.
  - **Status JSON not `complete`:** write `.import_failed`. It is never retried here.
  - **Status `complete`:** call `register_delivery(snapshot_sha)` (`:180-188, 358-400`).
- **`register_delivery`** (`src/fisheye/intake/registration.py:148-244`):
  - re-checks admission and refuses synthetic data;
  - takes `.transfer_intake/<sha>.register.lock`;
  - runs `probe_import` and `probe_register`, and stops early if the delivery is already registered;
  - calls `shadow_synchronize_recording_imports` once for all Zarrs (one backup, all-or-nothing);
  - maps a producer-commit mismatch to exit 65 `registrar_commit_mismatch` and a newer registry schema to 65 `registry_schema_newer_than_code`;
  - re-probes and requires `verdict=true`.
- **Outcome files:**

  | Outcome | File | Retried? |
  |---|---|---|
  | Registered | `<key>.registered` (`datasets` map, `registered_utc`) | — |
  | Retryable failure | `<key>.registration_failed` | yes, next tick |
  | Deterministic refusal | `<key>.registration_refused` | no, terminal |

- **Cleanup.** After registration, a non-recursive `rmdir staging/<delivery>` (`:266-287`).
- **What marks it done:**
  - registry rows in `recording_import_receipt_bindings` and the dataset tables. This is what `probe_register` reads (`discovery.py:157-184`; `probes.py`);
  - `<key>.registered`;
  - the log line `registered key=... datasets=[...]`.

**Observed timeline** for 2026_11_06_14_17_17, from `citrus_v2_registrar.log` [V]:

- submitted 20:55Z;
- "pending" until 21:15Z;
- registered 21:15:51Z;
- staging folder removed at the same moment.

### Step F: definition of done [V]

- `scripts/py -m fisheye.intake probe-import <sha> --destination-root ...` and `probe-register <sha> [--registry ...]` are read-only.
  - They exit 0 for a true verdict and 1 for false.
  - They print one JSON document with `evidence_digest` and `producer_git_sha` (`src/fisheye/intake/__main__.py:204-234`; `probes.py:1-12`).
- These probes, not the ledger files, are the authority.

---

## 2. Recording kinds and layouts

| Kind | How it is identified | Path through intake | Status |
|---|---|---|---|
| Transfer-v2, `rolling_clips` or `single_video` layout | `snapshot.recording_layout`; `TRANSFER_PARENT_LAYOUTS` (`recording_transfer_snapshot.py:132`) | Same automated path. Both are stored as clip collections. | Live [V]. Example: 2026_11_06 was `single_video`. |
| Unified Citrus H5 payload | `recording_payload_kind=citrus_h5` (any `.h5`/`.hdf5` in the snapshot refs, `recording_transfer_snapshot.py:1499-1503`) | Stimulus import writes `stimulus_runs/unified_native_*` as a sealed reference to the H5, not a copy. Subject and setup come from the H5. | Live [V] |
| Video-only transfer-v2 | `recording_payload_kind=video_only` | Same automated path, no H5 binding | Accepted by `check_marker` [V]. No recent live example inspected. |
| `recording_intent=stimulus_experiment` vs `recording_only` | per-parent context; must be uniform per transfer (`delivery.py:198-206`) | `recording_only` skips stimulus import (`require_stimulus=False`, `importing.py:141-150`). A bound Citrus observation on a recording_only parent is refused (`recording_transfer_snapshot.py:629-645`). | [V] |
| `data_origin=synthetic` | parent context | Imports, but is **never registered** in the canonical registry. It can register only into an isolated registry with `--allow-synthetic-isolated-registry` (`delivery.py:209-227`). | [V] |
| Legacy (non-unified) H5 inside transfer-v2 | — | Refused (exit 65; `outcomes.py:422`). Decided by Jeremy 2026-10-07. | [V] |
| Legacy v1 marker (`citrus.transfer_completion_marker.v1`) | marker schema | Ignored by poller and discovery. 65 remain in staging, all 2026-03 → 2026-08. | [V] |
| Job-mode (retired) deliveries | `admission_contract.registry_path` set | `discover` reports `legacy_mode`. `import`/`register` refuse 65. Finished only by hand on ws1 (`delivery.py:9-40`). | [V] |
| Crops (Orange acquisition crop streams, `cams/acquisition/external_crop_recorder/*_crop_external.mp4`) | part of a transfer-v2 parent | Organized and ledgered with the parent. Sync-sample/GOP contradictions refuse (one historic `.import_failed`, key b8217a31). | [V] |
| Orange realtime products (yolo/pose event logs) | `recording_session.json` `realtime_products` | Validated, placed per camera, recorded in Zarr and registry (`shared/orange_realtime_products.py`, `registry/realtime_products.py`; design `2026-10-09-realtime-products-intake`) | [V] that the code exists |
| Crop-only + registered context (Orange `registered_context_and_moving_crops`) | — | **No code**: no hit in `src/`. | Not implemented [V]. Memory says "Palette owes answers". |
| Multi-fish / dish groups | subject record `subject_type`, `member_fish_ids` | Intake records the dish group and refuses a fish repeated across arenas (`importing.py:292-377`). No multi-fish tracking exists anywhere downstream. | [V] |
| Manual video-only training Zarr | `fisheye.utils.intake_video_only_recording <mp4> --recording-id ... [--register --registry]` | Not part of the automated path. It writes a *training* Zarr with operator-typed metadata. `--register` opens `Registry(path).scan_zarr` directly (`intake_video_only_recording.py:642-649`), **bypassing the shadow gateway**. | [V]. The single-writer design (`README.md:81`) says it should route through the gateway; the code does not. |
| Old organizer (`scripts/organize_staging.sh`) | — | Deleted in 4cc1fb0a "make transfer-v2 the only way new recordings enter". The untracked v1 `~/bin/citrus_staging_marker_poller.sh` still exists but is not in cron. | [V] |

---

## 3. Refusal and failure modes, how they surface, and recovery

**Exit-code contract** (`src/fisheye/intake/outcomes.py:320-339`):

| Code | Meaning | Handling |
|---|---|---|
| 0 | done; the probe is true | — |
| 65 | refused; deterministic | not retried |
| 75 | held by another live job | attached |
| 1 | retryable | retried |

- **Deterministic organizer invariants:** `outcomes.py:381-423`.
- **Deterministic per-parent import steps:** `outcomes.py:430-435`.

**No email, no alerting** [V].

- Intake, flow and the launcher contain no mail code.
- The crontab has no `MAILTO`, and all output is redirected to `~/.palette/logs/*.log`.
- Every failure is visible only in the logs, ledger files or `refused.json`.
- The `~/.palette/email_outbox/` messages about new recordings were sent by agents by hand (`fisheye.utils.send_email`).

| Failure | Where it surfaces | Recovery |
|---|---|---|
| Malformed v2 marker / snapshot digest mismatch | `citrus_v2_poller.log`: `refused marker=<path>: <reason>`, repeated every tick | The producer re-seals. Palette never edits staging. |
| bsub/ssh failure | `<key>.failed` + log `submission failed rc=...; will retry` | Automatic next tick (`poller.py:156-163`). Launcher is idempotent via `by_marker` + `bjobs` (`launcher :116-182`). |
| Job ends without status JSON / with an unreadable one | Registrar writes `<key>.import_failed` (`register_completed_imports.py:310-339`) | Manual. See procedure R1. |
| Import refused (65) or failed (1) | `<key>.import_failed`. The status JSON holds `error` and per-parent `failed_step`. Payload logs are in `RUN_DIR/*.payload.err`. | Manual R1. A real example: four 2026-10-09 deliveries with `plan_refused: ... yolo_events.jsonl digest differs from the sealed inventory` (producer bug; re-sealed as `_resealed`, originals held). |
| Held (75): another job holds the `.workflow.lock` | Registrar `attached:` log, then `<key>.attached_pending`. After 12 ticks or 6 h, `<key>.attached_unresolved`. | The NFS lease frees the lock about 90 s after a dead holder. Then manual R1. |
| `delivery_producer_commit_mismatch` (65) | status JSON | Finish from a deployment at the commit named in `receipt_producer_git_shas` (`importing.py:279-289`). |
| `delivery_duplicate_individual_fish` (65) | status JSON `repeated_fish` | A metadata correction upstream (MetaZebrobot/Citrus). The as-recorded Zarrs stay. Staging is not retired. |
| `registrar_commit_mismatch` (65) | `<key>.registration_refused` with `receipt_producer_git_sha` | Delete `<key>.registration_refused`, then run `scripts/py -m fisheye.intake register-delivery <sha> --config ~/.palette/citrus_v2_poller.json --destination-root /groups/.../recordings` **from `~/.palette/deployments/ops-<that sha>`** (`intake/__init__.py:19-32`; `registration.py:10-17`). |
| `registry_schema_newer_than_code` (65) | `.registration_refused` | Register from a newer deployment. Avoid it by draining before re-pinning (`pin-check`). |
| Registration error (I/O, held register lock) | `<key>.registration_failed` | Automatic retry each tick. |
| Synthetic delivery | `.registration_refused` | By design. |
| Legacy job-mode delivery | 65 `legacy_job_mode_delivery` | Manual 3-step procedure in `delivery.py:21-40`. |
| **Kerberos ticket expiry on ws1** | Python tracebacks `OSError: [Errno 127] Key has expired: '/groups/.../.processing_state_v2'` in both logs. 228 poller and 228 registrar failures under pin ops-c7bcd0a8 (roughly 19 h of ticks, last around 2026-11-12 17:20 local). The poller log has no timestamps, so the exact window is unknown. | Intake is silently down until the ticket is renewed. No alerting exists [V]. The renewal mechanism is unknown [I]: `klist` shows a 10 h ticket. |
| Registrar `PermissionError` on `registrar.lock` | log (seen after a reboot) | Transient. |
| A pin moved while deliveries are in flight | `registrar_commit_mismatch` | Prevented by the re-pin script's in-flight check (§4.3). |
| Stale `by_marker/<key>.job` | Launcher returns the old finished job instead of resubmitting | Delete `by_marker/<key>.job` when deliberately resubmitting (`launcher :116-119`; runner design §6.3 notes a 2026-10-11 incident). |

**R1: resubmitting an `.import_failed` delivery on the cron path.** Inferred from the code plus the log history: the same keys were resubmitted on 10-19, 10-28 and 11-04 under new pins.

1. Fix the cause. This usually means a new Palette commit and a re-pin, or a producer re-seal.
2. The marker must still be in staging. Retirement happens only after a successful import.
3. Remove, for that key:
   - `state_dir/<key>.import_failed`;
   - `state_dir/<key>.submitted`;
   - `log_dir/bsub_submissions/by_marker/<key>.job`.

   You may leave `<key>.claimed`; the poller then logs "retrying unfinished claim" and resubmits.
4. On the next tick the poller submits a fresh job with a new RUN_DIR. `import_delivery` resumes from durable state, and the registrar then registers it.

There is no tracked script for this. It is head knowledge and a skill candidate.

---

## 4. Manual operations

### 4.1 Run intake for one delivery by hand [V]

**Dry-run what the poller would do (ws1):**

```
cd ~/.palette/deployments/ops-<pin> && scripts/py -m fisheye.utils.citrus_transfer_v2_poller --config ~/.palette/citrus_v2_poller.json --dry-run
```

**Submit one import (login node, from the pinned `/groups` worktree):**

```
ssh login1-citrus-poller 'cd /groups/.../palette-worktrees/intake-<pin> && scripts/submit_citrus_session_import_bsub.sh --session-dir /groups/.../staging/<delivery> --marker-key <key> --log-dir /groups/.../staging/.processing_logs_v2/bsub_submissions [--dry-run|--job-dry-run]'
```

- `--dry-run` prints the bsub command.
- `--job-dry-run` submits a planning-only job.
- `--resume-transfer-plan PATH` replays an exact saved plan.
- **Warning:** this bypasses the poller ledger, so the registrar will not see the job. Register by hand afterwards, or use the poller's claim key and write `.submitted` (not recommended).

**Lower-level CLI** (`src/fisheye/intake/__main__.py:173-210`; stdout is one JSON document):

```
scripts/py -m fisheye.intake discover --staging-dir S --destination-root R --registry REG
scripts/py -m fisheye.intake import-delivery <sha> --run-dir NEW --staging-dir S --destination-root R      # on LSF
scripts/py -m fisheye.intake register-delivery <sha> --config ~/.palette/citrus_v2_poller.json --destination-root R   # ws1, from ops-<producer sha>
scripts/py -m fisheye.intake probe-import|probe-register <sha> --destination-root R
```

**Caveat** (from the memory notes): an interactive ws1 shell has had `PALETTE_RECORDINGS_ROOT=/nvme1/recordings`. Always pass `--destination-root`. `/nvme1` is now refused (65) rather than used.

### 4.2 Check status [V]

- **Logs:**
  - `tail ~/.palette/logs/citrus_v2_poller.log`: submissions and refusals. No timestamps; "legacy v1 markers ignored: 65" every 5 minutes.
  - `~/.palette/logs/citrus_v2_registrar.log`: timestamped; quiet when idle.
- **Ledger:** `ls /groups/.../staging/.processing_state_v2/`. Today: 20 claimed, 20 submitted, 16 registered, 4 import_failed (all historic 2026-10-09 deliveries).
- **Per-job evidence:** `.processing_logs_v2/bsub_submissions/citrus_import_*_<key>/`:
  - `<job>.out` / `.err`;
  - `*.status.txt`. **Note:** its `started_at` is written *after* the payload, so it is really the end time (`launcher :248-266`);
  - `workflow-*/citrus_session_import.status.json`.
- **Durable state:** `recordings/.transfer_intake/<sha>/organization_state.json`, plus the lock-file holder JSON.
- **Verdicts:** `fisheye.intake probe-import` / `probe-register`, or `discover`.
- **Runner view:** `scripts/palette_flow.sh status intake --config ~/.palette/flow_intake.json`, NFS-only (`src/fisheye/flow/intake.py:503-549`). It shows only runner deliveries; today that is the four holds.

### 4.3 Re-pin (move intake to a new commit) [V; the procedure lives in untracked files]

1. **Deploy the LSF side.**

   ```
   scripts/deploy_palette_cluster_worktree.sh --branch <deploy-branch> --destination /groups/.../palette-worktrees/intake-<sha>
   ```

   It pushes and creates a detached, locked worktree. It verifies `fisheye.__file__` and runs `fisheye.utils.check_intake_runtime` on `login1-citrus-poller` (`deploy_palette_cluster_worktree.sh:354-358`).
2. **Create the ws1 worktree.** `~/.palette/deployments/ops-<sha>` is a locked, detached `git worktree` of `~/gitrepos/palette`. **No tracked script creates it** [I: `git worktree add --detach` + `git worktree lock`].
3. **Prepare the new files.**
   - `~/.palette/citrus_v2_poller.<sha>.json`, with `submit.repo` → `intake-<sha>`;
   - `~/.palette/crontab.<sha>`, with the `cd` → `ops-<sha>`.
4. **If the target adds registry migrations,** run `scripts/palette_flow.sh pin-check intake --config ~/.palette/flow_intake.json --to-ops ops-<sha> --to-lsf intake-<sha>`. It refuses (65) until older imports are registered (`flow/intake.py:450-496`).
5. **Swap.** Run `~/.palette/repin/install_repin_v2.sh <sha>` (untracked). It:
   - takes `poller.lock` and `registrar.lock` (900 s wait);
   - refuses if any `<key>.submitted` lacks a terminal file;
   - backs up the live crontab and config to `*.live-before-<sha>`;
   - installs both, verifies by diff/cmp, and auto-restores on failure.

   Its log goes to `~/.palette/repin/install_repin_<sha>.log`. The last swap was 80e4f2fb at 16:12:27Z on 2026-11-17.
6. **Keep old deployments.** Old `ops-*` deployments are kept because registration must run at a receipt's producer commit. There are 40+ `ops-*` and many `intake-*` worktrees.
7. **Coordinate.** Memory notes say re-pins are coordinated with peer agents and need Jeremy's approval. Never pipe into `crontab -`.

### 4.4 Roll back [V/I]

- Run `install_repin_v2.sh <previous sha>`. The previous `crontab.<sha>` and `citrus_v2_poller.<sha>.json` are kept. The current rollback is 8f961c82, according to the memory notes.
- Or reinstall `~/.palette/crontab.live-before-<sha>` and `citrus_v2_poller.live-before-<sha>.json` under the same locks.
- **Caveat:** a rollback across a format change can be unsafe. One example is b9a49c43, which rejects v2 frame clocks.

---

## 5. Automated vs manual, and where the chain stops

**Automated today** [V]:

- marker discovery;
- LSF submission (idempotent);
- import, organize and staging retirement;
- writer-host registration;
- staging `rmdir`;
- retry of submission and registration errors.

**Manual today:**

- every terminal failure: `.import_failed`, `.registration_refused`, `.attached_unresolved`;
- re-pin and rollback (untracked scripts);
- creating ops-worktrees;
- Kerberos and log monitoring;
- the legacy job-mode and video-only tools;
- notifying collaborators (manual emails);
- the runner handover.

**Where the chain stops.** It stops after `register_delivery`.

- Code proof:
  - `workflows/intake.smk:38-40`: `rule all` targets only `register.done.json`, and there is no downstream rule;
  - the registrar ends at `_remove_empty_staging_folder` (`register_completed_imports.py:394-400`);
  - `run_citrus_session_import.py:11` says it "does not run detect, refine, crops, keypoints, or masks".
- **No hook, sentinel consumer or planner** reads `<key>.registered`, `register.done.json` or new `recording_import_receipt_bindings` rows. A grep for post-intake triggers finds nothing.
- Downstream planners need operator inputs. Examples:
  - `fisheye.cluster.whole_recording_analysis`: `--manifest`, `--run-label`, `--run-root`, `--model-set-id`, `--model-run-id`, `--model-input-contract` (`:1196-1238`);
  - `native_detection_campaign`: `--manifest`, `--detection-set-id`, `--detection-run-id` (`:386-400`);
  - also `arena_geometry_campaign`, `clipped_inference` and `whole_video_detection` in `src/fisheye/cluster/`.
- **What would come next** (from runner design §8 step 5, `docs/design/2026-10-07-workflow-runner/README.md` §8; the order is the design's, not executed):
  1. arena geometry / dish mask;
  2. detect;
  3. refine;
  4. crop / flat ROI cache;
  5. keypoints;
  6. subject masks;
  7. kinematics / analysis workflow.

  §8 says this "needs a separate decision about which recordings are eligible".
- **Memory note (2026-11-15):** all 52 unified recordings hold only intake groups and have no detect/track analytics. The registry has no semantic-hash rows for them.
- **Natural trigger points for a future recipe:**
  - the `register.done.json` sentinel (runner path), or `probe_register` true;
  - an eligibility filter on `recording_intent`, `recording_payload_kind`, `data_origin=acquired` and protocol.

  The planned `recording_analysis.smk` does not exist.

---

## 6. The Snakemake design: implemented vs designed

**Implemented on main** [V]:

- `workflows/intake.smk` (60 lines):
  - plan at DAG-build time via `fisheye.flow.intake plan`;
  - rules `import_delivery` (LSF via `fisheye.flow.lsf`, `lsf_jobs=1`) → `register_delivery` (local, `registry_writer=1`);
  - sentinels at `<flow_root>/intake/<sha>/{import,register}.done.json`.
- `scripts/palette_flow.sh` with `run | dry-run | status | pin-check`:
  - flock per workflow;
  - snakemake from the `palette-flow` env (Snakemake 9.27.0 per the log);
  - flags `--retries 0 --keep-going --rerun-triggers mtime --nolock`.
- `fisheye.flow.intake` (`plan`, `import`, `register`, `status`, `pin-check`, `adopt-ledger`):
  - retry cap of 3, after which it writes `refused.json` (`:86-114`);
  - registration runs from `ops-<producer sha>` (`:310-314, 361-403`);
  - NFS negative-cache wait (`:317-358`).
- `fisheye.flow.lsf`:
  - SSH `bsub`;
  - heartbeat, `result.json` and `exit_code` evidence;
  - a `bjobs` cache refreshed at most every 300 s.
- `fisheye.flow.adopt_ledger`: dry-run by default.
- `fisheye.flow.config`.
- Tests: `test_flow_intake.py`, `test_flow_adopt_ledger.py`, and the snakefile lint test cited in `intake.smk:7`.

**Installed** [V]:

```
*/10 * * * * cd ~/.palette/deployments/ops-0c7c4823 && scripts/palette_flow.sh dry-run intake --config ~/.palette/flow_intake.json ... # palette_flow_intake_shadow
```

- It runs as a **dry-run only**, from a **2026-10-11 pin** that is 5 weeks stale.
- Its `lsf_repo` is `intake-0c7c4823`.
- Output: `rule all` with nothing to drive, plus "not driving ... refused" for 3 hand-written holds every tick. There are 4 holds under `/groups/.../logs/palette_flow/intake/`: 5ea8847f, 8aedb4dd, e90d39eb and e15446de.
- `palette_flow_intake_shadow.log` is 42 MB and 540k lines, with 5572 controller starts.

**Designed but not built** [V, absent from code]:

- `fisheye.flow.run_job`, `fisheye.flow.probes`;
- `palette-flow resume | reconcile | report`. Exit criterion 4, "`palette-flow reconcile intake` reports zero drift", cannot be run;
- `workflows/profiles/`, `plan_executor.smk` (slice 2), `recording_analysis.smk` (step 5);
- the status web page.

**Handover not done.** Per design §6.3, the remaining steps are:

1. comment out the poller cron;
2. `adopt-ledger` dry-run report to Jeremy;
3. `--apply`;
4. switch the shadow line from `dry-run` to `run`.

None has happened. The exit criteria in §6.4 (kill tests, a real delivery with no agent involved) are not recorded as met.

**Docs contradicted by code or live state:**

- **`docs/design/2026-10-07-workflow-runner/README.md:3`** says "Nothing is implemented, and no runner has been installed". Both are false.
  - §6.1 says `import_delivery [LSF short, 1 core, 4 GB, 1h]`; the config and launcher use 16 GB and 4:00.
  - §6.2 says cron runs `palette-flow run intake`; it is actually `dry-run`.
  - §4 cites a `select[hname==…]` writer pin in the intake launcher; it no longer exists.
  - §6.1 says import passes `--resume-transfer-plan`. The code instead lets `import-delivery` load `state["plan"]` itself and passes `--staging-dir` (`flow/intake.py:273-278`). The code is better; the doc is stale.
- **`docs/design/2026-10-07-intake-single-writer/README.md:3,193-208`** says "rollout step 1 in progress", and its table says steps 3-6 "not started". In fact `fisheye.intake` (step 3) is merged and live.
- **`docs/design/2026-11-05-intake-verify-once-memo/README.md:3`** and **`2026-11-06-...memo/README.md:3`** say "not merged, not deployed". Both are on main (4e7c46cf, eb44145c), and the 11-06 memo itself says #430 was live on 45b1ac30.
- **`citrus_transfer_v2_poller.py:21-23`** says installation is a "separate, user-authorized step". It is installed.
- **`intake_video_only_recording --register`** writes the canonical registry directly. The single-writer design says it routes through the gateway.

---

## 7. Proposed skills

### 7.1 `palette-intake-status`

- **When to use:** "did recording X arrive / import / register?", or "is intake healthy?"
- **Prerequisites:** ws1 shell; a valid Kerberos ticket (`klist`).
- **Commands:**
  - `crontab -l | grep palette_citrus_v2_intake` (pin);
  - `tail -50 ~/.palette/logs/citrus_v2_{poller,registrar}.log`;
  - `grep -c 'Key has expired' ...`;
  - `ls /groups/.../staging/.processing_state_v2 | sed 's/.*\.//' | sort | uniq -c`;
  - per key: `cat <key>.claimed` (gives `snapshot_id`), then the newest `bsub_submissions/citrus_import_*_<key>/workflow-*/citrus_session_import.status.json`;
  - `cd ~/.palette/deployments/ops-<pin> && scripts/py -m fisheye.intake probe-register <sha> --destination-root /groups/.../recordings`;
  - `... discover --staging-dir ... --destination-root ... --registry <canonical>`.
- **Verification:** `probe-register` verdict is true and `<key>.registered` exists.
- **Common failures:**
  - Kerberos expiry, which shows up as Python tracebacks in the logs;
  - a key stuck "pending" because the job is still queued;
  - an ambiguous run dir.

### 7.2 `palette-intake-import-one` (manual or re-run import)

- **When to use:** import a delivery outside the poller, or retry after a fix.
- **Prerequisites:**
  - the sealed marker is still in staging, or durable state exists;
  - a pinned, clean `intake-<sha>` worktree;
  - `check_intake_runtime` passes.
- **Commands:** the launcher with `--dry-run`, then a real submit (§4.1). For a ledger-tracked retry, follow R1 (§3).
- **Verification:** status JSON `status=complete`; `probe-import` is true.
- **Common failures:**
  - a stale `by_marker` record returns the old job;
  - exit 75 because the delivery is held;
  - deterministic 65 refusals (see `outcomes.py:381-435`);
  - `/nvme1` destination root.

### 7.3 `palette-intake-register-delivery`

- **When to use:** a delivery imported but not registered, or `.registration_refused` with `registrar_commit_mismatch`.
- **Prerequisites:**
  - on ws1 (writer host);
  - `ops-<receipt producer sha>` exists;
  - registry backup health (`scripts/backup_palette_registry.sh`; AGENTS rule).
- **Commands:**

  ```
  cd ~/.palette/deployments/ops-<producer sha> && scripts/py -m fisheye.intake register-delivery <sha> --config ~/.palette/citrus_v2_poller.json --destination-root /groups/.../recordings
  ```

  Afterwards, clear `<key>.registration_refused` so the registrar's bookkeeping converges [I: or write `.registered` by letting the registrar re-run].
- **Verification:**
  - `probe-register` is true;
  - `scripts/py -m fisheye.utils.registry_integrity --registry <canonical>`.
- **Common failures:**
  - wrong deployment (65);
  - `registry_schema_newer_than_code`;
  - an NFS negative-cache delay right after import (wait about 60–180 s).

### 7.4 `palette-intake-triage-refusal`

- **When to use:** `.import_failed`, `.registration_refused`, `.attached_unresolved` or a runner `refused.json` appears.
- **Prerequisites:** read-only access.
- **Commands:**
  - read the ledger file;
  - read the status JSON `error` and `parents[].failed_step`;
  - read `*.payload.err`;
  - classify against `outcomes.py`. The categories are: producer defect (re-seal), Palette bug (fix, then re-pin, then R1), metadata defect (duplicate fish, subject), or held/legacy.
- **Verification:** a written diagnosis plus the chosen recovery path.
- **Common failures:**
  - mistaking "pending" for failure;
  - superseded originals and their `_resealed` successors organize to the same `recordings/<session>_Cam*`, so a hold must stay on the original.

### 7.5 `palette-intake-repin` (and rollback)

- **When to use:** moving live intake to a new main commit.
- **Prerequisites:**
  - CI green on the target commit;
  - Jeremy's approval;
  - peer agents notified;
  - nothing in flight.
- **Commands:**
  - the deploy helper (LSF side);
  - create and lock `ops-<sha>`;
  - write `crontab.<sha>` and `citrus_v2_poller.<sha>.json`;
  - `pin-check` if the target adds migrations;
  - `~/.palette/repin/install_repin_v2.sh <sha>`.
- **Verification:**
  - `crontab -l` diff;
  - the config's `"repo"`;
  - the first clean tick in the poller log.
- **Rollback:** `install_repin_v2.sh <old sha>`.
- **Common failures:**
  - a tick racing the swap;
  - a mismatched crontab and config;
  - a target that cannot read the clock or formats produced by the newer pin;
  - deleting an `ops-*` that receipts still name.
- **Note:** this skill should first move `install_repin_v2.sh` into the repo, since today it is untracked.

### 7.6 `palette-intake-health` (could merge into 7.1)

- **When to use:** a daily or watchdog check.
- **Checks:**
  - Kerberos ticket validity;
  - the log mtime advancing;
  - no tracebacks since the last check;
  - no unresolved terminal ledger files;
  - staging has no v2 marker older than N hours without `.submitted`.
- **Gap:** this is the alerting the system lacks.

### 7.7 `palette-flow-intake-runner` (planned)

- **When to use:** shadow inspection now; the handover later.
- **Commands:**
  - `scripts/palette_flow.sh dry-run|status intake --config ~/.palette/flow_intake.json`;
  - `scripts/py -m fisheye.flow.intake adopt-ledger --config ... [--apply] [--abandon SHA:REASON]`.
- **Prerequisites for the handover:**
  - update `flow_intake.json` to the live pin. It is stale at 0c7c4823;
  - pause the poller cron;
  - Jeremy reviews the report.
- **Common failures:**
  - `registry_error` in plan;
  - a missing producer deployment, which becomes a retry-cap hold.

### 7.8 `palette-intake-legacy-manual` (low priority)

- **Covers:** job-mode deliveries (`delivery.py:21-40`) and `intake_video_only_recording`.
- **Warning:** the video-only `--register` writes the registry directly. Prefer not to use it on the canonical registry.

---

## 8. Mermaid contribution

**Legend:**

- solid arrow = automated today;
- `-.->` = manual;
- `==>` = planned or designed only.

```mermaid
flowchart LR
  subgraph Rig["Rig / producer"]
    SEAL["Citrus/Orange sealer<br/>staging/&lt;delivery&gt;/_citrus_transfer_complete.json"]
  end
  subgraph WS1["delahantyj-ws1 (writer host, no bsub)"]
    CRON["cron */5 palette_citrus_v2_intake<br/>ops-&lt;pin&gt;"]
    POLL["citrus_transfer_v2_poller<br/>state_dir/&lt;key&gt;.claimed/.submitted"]
    REG["register_completed_imports →<br/>fisheye.intake.register_delivery<br/>&lt;key&gt;.registered"]
    REGISTRY[("palette_registry.sqlite<br/>receipt bindings + datasets")]
    RMDIR["rmdir empty staging folder"]
    SHADOW["cron */10 palette_flow dry-run intake<br/>(ops-0c7c4823, shadow)"]
    REPIN["install_repin_v2.sh<br/>(untracked)"]
  end
  subgraph LSF["Janelia LSF"]
    LAUNCH["login1: submit_citrus_session_import_bsub.sh<br/>by_marker/&lt;key&gt;.job"]
    JOB["bsub job: run_citrus_session_import →<br/>fisheye.intake.import_delivery"]
    ZARR[("recordings/&lt;session&gt;_Cam*/zarr/*_analysis.zarr<br/>+ .transfer_intake/&lt;sha&gt;/organization_state.json")]
  end
  OPS(("Operator / agent"))
  DOWN["Downstream planners<br/>arena geometry, detect, refine, crops,<br/>keypoints, masks, analysis"]
  RUNNER["intake.smk run (handover)"]
  RECIPE["recording_analysis.smk"]

  SEAL --> CRON
  CRON --> POLL
  POLL -->|"ssh"| LAUNCH
  LAUNCH -->|"bsub"| JOB
  JOB --> ZARR
  JOB -->|"status JSON"| REG
  CRON --> REG
  REG --> REGISTRY
  REG --> RMDIR
  SHADOW -.->|"reads only"| ZARR
  OPS -.->|"triage .import_failed / R1 retry"| POLL
  OPS -.->|"register at producer commit"| REG
  OPS -.->|"re-pin / rollback"| REPIN
  REPIN -.-> CRON
  OPS -.->|"--manifest, model ids"| DOWN
  REGISTRY -.->|"manual selection"| DOWN
  SHADOW ==>|"adopt-ledger, then dry-run→run"| RUNNER
  RUNNER ==>|"replaces poller+registrar"| REG
  RUNNER ==>|"register.done.json"| RECIPE
  RECIPE ==> DOWN
```

**Edge classification:**

- **Automated today:**
  - sealer → cron;
  - cron → poller → login1 launcher → LSF job → Zarr/state;
  - job status → registrar → registry → staging rmdir.
- **Manual:**
  - every terminal-failure recovery;
  - registration at a non-current producer commit;
  - re-pin and rollback;
  - all downstream analysis (no edge from registry to downstream exists in code).
- **Planned:**
  - runner handover;
  - `recording_analysis.smk` triggered by `register.done.json`;
  - an eligibility rule for which recordings enter analysis.

---

## Key file references

| Path | Role |
|---|---|
| `src/fisheye/utils/citrus_transfer_v2_poller.py` | poller |
| `scripts/submit_citrus_session_import_bsub.sh` | launcher |
| `src/fisheye/utils/run_citrus_session_import.py` → `src/fisheye/utils/citrus_transfer_parent_workflow.py` → `src/fisheye/intake/importing.py` | job payload |
| `src/fisheye/utils/register_completed_imports.py` → `src/fisheye/intake/registration.py` | registrar |
| `src/fisheye/intake/{discovery,delivery,probes,outcomes,__main__}.py` | intake library and CLI |
| `workflows/intake.smk`, `scripts/palette_flow.sh`, `src/fisheye/flow/{intake,lsf,config,adopt_ledger}.py` | runner |
| `~/.palette/citrus_v2_poller.json`, `~/.palette/flow_intake.json` | live configs |
| `~/.palette/repin/install_repin_v2.sh` | re-pin script (untracked) |
| `~/.palette/logs/` | logs |
| `/groups/.../staging/.processing_state_v2/`, `/groups/.../staging/.processing_logs_v2/bsub_submissions/` | ledger and job evidence |
| `/groups/.../logs/palette_flow/` | runner state |
