---
name: palette-intake-status
description: Check whether a recording delivery arrived, imported and registered in Palette, and whether the automatic intake on delahantyj-ws1 is healthy. Use for "did recording X come in", "is intake running", "why has nothing registered", or before any re-pin. Read-only.
---

# Palette intake status

Intake is the only automated stretch of the pipeline. A sealed delivery in
staging is picked up by cron, imported on LSF, and registered on the
workstation. This skill reads that state. It changes nothing.

## How intake runs

1. An operator on the rig runs the transfer. The sealer writes
   `_citrus_transfer_complete.json` last, into
   `/groups/johnson/johnsonlab/jeremy/staging/<delivery>/`. The transfer is
   manual; nothing arrives until someone runs it.
2. Cron on `delahantyj-ws1`, every 5 minutes, line tagged
   `# palette_citrus_v2_intake`, runs the poller and then the registrar from a
   commit-pinned deployment `~/.palette/deployments/ops-<sha>`.
3. The poller claims each new marker and submits one LSF import job over
   `ssh login1-citrus-poller` from
   `/groups/johnson/johnsonlab/jeremy/gitrepos/palette-worktrees/intake-<sha>`.
4. The job organizes the delivery into `recordings/<session>_Cam<serial>/`,
   writes one `*_analysis.zarr` per camera, and writes a status JSON. It never
   writes the registry.
5. On a later tick the registrar registers the delivery in
   `/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite` and
   removes the emptied staging folder.

Nothing runs after registration. Detection, crops, pose, masks and analysis
are all launched by hand.

Expect about 25 minutes from marker to registered for a four-camera delivery:
up to 5 minutes for the poller tick, roughly 10 to 20 minutes of job time, and
up to 5 minutes for the registrar tick.

## Rules

- Run on `delahantyj-ws1`. It has no `bsub` or `bjobs`.
- Read the live pin from the crontab every time. It changes often; never
  hardcode a sha.
- Use `scripts/py` from the pinned deployment, never bare `python`, and never
  the system `sqlite3` binary.
- Always pass `--destination-root`. Some shells still export
  `PALETTE_RECORDINGS_ROOT` pointing at the deleted `/nvme1` store; prefix
  commands with `env -u PALETTE_RECORDINGS_ROOT`.
- Do not create, edit or delete anything under `staging/`,
  `.processing_state_v2/` or `.processing_logs_v2/`. Recovery is a separate,
  approved procedure.
- Ask the cluster for job state at most once per 5 to 10 minutes, in one
  batched `bjobs` call. Prefer the files on NFS.

## Step 1: is intake able to run?

```bash
crontab -l | grep palette_citrus_v2_intake
klist
ls -l --time-style=long-iso ~/.palette/logs/citrus_v2_poller.log ~/.palette/logs/citrus_v2_registrar.log
tail -n 5 ~/.palette/logs/citrus_v2_poller.log
```

- The crontab line gives the live `ops-<sha>`. Use that directory below.
- `klist` must show a valid ticket. `/groups` is Kerberos NFS, so an expired
  ticket stops intake silently. Check `renew until`: once that time passes the
  ticket cannot renew without a password login, sudo or screen unlock. Report
  the date if it is within two days.
- The poller log should have been modified within the last 5 minutes. It has
  no timestamps, and repeats `legacy v1 markers ignored: 65` every tick; that
  line is normal.
- `OSError: [Errno 127] Key has expired` at the tail of either log means the
  ticket has expired and intake is down. The registrar is silent on success, so
  an old traceback at the end of the registrar log is not by itself a current
  failure; compare the file's modification time with the poller's.

There is no alerting. If this step fails, intake has been down since the last
good tick and nobody was told.

## Step 2: what state is every delivery in?

```bash
ST=/groups/johnson/johnsonlab/jeremy/staging/.processing_state_v2
ls "$ST" | sed 's/.*\.//' | sort | uniq -c
```

Each delivery has a key and a set of files `<key>.<suffix>`:

| Suffix | Meaning |
|---|---|
| `claimed` | The poller saw the marker. Holds the marker path and `snapshot_id`. |
| `submitted` | An import job was submitted. |
| `failed` | Submission failed. Retried automatically on the next tick. |
| `registered` | Done. Lists each camera Zarr and its dataset id. |
| `import_failed` | The job refused or failed. Not retried. |
| `registration_refused` | Registration refused. Not retried. |
| `registration_failed` | Registration hit an error. Retried automatically. |
| `attached_pending` | Another live job holds this delivery. Still waiting. |
| `attached_unresolved` | Waiting gave up after 12 ticks or 6 hours. |

A healthy key has `claimed`, `submitted` and `registered`. A key with
`submitted` and no terminal file is in flight. `import_failed`,
`registration_refused` and `attached_unresolved` need a person.

Four `import_failed` keys from 2026-10-09 are historic: a producer defect,
re-sealed and re-sent as `_resealed` deliveries. Do not count them as new
failures, and do not clear them.

## Step 3: find one delivery

By recording name:

```bash
grep -l '<YYYY_MM_DD_HH_MM_SS>' "$ST"/*.claimed
```

The file name is the key. From `<key>.claimed` read `marker` and
`snapshot_id`. If no file matches, check whether the marker exists at all:

```bash
ls /groups/johnson/johnsonlab/jeremy/staging/<delivery>/_citrus_transfer_complete.json
```

No marker means the transfer from the rig never finished. That is a rig-side
question, not a Palette one. A folder under `staging_hold/` is deliberately
parked and is not polled.

## Step 4: read the job evidence

```bash
LOGS=/groups/johnson/johnsonlab/jeremy/staging/.processing_logs_v2/bsub_submissions
ls -dt "$LOGS"/citrus_import_*_<key> | head
```

In the newest run directory:

- `<job>.out` and `<job>.err`: LSF output. The footer of `.out` gives the exit
  state and run time.
- `workflow-*/citrus_session_import.status.json`: `status`, `error`, and for
  each camera parent the `failed_step`.
- `*.payload.err`: the Python traceback or refusal text.
- `*.status.txt`: its `started_at` is written after the job body, so it is the
  end time.

Slow or stuck: while a job runs, files keep appearing under
`recordings/<session>_Cam<serial>/derived/recording_frame_index/`. No new file
for more than 10 minutes after the camera folders exist means stuck.

## Step 5: get the verdict

The ledger files are bookkeeping. The probes are the authority.

```bash
cd ~/.palette/deployments/ops-<live sha>
env -u PALETTE_RECORDINGS_ROOT scripts/py -m fisheye.intake probe-import <snapshot_sha> \
  --destination-root /groups/johnson/johnsonlab/jeremy/recordings
env -u PALETTE_RECORDINGS_ROOT scripts/py -m fisheye.intake probe-register <snapshot_sha> \
  --destination-root /groups/johnson/johnsonlab/jeremy/recordings
```

`<snapshot_sha>` is `snapshot_id` from `<key>.claimed` without the `sha256:`
prefix. Each probe prints one JSON document and exits 0 for true, 1 for false.
`probe-register` lists a binding per camera: `dataset_id`, `receipt_sha256`
and `zarr_path`.

A delivery is registered when `probe-register` exits 0 and `<key>.registered`
exists. Say which of the two you checked.

## Reading a failure

Exit codes from the import and register commands:

| Code | Meaning |
|---|---|
| 0 | Done. |
| 65 | Refused. Deterministic; a retry gives the same answer. |
| 75 | Held by another live job. |
| 1 | Retryable error. |

Most refusals are contract refusals: the recording carries a schema or
protocol version newer than the live pin can read. That means Palette lacks a
reader, not that the recording is bad. Read the version from the artifact, not
only the message, and compare it with the pins listed in
`src/fisheye/shared/contracts/README.md`.

Other recurring ones:

- `delivery_duplicate_individual_fish`: the same fish is declared in two
  arenas. There is no correction tool yet; the delivery stays where it is.
- `registrar_commit_mismatch`: the delivery was imported under a different pin
  from the one now registering it. Registration must run from the deployment at
  the receipt's `producer_git_sha`.
- `registry_schema_newer_than_code`: the registering deployment is older than
  the registry schema.
- `plan_refused: ... digest differs from the sealed inventory`: a producer
  defect. The producer re-seals.

Stop at diagnosis. Never edit a sealed H5, a marker, or a state file, and never
move anything out of `staging_hold`; those copies are the only copies. Report
the key, the recording name, the refusal text and the live pin, and say which
side has to act: the producer (re-seal or re-send), Palette (reader change,
merge, re-pin), or a metadata correction.

## What to report

- Live pin, and whether the ticket and logs show intake running.
- Counts by state, with any key that needs a person named.
- For a specific delivery: marker present or not, state files, job status, and
  the probe verdicts.
- Anything you could not check, stated as unchecked.
