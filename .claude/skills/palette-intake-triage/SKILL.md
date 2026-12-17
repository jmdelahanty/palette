---
name: palette-intake-triage
description: Diagnose a Palette intake delivery that did not register — an import_failed, registration_refused or attached_unresolved state file, or a refusal repeating in the poller log — and name who has to act and by which recovery path. Use after palette-intake-status has found a delivery that needs a person. Diagnosis is read-only; every recovery step needs Jeremy's approval.
---

# Palette intake triage

Run `palette-intake-status` first. It gives the live pin, the delivery's key,
and the `snapshot_id`. This skill starts from a key that needs a person.

The same rules apply: work on `delahantyj-ws1`, read the live pin from the
crontab, use `scripts/py`, pass `--destination-root`, and change nothing under
`staging/`, `.processing_state_v2/` or `.processing_logs_v2/` while diagnosing.

## Step 1: is it a failure at all?

A key with `claimed` and `submitted` and no terminal file is in flight, not
failed. Allow about 25 minutes for a four-camera delivery before treating it
as stuck. `attached_pending` is also a wait, not a failure.

These need a person: `import_failed`, `registration_refused`,
`attached_unresolved`, and a `refused marker=<path>: <reason>` line that
repeats every tick in `~/.palette/logs/citrus_v2_poller.log`.

## Step 2: read the evidence, in this order

```bash
ST=/groups/johnson/johnsonlab/jeremy/staging/.processing_state_v2
LOGS=/groups/johnson/johnsonlab/jeremy/staging/.processing_logs_v2/bsub_submissions
cat "$ST"/<key>.import_failed "$ST"/<key>.registration_refused 2>/dev/null
RUN=$(ls -dt "$LOGS"/citrus_import_*_<key> | head -1)
cat "$RUN"/workflow-*/citrus_session_import.status.json
tail -n 40 "$RUN"/*.payload.err
```

1. The state file: the registrar's reason. `registration_refused` carries
   `receipt_producer_git_sha` when the commit is the problem.
2. The status JSON: `status`, `error`, and each camera parent's `failed_step`.
3. `*.payload.err`: the traceback or refusal text.
4. The LSF `.out` footer: exit state and run time. A job killed by LSF leaves
   no status JSON; the registrar then writes `import_failed` for that reason.

Then read the exit code:

| Code | Meaning |
|---|---|
| 65 | Refused. Deterministic. Resubmitting unchanged gives the same answer. |
| 75 | Held by another live job. |
| 1 | Retryable error. |

## Step 3: classify

| What you see | Cause | Who acts | Recovery |
|---|---|---|---|
| `refused marker=...` in the poller log; digest or schema mismatch in the marker or snapshot | Producer defect | Producer | Re-seal and re-send. Palette never edits staging. |
| `plan_refused: ... digest differs from the sealed inventory` | Producer defect | Producer | Re-seal. The original stays where it is. |
| A schema or protocol version the pin cannot read | Palette lacks a reader | Palette | Reader change, merge, re-pin, then path R1. |
| `delivery_duplicate_individual_fish` | Same fish declared in two arenas | Metadata owner | Correction upstream. No Palette tool exists; the delivery stays. |
| `delivery_producer_commit_mismatch` | Import started under one pin, resumed under another | Palette | Finish from a deployment at the commit in `receipt_producer_git_shas`. |
| `registrar_commit_mismatch` | Imported under one pin, registering under another | Palette | Path R2. |
| `registry_schema_newer_than_code` | Registering deployment older than the registry | Palette | Register from a newer deployment. |
| `attached_unresolved` | The job that held the delivery died or never finished | Palette | Confirm no job is live, then path R1. |
| No status JSON, LSF footer shows kill or run-limit | Infrastructure | Palette | Path R1. |
| `OSError: [Errno 127] Key has expired` in both logs | Kerberos ticket expired on ws1 | Jeremy | Renew the ticket. Every delivery is affected, not this one. |
| `legacy_job_mode_delivery` | Old delivery layout | Palette | Manual procedure in `src/fisheye/intake/delivery.py`. |
| Synthetic delivery refused at registration | By design | Nobody | None. |
| `unified_offline_seal_not_admitted` | The H5 has `/metadata/offline_seal`: Citrus sealed a session that never finalized. Refused by design since `db51627a`; it is the first admission check, so it shows even when other checks would also refuse. | Nobody | None. The file is evidence, not a recording. Do not retry it. |

For a version refusal, read the version from the artifact itself and compare
it with the pins in `src/fisheye/shared/contracts/README.md`. The message
alone can mislead.

A re-sealed delivery and its original organize to the same
`recordings/<session>_Cam<serial>` folders. If a `_resealed` successor exists,
the original must stay held and must not be retried.

## Step 4: report, then stop

Report the key, the recording name, the live pin, the state file, the refusal
text verbatim, the class from the table, and who has to act. Say what you did
not check.

Do not start a recovery path on your own. Each one below changes ledger state
or the registry and needs Jeremy's approval in this session.

## Recovery paths

### R1: resubmit a failed import

Unverified. No tracked script exists for this. The steps are inferred from the
poller and launcher code and from log history showing the same keys
resubmitted under new pins on 2026-10-19, 10-28 and 11-04. Treat the first use
as a test and watch it through to registration.

1. Fix the cause first: a re-pin to a commit that can read the delivery, or a
   producer re-seal. An unchanged resubmit of a code 65 refusal fails again.
2. Confirm the marker is still in the staging folder. Staging is only retired
   after a successful registration.
3. Confirm no job for the key is live, in one `bjobs` call over
   `ssh login1-citrus-poller`.
4. Remove three files for that key and nothing else:
   - `$ST/<key>.import_failed`
   - `$ST/<key>.submitted`
   - `$LOGS/by_marker/<key>.job`

   Leave `<key>.claimed`. If `by_marker/<key>.job` stays, the launcher returns
   the old finished job instead of submitting a new one.
5. On the next tick the poller logs "retrying unfinished claim" and submits a
   new job in a new run directory. The import resumes from its durable state
   under `recordings/.transfer_intake/<snapshot_sha>/`.
6. Follow it with `palette-intake-status` until `probe-register` exits 0.

### R2: register from the producing commit

For `registrar_commit_mismatch`. The registry is written only from ws1.

1. Read `receipt_producer_git_sha` from `<key>.registration_refused`.
2. Confirm `~/.palette/deployments/ops-<that sha>` exists. Old deployments are
   kept for exactly this.
3. Remove `<key>.registration_refused`.
4. From that deployment:

   ```bash
   cd ~/.palette/deployments/ops-<producer sha>
   env -u PALETTE_RECORDINGS_ROOT scripts/py -m fisheye.intake register-delivery <snapshot_sha> \
     --config ~/.palette/citrus_v2_poller.json \
     --destination-root /groups/johnson/johnsonlab/jeremy/recordings
   ```

5. Verify with `probe-register` and the presence of `<key>.registered`.

## Never

- Edit a sealed H5, a marker, or the contents of a state file.
- Move anything out of `staging_hold/`. Those are the only copies; copy, never
  move.
- Stage or import a fish-free test recording.
- Clear the four historic `import_failed` keys from 2026-10-09.
- Submit an import by calling `scripts/submit_citrus_session_import_bsub.sh`
  directly as a shortcut. That bypasses the ledger, and the registrar will not
  see the job.
