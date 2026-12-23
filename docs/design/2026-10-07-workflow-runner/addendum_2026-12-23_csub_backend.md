# Addendum: csub as an optional way to submit runner jobs

- **Status:** implemented in `fisheye.flow.csub_backend`; not deployed, and no real job has run through it. `bsub` over ssh stays the default.
- **Owner:** the user. Written by the runner's owner (`intake-workflow`); the request mapping is reviewed by `csub-palette-integration`.
- **Last reviewed:** 2026-12-23, against `main` at `34ba0b6a5` and the csub client at `ecb1880e45fbee56d99dbdab83042d4eccef68dd`.
- **Amends:** `docs/design/2026-10-07-workflow-runner/README.md` §5.1 (LSF contact). Section numbers refer to that document.
- **Requested by:** the user, 2026-12-23: "Lets use csub's method for this then?" and "I want to move away from apptainer asap".

## Summary

- A runner config can set `lsf.backend` to `"csub"`. A step's job then goes to csub's broker instead of `bsub` over ssh. The broker submits it as the user and runs it in a sandbox that sees only the mounts the config lists, with no home directory.
- Only three things differ by backend: how a job is submitted, where LSF's own output is read, and which status call fills the shared cache. Waiting, attaching, the loss record, attempt numbering and "Palette decides done" are the same code.
- With `backend` absent the runner behaves as before. The `bsub` job script, its submission record and its cache file are unchanged, and tests pin them.
- Intake and training refuse `backend: "csub"` (see "What stays on bsub").

## What must not change

1. **Palette decides done (§4).** Nothing here touches validators or sentinels.
2. **NFS evidence first (§5.1).** The job script publishes `heartbeat`, `result.json` and `exit_code` exactly as the `bsub` job does. The scheduler is asked only about a job with no fresh evidence.
3. **One submission per attempt, and never two jobs for one attempt.** See "A submission nobody knows the outcome of".
4. **The login-node budget (§5.1, §10).** `bjobs` stays at most once per 5 minutes. csub's status call also reaches a login node and has the same floor: 5 minutes, and a lower value in a config is refused (the user, 2026-12-23: "Set 5 minutes first").

## Config

```json
"lsf": {
  "backend": "csub",
  "csub": {
    "checkout": "/home/<user>/gitrepos/csub",
    "commit": "<40 hex>",
    "session": "palette-<campaign>",
    "broker_jobs_dir": "/groups/<lab>/home/<user>/.csub/jobs",
    "mounts": [
      {"path": "<flow_root>", "mode": "rw"},
      {"path": "<the stores a step writes>", "mode": "rw"},
      {"path": "<the deployment>", "mode": "ro"},
      {"path": "<the main checkout's .git>", "mode": "ro"},
      {"path": "<the environment>", "mode": "ro"}
    ],
    "python": "<the environment>/bin/python",
    "env_identity": "<the environment>/IDENTITY.json",
    "env_identity_sha256": "<64 hex>",
    "status_min_interval_s": 300,
    "settle_after_s": 300
  }
}
```

- `queue`, `ncores`, `mem_gb`, `walltime` and `gpu` keep their meaning and are converted: cores, memory in MB, walltime in minutes, and `gpu: "num=N"` to N GPUs. Any other `gpu` form is refused, and a GPU job needs a queue. The broker turns cores and memory into slots by its own rule; what it resolved is recorded.
- `submit_host` is not needed: csub's client has its own.
- The client is run from `checkout` with the runner's interpreter. Nothing is installed. A job is submitted only when the checkout is at `commit` with no changes under `src`.
- The client reads its own settings (submit host, user, key path) from `~/.config/csub/client.toml`. That file is not pinned; its SHA-256 is recorded in each submission record.
- Every mount must also be under the broker policy's allowed roots, or the broker refuses the job.
- The broker cuts a job name to 64 characters from the left. The runner's names share a long prefix, so csub is sent the last 64 characters, which name the recording and the step. The broker also refuses a name that contains the user's name or one of a few reserved words.

## Mounts

- The list is fixed in the config and recorded in every submission record.
- No mount may be inside another. The interpreter, the environment identity, the deployment and the deployment's git directory must be on read-only mounts; the attempt folder and a chain step's destination folder must be on read-write mounts. Together these rules mean no single mount can hold both the code and the place a job writes, so a whole storage root cannot be mounted.
- The checks run on ws1 before anything is created. A chain step whose destination folder is outside a read-write mount is a refusal (exit 65), and no job is spent.
- A command that writes a temporary folder and renames it to the destination needs both under one mount: a rename across two mounts fails. The runner checks only the destination's folder.

## The job

- The sandbox has no home directory, so the job script sets `PALETTE_PYTHON` to the configured interpreter and puts its folder first on `PATH`. `scripts/py` already honours `PALETTE_PYTHON`.
- Every csub job asks for node scratch. `YOLO_CONFIG_DIR` and `MPLCONFIGDIR` go under `TMPDIR`. A job with no `TMPDIR` runs nothing and exits 70.
- The node hashes the environment's identity file and compares it with the configured digest before it runs anything (exit 78 when it differs). ws1 makes the same check before it submits.
- A step that needs the Palette image (`ContainerSpec`) is refused: csub's sandbox has no Apptainer.

## Status

- LSF's own output for job N is `<broker_jobs_dir>/N/lsf.out`, which ws1 can read. The submission record names it (`lsf_out`), and the footer check reads it there.
- The shared cache is filled by one `csub status` call for the whole session. That call reaches a login node, so it is made only for a job with no fresh NFS evidence, and at most once per `status_min_interval_s`. The default and the minimum are both 300 s, the same as `bjobs`.
- The runner never calls `csub wait`.
- csub reports `UNKNOWN` for a job LSF has forgotten that recorded no exit code. The cache leaves such a job out, so the loss rule of §5.1 applies to it: two separate complete listings without the job. With a 5-minute floor those listings are at least 5 minutes apart, and a job that vanishes is recorded lost 10 to 15 minutes after it was submitted, as on `bsub`.
- A session listing names every job the session has ever had. Use one session per campaign so it stays short.

### What the 5-minute limit covers

The limit holds per status cache, and it always has: it is not one limit for the whole of ws1.

- A cache lives in a runner state folder, `<flow_root>/lsf`. Every step and process that waits under one `flow_root` shares it. This is how `bjobs` already works: intake's shadow and each chain campaign have their own `flow_root`, so each can make one `bjobs` call per 5 minutes.
- A runner config has one backend and, for csub, one session, so one flow makes at most one status call per 5 minutes on either backend.
- The `bjobs` cache and each csub session's cache are separate files (`bjobs_cache.json`, `csub_<session>_cache.json`). If two configs share a `flow_root` and differ in backend or session, each makes its own call. Nothing does this today.
- So the number of status calls per 5 minutes is the number of flows that have a job with no fresh evidence at that moment. Running N campaigns at once means up to N calls per 5 minutes. This PR does not change that; one limit across every flow on ws1 would be a separate change that also touches the `bsub` path.
- Apart from status: each submission is one client call, in which the broker runs `bjobs` once and `bsub` once on the login node.

## A submission nobody knows the outcome of

A csub submission can fail after the job is already in LSF. The ssh call can die or time out. The broker can also report an error for a `bsub` that LSF accepted, or fail just after `bsub`; in both cases it keeps no record of the job, and the job still runs. The same risk exists for `bsub` over ssh, where today the next run simply submits again.

- The client's exit codes 2, 3 and 7 (invalid request, policy violation, broker misconfigured) are raised before `bsub`: nothing was submitted. For any other failure, or an answer with no job id, `submit` writes `submission_unknown.json` in the attempt folder.
- No new attempt is submitted while that is unsettled. A later run settles it in this order:
  1. **The job's own folder.** csub's wrapper makes `<attempt>/.csub/jobs/<job id>/` when a job starts. One such folder: that job is adopted (`submission.json` with `adopted: true`) and waited on. This needs neither the broker nor LSF to remember the job. Two folders, or a heartbeat or result with no folder: nothing is submitted until an operator looks.
  2. **A session listing**, complete, and fetched at least `settle_after_s` (300 s) after the client call returned. The broker may run `bjobs` and then `bsub`, each for up to 120 s, after our call has already failed, so an earlier listing proves nothing. The listing comes from the same cache, which is refreshed at most every 5 minutes: one fetched just before the 300 s mark does not count, and the next is 5 minutes later. So settling by listing takes between 5 and about 10 minutes after the failed call, and then happens on the controller's next run.
     - One job whose working directory is the attempt folder (compared with symbolic links resolved, as the broker records it): adopted.
     - Any job in the session that the broker has no record of: nothing is submitted. It could be this attempt's, and its name cannot tell, because LSF's name is the broker's own form. Once it starts, step 1 adopts it.
     - Otherwise `submission_absent.json` is written, and a new attempt may start.
- Settings for another backend or session cannot settle it, and refuse.
- What is left: a job with no broker record that is killed while still pending leaves no trace anywhere once LSF forgets it. Settling then says "never submitted", which is true in effect: it never ran.
- A refusal because the session already has its limit of pending jobs is not a fault in the request. The attempt folder is taken back, so waiting for room does not use up an attempt.

## What stays on bsub

- **Intake**, and the supersede path. Intake saves the identity of the directories it owns. Inside csub's sandbox a mount's source includes the mounted sub-path, so that identity differs from the `bsub` view, and a delivery begun on one route fails "directory ownership lost" on the other. The check is not loosened.
- **Training**, until it has a path without the image.

## Not done

- No job has been submitted through this backend. The first slice is a synthetic step (success, non-zero exit, killed while pending, walltime, controller restart), then one `provider_behavior` task on a scratch copy, compared with its `bsub` result.
- Not covered by any test yet: GPU decoding against software decoding in the csub environment.
- `provider_behavior` does not check its output paths against the mounts; a wrong mount list shows up as a failed job.
