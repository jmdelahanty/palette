# Intake auto re-pin

Status: implemented and **not activated**. Approved to build on 2026-12-08;
activation needs Jeremy's word.
Code: `src/fisheye/utils/intake_auto_repin.py`.
Policy: AGENTS.md, "Intake Auto-Deploy Rule".

## Why

Until now, every merge to `main` reached live intake only through a manual
re-pin with Jeremy's word, done by the intake owner.

- Live intake lagged main.
- One manual re-pin (2026-12-08) overrode the installer's in-flight guard and
  stranded two deliveries.

The registrar binds an import receipt only at the receipt's producer commit.
So any re-pin made while a delivery sits between import and registration
strands that delivery for good: it gets `registrar_commit_mismatch`.

The job makes the re-pin routine and keeps that guard intact.

## Classification

This is new operational tooling. It adds no change to any intake, registry or
import contract.

- It runs the existing manual procedure step for step.
- It deploys only commits that the existing CI already accepted.
- It adds no new authority over recordings, receipts or the registry.

## One run

The job is meant to run from cron every 15 minutes.

1. **Live pin.**
   - Crontab: the line tagged `# palette_citrus_v2_intake` must `cd` into
     exactly one `.../ops-<sha>`.
   - Poller config: `submit.repo` must be `.../intake-<sha>`.
   - Both deployments' `git rev-parse HEAD` must agree with each other and
     with their names. Otherwise the run stops: `live_pin_split` or
     `live_pin_unreadable`.
   - The pin must equal the one the job last recorded in
     `record_dir/state.json`. Otherwise the run stops with `pin_drift`.
   - The first run adopts the live pin. After a deliberate manual re-pin,
     run once with `--adopt-live-pin`.
2. **Trigger.**
   - Fetch `origin/main` with the ws1 key.
   - Stop with `up_to_date` when it equals the pin.
   - Refuse with `not_descendant` when it does not descend from the pin.
3. **Gates.** These are evaluated in order. A failing gate changes nothing.
   - `HOLD` file present: `hold`, no alert.
   - Main integration on the exact commit:
     - `pending` or `missing` waits, with no alert;
     - any other conclusion of the latest run is `main_integration_failed`
       and alerts.
   - Migrations:
     - `MIGRATION_METHODS` and `ADDITIVE_MIGRATIONS` are parsed with `ast`
       from `git show <sha>:src/fisheye/registry/migrations.py` at both
       commits. No code is executed.
     - Any version newer than the live latest that is not listed additive
       gives `non_additive_migration`, which alerts.
     - Additive ones pass. They are applied to the live registry at the next
       registration, through the shadow publication with its backup, exactly
       as a manual re-pin would apply them.
   - In flight: every `<key>.submitted` in the state dir needs `registered`,
     `import_failed`, `registration_refused` or `attached_unresolved`.
     - **`registration_failed` is not terminal.** The registrar retries it,
       and re-pinning under it strands the delivery.
     - Waiting is silent.
     - A key with no new marker for `stale_in_flight_s` (default 6 h) alerts
       once and keeps blocking.
   - Environment:
     - both intake lock files are readable and writable (an expired Kerberos
       ticket shows up here);
     - `ssh -o BatchMode=yes login1-citrus-poller true` succeeds.
4. **Observe mode** (the default) stops here with `would_deploy` and alerts
   once per target. **`--apply`** goes on.
5. **Deploy.** This is the manual procedure:
   - `git worktree add -b agent/palette/intake-deploy-<short>
     <source_worktree_root>/intake-deploy-src-<short> <sha>`;
   - from that worktree, `scripts/deploy_palette_cluster_worktree.sh
     --destination <cluster_deploy_root>/intake-<short>`. It is idempotent
     for the same commit, and its output must report that commit;
   - `git worktree add --detach <ops_root>/ops-<short> <sha>` plus
     `git worktree lock`.
6. **Build.** The new crontab and config are built from the live copies:
   - only the intake line's `ops-<old>` becomes `ops-<new>`;
   - only `submit.repo` changes in the config;
   - each must be a one-line change, or the run aborts with `not_one_line`.
7. **Install.** This mirrors `install_repin_v2.sh`:
   - take `poller.lock`, then `registrar.lock` (wait up to `lock_timeout_s`);
   - **repeat the in-flight check under the locks**;
   - check that the crontab and config are still the ones read;
   - back up both into the attempt directory;
   - install the crontab from a file (never piped) and confirm `crontab -l`
     equals it;
   - replace the config atomically and confirm it;
   - on any failure, restore both from the backups.
8. **Verify the next tick.** The job records the log sizes before the
   install, then waits for the next 5-minute boundary plus `tick_grace_s`
   (and at most `tick_deadline_s`).
   - The poller logs one line per run (`legacy v1 markers ignored: 65` when
     idle). The registrar is silent when idle.
   - The tick passes when the poller log grew, neither log gained a
     `Traceback`, and the registrar's `registration failed|refused: key=K`
     names no key that was not already failing before the install.
9. **On failure, roll back.**
   - The backups are restored under both locks, and the recorded pin returns
     to the old commit.
   - Exception 1: no rollback when a delivery submitted since the install is
     in flight, because rolling back would strand it. The result is
     `rollback_refused`, the new pin stays live, and the job alerts.
   - Exception 2: a tick traceback containing `Key has expired` or
     `Permission denied` is a host failure, not a code failure. The result is
     `deployed_unverified`: no rollback, and the job alerts.
10. **Image hook.** The default `image_build: {"mode": "none"}` does nothing.
    - With `{"mode": "command", "argv": [...]}`, the argv runs after a
      verified re-pin. Placeholders: `{sha}`, `{short}`, `{ops_path}`,
      `{cluster_repo}`.
    - Its exit code and output tail go into the receipt.
    - It never blocks or rolls back intake.
    - This is where csub's podman image build plugs in once it exists.

## Records and alerts

- Every run appends one JSON line to `record_dir/auto_repin.log.jsonl`.
- A deploy attempt also writes
  `record_dir/attempts/<utc>-<short>/{receipt.json, crontab.before,
  config.before, crontab.new, config.new}`. The receipt holds the decision,
  gates, shas, diff lines, verification evidence and rollback.
- `record_dir/state.json` holds the recorded pin and the alert keys already
  sent.
- Alerts use `fisheye.shared.email_delivery`, the same mechanics as
  `fisheye.utils.send_email`.
  - Recipients and sender come only from the config's `alerts` block.
  - Each message is written to the outbox. It is sent only when
    `alerts.send` is true.
  - Each distinct reason (for example `<sha>|migration`) is sent once.

## Config

The config is a JSON file, for example `~/.palette/intake_auto_repin.json`.
Unknown keys are refused.

```json
{
  "main_repo": "~/gitrepos/palette",
  "poller_config": "~/.palette/citrus_v2_poller.json",
  "ops_root": "~/.palette/deployments",
  "source_worktree_root": "~/gitrepos/palette-worktrees",
  "cluster_deploy_root": "/groups/johnson/johnsonlab/jeremy/gitrepos/palette-worktrees",
  "record_dir": "~/.palette/repin/auto",
  "hold_file": "~/.palette/repin/HOLD",
  "poller_log": "~/.palette/logs/citrus_v2_poller.log",
  "registrar_log": "~/.palette/logs/citrus_v2_registrar.log",
  "git_ssh_command": "ssh -i ~/.ssh/delahantyj-ws1-git-id_ed25519 -o IdentitiesOnly=yes",
  "alerts": {"to": ["<recipient>"], "sender": "<From line>", "send": false},
  "image_build": {"mode": "none"}
}
```

The optional keys, with their defaults:

| Key | Default |
|---|---|
| `state_dir` | the poller config's `state_dir` |
| `remote` | `origin` |
| `branch` | `main` |
| `github_repo` | `jmdelahanty/palette` |
| `workflow_name` | `Main integration` |
| `verify_host` | `login1-citrus-poller` |
| `lock_timeout_s` | 900 |
| `stale_in_flight_s` | 21600 |
| `tick_period_s` | 300 |
| `tick_grace_s` | 240 |
| `tick_deadline_s` | 900 |
| `tick_poll_s` | 15 |
| `command_timeout_s` | 1800 |
| `alerts.smtp_host` | the lab relay |
| `alerts.smtp_port` | 25 |
| `alerts.outbox` | `record_dir/outbox` |

## Running from cron on ws1

Checked on 2026-12-08 with a cron-like environment
(`env -i HOME USER LOGNAME PATH=/usr/bin:/bin`):

- **`gh`:** `gh run list` works. It uses the stored token in `~/.config/gh`.
- **`ssh -o BatchMode=yes login1-citrus-poller`:** works without a prompt.
  The poller already submits LSF jobs this way from cron.
- **Git push and fetch:** these use `git_ssh_command` with the ws1 deploy key.
- **`/groups` access:** this needs a valid Kerberos ticket for uid 64406.
  - rpc.gssd uses any valid `/tmp/krb5cc_64406*` cache.
  - On 2026-12-08 the default cache `/tmp/krb5cc_64406` had expired, and the
    `# palette_krb_renew` line was failing with "Ticket expired while
    renewing credentials". `/groups` still worked through the login session's
    `/tmp/krb5cc_64406_et2n29` cache.
  - When every cache expires, intake stops and so does this job: the
    environment gate fails and it alerts.
  - A durable fix (k5start or a keytab) is outside this job.

The job must run from its **own** deployment, not from the intake `ops-<sha>`
it re-pins. That way a re-pin never changes the deployer's code, and the
crontab change stays one line. Update the job's deployment deliberately, like
any other tool.

## What remains manual

- Re-pins the job refuses:
  - non-additive migrations;
  - a stuck delivery;
  - a split or drifted pin;
  - a main that does not descend from the pin;
  - a rollback it refused.
- Backfills, historical mutation, and recovery of stranded deliveries. Those
  are the supersede operation, which is its own tool and decision.
- Moving live intake to run from a container image.
- Changing the job itself.

## Activation (proposed; each step needs Jeremy's word)

1. Merge this PR. Deploy it to its own locked worktree:
   `git worktree add --detach ~/.palette/deployments/auto-repin-<sha> <sha>`,
   then `git worktree lock`.
2. Write `~/.palette/intake_auto_repin.json`, with `alerts.send: false` at
   first. Run it once by hand in observe mode, which adopts the live pin, and
   read the receipt.
3. Install the observe-mode cron line from a file, never piped, with a
   one-line diff:

   ```
   */15 * * * * cd ~/.palette/deployments/auto-repin-<sha> && scripts/py -m fisheye.utils.intake_auto_repin --config ~/.palette/intake_auto_repin.json >> ~/.palette/logs/intake_auto_repin.log 2>&1 # palette_intake_auto_repin
   ```

4. After a day of sensible `would_deploy` and `up_to_date` decisions, set
   `alerts.send: true` and add `--apply` to the cron line.

## Residual risks

- A delivery that arrives during the tick-verification window is imported at
  the new pin. If the tick then fails, the job leaves the new pin live rather
  than strand that delivery. That situation needs a person.
- The tick check is log-based. A logic bug that causes no traceback and no
  registration failure passes it. CI remains the real gate.
- Additive migrations are applied to the live registry without a separate
  word. That is the approved policy, and the shadow publication takes a
  backup first.
