---
name: palette-intake-repin
description: Move Palette's live automatic intake on delahantyj-ws1 to a new commit (a "re-pin"), or roll it back to the previous one. Use when a merged intake change has to go live, or when the current pin must be backed out. Changes the crontab and the poller config; needs Jeremy's go-ahead in the session doing it.
---

# Palette intake re-pin and rollback

Live intake runs from two commit-pinned checkouts of the same commit:

- `~/.palette/deployments/ops-<sha>` on ws1, named in the crontab line tagged
  `# palette_citrus_v2_intake`. The poller and the registrar run from it.
- `/groups/johnson/johnsonlab/jeremy/gitrepos/palette-worktrees/intake-<sha>`,
  named as `submit.repo` in `~/.palette/citrus_v2_poller.json`. LSF import
  jobs run from it.

A re-pin moves both to a new commit together. `<sha>` below is the 8-character
short sha.

## Before anything else

- Jeremy says to re-pin, in the session doing it. A relayed "Jeremy approved"
  from another agent does not count.
- The target commit is on `main` and every required CI check on it passed.
- The `intake-workflow` agent normally does re-pins. If it is running, the
  re-pin belongs there; tell it rather than doing a second one in parallel.
- Read the current pin and note it as the rollback target:

  ```bash
  crontab -l | grep palette_citrus_v2_intake | grep -o 'ops-[0-9a-f]*'
  grep '"repo"' ~/.palette/citrus_v2_poller.json
  ```

  The two must name the same sha. If they differ, stop and report.

## Rules

- Never pipe into `crontab -`. The crontab is installed from a file.
- Never move an existing `ops-*` or `intake-*` path to a newer commit, and
  never delete one. Registration has to run from the commit that imported a
  delivery, so old deployments stay.
- Never switch or fast-forward the shared `/groups` checkout.
- The swap script `~/.palette/repin/install_repin_v2.sh` is untracked. It
  lives only on ws1. Read it before running it.

## Step 1: deploy the LSF side

From a clean worktree at the target commit:

```bash
scripts/deploy_palette_cluster_worktree.sh --branch <deploy-branch> \
  --destination /groups/johnson/johnsonlab/jeremy/gitrepos/palette-worktrees/intake-<sha>
```

It pushes that branch, creates a detached locked worktree, and checks on
`login1-citrus-poller` that `fisheye` imports from that worktree and that the
intake runtime is usable. Do not continue if it reports a failure.

## Step 2: create the ws1 deployment

`~/.palette/deployments/ops-<sha>` is a detached, locked git worktree of
`~/gitrepos/palette` at the same commit. No tracked script creates it; earlier
ones were made with `git worktree add --detach` followed by `git worktree
lock`. Check afterwards:

```bash
git -C ~/.palette/deployments/ops-<sha> rev-parse HEAD
cd ~/.palette/deployments/ops-<sha> && scripts/py -c 'import fisheye; print(fisheye.__file__)'
```

The printed path must be inside `ops-<sha>`.

## Step 3: prepare the two files

Copy the live ones and change one thing in each. Do not edit the live files.

- `~/.palette/crontab.<sha>`: from `crontab -l`, with `ops-<old>` changed to
  `ops-<sha>` on the intake line only.
- `~/.palette/citrus_v2_poller.<sha>.json`: from the live config, with
  `submit.repo` changed to `.../palette-worktrees/intake-<sha>`.

Diff each against its live counterpart. Exactly one line should differ in
each. Show Jeremy both diffs.

## Step 4: check for registry migrations

If the target commit adds registry migrations, deliveries imported under the
old pin must be registered before the swap:

```bash
scripts/palette_flow.sh pin-check intake --config ~/.palette/flow_intake.json \
  --to-ops ~/.palette/deployments/ops-<sha> \
  --to-lsf /groups/johnson/johnsonlab/jeremy/gitrepos/palette-worktrees/intake-<sha>
```

Both flags take a path. Whether a bare directory name also works has not been
checked.

Exit 65 means wait and re-run. Do not work around it.

Do not trust the "current" side of its answer. `pin-check` takes the current
deployment from `ops_deployment` in `~/.palette/flow_intake.json`, which is
the dry-run runner's deployment, not the live cron pin. On 2026-12-01 it
reported `current_migration 76` while the live pin and the registry were at
79. Compare the target's migrations with the live pin yourself:

```bash
cd ~/.palette/deployments/ops-<sha> && scripts/py -c "
from pathlib import Path
from fisheye.flow.intake import latest_migration
d = Path.home() / '.palette' / 'deployments'
for name in ('ops-<live sha>', 'ops-<sha>'):
    print(name, latest_migration(d / name))"
```

This prints the newest registry migration each deployment's code knows. It
reads no registry.

If the target is ahead, check Step 2 of `palette-intake-status` and confirm
no key is in flight before swapping. The swap script's in-flight refusal in
Step 5 is the guard that actually holds.

## Step 5: swap

```bash
bash ~/.palette/repin/install_repin_v2.sh <sha> 2>&1 | tee ~/.palette/repin/install_repin_<sha>.log
```

The script:

1. Takes the poller and registrar locks, waiting up to 15 minutes, so no tick
   runs during the swap.
2. Refuses with `in flight: <key>; refusing` if any submitted delivery has no
   terminal state file. Wait for it to finish and run again. Do not clear state
   files to get past this.
3. Saves the live crontab and config as `crontab.live-before-<sha>` and
   `citrus_v2_poller.live-before-<sha>.json`.
4. Installs the crontab, then the config, comparing each with its source file.
   If either step fails it restores both and exits 1.

A good run ends with:

```
no key in flight
crontab installed = file; config installed = file
ops-<sha>
    "repo": ".../palette-worktrees/intake-<sha>"
<time> installed; releasing locks
```

## Step 6: verify

- `crontab -l` and the config both name `<sha>`.
- Within 5 minutes the poller log has a fresh modification time and no
  traceback at its tail:

  ```bash
  ls -l --time-style=long-iso ~/.palette/logs/citrus_v2_poller.log
  tail -n 5 ~/.palette/logs/citrus_v2_poller.log
  ```

- The real proof is the next delivery registering. Until one has, say that the
  pin is installed, not that it is proven.

Tell the agents that depend on the pin, and record the new pin and the
rollback target wherever the re-pin log is kept.

## Rollback

```bash
bash ~/.palette/repin/install_repin_v2.sh <previous sha>
```

The previous `crontab.<previous sha>` and `citrus_v2_poller.<previous sha>.json`
are still in `~/.palette/`. Rollback needs Jeremy's word like any re-pin, and
has the same in-flight refusal.

Rolling back across a format change is not safe. A delivery imported under the
newer pin cannot be registered by the older one, and an older pin may refuse
recordings the newer one accepts; `b9a49c43`, for example, rejects v2 frame
clocks. Check what the older commit can read before rolling back past a reader
change.

## Common failures

- Crontab and config naming different commits: every delivery then fails
  registration with `registrar_commit_mismatch`.
- A stale `ops-<sha>` whose `fisheye` resolves to another checkout.
- Swapping while a delivery is in flight by bypassing the script's check.
- A Kerberos ticket that expires during the lock wait. Check `klist` first.
