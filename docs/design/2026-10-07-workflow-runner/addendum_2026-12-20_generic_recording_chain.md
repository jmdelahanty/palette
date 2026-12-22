# Addendum: one generic per-recording chain on the runner

- **Status:** draft for the user's approval. No code is written. The direction was chosen by the user on 2026-12-20 ("lets do this", after being told it reorders decision 4 of §10).
- **Owner:** the user. Drafted by the `palette-training-data` session; the runner's owner (`intake-workflow`) reviews it before it goes to the user.
- **Last reviewed:** 2026-12-20, against `main` at `56ed2027e`.
- **Amends:** `docs/design/2026-10-07-workflow-runner/README.md` (the runner design). Section numbers below such as §4 refer to that document.
- **Requested by:** the user, 2026-12-20: a new cluster chain "should be part of our work to integrate snakemake into the pipeline", and "I want to avoid the tons of small individual planners". On 2026-12-19 he also said that resources, queues, stage parameters and submission mechanics "should all be things that are configurable inside a unified planner instead of this hardcoded component".

## Summary

- The runner has three workflows today: `intake`, `training` and `provider_behavior`. Each has its own step module of 600 to 820 lines on top of the shared `fisheye.flow.lsf`. A fourth written the same way would be another small planner.
- This addendum proposes **one** module and **one** Snakefile that run any per-recording chain described by a config file. A chain is a list of steps; each step is an existing Palette command, the cluster resources it needs, the steps it needs first, and the existing Palette validator that decides whether it is done.
- The first chain is the training-store chain the user approved on 2026-12-20 for 16 camera streams (§ "First chain" below). `provider_behavior` can move onto the generic module later; that move is not part of this addendum.
- Two earlier decisions change, and both need the user's explicit yes (questions 1 and 2):
  1. §10 decision 4 said the generic executor gets its own review only after intake meets its exit criteria (§6.4). Intake on the runner is still a dry-run shadow. This addendum builds the generic chain first.
  2. §9 listed "No YAML stage language" as a guard against a Palette DSL. A chain config is a small stage description. It is kept deliberately weak (below) so that it cannot grow into a language.
- It replaces the plan of §8 step 2 (a "plan executor" that reads `LsfWorkflow` plans from the family planners). The family planners are untouched and can still be driven later; nothing here retires them.

## What must not change

These are the runner design's rules. The generic module keeps every one; the list is the review checklist for the implementation.

1. **Palette decides done (§4).** A step's sentinel is written only after a Palette validator passes on the step's evidence. Exit code 0 and a parseable result are never enough. A step with no validator cannot be configured: the loader refuses it. Validators are thin calls into validators Palette already has; none is written for the runner.
2. **Sentinels are memos (§4).** Snakemake runs with `--rerun-triggers mtime`. A sentinel is written once and never deleted by the runner. Recomputing means a new target with a new run name, decided when the task is sealed. `reconcile` reports drift and heals nothing.
3. **Retries and claims (§5.3).** A retry is a new numbered attempt. The module's own exit codes keep their meaning: 0 published, 65 refused (no retry, operator incident), 75 held by a live holder (attach), 1 failed (retry up to the limit). A step whose command already takes its own exclusive lock gets no second claim. For a step that publishes a run group in place under a name the runner derives, the `_a<attempt>` suffix rule of §4 still applies; the first chain has no such step (see "Order of checks in `step`").
4. **Login-node budget (§5.1).** All LSF traffic goes through `fisheye.flow.lsf`: one `bsub` per attempt, the NFS heartbeat with `result.json` and `exit_code`, and the shared `bjobs` cache refreshed at most every 5 minutes. A step never contacts LSF itself.
5. **Pinning (§5.4).** The ws1 deployment and the node-side deployment are dedicated, commit-pinned, at the **same commit**, and recorded in every sentinel. The loader refuses a campaign whose two deployments differ, as intake's `pin-check` does. A changed HEAD refuses to resume. The runner never creates or moves a deployment.
6. **The runner chooses nothing scientific.** Sources, run names, models and parameters are frozen in a sealed task file before Snakemake loads. The plan step checks the seal and refuses a task that changed.
7. **Outputs.** Snakemake outputs are sentinels under `<flow_root>/<chain_id>/<campaign_id>/` only: never a Zarr, a recording or a task path, and never `directory()`. Every rule is local and Snakemake runs only on ws1. Each campaign has its own controller directory and lock.
8. **Registry.** No step writes the registry from a compute node. A chain that needs a registry update declares a local ws1 step. That step runs under `flock /tmp/palette-registry-writer.lock` (the ws1 host lock) and writes through `publish_registry_shadow`, which takes the `/groups` `.palette_registry.sqlite.writer.lock`. It refuses unless the deployment's `LATEST_MIGRATION_VERSION` equals the live registry's schema version, checked read-only: a chain step must never be what applies a migration. That stays a re-pin decision.

## Design

### Three inputs

| Input | Who writes it | What it holds |
|---|---|---|
| **Chain definition** (in the repository, reviewed) | a developer, by pull request | The ordered steps of one kind of chain. One JSON file per chain under `workflows/chains/`. |
| **Campaign config** (outside the repository) | the operator | Which chain, the campaign id, `flow_root`, the two pinned deployments, the task folder, the job cap, and the LSF settings for each step. |
| **Sealed task** (outside the repository), one per recording | the operator, with a chain-specific sealing command | Everything scientific for that recording: paths, run names, model ids, parameters, and the digest of each input the chain reads. |

Splitting the chain definition from the campaign config keeps what is reviewed (the commands and validators) apart from what an operator tunes (queue, GPU request, cores, wall time, job cap). That is where the hard-coded resource literals go.

The loader refuses unknown keys in all three files. A campaign config supplies only the per-step `lsf` blocks (parsed by the existing `parse_lsf_settings`), the job cap, the deployments and the paths. It cannot set or override a step's `argv`, `validator`, `gate`, `needs` or `where`.

### A step

A step in a chain definition has exactly these fields:

| Field | Meaning |
|---|---|
| `name` | Unique in the chain. Used in the sentinel name. |
| `destination` | The task key of the path or run this step publishes. Required: the order of checks below depends on it. |
| `needs` | Names of steps whose sentinels must exist first. |
| `where` | `lsf` (one job through `fisheye.flow.lsf`) or `local` (run on ws1). |
| `argv` | The command as a list. Entries may contain `{task.<key>}`, `{attempt_dir}` and `{node_scratch}`. Nothing else is substituted. Each entry expands to exactly one argument: nothing is split, and a task value that is a list is refused. `{task.<key>}` may name only keys the chain definition declares for its tasks. |
| `validator` | The registered name of a Palette validator, and the task keys it is given. Required. |
| `gate` | Optional. The registered name of a predicate that must hold before the step is planned (see "Human gate"). |
| `registry_writer` | Optional, `local` steps only. The step takes the ws1 registry writer lock. |
| `environment` | Optional (added 2026-12-21). The step's command runs under another Python environment, named by sealed task keys (see "A step with its own environment"). |

What the format deliberately cannot express: conditions, loops, expressions, environment variables, shell strings, or a path that is not a task key. A step that needs logic gets that logic in its own Palette command, not in the config.

`validator` and `gate` names resolve through one small registry in the module (`fisheye.flow.probes`, as §5.1 already planned). Adding a name is a code change with a test. A config cannot name arbitrary Python.

### A step with its own environment

Added 2026-12-21 for the SAM 3 mask-seed chain. Some models need packages that Palette's environment cannot hold (SAM 3: Python 3.12, NumPy 1.26; Palette: Python 3.11, NumPy 2.2). Such a step declares the environment its command runs under:

```json
"environment": {
  "kind": "pinned_env_dir",
  "python": "<task key: absolute path of the interpreter>",
  "identity_file": "<task key: absolute path of the environment's identity file>",
  "identity_sha256": "<task key: SHA-256 of that file's bytes>",
  "pythonpath": ["<task key>", "..."]
}
```

Every value is the name of a declared task key, so the environment is fixed at sealing like every other path. The block cannot hold a literal path, a shell string or an environment variable.

What changes for such a step, and what does not:

- The job is still `node-run` at the pinned Palette commit: job scratch, signal handling and the registry guard are the same. Only the child process differs. It is `<python> <argv...>` and not Palette's interpreter.
- The child's `PYTHONPATH` is exactly the sealed `pythonpath` folders (none if the list is empty). Palette's source tree is not on it, and the variables that point Python at Palette's or the user's environment are removed. So are `LD_LIBRARY_PATH` and `LD_PRELOAD`: the job starts through `scripts/py`, which puts Palette's library folder first, and a model's own compiled packages must not load Palette's libraries. `PYTHONSAFEPATH=1` keeps the working directory and the script's own folder off `sys.path`, so the script can import only its environment's packages and the sealed folders. A library folder the other environment needs would be a sealed value; none is supported yet. `HOME` and `XDG_CACHE_HOME` are folders in job scratch, removed with the job, because model libraries write caches there and compute nodes have no home.
- The working directory is the pinned Palette deployment, so `argv` can name a script in the repository by relative path. That script must import no Palette code: it runs under the other interpreter.
- A step like this never writes a Palette store. It writes a plain intermediate to its `destination`; a later ordinary step, under Palette's environment, validates that intermediate and writes the store. One step is one command, so a model that needs both is two steps.
- ws1 checks the environment before it submits: the identity file's SHA-256 must be the sealed one, the interpreter must be an executable file whose path is below the folder that holds the identity file (paths are compared as written; a symbolic link is not followed), and each `pythonpath` entry must be a folder. A difference is a refusal (exit 65), and no job is spent. The node makes the same check again before it launches the command. A controller that restarts while the job is running attaches to it without checking again, so the job's result is still collected.
- The step's sentinel records the environment: kind, interpreter path, identity file path and digest, and the `pythonpath` folders. Sentinels of steps without the block are unchanged.

What the pin proves, and what it does not. The digest is of the identity file, which names what the environment was built from. It shows which environment the task named and that its identity file has not changed. It is not a hash of the environment's contents, so it does not show that no file inside the folder was changed. An Apptainer image pinned by the SHA-256 of the image file is the stronger form, and `fisheye.flow.lsf` already has it for Palette's own image (`ContainerSpec`). It is a second `kind` for this block, refused today and to be added when a chain has an image to run. The block has the same shape for both, so a chain definition changes one block when that happens.

This does not change the chain definition schema id. A definition without the block parses to the same steps and the same digest as before. A deployment older than this change refuses a definition that has the block (unknown key), which is the wanted outcome.

### What the module does

```text
python -m fisheye.flow.chain <plan|step|status|controller|node-run> --config CAMPAIGN.json
```

- **`plan`** (ws1, at Snakefile load): reads the chain definition, the campaign config and every sealed task. It refuses a chain, config or task that does not validate, and a task whose seal does not match. For each recording it reports which steps are done (sentinel present), which can be driven now, and which are not driven and why.
- **`step <recording> <name>`** (ws1, one Snakemake local rule): validates first, then for an `lsf` step submits at most one attempt through `fisheye.flow.lsf.run_attempt` with that step's LSF settings and waits on NFS evidence; for a `local` step it runs the command. It writes the sentinel only if the validator passes. The exact order is under "Order of checks in `step`".
- **`node-run`** (compute node): the payload of every `lsf` step. It makes a scratch folder under the job's own node-local directory, fills in `{node_scratch}`, runs the step's command and passes the command's stdout through. It removes the scratch folder on every exit path, including failure and signals, so a crashed job leaves nothing on a shared path. This keeps `fisheye.flow.lsf`, which intake and training share, unchanged.
- **`status`** (ws1): NFS evidence only.
- **`controller`**: prints the controller directory, the lock and the job cap for `scripts/palette_flow.sh`, as `provider_behavior` does.

The Snakefile is generic: one rule, with the recording and the step as wildcards, whose inputs are the sentinels of the steps it needs. `rule all` asks for the sentinels `plan` says can be driven.

A step's command prints one JSON document to stdout; `flow.lsf` keeps it as `result.json`. The validator may read it, but the verdict comes from the evidence the validator opens itself.

### Order of checks in `step`

`flow.lsf.run_attempt` attaches only to an attempt that has no exit record. If the controller died after a job published but before its validator ran, a naive rerun would submit a second job into a destination that already exists. So `step` does this, in this order:

1. Check the step's gate again, if it has one. A gate that no longer holds stops here; nothing is submitted.
2. Run the validator on the destination. If it passes, write the sentinel and submit nothing.
3. If the latest attempt is still live, attach to it and wait.
4. If the destination is absent, submit one new attempt, wait, then run the validator.
5. If the destination is present and does not validate, refuse (exit 65): an operator incident, with no new attempt and no retry. The operator's fix is to seal the task again with a new run name or path.

Two conditions make this safe, and the loader and tests enforce them:

- **Every step's command must refuse an existing destination.** A command that overwrites cannot be in a chain with frozen names.
- **The commands' own exit codes are not interpreted.** Existing Palette commands do not follow the 0/65/75/1 convention. The module treats any nonzero exit as "failed" and then applies the five checks above.

**Retries.** The campaign config gives each step an attempt cap. Attempts are counted from the step's numbered attempt folders. A retry happens only through check 4, at the next controller run, when the destination is absent. Once the cap is reached the step refuses (exit 65) as an operator incident.

### Human gate

A person never appears in the graph, and no rule ever writes a gate.

- A step may name a `gate`: a registered predicate over validated evidence in the store. For the first chain it is "the box review of this training base is approved for training", checked with the existing `validate_training_detection_review_base`.
- `plan` evaluates the gate. A recording whose gate does not hold is listed as **awaiting review** and its gated step is simply not a target. The controller finishes; a later run picks the recording up once the review has been accepted.
- `step` checks the gate again on ws1 just before it submits (check 1 above).
- The gate returns the digest of the evidence it accepted (for the first chain, the review status digest and the frame-decision digest). `step` passes that digest to the gated step's validator, which requires the published artifact to record the same digests. An edit made after acceptance is therefore caught and not silently cropped.
- The operator command that records the decision (`accept_detect_review`) is unchanged and is never run by the runner.

### Sentinel

`<flow_root>/<chain_id>/<campaign_id>/<recording>/<step>.done.json`, schema `palette.flow_chain_step.v1`: chain id and definition digest, campaign id, recording, step, task seal digest, the validator's name and the evidence digest it returned (computed by the validator from what it opens, never taken from `result.json`), the gate's name and evidence digest if the step has one, the run names produced, both deployment paths and full commits, the attempt, and for `lsf` steps the job id and host.

### What a chain author writes

- the chain definition (JSON);
- a sealing command that writes one task per recording (chain-specific, because choosing sources and names is the scientific part);
- registry entries for any validator or gate the chain is the first to use, each a thin call into an existing validator.

No Snakefile, no submission code, no waiting or retry code, no status page.

## First chain: `training_store`

One task per camera stream. Every command below exists on `main`; this table is the chain definition in prose.

| Step | Where | Command | Done when |
|---|---|---|---|
| `publish_base` | lsf, GPU | `fisheye.utils.publish_sampled_training_base` with the task's frame list | `validate_sampled_training_base` passes on the destination |
| `detect` | lsf, GPU | `fisheye.utils.run_sampled_training_detection_canary` with the task's registered model and explicit artifact and detector run names | `validate_sampled_training_detection_run` passes |
| `review_seed` | lsf, CPU | `fisheye.refinement.refine_detect` passthrough, top one box per frame, explicit run name | `validate_refined_detect_run` passes and the run names its detector run |
| `publish_crops` | lsf, GPU | `fisheye.utils.publish_training_crop_materialization --create-artifact --acquisition-crop-video` | the published artifact binds (`bind_training_dataset_composition`) to the task's crop, detector and review runs |

`publish_crops` carries the gate "box review approved for training". Between `review_seed` and `publish_crops` the boxes are reviewed in the labeling app and accepted by the operator.

Frame choice is scientific, so it happens when the task is sealed, not in the graph: the sealing command runs the merged frame selector (`fisheye.utils.select_motion_weighted_training_frames`) and records the list's path and SHA-256 in the task. The published base then records how its frames were chosen.

Things the first chain has to settle, which are about the chain and not the runner:

- **Where the base lives.** The crop publisher writes a new artifact copied from the reviewed base; it does not add to the base in place. The user's rule is one `<recording>_training.zarr` beside the recording. Proposal: the base is published in the campaign's own folder and reviewed there, and only the artifact with crops is published as `<recording>_training.zarr` beside the recording (question 4).
  **Superseded 2026-12-20.** The user's word: "the recording_training.zarr is *the* source for this, never a diverged thing", and "The training base *is* the training.zarr". The base is published directly as `<recording>_training.zarr` beside the recording, and every later step, crops included, writes into that store (the crop publisher gained that mode in #584). No copy of the base exists anywhere else.
- **Stored image size.** The detector step accepts only a stored image that is a plain resize with no padding. For square 4512x4512 frames that is 640x640 (`configs/fisheye/import_batman_training_canary.yaml`), not the 768x1280 padded image of the June stores.
- **Explicit run names.** `refine_detect` and the detector step take explicit run names already. Any command found without one gets it added first (rule 2).
- **Precedent.** The same commands ran end to end by hand on Batman in August 2026 (`recordings/.palette_benchmarks/training/batman_training_canary_20260806_v1/`), through box review, crop publication and mask review.
- **Lane cameras.** The palm-3 lane recordings cannot use the `detect` step as written (padded images, and boxes that came from a table). That is a separate design: `docs/design/2026-12-20-training-detector-run-producers/`.

## Delivery

| PR | Content | Kind |
|---|---|---|
| 1 | `fisheye.flow.chain` (loader, plan, step, status, controller, node-run), the generic Snakefile, one more `case` arm in `palette_flow.sh`, the validator and gate registry with the entries the first chain needs, the lint test that outputs stay under `flow_root`. Tests use a two-step toy chain with fake LSF, as the existing flow tests do, and cover each of the five checks in `step`. `fisheye.flow.lsf` is not changed. The `palette_flow.sh` change keeps the `intake`, `training` and `provider_behavior` arms byte-identical in behaviour, tested as #556 did; `intake-workflow` reviews that file specifically. | New interface, no caller |
| 2 | `workflows/chains/training_store.json`, its sealing command, tests against a base and stores built by the real tools in a temp folder. | First chain |
| 3 | One camera stream end to end from a pinned deployment, as the canary, including opening a keypoint task on the published crops. Then the other 15. | Run, needs the user's go at each stage |

`provider_behavior` and `training` keep their own modules until someone moves them. Intake's code is not touched; the one shared file that changes is `scripts/palette_flow.sh`, as described for PR 1.

## Questions for the user

1. **Order.** Build the generic chain before intake on the runner meets its exit criteria (§6.4), reversing §10 decision 4? (You said yes to the option on 2026-12-20; this records it against the decision it changes.)
2. **A stage description file.** Accept a chain definition file, limited as described under "A step", although §9 said "no YAML stage language"? The alternative is one Python step module per chain, which is what you asked to avoid.
3. **Chain definitions in the repository, campaign configs outside it.** Is that the right split? It means a new chain is a reviewed pull request, and a queue or wall-time change is not.
4. **Where the training base lives** before its crops exist: in the campaign folder (proposed), or beside the recording under another name?
5. **Who builds PR 1.** `intake-workflow` owns the runner; `palette-training-data` has the first chain and the go to build the stores. Proposed, and agreed between the two sessions: `palette-training-data` writes PR 1 and PR 2, `intake-workflow` reviews both.

## Decision log

- 2026-12-21: `environment` added to a step (section "A step with its own environment"). The user, in the `palette-training-data` session, on letting a chain step run in its own container image for the SAM 3 mask-seed chain: "Can we start it". No image of the SAM 3 environment exists, so the first kind is a pinned environment folder with a sealed identity-file digest, which `sam3-finetune` has and has run on the cluster. The image kind is described and refused until an image exists. `sam3-finetune` asked for one step with two commands or two steps; the answer is two steps (`infer` under the other environment, `seed` under Palette's), because a step is one command with one destination and one validator. Open for the user: whether the environment-folder pin is acceptable for seeds, or whether seeding waits for an image.
- 2026-12-20: question 4 answered by the user in the `palette-training-data` session: the base is the store beside the recording; nothing is kept in the campaign folder but sealed tasks, frame lists and the model spec. `workflows/chains/training_store.json` is written to that. Questions 1, 2, 3 and 5: the user's "I agree with these" was relayed by `tailcycle-net` from the `universal-pose-model` session; that relay also covered question 4 as first proposed, which the direct answer above replaces.
- 2026-12-20: reviewed by `intake-workflow`. Added: the order of checks in `step` and the rule that every command refuses an existing destination; both deployments at one commit; the registry step's locks and its refusal to migrate; the gate rechecked in `step` and its evidence digest bound to the gated step; `node-run` so that `fisheye.flow.lsf` stays unchanged; the loader refusing unknown keys and campaign overrides.
- 2026-12-20: drafted after the user asked for the training-store chain to go through Snakemake and to avoid another small planner. `intake-workflow` recommended a generic chain over a fourth step module and supplied the list under "What must not change". `palette-lite-supervisor` and `full-pipeline-runner` reported no runner work in flight.
