# Chain definitions

One JSON file per chain, read by `fisheye.flow.chain` and driven by
`workflows/chain.smk`. A definition lists a chain's steps: the command, the
steps it needs first, the task key of what it publishes, the registered
validator that decides it is done, and an optional registered gate.

A definition is reviewed by pull request. A campaign config (outside the
repository) can tune a step's cluster resources and attempt cap, and nothing
else. Design: `docs/design/2026-10-07-workflow-runner/addendum_2026-12-20_generic_recording_chain.md`.

## Chains

- `training_store.json`: builds a recording's `<recording>_training.zarr`
  (base, registered detector run, review run, crops after the box review is
  accepted). Tasks are sealed by `fisheye.utils.seal_training_store_tasks`.
  See "Building a recording's training store on the cluster" in
  `docs/training_data_workflow.md`.
- `full_frame_training_store.json`: builds the same store for a recording
  that has only a full-frame video: no crop video, no detector run. Steps:
  `publish_base` (the same command as `training_store`), `box_start`
  (`fisheye.utils.start_refined_detect_from_scratch`: a complete box run with
  no boxes, for a person to draw every box), and `publish_crops` after the box
  review is accepted (`publish_training_crop_materialization
  --sampled-images-full --roi-size <sealed size>`: crops cut from the store's
  own full frames). The maintainer's decisions: 2026-12-24, "yes, we should
  make it possible to make crops just from the full frame video"; 2026-12-25,
  "Lets do 400 frames randomly through the recording, I agree drawing from
  scratch to start, and that crop size should be fine" (896 x 896 pixels).
  Tasks are sealed by `fisheye.utils.seal_full_frame_training_store_tasks`,
  which chooses frames uniformly at random from a seed (or takes supplied
  frame lists) and refuses a recording that has a crop stream: that one
  belongs to `training_store`. A store built this way has no `detect_runs`,
  and its crops carry no pixel format name for now. See "A recording with only
  a full-frame video" in `docs/training_data_workflow.md`.
- `subject_mask_seed.json`: mask seeds from a registered promptable model
  (design `docs/design/2026-12-20-sam3-mask-seeds/README.md`). `infer` runs
  `scripts/sam3_mask_seed_infer.py` under the pinned SAM 3 environment
  (`environment` kind `pinned_env_dir`) and writes a job intermediate; `seed`
  writes `subject_mask_runs/<seed_run>` into the training store; `editable_run`
  (`fisheye.utils.prepare_refined_subject_mask_run`) makes
  `refined_subject_masks_runs/<editable_run>` from it, carrying the seed's
  per-row validity. The `seed` step's validator gets the sealed base-weights
  and environment-identity digests, the prompt recipe and the intermediate's
  path: the run must record those, and the intermediate is re-hashed and must
  be the file the run was made from (its digest is known only after `infer`,
  so it cannot be a sealed key or an argument of `seed`). What stays unbound:
  the seed command itself is not given the intermediate's digest, and the
  intermediate must still exist when the `seed` step is validated (the
  campaign cleans it up only after that, as for `infer`). A step that needs only `seed` (for example keypoint
  candidates) can be added beside `editable_run`. Tasks are sealed on ws1 by
  `fisheye.utils.seal_subject_mask_seed_tasks`, which looks the model up by
  run id in the registry opened read-only (models are registered by
  `fisheye.utils.register_promptable_mask_model`), re-hashes the weights, base
  weights and environment identity file, and refuses a crop run whose size or
  pixel contract the model was not trained on. Before it trusts anything a
  crop run of the acquisition-hybrid provider records about its rows, it runs
  the training crop publication validator on it
  (`bind_training_crop_materialization`) and refuses a run that does not
  pass; crop runs of other providers are not validated. It then reads the
  crop run's pixel contract together with the compression of its crops and
  seals both (`crop_pixel_contract`, `crop_source_compression`). The sealed
  compression is the rule only, as canonical JSON of `status`, `kind`, `rule`
  and `qp` (the constant QP; null for lossless), so it is the same whichever
  attribute of the crop run recorded it. The contract is read by row: a crop
  run in which some rows have no named pixel format (full-frame fallback rows
  of an acquisition crop run) is sealed when at least one row is named, and a
  third key, `crop_row_naming` (row counts, unnamed rows by reason, and a
  digest of which rows are named), binds the rows. The task has 23 keys.
  `infer` still runs on every row. `seed` is given the three keys, runs the
  publication validator again, refuses a crop run whose contract, compression
  or row naming is no longer the sealed one, writes the unnamed rows empty
  and not valid on every component (`crop_pixels_not_named`), and records
  what it read on the seed run; the `seed` validator checks the run against
  the crop run and the three keys (design
  `docs/design/2026-12-24-seed-crop-compression/README.md`). A task sealed
  before these three keys existed (20 keys, the November 2026 campaign) does
  not load under this definition: its finished steps stay done (sentinels),
  `plan` lists it as skipped, and a new store is sealed into a new campaign.
  An unfinished step of such a task
  cannot be finished by the chain under this definition.
