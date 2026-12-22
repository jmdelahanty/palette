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
- `subject_mask_seed.json`: mask seeds from a registered promptable model
  (design `docs/design/2026-12-20-sam3-mask-seeds/README.md`). `infer` runs
  `scripts/sam3_mask_seed_infer.py` under the pinned SAM 3 environment
  (`environment` kind `pinned_env_dir`) and writes a job intermediate; `seed`
  writes `subject_mask_runs/<seed_run>` into the training store; `editable_run`
  (`fisheye.utils.prepare_refined_subject_mask_run`) makes
  `refined_subject_masks_runs/<editable_run>` from it, carrying the seed's
  per-row validity. A step that needs only `seed` (for example keypoint
  candidates) can be added beside `editable_run`. The sealing command for this
  chain is not written yet: it must resolve the model in the registry on ws1
  and seal every key in `task_keys`.
