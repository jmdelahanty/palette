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
