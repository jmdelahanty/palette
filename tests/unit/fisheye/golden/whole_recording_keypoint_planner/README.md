# Golden plans for the whole-recording keypoint planner

Both files hold every rendered form of the Ultralytics plan from `fisheye.cluster.keypoints.whole_recording`,
as one JSON object of name to text, produced by `collect_ultralytics_plan_artifacts` in
`test_whole_recording_keypoint_planner_preservation.py`: the command line's `--dry-run --json` and `--dry-run`
output, the four files of the materialized plan bundle and the run-root listing, and two further plans built
through `build_plan` (caches still to be built by a shared job; a provider record with a separate crop-geometry
run, non-default resources and the optional assertions). The temporary directory and the two manifest digests
that contain it are replaced by placeholders; nothing else is.

- `ultralytics_plan_before_producer_choice.json.gz`: captured on 2026-12-20 from the planner at commit a827e4a4b,
  before a second keypoint producer was added. Never re-capture it. The prediction and finalize jobs, the cache
  jobs, the target records and every other plan field are still compared with it.
- `ultralytics_plan_registry_deferred.json.gz`: the plan as it is now, compared byte for byte. Captured on
  2026-12-20 for the change that removed registry access from the last job, requested by the planner's owner.
  Against the first file, line by line (checked before capturing), the only differences were:
  - the last job (`registry_finalize`, candidate validation): `--registry <path>` removed from its command,
    `--env PALETTE_DISABLE_REGISTRY_WRITES=1` added, and its metadata key `registry` replaced by
    `registry_access: "none"`; its name, resources, dependency, log paths and expected outputs are unchanged;
  - a new plan field `deferred_registry_update`;
  - two lines of the `--dry-run` text that print that field.

Re-capture the second file only for a change that is meant to alter the Ultralytics plan, and say in this file
what changed. A change that is meant to alter a prediction or finalize job also has to say why the comparison
with the first file is being narrowed.
