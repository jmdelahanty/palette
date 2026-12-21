# Golden plan for the whole-recording keypoint planner

`ultralytics_plan_before_producer_choice.json.gz` holds every rendered form of the Ultralytics plan from
`fisheye.cluster.keypoints.whole_recording`, captured on 2026-12-20 from the planner at commit a827e4a4b (the
keypoints-planner branch before any planner source was edited), by calling
`collect_ultralytics_plan_artifacts` in `test_whole_recording_keypoint_planner_preservation.py`.

It is one JSON object of name to text: the command line's `--dry-run --json` and `--dry-run` output, the four
files of the materialized plan bundle and the run-root listing, and two further plans built through
`build_plan` (caches still to be built by a shared job; a provider record with a separate crop-geometry run,
non-default resources and the optional assertions). The temporary directory and the two manifest digests that
contain it are replaced by placeholders; nothing else is.

Re-capture it only for a change that is meant to alter the Ultralytics plan, and say in this file what changed.
