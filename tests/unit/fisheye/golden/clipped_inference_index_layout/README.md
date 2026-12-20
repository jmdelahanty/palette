# Golden plans for the clipped index-layout tests

`legacy_keypoints_plan.json.gz` and `legacy_native_detection_campaign_plan.json.gz` were re-captured on 2026-12-20
when the walkthrough branch was merged with the clipped-orchestrator branch. Commit e7f7eafed on the walkthrough
branch resized the native detection job from 8 slots / 120 GB to 2 slots / 30 GB, from a measured run on the same
clip work-unit worker. Against the goldens captured on main, the only differing lines were `cores_per_task`,
`mem_gb` and `ncores` of the detection job (checked line by line before re-capturing). `legacy_downstream_plan.json.gz`
did not change.
