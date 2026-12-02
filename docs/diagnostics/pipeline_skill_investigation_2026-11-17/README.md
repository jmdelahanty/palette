# Pipeline skill investigation, 2026-11-17

Six reports written by parallel investigators reading main at `8d5d7809`, as
groundwork for per-step Claude Code skills. Each covers one slice of the
pipeline and cites file and line. They are a snapshot: pins, counts and "live"
states in them were true on 2026-11-17 only.

| File | Slice |
|---|---|
| `01_intake.md` | Rig delivery to registered recording |
| `02_detect_crop.md` | Detection, quality, refinement, crops |
| `03_pose_masks.md` | Keypoints and subject masks |
| `04_analysis.md` | Analysis workflows, chaser analytics, cohort release |
| `05_training_loop.md` | Labeling, training, promotion |
| `06_orchestration.md` | Launchers, LSF kernel, runner, registry writes |

Markers in the reports: `[V]` verified by the investigator in code or on disk,
`[I]` inferred.

## Corrections

Found after the reports were written, by the `cluster-training-workload`
review the same day. The reports are left as written.

- `06_orchestration.md` says the Python LSF kernel generates a job script that
  re-checks the commit on the node. It does not. The kernel in
  `src/fisheye/cluster/lsf/` exports `PALETTE_COMMIT` and nothing on the node
  reads it. Only shell launchers re-check, for example
  `scripts/submit_analysis_workflow_bsub.sh`.
- `05_training_loop.md` ties the registered pose run
  `pose_head_192_..._20260915` to `experimental_training/run_yolo11n_pose_100e.sh`.
  That script produced a different, unregistered run on 2026-09-14. The
  registered run was a direct `train_pose` call at clean commit `7c7df69f`,
  and it wrote the registry itself.
- Where a report implies models were trained on the cluster: none was. All 13
  registered training runs ran on the ws1 GPU. The `gpu_l4` jobs with
  "training" in their names run inference or data preparation over training
  data.

## Not confirmed by anyone

Status as of 2026-12-02 is given after each item.

- That the detection planners refuse unified v2 recordings. This is from code
  reading; no planner dry-run was made. *Confirmed 2026-11-30 for the
  whole-video planner from the registry and the code, and fixed by PR #491
  (`19322674`). The clipped planners are still unchecked.*
- The procedure in `01_intake.md` section 3 for resubmitting a failed import.
  It is inferred from code and log history.
- That registry finalizers write the registry from LSF nodes. Three reports
  say so; it was not re-checked. *Confirmed 2026-12-02 for the whole-video
  detection planner: its `registry_reconcile` job runs
  `fisheye.utils.registry_rescan` on the `short` queue
  (`src/fisheye/cluster/whole_video_detection.py`). Other finalizers are
  still unchecked.*
