# Training data export: findings, 2026-12-08

Contradictions and gaps found while building the read-only training-data
catalogue (`fisheye.utils.training_data_catalog`) and the collaborator reader
(`docs/examples/palette_zarr_reader.py`). Nothing here was changed; each item
needs its own decision.

Evidence: a read-only query of the live registry (schema 83, `sqlite3 mode=ro`),
`zarr.json` reads and `mode="r"` array reads, at main `3ac5a2c8`. Items marked
*peer* were reported by another agent session and not re-checked.

## Contradictions

| # | What disagrees | Detail |
| --- | --- | --- |
| C1 | Detect v004 layout vs current exporter | v004 (and v001-v003, v007) store boxes in `crop_runs/<run>/bbox_norm_coords`, one row per image. The current exporter and `docs/detection_merged_export_contract.md` write `refined_detect_runs/<run>/instances` on a frame axis. A reader written from the contract cannot read the deployed model's training set. |
| C2 | Subject-mask labels coded `auto` | All 9,459 channel labels (3,153 rows x 3) in the only subject-mask set have `label_origin_codes = 1` (auto), though the source run name reads as reviewed. **Resolved (Jeremy, 2026-12-08):** merged-set labels are human-reviewed; the code records how a label was seeded. |
| C3 | `/nvme1` paths | 113 `datasets` rows point at `/nvme1` and are `missing`. |
| C4 | Skeleton specs | Registry `pose_skeleton_specs` (8 rows) lacks `pose_skel_traditional_v3`, `pose_skel_head_tail11_fins_v1/v2`. Three specs share the name `pose_schema`; `pose_skel_ba1103cdcdc2` has null labels; `pose_skel_c49cc8c15b8b` has shape [5,3] and 3 labels. |
| C5 | Pose-head skeleton naming | zarr `pose_schema:traditional_v1`; registry set row `pose_skel_d93663a59179`. |
| C6 | Review status attr vs admin verdict | ravis 17-16-51_a4 zarr `needs_review`, admin `accepted_with_corrections` (*peer*). |
| C7 | `fisheye.api.open_recording` | Reads family `latest`; ignores root `keypoint_bundle_authority` (88 stores) and `subject_mask_authority` (4); refined detections live under `instances/` so come back empty. |
| C8 | Registry skeleton ids never used in zarrs | No keypoint run on disk uses any `pose_skel_<12 hex>` id. |
| C9 | One id, two point counts | `pose_skel_traditional_v2` = 5 points almost everywhere, 3 points in `pose_cedar_shadow_pose_traditional_v2_v001/v002`. |
| C10 | Sets disagree with themselves | `..._traditional_v2_v001`: 3 stored points, `kpt_shape [5,3]`. `..._v002`: 5 stored points, 3 names; a registered pose model was trained on it. |
| C11 | Mask runs not selectable | 200 stores hold subject-mask runs; the resolver selects one in 73. The rest: "no stable complete selector-eligible run is selected". |

## Metadata gaps (486 recordings, 412 recording-subject rows)

| Field | Coverage | Gap |
| --- | --- | --- |
| Age (`dpf_at_acquisition`) | 412/412, 5-12 dpf | none |
| Subject row | 412 of 486 recordings | 74 recordings have none (44 legacy, 30 unified) |
| Genotype / line | 348/412 named | 16 null (all *Danionella*), 48 `EXPERIMENTAL` |
| Pigmentation | 280/412, AB only | Casper_HHMI (22), transgenic (46), EXPERIMENTAL (48) have none; only AB is in `strain_label_mappings` / `strain_trait_expectations` |
| Pigmentation origin | 36 observed, 244 strain-expected | mostly inferred |
| Protocol / rig | 27 / 30 recordings null | untraced |
| Keypoint skeleton in run attrs | 101 raw 5-point runs (89 analysis + 8 training stores) record none anywhere | names must be inferred |

## Training data gaps

- No merged set or registry spec for `traditional_v3` (10 pt; 32 training zarrs, 6,339 rows) or `head_tail11_fins_v2` (19 pt; 16 zarrs, 10,610 rows, mask-derived).
- 7 merged pose sets under `recordings/.palette_benchmarks/training/` are unregistered (including the 12,704-row five-point v3 set, never trained).
- 3 registered sets have no merged zarr: `detect_..._v004_repair_check_v001`, `pose_pose_box_only_smoke_v001`, `pose_cedar_shadow_manual_gray_latest_traditional_894ad574_v004` (lost; weights survive).
- `detect_omnifin0_palm3_lanes_v001/zarr/..._v004_subset.zarr` declares `set_id = detect_all_available_detect_training_v004` (builder bug, fixed in the palm-3 tools; the zarr is corrected when the set is built, per palette-training-data). The catalogue excludes the whole palm-3 folder (`EXCLUDED_SET_DIRS`).
- Source trail: source zarrs named in `source_index` are missing for 56/60 (detect v004), 55/59 (pose v2), 15/15 (masks).
- The subject-mask merged zarr has no `training_export.set_id`.
- `training_run_inputs` has 0 rows; its backfill was never approved (*peer*).
- The eye-mask training run and its 3 sets have null `task_type` in `training_runs` / `training_sets`.
- YOLO detect/pose metrics live in `final_metrics_json` (`metrics_source = best.pt:train_metrics`); `best_metric_*` is filled only for the U-Net, by design (*peer*: cluster-training-workload). Not a gap.
- `pose_head_192_recovered_reviewed_v001.manifest.json` is mode 600; everything else checked is world-readable.

- Per-recording training zarrs mix finished labels with seeds and unfinished work. 10-point (`traditional_v3`) runs: 5 `approved`, 22 `needs_review` seeds. 19-point runs: 52 refined runs, about 4,800 rows with hand-placed points (`keypoint_origin = 3`), 5,801 `training_eligible`. Readers must filter on `review_state` / `training_eligible`.
- Jeremy's unfinished labelling (labeling store, read-only): 9 tasks started and never completed, all on recordings assigned to him: 4 keypoint (Batman 2026-07-21T20-12-57Z arenas 1 and 4; RedScare 2026-06-23T16-43-36Z arena 4 and 17-16-51Z arena 3) and 5 mask components on Batman 20-12-57 (body a1/a3, eye_left a1/a3, eye_right a2). Mask checkpoints saved after each task's last Apply exist only in the labeling store.

- `analysis/subject_shape_runs`: 93 recording stores, 112 runs, no `latest` selector anywhere, all `stage_selector_eligible = False`; canary runs sit beside the production-named ones. GoodBatBadBat/GoodCopBadCop body masks exclude the tail, so their midlines (median 74 px) stop at the trunk and `tail_tip_xy` marks the mask's end; sleepyfish 08-06 midlines span the whole fish (median ~190 px). Verified by drawing splines on a decoded GoodBatBadBat frame and on both source masks.

## Verified to work

- All four current merged sets read with the standalone reader (`python -I`, no Palette import).
- GoodBatBadBat 2026-08-10 arena 1, frame 300: refined box and five `keypoints_img` points drawn on the full-range decoded frame land on head and landmarks.
- Sleepyfish 2026-08-06 cam2010093: 10/10 sampled refined masks: crop contains the detection box, body centroid inside it, frame indices agree.
