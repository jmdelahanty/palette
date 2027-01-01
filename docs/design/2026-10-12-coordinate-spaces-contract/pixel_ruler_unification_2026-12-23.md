# Addendum: one pixel ruler for stored points (2026-12-23)

Addendum to the coordinate-spaces design record (`README.md` in this folder,
palette#377). Plan only: nothing here changes code, stored data or contracts.

**Ownership (Jeremy, 2026-12-23, given in the Palette owner session):**
- The coordinate-spaces session owns this addendum, the §2 ruler definitions and the §10 deviation list.
- The eye-angle session (problem-tree node `pal-tkgk`) owns the survey and the successor design for eye-geometry runs (D4).
- The subject-shape session (node `pal-9j5t`, a child of `pal-tkgk`) owns the successor design for subject-shape runs (D5–D10) and tail-posture views (D11).
  - D5–D10: Jeremy said so in the eye-angle session on 2026-12-23, as relayed by that session: "There's also a subject-shape agent now that can be briefed about owning the subject-shape ruler fix." This supersedes an earlier relay, via Crimson, that gave these runs to the eye-angle session.
  - D5–D11 confirmed: Jeremy said so in the subject-shape session on 2026-12-24 ("Yes and yes to both please"), as relayed by the eye-angle session.

## The ruler

§2 already fixes the rulers. This addendum restates them only so that a finding can be checked against them:
- points: `continuous_pixel_edge`, which is the meaning of Palette's `continuous`. Pixel `i` spans `[i, i + 1)`, with its centre at `i + 0.5`.
- boxes: `pixel_edge_half_open`;
- raster indices: `pixel_center`.

## What the survey found

Source: `pixel_ruler_survey_2026-12-23/inventory.md` beside this file. It is a byte copy of the survey made read-only on main `a58a63e4f` (sha256 `211fb0bd96a38f7e7753af571d6eb255c47b96167d082571983b182e896ad395`).

Its synthetic tests and their outputs are held by the survey owner in `~/phd-projects/palette/evidence/pal-tkgk/survey_2026-12-23/`:

| File | sha256 |
|---|---|
| `t1_mask_rulers.py` | `ba93ed80f587c427b28a1155e927a41cd5843498348e2d7ede652aa10ec6bd27` |
| `t1_output.txt` | `b9502e56fa22bc7684acab1d2b605b09fdd6259d5a44bea18e073cd85786183d` |
| `t2_transforms.py` | `9a04cc1ae2704b3fd3c62c29ec19965bc43b99da46e36c1a7fa4a3dec05c96e0` |
| `t2_output.txt` | `12e483abbff8940dce57e5d844eae40b487bc120ddc1c33ce64149dd385752ad` |

I rechecked three claims on main `10242efa`, and all three hold:
- `tests/unit/fisheye/test_mask_geometry.py` pins the raster centroid.
- `shared/subject_mask_coordinate_publication.py` declares `centroid_xy` as `continuous` while naming its operation `mean_foreground_pixel_center_xy_v1`.
- `shared/pixel_frame_authority.py` chooses its edge or pixel-centre scale formula by the label.

**Mislabelled surfaces: raster-index values under `continuous`.** Each is 0.5 px up and left of its label. The ids are the inventory's.
- D1–D3: subject-mask and refined-mask `metrics/centroid_xy`, and refined eye `ellipse_params` centres.
- D4: `analysis/eye_geometry_runs` ellipse centres (#611). Three runs are staged and none is imported.
- D5–D10: every point array of `analysis/subject_shape_runs`, and its source-camera publication.
- D11: tail-posture-view `head_xy` and `tail_keypoints_xy`.
- D11b (added 2026-12-24, from the subject-shape session's change-site map; checked on main `36004437`): tail-kinematics `tail_angle_sample_xy`. It is derived from subject-shape `tail_sample_xy`/`tail_base_xy` and published as `continuous` (`shared/tail_coordinate_publication.py:129, 1184`), so it is raster by inheritance. Tail angles and lateral deflection are differences and do not change. It follows its source shape run's ruler and must not add its own shift. Owner: the subject-shape session, with D11. It was proposed here without Jeremy's word; the session took it on and fixed it in palette#708.
- D12: subject-position runs from the two mask estimators.
- D13: the Palette image-fit dish circle.
- D14: the legacy `dish_mask` centre. It is a raster index that is then rescaled as if it were on the edge ruler, so it is off by about `0.5·(s − 1)` px after the rescale.
- B1, a box: the classical subject-segmentation `bbox_xyxy` is inclusive where half-open is assumed.

**Not determined.**
- K1, pose keypoints. Palette's pose path only pads and translates, so each model reproduces the ruler of its training labels, and those labels are mixed. The survey's §C gives the per-model measurement that settles it.
- The Orange dish-circle fit.
- Whether production detection ever used the Ultralytics LetterBox and `scale_boxes` path, which shifts y by up to −1.7 px on 4512×1792 frames. Each run records its pre-resize and `imgsz_applied`.

**What the error affects and what it does not.**
- Unaffected: directions, angles, lengths, and velocities from a single estimator. Eye angles read only an ellipse's angle and axis lengths.
- Affected: positions, by 0.5 px per axis. At about 53 camera px/mm that is about 0.01 mm.
- Where it shows up:
  - comparing estimators, or switching estimator within a track (a 0.71 px jump);
  - dish inside/outside tests and wall distance against detection centres;
  - chaser distance when the fish position comes from a mask estimator;
  - overlays;
  - near-ties in nearest-component eye assignment.

**Guardrails check labels, not values.** No validator would catch D1–D14, B1 or K1.

## Constraints

- **No rewriting of stored runs.** The precedent is palette#637: named successor recipes record `stored_point_convention`, and historical ids keep their meaning. That follows AGENTS.md: "do not rewrite historical evidence to fit them".
- **Crimson's readers require the label `continuous` for points.** The contracts are `palette-crimson/keypoint_read.md` and `subject_shape_read.md` in agent-contracts. Relabelling a surface as `pixel_center` would break those readers. Adding 0.5 under the same label changes values and digests, so it needs a new version.
- **A raster value labelled `continuous` takes the wrong scale formula.** If a raster value labelled `continuous` were ever scaled (`s ≠ 1`), `pixel_frame_authority` would apply the edge formula to it. Crops are `s = 1` today.

## Plan

Each step is its own PR, in the order below. A step marked **(Jeremy)** waits for his word.

1. **The shared kernel (contract owner).**
   - Add edge-returning variants beside `mask_pixel_centroid`, `batch_mask_spatial_metrics`, `measure_mask_ellipse*`, and the contour and skeleton helpers in `shared/mask_geometry.py`.
   - Keep the existing functions unchanged, so the test that pins them still passes. Their callers and the publishers' re-derivation checks keep working.
   - Classification: behaviour-preserving addition.
   - **Done 2026-12-24:** palette#664, merged `36004437`. Each `*_edge` variant returns its original's output with exactly 0.5 px added to every point through `raster_index_points_to_pixel_edge`, so a stored raster value maps exactly to its edge value. The skeleton and `skimage` contour paths live in `analysis/subject_shape_runs.py`, not in this module; their successor applies the same helper.
2. **A reader-side ruler lookup (contract owner) (Jeremy).**
   - One table maps each known producer/method version that stores raster values under `continuous` to `raster_index`. Readers consult it, and stored attrs are never edited.
   - It gives consumers a way to know the true ruler of historical runs without rewriting them.
   - Classification: enforcement correction for the consumers that adopt it.
3. **Producer successors, in dependency order (Jeremy, per family).** Each successor is a new method version. It writes edge values under `continuous` and records its ruler, following #637.
   - a. Subject-mask and refined-mask metrics (D1–D3); these feed D12.
   - b. Subject-shape runs and tail-posture views (D5–D11). This touches the subject-shape publication contract and Crimson's `subject_shape_read`. Owner: subject-shape session.
     - **Producers done:**
       - D5–D10: palette#688, merged `cc91bc459`. Subject-shape bundle profile v6 / method 13 writes edge-ruler points and seals `stored_point_convention`. Methods 11 and 12 stay raster and admitted.
       - D11 and D11b: palette#708, merged `3e9d3ac65`. Tail posture and tail kinematics method version 2 seal the `stored_point_convention` inherited from the shape source and shift no tail point. Version 1 stays admitted on raster sources only.
     - No real method-13 run exists yet, and nothing is deployed.
     - Still open: the display shift in the two overlay tools (step 4 note).
   - c. Eye-geometry runs (D4); low priority, because centres are not used by angles. Owner: eye-angle session. Jeremy decided on 2026-12-23, in the eye-angle session as relayed by it, that the three staged runs are imported as they are: "So long as future runs are correct, I think A is okay. .5 pixels at about 50 microns per pixel is acceptable to me." Recipe `darkness_weighted_second_moments_in_refined_mask_v1` therefore stays a known raster-index deviation, which step 2's lookup lists. Its successor needs its own recipe id, because the v1 recipe record describes raster-index coordinates.
     - **Done:** palette#675, merged in `4aa2f616`. It adds recipe `darkness_weighted_second_moments_in_refined_mask_v2`, whose record describes edge coordinates and carries `stored_point_convention = continuous_pixel_edge`. The v1 record bytes and digest are unchanged.
   - d. Dish image-fit (D13) and the legacy dish rescale (D14).
   - e. B1: fix the inclusive box or refuse to publish it.
4. **Consumers that mix rulers (contract owner).**
   - Every consumer in the survey's §D refuses inputs whose rulers differ under step 2's lookup.
   - No consumer applies its own shift. A shift lives only in a producer successor, so there is one place where the +0.5 happens.
   - Added 2026-12-24: `analysis/core_chaser_relative_frame_adapter.py:238-292` subtracts the subject-shape body origin (raster) from chaser points (edge, from the Citrus homography).
   - Displays that draw a family's points on a raster `imshow` axis are proposed for that family's successor owner rather than step 4: `visualization/visualize_subject_shape_overlays.py` and `analysis/gaze_convention_validation.py`. The subject-shape session has taken these on; Jeremy has not stated an owner. The successor map is `~/phd-projects/palette/evidence/pal-9j5t/change_site_map_2026-12-24.md`.
5. **Keypoints (K1) (Jeremy).**
   - First run the survey's per-model residual measurement against held-out web-editor labels.
   - Then either retrain on edge-ruler labels only, or declare each model's measured ruler in its preprocessing record (a new admitted value beside `inherited_from_palette_training_labels_v1`).
   - Separately, change the ROI clip from `[0, roi_w − 1]` to `[0, roi_w]`.
6. **Outside Palette.**
   - The Ultralytics `scale_boxes` path: first find out whether any production run used it.
   - The Orange un-letterbox and the Orange dish-circle ruler (Orange).
   - Crimson's point-read contracts (agent-contracts).
     - **Decided 2026-12-25 (Jeremy, in the palette-agent-contracts session, as relayed by it):** external readers such as Crimson may apply a declared conversion to the edge ruler. Rules:
       - It is applied only when the run's exact identity is listed as raster: recipe id + recipe sha256 for eye geometry; method name + version for subject shape (methods 11 and 12 raster, 13 edge).
       - It adds 0.5 to x and y of point fields only. Lengths, axes, angles and half-open boxes are never shifted.
       - Unknown identities refuse; the ruler is never inferred from the label.
       - A converted value is used for display or comparison inside the reader and is never written back or republished.
       - Drawing raster points unconverted on a raster-index image axis is also correct: one ruler per drawing.
     - The conversion equals the step-1 kernels' shift (`raster_index_points_to_pixel_edge`), so it reproduces a successor's value to within one float32 ulp.
     - Contracts: agent-contracts #160 `eye_geometry_read` §8 (at `fbb26b0e`), and the coming `subject_shape_read` amendment.

## Decisions for Jeremy (open)

| # | Question | Recommendation |
|---|---|---|
| i | Mark historical runs by editing their attrs, or only through a reader-side lookup? | Reader-side lookup (step 2). Attrs stay untouched. |
| ii | Keep `continuous` as the edge name and move raster surfaces to +0.5 successors? | Yes. Relabelling to `pixel_center` breaks Crimson's readers. |
| iii | Pose models: re-measure, retrain or annotate? | Measure first (step 5); choose after. |
| iv | Shifts in consumers, or only in producers? | Producers only. Palette consumers refuse mixed rulers. Scope settled 2026-12-25: iv covers Palette's own consumers only; external readers follow the declared conversion in step 6. |
| v | Priority | Steps 1 and 2 now, since they are cheap and change no science. Then 3a, then 3b, as ordinary work. Every position error is 0.5 px (about 0.01 mm). |
