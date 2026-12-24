# Pixel-ruler inventory of stored image-point surfaces (Palette, origin/main a58a63e4f)

Survey date 2026-12-23. Code: worktree pixel-convention-survey-20261223 (detached at a58a63e4f), read only.
Tags: MEASURED = synthetic test run (scripts t1_mask_rulers.py, t2_transforms.py, outputs t1_output.txt, t2_output.txt beside this file);
READ = code/doc reading (file:line, paths relative to src/fisheye/ unless stated); ND = NOT DETERMINED.
Rulers: EDGE = continuous_pixel_edge (pixel i centred at i+0.5); RASTER = pixel_center / raster index (pixel i centred at i, i.e. 0.5 px up-left of EDGE); HO = pixel_edge_half_open boxes.

## A. Label/reality disagreements

| # | Surface | Producer | Label | Actual | Evidence |
|---|---|---|---|---|---|
| D1 | subject_mask_runs `metrics/centroid_xy` (U-Net, SAM, swim-bladder, merges) | segmentation/infer_unet_subject_masks.py:695-725 (torch), :794-826 (numpy); shared/subject_mask_coordinate_publication.py:2117-2131 (publisher recompute) | descriptor `continuous` (subject_mask_coordinate_publication.py:2704-2710) while the same record's operation id says `mean_foreground_pixel_center_xy_v1` (:2655) | RASTER | MEASURED: both U-Net functions give (6.5,3.5) for rows 3-4/cols 5-8 (edge truth 7.0,4.0) |
| D2 | refined_subject_masks_runs `metrics/centroid_xy` | shared/mask_geometry.py:88-142 `batch_mask_spatial_metrics` via refinement/finalize_subject_masks.py:4486, tune/refined_subject_mask_review.py:981-991,1981,2678 | `continuous` (refined_subject_mask_coordinate_publication.py:3039-3047) | RASTER | MEASURED (6.5,3.5) |
| D3 | refined_subject_masks_runs `components/<eye>/geometry/ellipse_params` centre | finalize_subject_masks.py:5002-5006 -> mask_geometry.measure_mask_ellipse (cv2.fitEllipse on findContours) | `continuous` (refined_subject_mask_coordinate_publication.py:2737-2744) | RASTER | MEASURED: centre (27.5,14.5) vs edge (28,15) |
| D4 | analysis/eye_geometry_runs ellipse centre | analysis/eye_geometry_runs.py:454-485 -> mask_geometry.measure_mask_ellipse_darkness_weighted (:713-812) -> measure_mask_ellipse_moments (np.nonzero indices) | `continuous` (shared/eye_geometry_run_contract.py:238-277; centre_semantics weighted_centroid :261) | RASTER | MEASURED (27.5,14.5) |
| D5 | subject_shape_runs `components/*/centroid_xy`, aggregate `component_centroid_xy` | analysis/subject_shape_runs.py:1528-1558 (batch_mask_spatial_metrics) | `continuous` (shared/subject_shape_coordinate_publication.py:3001-3046) | RASTER | MEASURED |
| D6 | subject_shape `components/{swim_bladder,eye_*}/ellipse_params` centre | subject_shape_runs.py:1513-1525 (cv2.fitEllipse) | `continuous` (:3048-3054) | RASTER | MEASURED |
| D7 | subject_shape `body_frame/origin_xy` | subject_shape_runs.py:1704-1758 (midpoint of eye centroids) | `continuous` (:3011-3016) | RASTER | MEASURED (52.5,31.5) vs edge (53,32) |
| D8 | subject_shape `subject_body/snout_tip_xy` | subject_shape_runs.py:1892-1947 (skimage find_contours level 0.5, :1805-1817) | `continuous` (:3093-3100) | RASTER | MEASURED: x 69.5 vs rostral edge 70; contour x range [19.5,35.5] vs edge [20,36] |
| D9 | subject_shape `centerline_xy`, `bspline_control_points_xy`, `bspline_sample_xy`, `tail_sample_xy`, `head_endpoint_xy`, `tail_tip_xy`, `tail_base_xy`, `swim_bladder/caudal_contour_point_xy`, `relations/eye_pair/midpoint_xy` | subject_shape_runs.py:2040-2160 (np.argwhere(skeletonize) paths), :1820-1862 (caudal contour), relations :2789+ | `continuous` (:3082-3113) | RASTER | READ (skeleton pixel indices; contour = find_contours); also stated in contract §10 (docs/design/2026-10-12-coordinate-spaces-contract/README.md:547) |
| D10 | subject_shape source-camera publication | shared/subject_shape_coordinate_publication.py:870-894, 1065-1140 (adds integer row offsets) | `continuous` | RASTER (translation preserves the ruler) | READ |
| D11 | tail_posture_view `head_xy`, `tail_keypoints_xy` | analysis/tail_posture_view_runs.py:420-445, 891 (copy of head_endpoint_xy/snout_tip_xy; arclength resample of tail_sample_xy) | `continuous` (shared/tail_coordinate_publication.py:1184) | RASTER (inherited) | READ |
| D12 | subject-position runs, estimators `mask_component_anatomical_triad_mean.v1`, `subject_body_mask_centroid.v1` | shared/subject_position_mask_source.py:613-656, 775-884 (D1 centroids through the continuous chain, checks chain label only :666-678) | `continuous source-camera x,y` (shared/subject_position_storage.py:126,228) | RASTER | READ (input is D1) |
| D13 | Palette image-fit dish circle (`palette_recording_image_fit` candidate) | diagnostics/probe_recording_dish_rim_fit.py:687-760, 823-900, 1061-1160 (cv2.remap radial samples, LSQ fit; coarse Hough scaled by `/ scale_x` :890) | `continuous` (analysis_workflows/materializers/arena_geometry_candidates.py:636, 718-723) | RASTER (cv2.remap samples pixel j at coordinate j) | READ (survey agent; remap lines verified :700-702) |
| D14 | legacy `analysis_metadata.attrs['dish_mask']` circle (`center_norm`) | tune/mask_tuner.py:733-753, 389-405 (HoughCircles, rounded) | none; consumers rescale edge-style `center_norm * width` (shared/arena_geometry.py:252; refinement/refine_detect.py:320-338) | RASTER on the tuning grid, then edge-rescaled: ~0.5*(s-1) full-res px up-left after rescale | READ |
| B1 | classical subject segmentation `metrics/bbox_xyxy` (box, not point) | segmentation/subject_segmentation.py:302-343; reused by segmentation/swim_bladder_segmentation.py:39-45, 774-776, 834-854 (writes channel 2 into an existing metrics array that other channels fill half-open) | none on the run; stage schema / publishers treat subject-mask bbox as half-open | INCLUSIVE max index (x_max = last column, not last+1) | MEASURED: [5,3,8,4] vs half-open [5,3,9,5] |
| K1 | pose `keypoints_roi`/`keypoints_img`/`keypoints_norm` (Ultralytics and TailCycleNet runs) | detection/detect_keypoints_yolo.py:2510-2556; TailCycleNet via shared/tailcyclenet_terminal_adapter.py | `continuous` (keypoint_coordinate_publication; external program: `inherited_from_palette_training_labels_v1`, shared/keypoint_preprocessing_runtime.py:58-66) | MIXED / ND: the network reproduces whatever its training labels were (see section C) | READ + doc measurement 2026-12-20 (docs/design/2026-12-20-keypoint-external-model-preprocessing/README.md:97) |

## B. Surfaces whose label and reality agree (or no claim)

| Surface | Producer | Label | Actual | Evidence |
|---|---|---|---|---|
| detect `bbox_norm_coords` (cxcywh normalized) | detection/detect_yolo.py:3040-3064 (normalized by result size); pre-resize cv2.resize :3303 or F.interpolate(align_corners=False) :3254-3258 | `continuous` normalized (coordinate_surface_contract.py:170-181) | EDGE | MEASURED: cv2.resize and F.interpolate(ac=False) map an edge point u to u*s within 0.003 px |
| detect `bbox_img_xyxy`, `centers_img_xy` | shared/observation_coordinate_publication.py:857-921 (norm*extent, midpoint) | HO / `continuous` | HO / EDGE | READ; validator re-derives exact midpoint :1302-1313 |
| caveat: Ultralytics numpy-input letterbox path | ultralytics 8.3.214 ops.scale_boxes (single gain) | as above | EDGE up to Ultralytics' own error | MEASURED: 4512x1792 -> 640: y error -0.65 px at frame centre, -1.73 px near bottom; x ~0.05. Whether production detection runs used this path (no pre-resize) is ND (run attrs `imgsz_applied`, pre-resize dims record it) |
| track `positions_px`, `positions_mm` | analysis/track_kinematics.py:1556-1577, 1740-1748; shared/track_coordinate_publication.py:294,345 | inherits source (`continuous`) | EDGE | READ (survey agent) |
| subject-position `detection_bbox_centroid.v1` | shared/subject_position_detection_source.py | `continuous` | EDGE | READ |
| crop `roi_coordinates_full` / `source_crop_xywh` origins | tracking/crop.py:480-485, 554-570 (round(center) - W//2) | HO / extraction origin `continuous` | integer window origin; translation is ruler-neutral | READ. Window is centred on the box centre only to within ±0.5 px (a placement choice, not a convention error) |
| subject-mask/refined `bbox_xyxy` (U-Net, refined) | mask_geometry.py:121-133; infer_unet_subject_masks.py:727-759, 794-826 | HO | HO | MEASURED [5,3,9,5] |
| refined masks `sampled_contours/points_xy`, packed `contours/points_xy` | finalize / refined_subject_component_contours (cv2.findContours) | `pixel_center` (refined_subject_mask_coordinate_publication.py:2812-2819, 3443) | RASTER | READ; agree |
| masks_roi, mask_probs_roi | various | `pixel_center` raster_yx | RASTER | READ |
| training tail keypoints, successor recipes `..._continuous_px_v1..v4` | training/mask_tail_keypoints.py:90-95, 238-271 | `stored_point_convention: continuous_pixel_edge` | EDGE | READ; tests tests/unit/fisheye/test_mask_tail_pixel_convention.py |
| training tail keypoints, historical recipes | same | `stored_point_convention: raster_index` | RASTER (correctly marked) | READ; docs/training_data_for_collaborators.md:147-157 |
| labeling store keypoints placed/moved in web editor | labeling/static/js/image_canvas_viewport.js:83-123 (drawImage maps image edges to canvas; click mapped linearly) | stored as `continuous` | EDGE | READ |
| keypoint mask-reapproval outlines | labeling/web_keypoint_mask_reapproval.py:374-392, 520 | `continuous` | EDGE (contour + 0.5) | READ |
| collaborator export reader | utils/training_data_catalog.py:391-424 (`stored_point_convention` per version) | per version | as labelled | READ |
| registered (Orange/Citrus) dish circle | shared/recording_geometry.py:400-422, 802-860 | `continuous` (:842) | ND (fit code is in Orange) | READ |
| camera mm (`physical.camera_mm`) | shared/source_camera_physical_authority.py:187-292; coordinate_frame_record.py:1309-1323,1427 | `continuous`, origin coincident with top-left corner, pure scale | EDGE * scale (raster input stays 0.5*mm_per_px off) | READ |
| stimulus/chaser canvas<->camera | shared/stimulus_frame_transform.py:86-481; unified_h5/presentation.py:28-33 (Citrus `continuous_pixel_edge_coordinates`) | `continuous` | EDGE (homography applied directly, matches Citrus declaration) | READ |
| chaser-distance `fish_centroid_img_xy`/`_arena_xy` | analysis/chaser_distance_coordinate_publication.py:648-660, 855-959, 1228-1257 | `continuous` | EDGE (detection centres) | READ |
| eye-angle `support/body_frame/origin_xy` | analysis/eye_angle_kernel.py:269-283; eye_angle_analysis.py:6779-6847 | coordinate space `roi_pixels`, no pixel_convention | keypoint ruler (K1, ND); reported only, never used in an angle | READ |
| keypoint body frame origin (position_body_frame_motion) | shared/coordinate_frame_record.py:3458 | `keypoints_img_source_camera_pixels` | keypoint ruler (K1) | READ |
| legacy eye_masks_runs ellipse/contours | legacy | none | RASTER | READ (no label; legacy compatibility) |

## C. Keypoints stage by stage (item 3)

1. Model output (model-input px): the ruler of the training labels. Ultralytics decodes keypoints with the same anchor/stride formula in training and inference, so the network reproduces its labels' ruler; Palette's training loader normalizes labels by ROI width/height (training/zarr_yolo_dataset_loader.py:1583-1587) and pads by whole pixels (:2026-2059) without resize, which preserves the ruler exactly (READ).
2. Un-letterboxing: Palette's pose path is pad-only. ModelInputTransform pad_to_size (shared/model_input_transform.py:174-235) and the persisted model-input-to-ROI matrix (keypoint_coordinate_publication.py:2439-2461, 755-806) subtract integer pads. MEASURED: (300.5,64.5) -> (236.5,0.5). No resize, so no half-pixel term. Ultralytics' own LetterBox is identity when the padded ROI equals imgsz (READ; whether every historical run met that is recorded in the run's preprocessing statement, ND here). Ultralytics scale_coords (float pad) would be off by up to 0.6 px if a resize ever happened (MEASURED on 4512x1792).
3. Stored ROI: same ruler as step 1. Small inconsistency: clip to [0, roi_w - 1] (detect_keypoints_yolo.py:2548-2549), a raster bound; under EDGE the valid range is [0, roi_w]. This affects only points within 1 px of the far edge.
4. Source camera: `keypoints_img = roi + integer top_left` (detect_keypoints_yolo.py:2551-2554; keypoint_coordinate_publication.py:2591). Ruler unchanged.
5. Training labels: mixed. Web-editor labels are EDGE. Historical mask-derived tail and snout points are RASTER (marked). The 2026-01-28 labels sit on the pixel-centre grid (2026-12-20 measurement, design doc :97). Successor recipes from 2026-12-23 are EDGE.
6. Augmentation: repo configs set fliplr, flipud, degrees, scale and translate to 0 (configs/fisheye/pose_config.yaml:64-70; experimental_training/*.yaml). If enabled: flips map x -> 1-x (edge-correct; MEASURED). A RASTER label then lands +0.5 instead of -0.5, so flips would average the x bias to zero. warpAffine augmentation is centre-correct for the image but edge-applied to labels: residual 0.5*(s-1), e.g. 0.10 px at scale 1.2, up to 0.29 px at scale 1.3/15 deg (MEASURED). The actual training args of the deployed models are ND here.
=> Inference keypoints are on the ruler of the labels each model was trained on: EDGE for models trained only on web-editor labels, a blend for models whose sets include the 2026-01-28 or historical mask-derived points. Code cannot settle the blend.

Measurement that would settle it, per model: take held-out frames with web-editor (EDGE) labels that are not in that model's training set. Run the deployed model through its normal path. Compute the mean signed residual (pred - label) in x and y per keypoint type, with a bootstrap CI. About -0.5 means RASTER, about 0 means EDGE, in between means a blend. Repeat on frames from the 2026-01-28 sessions to see whether the residual depends on the label source. A cheaper check that does not need the model is to compare each training set's per-source eye labels with the matching mask blob centroid + 0.5.

## D. Mixing of disagreeing surfaces with other rulers (item 2)
- Eye assignment: refinement/subject_eye_assignment.py:659-661 picks the mask component whose RASTER centroid is nearest an eye keypoint (EDGE or mixed). This can only matter at near-ties of 0.5 px. Midline split :1100-1150 is RASTER vs RASTER (consistent). Axis cosines are directions only.
- Subject positions: detection-box (EDGE), keypoint (K1) and mask (RASTER) estimators publish into the same `continuous` subject-position vocabulary. Comparing or switching estimators gives a constant 0.5 px (0.7 px diagonal) offset. Velocities from one estimator are unaffected. A track that switches estimator gets a 0.71 px jump.
- Arena/dish: RASTER image-fit circle (D13) and Hough dish centre (D14) are compared with EDGE detection centres in refine_detect.py:372-387, registered_detection_gate.py:690-694, audit_arena_geometry_detection_gates.py:94-128, and with fish arena positions in shared/arena_geometry.py:432-456 and chaser_spatial_occupancy_successor.py:189-199, 346-348. Effect: 0.5 px (about 0.01 mm at ~53 px/mm) in inside/outside and wall distance.
- Chaser providers: provider_chaser_distance_candidates.py:290, 613-635 and the relative-frame adapters take fish from subject-position runs. A mask estimator puts RASTER fish against EDGE chaser positions: 0.5 camera px.
- position_body_frame_motion: subject-position run (any estimator) joined with the keypoint body-frame origin. Mixed when the estimators differ.
- Subject-shape / tail posture against detections, tracks or keypoints (overlays, Crimson): 0.5 px. Rendering code for overlays was not audited (ND).
- Impact everywhere: directions, angles, lengths and per-source velocities are unaffected (MEASURED: forward axis (1,0); principal-axis length 16.0 = true). Positions are off by 0.5 px per axis.

## E. Transforms (item 4)
- Detection pre-resize: cv2.resize INTER_LINEAR and F.interpolate align_corners=False, then normalized by output size. Edge-correct (MEASURED).
- Ultralytics LetterBox + scale_boxes/scale_coords (numpy-input detection without pre-resize): single gain and float pad, not the exact inverse. Up to -1.7 px in y on 4512x1792 (MEASURED). Same class of defect as Orange's un-letterbox (docs/design/2026-12-09-training-image-letterbox/README.md:75-77).
- Training letterbox v2 recipe (Orange rig form): source_to_stored_boxes carries the half-pixel term u/f + pad + 0.5 - 0.5/f (letterbox README:128). Edge-correct for EDGE boxes; repo test test_training_image_transform_v2.py.
- Pose model input: integer pad only (MEASURED).
- ROI/crop placement: integer translation (crop.py; subject_shape_coordinate_publication.py:870-960; eye_geometry `add_row_xy_to_center_only`). Ruler-neutral.
- Rowwise ROI->camera chain: separate formulas exist for EDGE `offset + p*s` and pixel-centre `offset + (p+0.5)*s - 0.5` (shared/pixel_frame_authority.py:211-212; directed_transform_v2.py:1505-1518). The formula is chosen by the label, so a RASTER value labelled `continuous` would take the edge formula if s != 1. Crops are s = 1 today.
- Homographies (Citrus canvas<->camera): applied directly in EDGE (directed_transform_v2.py:1458-1468; chaser_distance_coordinate_publication.py:840-852). Consistent with the Citrus declaration.
- Legacy dish centre_norm rescale (arena_geometry.py:252, refine_detect.py:320-338): edge-form scaling applied to a raster index. Wrong form.
- Image-fit coarse Hough `/ scale_x` (probe_recording_dish_rim_fit.py:890): edge-form scaling of a raster value, then native refine (still RASTER).
- Pose training warpAffine augmentation: matrix applied centre-convention to pixels and edge-convention to labels (MEASURED, 0.5*(s-1)). Flips are edge-correct.
- Camera mm: pure scale about the top-left corner. Correct for EDGE.

## F. Guardrails (item 5)
- shared/coordinate_descriptor.py:144-152, 1959: validates that the label string is in the profile's allowed set. It never checks values.
- shared/coordinate_surface_contract.py: names the convention per surface id. Label only.
- Publishers re-derive some values from source data: detection midpoint (observation_coordinate_publication.py:1302-1313); refined bbox vs batch_mask_spatial_metrics (finalize_subject_masks.py:5900-5915; refined_subject_mask_review.py:218-230). Because these pin the value to the shared function, they also pin today's RASTER centroid behaviour.
- tests/unit/fisheye/test_mask_geometry.py:75-80 asserts mask_pixel_centroid = [5.0,3.0], i.e. pins RASTER. test_mask_tail_pixel_convention.py covers the successor +0.5. test_training_image_transform_v2.py and test_export_detect_training_zarr_letterbox.py cover the letterbox half-pixel term.
- Keypoint external-program record admits only `inherited_from_palette_training_labels_v1` (keypoint_preprocessing_runtime.py:58-66). Honest, but it asserts no ruler.
- Not covered by any value check: D1-D14, B1, K1 inference outputs, legacy dish metadata, Orange dish circle.
- Agent-contracts (local checkout ~/gitrepos/agent-contracts-main at df68e57, possibly stale): palette-crimson/keypoint_read.md:145-189 and subject_shape_read.md:206-207 require `continuous` for points. A relabel to `pixel_center` would break those readers. Adding +0.5 under the same label would not break them but changes values and digests.

## G. Order of work (options and dependencies only)
Precedent: tail-keypoint fix (named successor versions, old data keeps meaning, marked, not rewritten).
1. Mark first, decide later (cheap and non-scientific). Record a value-level ruler on each disagreeing surface family without changing numbers. Either a new attr such as `stored_point_convention: raster_index`, or a versioned descriptor/operation id; the subject-mask publisher already writes `mean_foreground_pixel_center_xy_v1`. Owner decision: is relabelling historical runs allowed (attrs only), or only readers' knowledge of method versions? The no-rewrite precedent suggests a reader-side lookup keyed on producer/method version.
2. Shared kernel: add edge-returning variants next to mask_pixel_centroid / batch_mask_spatial_metrics / measure_mask_ellipse* / contour and skeleton helpers. Keep the old ones; test_mask_geometry pins them. Every mask-point surface depends on this, along with the refined-review and finalizer bbox/centroid re-derivation checks.
3. Producer successors, in dependency order:
   a. subject-mask and refined-mask metrics (D1, D2, D3). These feed subject positions (D12).
   b. subject_shape_runs (D5-D10) and tail_posture_view (D11). Contract §10 leaves this open. It touches the subject-shape publication contract, the Crimson subject_shape_read contract and the tail kinematics inputs (angles unchanged).
   c. eye_geometry_runs (D4). Centres are unused by angles, so priority is low.
   d. dish image-fit (D13) and legacy dish rescale (D14). These matter for wall-distance and gate comparisons against EDGE detections.
   e. B1 classical segmentation inclusive bbox (legacy; fix, or refuse publication).
4. Consumers that mix rulers (section D): once producers are versioned, choose per consumer between refusing mixed versions and applying a declared shift.
5. Keypoints (K1): first run the per-model measurement in section C. Options: retrain on successor (EDGE) labels only, with 2026-01-28 labels shifted or excluded. Or declare the measured ruler per model in its preprocessing record (new admitted value beyond `inherited_...`). Separately, the [0, roi_w-1] clip.
6. Outside Palette: the Ultralytics scale_boxes error (detection path without pre-resize), Orange un-letterbox (Orange owner) and the Orange dish-circle ruler (ask Orange). Agent-contracts: the space registry move and the Crimson point-read contracts.
Owner decisions: (i) mark-only vs value successors per family; (ii) whether `continuous` stays the edge name and RASTER surfaces get a successor (+0.5) or a `pixel_center` label (which Crimson rejects today); (iii) whether historical keypoint models are re-measured, retrained or annotated; (iv) whether a shift is allowed in consumers or only in producers; (v) priority given that every position error is 0.5 px (~0.01 mm) and directions/lengths are unaffected.
