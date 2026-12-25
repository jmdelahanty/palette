# Recover masks and seed tail/fin pose review

This workflow joins a surviving merged subject-mask export to an existing
source-only recovered training archive. The join uses recording identity and
the historical sampled training-row key, then verifies identical crop pixels
and matching crop boxes (absolute tolerance `1e-7`, no relative tolerance).
Repeated images are allowed; ambiguous or missing row identities are rejected.

The default `head_tail11_fins_v2` skeleton contains 19 points:

- Existing `swim_bladder`, `eye_left`, `eye_right`, preserving indices 0–2.
- `tail_base`, `tail_point_01` through `tail_point_09`, `tail_tip`.
- Right and left pectoral fin insertion and tip, using the names from
  `traditional_v3`.
- `snout_tip`, also using the existing `traditional_v3` name.

Version 2 appends `snout_tip` at index 18, preserving all 18 indices from
`head_tail11_fins_v1`. The earlier schema remains available for historical
artifacts; it is never reinterpreted as a 19-point skeleton. New versions use
v2 by default. `--pose-schema head_tail11_fins_v1` is an explicit compatibility
option for historical reproduction/resume.

This is a scientific/schema addition with a crop-only review compatibility
path. The existing three- and ten-point schemas, analytics sampling defaults,
original recovery digest index, 192-pixel head crops, and stage selectors remain
unchanged. The browser's conversion of missing JSON points to zero is corrected
for all skeletons; recovered training saves additionally reject points outside
their crop.

## Geometry and provenance

The named recipe uses the existing head points for anatomical orientation and
the maintained subject-shape centerline, caudal contour, and spline functions.
The caudal-most swim-bladder contour point is projected onto the oriented body
centerline. Its normalized arc-length position determines the spline's start
parameter, matching the existing analytics convention. The tail ends at the
posterior skeleton endpoint. The eleven stations include both endpoints.

Unlike the existing parameter-spaced analytics output, this recipe integrates
the fitted spline's speed at 4,097 parameter samples and inverts cumulative
arc length. The intended stations are 0%, 10%, …, 100% of tail length;
integration is numerical, not an assertion of exact analytic distances.
The recipe records this resolution, spline degree/smoothing, intermediate
polyline base, contour anchor, output spline parameters, and arc length.

The snout uses the maintained subject-shape estimator: select the body-contour
point nearest the anatomical midline among candidates within one pixel of the
most forward contour projection. This is a mask-derived label for review;
its validity and failure reason are retained separately from tail validity.
Missing, fragmented, invalid, or out-of-crop snout estimates remain unannotated.

No mask cleanup is performed. Fragmentation, missing/ambiguous geometry, body
border contact, and tail stations outside the body produce retained rows with
missing tail points and explicit reasons. All four fins start missing. The
initial seed preserves head coordinates exactly and keeps per-landmark origins
(`missing`, `recovered_head`, `mask_derived`). Editable copies add `manual`
origin only to changed landmarks and retain a per-landmark edit flag. The
immutable seed retains the prior values and derivation lineage.

Origin codes come from the one codebook in `fisheye.shared.keypoint_origin`
(missing 0, recovered_head 1, mask_derived 2, manual 3, existing_keypoint 4,
model_prediction 5, manual_not_visible 6). Each run declares the codes it uses
in `keypoint_origin_codes`. Codes are append-only and never renumbered.
`manual_not_visible` means a person marked the point not visible (occluded or
outside the crop): the point is NaN, and it is a label, not a gap. The editor
offers the mark (key V) only on runs that carry both origin arrays and already
declare the code; recovered runs never get it, and no run's codebook is
extended when the mark is first used.

A hidden head point does not drop a row from training data. The head triangle
is the swim bladder and the two eyes. In a training store (`*_training.zarr`),
when a person marks one of those three points not visible, the row has no
head triangle to check, so the triangle check does not count against it. The
row is usable (`usable_keypoints` true) when at least two points are placed
and the placed points pass the confidence check. Two are needed because the
merged export computes the row's box from its placed points; with fewer the
row is saved not usable, its reason gains `fewer_than_two_placed_points`, and
the save response says so (`result.not_usable_notice`). Its `geometry_valid` stays false
and its triangle metrics stay NaN, because no triangle was checked; it has no
`geometry_issue` reason; and it has no heading when the heading needs the
hidden point. When all three head points are placed, the triangle check
applies as before, in every store. Outside a training store, a hidden head
point still makes the row unusable.

Surviving source paths, run attrs, source ROI/detection identifiers, supervision
codes, array digests, producing-code/environment provenance, and row joins are
retained. Historical manual edit events are not fabricated. `frame_indices`
on these compatibility runs means **source training row**, not a recovered
camera frame. Sensor-pixel origins are unavailable and are never synthesized.
The web editors display that distinction.

## Create one version

Run from the checkout that will also serve the recovered review workflow:

```bash
scripts/py -m fisheye.training.recover_merged_subject_masks \
  /path/to/recording_recovered_training.zarr \
  --merged /path/to/subject_mask_merged.zarr \
  --version v001 \
  --report /path/to/recovery-v001.json \
  --apply
```

Omit `--apply` to verify the join and report planned paths. Published sources
normally require consolidated metadata. For a historical merged export that
never published it, explicitly pass `--legacy-unconsolidated-source`; the
receipt records this archaeology mode. The source is not silently rewritten.

Each recording gets new, explicitly named, selector-ineligible runs:

| Family | Contents |
| --- | --- |
| `crop_runs/recovered_full_roi_<version>` | Identical full-size recovered ROI pixels and row lineage |
| `subject_mask_runs/recovered_masks_<version>` | Dense source masks and supervision provenance |
| `refined_subject_masks_runs/recovered_masks_edit_<version>` | Editable dense masks through the existing component editor |
| `keypoints_runs/head_tail11_fins_seed_<version>` | Immutable initial points, derivation diagnostics, and origin codes |
| `refined_keypoints_runs/head_tail11_fins_edit_<version>` | Editable pose labels with empty fin slots |

One recording is processed at a time, with a 512 MiB input payload limit. Image
and mask writes use one row per physical chunk and one writer per run. The
existing atomic run publisher imports each child. No selectors are advanced;
only after all children validate is root metadata consolidated and the report
with tasks released. On interruption, `--resume` accepts only identical,
unedited children. Existing edits, conflicting sources, and tampered payloads
are refused rather than overwritten. Use a new report filename for each call.

## Review and corrections

The report's `tasks` list is accepted by the existing task importer. It contains
an all-row keypoint task and, when needed, a mask task scoped to failed ROI
indices. Each failure also lists its merged row, recovered pose row, historical
source row, and reason. Task import does not assign a recording automatically.

```bash
scripts/py -m fisheye.labeling.web --store /path/to/labeling.sqlite \
  import-tasks --input /path/to/recovery-v001.json
# Add --apply after examining the import report and existing assignment.
```

Use the viewer from this implementation: older versions require sensor origins
and convert missing landmarks to zero. Click a landmark name to select it, then
place it in the image; `[` and `]` also cycle through all 19 points. Initial load
and reset select the first missing point. Saving requires every point to be
finite and inside the crop. `training_eligible` is false until a complete save
passes the existing head-geometry QC. Rejecting/clearing a row clears eligibility.
The required points include the snout; a row with a missing snout is incomplete.

The run as a whole can carry a review state (`pending`, `needs_review`,
`approved` or `rejected`), set from the editor's review controls. For these
crop-only runs the review is always for training: approval records the review
on the run and never makes the run a recording's selected keypoints (no
`palette approve`, no `authoritative_run`, no `keypoint_review_status_latest`).
See `docs/design/2026-12-09-one-keypoint-labelling-workflow`, section 4.
No new merged export or model training is performed by recovery. A future
export adapter must consume this explicit schema and its eligibility/visibility
checks; these runs do not masquerade as the existing head-only crop product.

In the mask editor, choose **View → Binary mask** to inspect the selected label
as white foreground on black background. Painting, erasing, and lasso editing
work in both views. Switching views preserves unsaved mask edits and the current
zoom; the selected view stays active while navigating between ROIs.

Mask corrections stay in dense editable masks. To regenerate from corrected
masks, use a **new** version and add:

```text
--refined-mask-run recovered_masks_edit_v001
```

The new derivation snapshots those exact dense pixels and records their digest
and edit-source attrs. Previous pose edits and seeds remain intact in their
existing version. This initial adapter does not transfer manually edited pose
points between versions: finish mask corrections before investing in fin
annotation. Label-based transfer from ten-point or previously edited skeletons
is a separate extension; positional copying from `traditional_v3` is invalid.

A targeted mask task is diagnostic coverage of the listed rows. Its completion
does not establish a new whole-recording mask review or activate authority.
Historical eye-union supervision remains a union; it is not split into invented
left/right eye labels.

## Mask-Apply successors: format v1 and v2

Applying body or swim-bladder mask edits in the browser publishes a new,
selector-ineligible tail successor version
(`fisheye.training.mask_tail_apply_refresh`). The version digest covers the
refresh proof, including its policy identifier, so the two formats never share
a version:

| Format | Policy id | Runs | Layout |
| --- | --- | --- | --- |
| v1 (historical) | `new_mask_seed_and_review_version_preserve_recorded_manual_points_v1` | crop identity copy, mask snapshot, mask edit, keypoint seed, keypoint edit | chunk-only |
| v2 (current) | `new_mask_seed_and_review_version_reference_crop_sharded_v2` | mask snapshot, mask edit, keypoint seed, keypoint edit | `training_review_run_v1` shards |

v2 publishes no crop run. All four runs record the existing crop run as
`source_crop_run`, and the proof binds that crop's contract digest
(`source_crop_contract_sha256`); its pixels are revalidated before publication
and before a completed version is reused. Row identity is unchanged: rows are
the crop run's rows in order (`source_crop_row_ids`). Review tasks carry the
referenced crop as `scope.crop_run`.

v2 runs keep each array's inner chunk shape (for example one row of
`keypoints_roi`) inside indexed outer shards planned by the shared storage
planner: whole-run shards for small arrays, 16 MiB shards (64 MiB maximum) for
large per-row arrays. Each run records `review_storage_plan` and
`physical_storage_layout`. The payload is sharded in private scratch by one
writer before atomic publication; editable runs are then written only by the
serialized review writer, which rewrites the containing shard.

v1 successors remain valid and readable; nothing historical is rewritten. An
Apply whose v1 publication had already started resumes in v1, so a retry of the
same source keeps the same version.
