# Labeling: admin review of boxes and masks, with in-place corrections now and delta versioning later

- **Status:** accepted (the user chose option A for now and B as the recorded successor, 2026-12-08). Phase 1 is implemented on branch `agent/palette/admin-label-review-20261208`, off `main` 3ac5a2c8; not deployed (2026-12-08).
- **Owner:** palette-training-data session (for the user); last reviewed 2026-12-08.
- **Requested by:** the user, who has to review frames from everyone who has labeled in Palette, and wants one general way to view and edit masks and boxes as admin.
- **Builds on:**
  - `/admin/inspect` (merged 2026-10-02): `fisheye.labeling.admin_inspect` and `web_admin_inspect.py`.
  - [2026-10-14 peer review flags](../2026-10-14-peer-review-flags/README.md).
  - `docs/mutable_review_runs_contract.md`.
  - `docs/refined_detection_delta_v2_contract.md`.

## What exists today (deployment 080c5301; `main` has no newer labeling code)

| Capability | Keypoints | Subject masks | Detect boxes |
|---|---|---|---|
| Admin read-only view of any labeler's rows (`/admin/inspect`) | yes: applied and saved points | yes: applied and saved mask overlays | **no.** `inspect_tasks` lists only mask and keypoint tasks. |
| Peer view (`/peer`) | applied rows | applied rows | no, refused at `peer_review.py:67-71` |
| Admin correction | `/api/admin/keypoint-corrections`, completed tasks only | **none.** The task page says "admin correction writes are a follow-up slice". | **none** |
| Admin opens the labeler's editor | refused: `_task_open_preflight_error` (`web.py:691`) and `create_session` allow only the active assignee | same | same |
| How a save is stored | checkpoint, then Apply in place. Base runs marked `immutable_snapshot` get `edit_delta_runs` partitions instead. | checkpoint, then Apply overwrites `masks_roi` in place | written straight into `refined_detect_runs/<run>/instances`, with no checkpoint |
| Stale-save guard | per-row expected state and sha256 | `target_edit_revision`, with a fallback to the component sha | **none**: the last write wins |
| Who edited, on the zarr side | `editor: "unknown"` in every delta partition (`web_runtimes.py:192` passes no editor) | not recorded | `manual_edit_flags` only |
| Who edited, in the store | `labeling_task_events`, `labeling_session_checkpoints` | same, but mask events carry areas, not pixels | `labeling_task_events` `save_detect_bbox` and `mark_detect_frame_negative`, with full before and after detections |

So edits are not versioned datasets. Training exports copy labels into a separate training zarr. Nothing records which label `edit_revision` an export read.

## Decision

**Option A now:** admin review and correction through the existing mutable review contract, with guards.

**Option B later:** append-only delta versioning for boxes and masks, so that edits never overwrite. This is recorded as explicit future work below. Option A must not make B harder.

## Phase 1: read-only box inspection (this branch)

`/admin/inspect` gains `detect_training` tasks. The page stays read-only. It creates no session, event or checkpoint, it opens the zarr with `mode="r"`, and it reads the store over a `mode=ro` connection.

| Piece | Change |
|---|---|
| `tune/detect_review_backend.resolve_review_context` | New keyword `read_only=False`. When it is true, the archive opens with `mode="r"` and the `FRAME_REVIEW_CONTRACT_ATTR` stamp is skipped. The default path is byte-for-byte unchanged. The payload loaders and `load_detect_frame_decisions` already only read. |
| `admin_inspect.inspect_tasks` | Lists `detect_training` tasks too. Box tasks have no checkpoints, so per-frame status comes from `labeling_task_events`: a frame is `applied` when the latest edit event naming that `frame_idx` is `save_detect_bbox` or `mark_detect_frame_negative`, and `untouched` otherwise. Box tasks never have `saved`, because box saves are not staged. `labelers` is the set of users on those events. |
| `admin_inspect.inspect_task` | For a box task, rows are the task's review frames (`target_frames`, or every frame), each with status, labeler and edit time. |
| `admin_inspect.inspect_row` | For a box task: the `images_ds` frame, the current boxes (`bbox_norm` in `source_image_xywhn`, plus the editor's `bbox_display_transform`), and the frame decision (`negative` and its reason). It also returns the latest edit event's `before` detections, so the page can draw what the labeler changed. |
| `static/js/inspect_page.js` | Draws boxes: current boxes solid; with "Both" selected, the pre-edit boxes dashed. Shows the frame decision. It reuses the editor's display transform, so letterboxed sources (palm-3) and stretched ones (v004) both line up. |
| Peer view | Unchanged. Showing boxes to peers is a separate decision. |

Tests use an in-memory or temporary zarr and a temporary store:
- a box task is listed, with status taken from events;
- the row payload carries the boxes, the display transform and the before boxes;
- a `read_only=True` resolve leaves the zarr unchanged (attrs and arrays compared before and after);
- the default resolve still stamps the contract attr.

## Phase 2: admin corrections for masks and boxes (option A, separate PRs)

1. **Attribution fix** (enforcement correction, small): pass the session user as `editor` into the keypoint review session, so new delta partitions name the person who edited. Historical `"unknown"` partitions stay as they are; the store events already name the user.
2. **Box stale-save guard** (enforcement correction):
   - Add an `edit_revision` counter to the refined detect run, bumped on every box or negative-frame write.
   - The session records the revision it loaded, and a save against an older revision is refused with a reload prompt.
   - Saves that are valid today keep working. Only a concurrent writer is newly refused, and that gets its own test.
3. **Admin correction session:**
   - An explicit `admin_review` session mode lets the admin open any task in the normal editor. Masks and boxes use their own save and Apply paths, so there is no parallel write path.
   - Preconditions are the same as admin keypoint corrections: the task is complete, and the labeler has no open session (the existing reassignment session-safety check).
   - Saves are recorded under the admin's name. Events are typed `admin_*_correction` and carry `labeler_user`.
   - The admin review moves to `accepted_with_corrections`, and `correction_event_count` counts the edits.
4. **Labeler snapshot before the first admin edit:** before the first admin write on a task, copy the labeler's run to a selector-ineligible snapshot run named after the admin review, and record it on the admin review row. Boxes are small. For masks the copy covers `masks_roi` for that run, which bounds the cost to one review.

**Decided by the user (2026-12-08):**
- Admins edit only tasks the labeler has completed. An unfinished task is never opened for admin correction, so there is no admin "reopen to edit" path; to change an unfinished task, send it back to the labeler.
- A full snapshot copy of the labeler's masks before the first admin edit is acceptable (item 4 copies `masks_roi` for that run).

## Future: option B, delta versioning for boxes and masks (not scheduled)

- **Boxes:** route review saves through refined detection delta v2. First finish the unchecked items in `docs/refined_detection_delta_v2_contract.md`:
  - a full-duration copied snapshot run;
  - crash-injection tests and atomic candidate copy-back;
  - downstream copy-forward and invalidation planning;
  - pre-compaction overlays, only if needed.

  Then reroute saves and selectors. Admin corrections then become delta partitions with an `actor_id`, and the labeler snapshot in step 4 is no longer needed.
- **Masks:** no mask edit-delta design exists. Write one. Start from the sealed-snapshot lifecycle (`shared/refined_subject_mask_mutation.py`) and the tail-successor runs (`docs/diagnostics/mask_apply_tail_successors_2026-09-23.md`). Decide whether a mask delta is a per-ROI dense replacement (the unit checkpoints already use) or something smaller.
- **Exports:** record the label `edit_revision`, or the delta generation, that each training export read.
- **Constraint on option A:** phase 2 keeps every write behind the existing editor save and Apply entry points, so that B can replace them without a second migration of admin paths.
