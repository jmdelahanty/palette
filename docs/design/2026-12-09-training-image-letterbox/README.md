# Training images for non-square cameras: a declared letterbox that matches the rig

- **Status:** draft, for the user's approval. No code is written. The user approved adding a versioned letterbox mode on 2026-12-09 and asked for this design first.
- **Owner:** palette-training-data session (for the user); last reviewed 2026-12-09.
- **Requested by:** the user, after cluster-training-workload found that the standard training-zarr path cannot hold the rig's detector input for the 4512x1792 omnifin0 lane cameras.
- **Builds on:**
  - `docs/sampled_training_detection_contract_20260806.md`, which already says: "Letterboxed inference requires a separately versioned inverse-box transform and is not accepted by this contract."
  - `docs/video_pixel_model_input_contract.md`: train "with a recorded resize/letterbox/pad policy"; never promote an inferred letterbox matrix.
  - `docs/detection_merged_export_contract.md` (version 4).
  - `src/fisheye/shared/pose_model_input_contract.py`: pose already pins `letterbox_padding_value_uint8: 114` and `rect: False` in the canonical ONNX manifest. Detection has no equivalent.
  - Skill `palette-training-data-layout`: a new or changed file format needs the maintainer's word. This document is that request.

## Problem

The rig ("Orange") feeds the detector a 640x640 image made by letterboxing the camera frame: scale to fit, centre, pad the rest with gray 114. Palette's training images are stored as `raw_video/images_ds`, also 640x640, and the trainer uses them exactly as stored.

Every camera until now was square (4512x4512). For a square frame a stretch, a zero-pad letterbox and Orange's letterbox give the same image, so the difference was invisible. The omnifin0 lane cameras are 4512x1792. For them:

| | Image the model sees | A larva's shape |
|---|---|---|
| Orange on the rig | 640x254 content in rows 193–446, gray 114 above and below | true aspect |
| Palette stretch | 640x640, frame stretched vertically | about 2.5x too tall |
| Palette letterbox today | 640x254 content, **0** above and below | true aspect, wrong surround |

A detector trained on either Palette form is trained on a different input than the rig runs.

## What exists on `main` (4ee414b9)

**What Palette's own docs already say about Orange's preprocessing**

- `docs/archive/orange_a16_tensorrt_engine_handoff.md` (archived 2026-07-04): mono/luma frame, letterbox resize to 640x640, padding value 114, divide by 255, replicate luma into three planes, planar NCHW FP32.
- `docs/geometry_only_crop_workflow_cache_design.md` (Orange runtime audit, 2026-05-16): the same chain, and "no mean/std normalization".

Neither gives the arithmetic: how the content size is rounded, which interpolation, where samples are taken. No agent-contract defines it either.

**Two implementations of that arithmetic are known**

| Source | Resize | Content size | Padding offsets |
|---|---|---|---|
| `JohnsonLabJanelia/orange` `main` 6c46dc5f (2026-05-01), `src/yolov8_det.cpp` | NPP `NPPI_INTER_SUPER` | not read for this doc | `round(dh - 0.1)` |
| Deployed Orange, `src/optimized_yolo_preprocess.cu` (`mono_to_yolo_pixel`), as reproduced on 2026-12-06 | bilinear, source = (dst − pad) × (W / content W), no half-pixel offset | truncation: `int(W × scale)` | integer division |

The second is what the palm-3 review images were made with. The orange agent has been asked to confirm it against the deployed build (`orange-v2026.12.08.1`, c99296de) and has said it will answer. **Until it does, the exact arithmetic in this document is unconfirmed.**

**Palette's training image code**

- Transform grammar: `palette.sampled_training_downsample_transform.v1` (`shared/zarr/training_image_storage.py`). Eight keys. `mode` is `direct_resize` or `aspect_preserving_letterbox`. `padding_value_uint8` is hard-coded 0. The content size is rounded, not truncated. It is stored on `raw_video` (`downsample_transform`) and on `images_ds` (`source_to_stored_transform`).
- Three writers of a recording's `images_ds`:

| Writer | Geometry | Records a transform |
|---|---|---|
| `utils/import_sampled_training_pynvvc.py` (the canonical importer) | stretch, or letterbox padded with 0 | yes, v1 |
| `utils/create_clipped_training_zarr.py` | stretch (`INTER_AREA`) | no |
| `tune/detect_training_promotion_backend.py` | stretch (`INTER_AREA`) | no |

- Validator: `shared/zarr/sampled_training_detection_publication.py` accepts a transform only with no padding at all and pad value 0.
- Labels: `refined_detect_runs/<run>/instances/bbox_norm_coords` is `cxcywh`, normalised to the **source image** (`bbox_norm_reference_space`, written by `shared/refined_detect_curation.py`).
- Merged export (`utils/export_detect_training_zarr.py`): copies `images_ds` and the boxes verbatim. It never reads a transform, so a stretched and a letterboxed source of the same shape merge silently.
- Trainer (`training/train_detection.py` with `zarr_yolo_dataset_loader`): reads `images_ds` as stored, with no resize, and passes the stored boxes to YOLO as normalised to that image.
- Review display (`tune/detect_review_backend.py` `_bbox_display_transform`): letterboxes boxes for display when `downsample_preserve_aspect` is set, using a float offset (192.9 for this camera) where the stored image uses 193.

**The gap, in one line:** boxes are stored normalised to the source frame, and the trainer reads them as normalised to the stored image. Those are the same numbers only when the stored image has no padding. Nothing maps one to the other.

## Design

### 1. Transform grammar v2: a named recipe with every parameter written out

New schema id `palette.sampled_training_downsample_transform.v2`. v1 documents stay valid and are never rewritten; v1 keeps meaning what it means today.

v2 keeps the v1 keys and adds:

| Key | Meaning |
|---|---|
| `recipe_id` | a name from a small registry in code, e.g. `rig_detector_letterbox_v1` |
| `padding_value_uint8` | declared, no longer fixed at 0 |
| `content_size_rounding` | `truncate` or `round` |
| `sampling` | how a stored pixel maps to a source position, e.g. `corner_aligned_no_half_pixel_bilinear` |
| `recipe_reference` | what the recipe reproduces: the Orange source file, commit and contract version |

A transform is accepted only if its `recipe_id` is registered and its parameters equal that recipe's. Padding value is a parameter of a recipe, not a free number: an agent cannot store 114, or 37, by setting an attribute.

Recipes at the start: the two v1 behaviours as they are, and `rig_detector_letterbox_v1` for Orange.

### 2. One implementation, with the box mapping the contract asked for

In `shared/zarr/training_image_storage.py`:

- `apply_training_image_transform(frame, transform)`: the only code that makes a stored image from a source frame under a v2 recipe.
- `source_to_stored_boxes(boxes, transform)` and `stored_to_source_boxes(boxes, transform)`: the forward and inverse box mapping that `sampled_training_detection_contract_20260806.md` says letterboxing requires.

The offsets in the transform are the integers the image was made with. The review display reads them from the stored transform, so the 192.9-versus-193 difference goes away.

### 3. Labels stay in source-image coordinates

A recording's training zarr keeps `bbox_norm_coords` normalised to the source image. That is the existing rule (`bbox_norm_reference_space = source_image`), the editor and `/admin/inspect` already assume it, and it means a label does not depend on which model input size is in use.

### 4. The merged export maps boxes into the stored image and records how

`export_detect_training_zarr` changes (contract version 5):

- It reads each source's transform. A source with no recorded transform is accepted only if stretching it changes nothing, that is, its source frame has the same aspect ratio as the stored image. Otherwise the source is refused.
- It writes boxes normalised to the stored image, using `source_to_stored_boxes`, and declares that space on the merged zarr. For every existing merged set the two spaces are identical numbers, so no existing set changes and none is rewritten.
- It records each source's transform in `source_index`.
- All sources of one set must produce the same stored size. Mixed recipes are allowed (square cameras and lane cameras in one set) because each is recorded.

The trainer is unchanged: it keeps reading the stored image and the stored boxes.

### 5. Writers

- `import_sampled_training_pynvvc` gains the v2 recipe as an option and writes it through `apply_training_image_transform`.
- The two stretch writers start recording a v1 `direct_resize` transform, and refuse a source whose aspect ratio differs from the stored image unless a recipe is named. This is a new refusal, but only for inputs that today produce a distorted image.
- The validator in `sampled_training_detection_publication.py` accepts registered v2 recipes and uses the inverse box mapping. Its v1 behaviour is unchanged.

### 6. What the model declares (later, with Orange)

The canonical ONNX manifest gains a detect model input contract, like the pose one: the recipe the model was trained with. Then Orange can refuse a model whose training recipe is not the one it runs, and Palette can refuse to promote one. This needs Orange and palette-agent-contracts and is not part of the first PRs.

### 7. Evidence that the recipe matches the rig

Palette's reproduction of Orange's arithmetic must be tested against Orange, not against itself. Ask Orange (through agent-contracts) for a fixture: a few source frames and the exact 640x640 tensors its preprocessing produces, with the Orange commit. `apply_training_image_transform` must reproduce them, to the byte after the same uint8 rounding. Without that fixture the recipe is "reproduced by reading the source", and should be labelled so.

## Palm-3 migration (data; needs the user's go when the code is merged)

The two reviewed stores under `training/datasets/detect_omnifin0_palm3_lanes_v001/review/` hold 700 frames each with one box per frame, all accepted unchanged by the user on 2026-12-09. They differ from the standard in four ways, each fixed by the migration:

| Today | After |
|---|---|
| In the set folder | `recordings/2026_12_06_17_24_56_Cam201009{5,6}/zarr/<recording>_training.zarr` |
| Boxes normalised to the 640x640 padded image | boxes normalised to the source frame, through `stored_to_source_boxes` |
| Transform recorded under an invented id, `palm3.orange_exact_letterbox.v1` | the registered v2 recipe |
| A per-frame split code (`palm3_split_codes`) | removed; the merged export makes the split |

The pixels are kept if Orange confirms the arithmetic, and regenerated from the recording if not. The reviewed stores are copied, not moved, and stay where they are until the new ones validate. Then a new merged detect set is exported from the v004 sources plus these two recordings.

## Not in this design

- Palette's own offline detection (`detect_yolo.py`) stretches and then lets Ultralytics letterbox. For a non-square camera that is not the rig's input either. It affects detections made by Palette, not training data, and is left for a separate design.
- A held-out recording or time block for scoring. The user accepted the frame-level shuffle on 2026-12-09.
- Pose and subject-mask training images. They are crops with their own input contracts.

## PR order

Each is one change class, as `AGENTS.md` asks.

| PR | Contents | Change class |
|---|---|---|
| 1 | v2 grammar, recipe registry, `apply_training_image_transform`, the two box mappings, tests (v1 documents byte-identical; round-trip of boxes; the Orange fixture when it exists). No callers. | New interface |
| 2 | Importer writes v2; the two stretch writers record v1 and refuse aspect-changing stretches | New option; enforcement correction |
| 3 | Validator accepts registered v2 recipes | Enforcement correction |
| 4 | Merged export: read transforms, map boxes, record them, refuse undeclared non-matching sources; contract v5; a test that every existing kind of source exports identical boxes | Schema version change |
| 5 | Review display reads the stored transform | Bug fix |
| 6 | Palm-3 migration and the new merged set | Data; the user's go |
| 7 | Detect model input contract in the ONNX manifest | With Orange; later |

## Questions for the user

1. **Label space.** Keep a recording's boxes in source-image coordinates, and map them at merged export (recommended, sections 3 and 4)? The alternative is storing boxes in the padded image, as the palm-3 review stores do now; that makes labels depend on the model input size.
2. **Recipes, not free values.** Accept only registered recipes (recommended, section 1)? The alternative is a free `padding_value_uint8`, which is simpler and easier to misuse.
3. **Orange fixture.** Ask Orange for a fixture and treat the recipe as unproven until Palette reproduces it (recommended, section 7)?
4. **Stretch writers.** Make the two stretch writers refuse non-square sources without a recipe (recommended, section 5)? If any existing workflow stretches a non-square frame on purpose, this would stop it; none is known.
5. **Orange's own contract.** Should Orange's preprocessing be written down in agent-contracts, owned by Orange, so this recipe cites a contract and not a source file?

## Decision log

- 2026-12-09: the user approved adding a versioned letterbox mode and asked for this design before code.
