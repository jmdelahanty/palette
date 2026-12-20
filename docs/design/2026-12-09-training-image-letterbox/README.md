# Training images for non-square cameras: a declared letterbox that matches the rig

- **Status:** accepted for the mask-off recipe (the user answered questions 1–5 with yes on 2026-12-09). Question 6 (masked dish input) is open and does not block PRs 1–5. PR 1 is #537.
- **Owner:** palette-training-data session (for the user); last reviewed 2026-12-09.
- **Requested by:** the user, after cluster-training-workload found that the standard training-zarr path cannot hold the rig's detector input for the 4512x1792 omnifin0 lane cameras.
- **Builds on:**
  - `docs/sampled_training_detection_contract_20260806.md`, which already says: "Letterboxed inference requires a separately versioned inverse-box transform and is not accepted by this contract."
  - `docs/video_pixel_model_input_contract.md`: train "with a recorded resize/letterbox/pad policy"; never promote an inferred letterbox matrix.
  - `docs/detection_merged_export_contract.md` (version 4).
  - `src/fisheye/shared/pose_model_input_contract.py`: pose already pins `letterbox_padding_value_uint8: 114` and `rect: False` in the canonical ONNX manifest. Detection has no equivalent.
  - Skill `palette-training-data-layout`: a new or changed file format needs the maintainer's word. This document is that request.

## Problem

The rig ("Orange") feeds the detector a 640x640 image made by letterboxing the camera frame: scale to fit, centre, and fill the rest with a pad value. That value is 114 when Orange's spatial input mask is off and 0 when it is on (see "What Orange confirmed"). Palette's training images are stored as `raw_video/images_ds`, also 640x640, and the trainer uses them exactly as stored.

Every camera until now was square (4512x4512). For a square frame a stretch, a zero-pad letterbox and Orange's letterbox give the same image, so the difference was invisible. The omnifin0 lane cameras are 4512x1792. For them:

| | Image the model sees | A larva's shape |
|---|---|---|
| Orange on the rig, input mask off (the 2026-12-06 lane session) | 640x254 content in rows 193–446, gray 114 above and below | true aspect |
| Palette stretch | 640x640, frame stretched vertically | about 2.5x too tall |
| Palette letterbox today | 640x254 content, **0** above and below | true aspect, wrong surround |

A detector trained on either Palette form is trained on a different input than the rig runs.

## What exists on `main` (4ee414b9)

**What Palette's own docs already say about Orange's preprocessing**

- `docs/archive/orange_a16_tensorrt_engine_handoff.md` (archived 2026-07-04): mono/luma frame, letterbox resize to 640x640, padding value 114, divide by 255, replicate luma into three planes, planar NCHW FP32.
- `docs/geometry_only_crop_workflow_cache_design.md` (Orange runtime audit, 2026-05-16): the same chain, and "no mean/std normalization".

Neither gives the arithmetic: how the content size is rounded, which interpolation, where samples are taken. No agent-contract defines it either.

**What Orange confirmed (orange agent, 2026-12-09)**

Read from c99296de (`orange-v2026.12.08.1`, installed and running on omnifin0), `src/optimized_yolo_preprocess.cu`, `mono_to_yolo_pixel`:

- `scale = min(640/W, 640/H)` in float32. Content size `sw = (int)(W*scale)`, `sh = (int)(H*scale)`: truncated. For 4512 the product is exactly 640; for other sizes truncation can lose a pixel.
- `pad_left = (640-sw)/2`, `pad_top = (640-sh)/2`, integer division. Content is where `pad <= coordinate < 640-pad`. If `640-sw` is odd, the content region is one column wider than `sw` on the far side, and that column samples at about `W` and clamps.
- 4512x1792 gives `sw` 640, `sh` 254, `pad_top` 193, content rows 193–446.
- Sampling: `src = (dst - pad) * (W/sw)` per axis in float32, no half-pixel offset. The two axis factors are separate (7.05 and 7.055118 for this camera). Bilinear with `x0 = floor(src)`, `x1 = min(x0+1, W-1)`; the weight is taken before `x0` is clamped.
- Source is the mono Y plane, no range conversion, divided by 255, written to all three planes.
- The same arithmetic applies to every camera size, every input size, and FP16 and INT8 engines. The Bayer colour path differs (nearest neighbour) and is not production.

This matches the reproduction made on 2026-12-06 for the palm-3 review images, except the "weight before clamp" detail, which the Orange fixture (section 7) will test.

**What Orange's fixture showed (orange agent, 2026-12-19)**

Orange built `letterbox_fixture_v1` from the production kernel (unchanged since ee50d373): six 4512x1792 frames (five decoded from the 2026-12-06 lane recording, one synthetic edge frame) and the float32 plane the rig produces for each, mask off. It is on the rig machine and not yet in agent-contracts.

- The rig's output is float32 (`value / 255`, three identical planes), not uint8. The stored uint8 image is compared as `rint(float32(tensor * 255))`.
- Each bilinear step is `a * (1 - w) + b * w`, which the kernel's compiler contracts to `fma(a, 1 - w, b * w)`: `b * w` is rounded to float32 first, then the fused multiply-add is rounded once. The first implementation here used `a + (b - a) * w`. The two differ by a few float32 ulp, and a value within that distance of a .5 tie rounds to the other uint8 level.
- Hash comparison of the five real frames (same decode on both sides, inputs identical): four outputs matched, one differed in one pixel by one level (Cam2010095 frame 1000, stored pixel x=18, y=329: rig 255, old form 254).
- `apply_training_image_transform` now uses the rig's form, with a correctly rounded float32 fused multiply-add. It reproduces the uint8 hash of all six fixture outputs. The palm-3 review images of 2026-12-06 were made with the old form, so a store built by the recipe can differ from them by one level in about one content pixel per million.
- The recipe stayed unproven until the fixture was published in agent-contracts and pinned from there. That happened on 2026-12-20: contract and fixture merged at agent-contracts 0f2a70ac (`orange-palette/rig_detector_letterbox_v1/`), the 22 image planes copied to `/groups/johnson/johnsonlab/jeremy/agent_review_evidence/orange-letterbox-fixture-v1/`, and Palette reproduced every pixel of all six frames against both launches of the kernel. The recipe is registered as proven and cites the contract.

**The pad value is not one number.** It depends on Orange's spatial mask for the session:

| Session setting | Letterbox padding | Pixels outside the dish circle |
|---|---|---|
| `spatial_mask.mode: off` | 114 | unchanged |
| `gate_and_input_mask`, `outside_tensor_value: 0.0` | 0 | 0 |

- The 2026-12-06 lane recording ran with the mask **off** on both cameras (its `yolo_events` session header: `mode: off`, `input_mask.enabled: false`), so pad 114 is what the rig ran there.
- Dish sessions on omnifin0 run with the input mask **on** (per Orange, every G2 session on 2026-12-09). Their detector input has every pixel outside the dish circle set to 0. Palette's training images for dish cameras are whole unmasked frames. That difference exists today, independently of this design.
- The session header records the mask settings but not the letterbox parameters.

**Where Orange's preprocessing is written down**

- Orange's own `docs/palette_orange_tensor_input_contract.md` describes it loosely (letterbox, bilinear mono, pad 114), without the truncation, pad rounding or half-pixel detail and without the masked pad value. This was not read for this document; it is as reported by the orange agent.
- No agent-contracts document covers it, and the ONNX and engine manifests carry no letterbox field.

**Orange's boxes are not un-letterboxed with the exact inverse**

Orange maps detections back to camera pixels with float pads and one factor for both axes (`r = min(640/H, 640/W)`), not the integer pads and per-axis factors it used going in. For a square camera this is exact. For 4512x1792 it is off by up to about ±0.65 native px in y (x is exact). Those boxes are what Orange writes to `yolo_events` and sends on, and the H5 inherits them. Whether to fix it is the user's decision, on the Orange side; it does not affect training images.

An older implementation exists in `JohnsonLabJanelia/orange` `main` 6c46dc5f (2026-05-01), `src/yolov8_det.cpp`: NPP `NPPI_INTER_SUPER` resize with `round(dh - 0.1)` offsets. It is not what is deployed.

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
| `axis_scale_xy` | the two per-axis source/stored factors actually used (they differ for non-square frames) |

A transform is accepted only if its `recipe_id` is registered and its parameters equal that recipe's. Padding value is a parameter of a recipe, not a free number: an agent cannot store 114, or 37, by setting an attribute.

One v2 recipe exists at the start: `rig_detector_letterbox_v1`, Orange with the input mask off (pad 114). The two v1 behaviours stay v1 documents; registering them as v2 recipes would mean pinning the pixel arithmetic of their writers, which nothing needs. A recipe also carries `proven_by_fixture`, false until section 7 is done; writers of production stores refuse an unproven recipe. A recipe for the masked input (pad 0 and the dish circle zeroed) is a separate recipe and a separate decision (question 6): it needs the dish geometry per recording, not only a pad value.

### 2. One implementation, with the box mapping the contract asked for

In `shared/zarr/training_image_storage.py`:

- `apply_training_image_transform(frame, transform)`: the only code that makes a stored image from a source frame under a v2 recipe.
- `source_to_stored_boxes(boxes, transform)` and `stored_to_source_boxes(boxes, transform)`: the forward and inverse box mapping that `sampled_training_detection_contract_20260806.md` says letterboxing requires.

**The half-pixel term.** Orange samples without a half-pixel offset: stored pixel `i` reads source index `(i − pad) × factor`. With boxes in the usual convention (the image spans 0 to its width, pixel centres at half-integers), a source position `u` therefore appears at `u / factor + pad + 0.5 − 0.5 / factor`, not at `u / factor + pad`. For the lane camera the difference is 0.43 stored pixels, about 3 native pixels. The mapping includes it, and a test draws a blob at a known source position and finds it in the stored image where the mapping says.

The offsets in the transform are the integers the image was made with. The review display reads them from the stored transform, so the 192.9-versus-193 difference goes away.

### 3. Labels stay in source-image coordinates

A recording's training zarr keeps `bbox_norm_coords` normalised to the source image. That is the existing rule (`bbox_norm_reference_space = source_image`), the editor and `/admin/inspect` already assume it, and it means a label does not depend on which model input size is in use.

### 4. The merged export maps boxes into the stored image and records how

`export_detect_training_zarr` changes (contract version 5):

- It reads each source's transform. A source with no recorded transform is accepted only if stretching it changes nothing, that is, its source frame has the same aspect ratio as the stored image. Otherwise the source is refused.
- It writes boxes normalised to the stored image, using `source_to_stored_boxes`, and declares that space on the merged zarr. For a square source resized to a square image the two spaces are identical numbers, so such a set does not change and none is rewritten. This is checked for shape only: every merged detect set is 640x640 and every per-recording training store that holds images has a 4512x4512 source (census of 136 stores, 2026-12-09). It cannot be re-checked per source for v004, because 59 of the 60 source paths recorded in that merged set are no longer on disk. Separately, older per-recording stores hold the square frame letterboxed into 768x1280 with no recorded transform (52 of the 136 stores in the 2026-12-09 census; 57 of 151 in a wider census for PR 4 on 2026-12-11); none is in a merged detect set, and the new rule refuses them until a transform is declared.
- It records each source's transform in `source_index`.
- All sources of one set must produce the same stored size. Mixed recipes are allowed (square cameras and lane cameras in one set) because each is recorded.

The trainer is unchanged: it keeps reading the stored image and the stored boxes.

### 5. Writers

- `import_sampled_training_pynvvc` gains the v2 recipe as an option and writes it through `apply_training_image_transform`.
- The two stretch writers start recording a v1 `direct_resize` transform, and refuse a source whose aspect ratio differs from the stored image unless a recipe is named. This is a new refusal, but only for inputs that today produce a distorted image. As built in PR 2: both refuse, with an exact integer aspect test (`direct_resize_preserves_aspect`); `create_clipped_training_zarr` records the v1 transform; `detect_training_promotion_backend` does not record one yet and also refuses to copy an analysis `images_ds` that was already stretched; neither applies a recipe, so a non-square camera reaches a training store only through the importer.
- A recipe is named in the import config as `import.downsampled.recipe`. The importer refuses an unproven recipe unless its caller passes `allow_unproven_recipe`, and the publisher never does, so no published base could carry `rig_detector_letterbox_v1` until the Orange fixture existed (it does since 2026-12-20; the refusal remains for any recipe registered without a fixture).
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
| Boxes normalised to the 640x640 padded image | boxes normalised to the source frame |
| Transform recorded under an invented id, `palm3.orange_exact_letterbox.v1` | the registered v2 recipe |
| A per-frame split code (`palm3_split_codes`) | removed; the merged export makes the split |

The reviewed boxes were written by the 2026-12-06 script as `native / factor + pad`, with the native head position in pixel-index coordinates. The migration recovers that native position with the inverse of the formula that wrote it and then expresses it in the usual convention; it does not run `stored_to_source_boxes` on them, which would move each box by about 3 native pixels. The new image transform is byte-identical to that script's on random 4512x1792 and 4512x4512 frames (checked locally on 2026-12-09).

The pixels are kept if the Orange fixture reproduces (Orange has confirmed the arithmetic in words; the fixture checks the weight-before-clamp detail), and regenerated from the recording if not. Pad 114 is right for these two recordings: the rig ran them with the mask off. The reviewed stores are copied, not moved, and stay where they are until the new ones validate. Then a new merged detect set is exported from the v004 sources plus these two recordings.

## Not in this design

- Palette's own offline detection (`detect_yolo.py`) stretches and then lets Ultralytics letterbox. For a non-square camera that is not the rig's input either. It affects detections made by Palette, not training data, and is left for a separate design.
- A held-out recording or time block for scoring. The user accepted the frame-level shuffle on 2026-12-09.
- Pose and subject-mask training images. They are crops with their own input contracts.

## PR order

Each is one change class, as `AGENTS.md` asks.

| PR | Contents | Change class |
|---|---|---|
| 1 (#537) | v2 grammar, recipe registry, `apply_training_image_transform`, the two box mappings, tests (v1 documents byte-identical; round-trip of boxes; the Orange fixture when it exists). No callers. | New interface |
| 2 | Importer writes v2 and its publisher validates it; the two stretch writers refuse aspect-changing stretches and the clipped writer records v1 | New option; enforcement correction |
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
6. **Which rig input should training match?** Lane sessions ran with the mask off (pad 114), and this design covers that. Dish sessions run with the input mask on, so the rig's model sees zeros outside the dish while Palette trains on whole frames. Is that difference intended, or should a masked recipe follow? And will future lane sessions keep the mask off?
7. **Orange's inverse.** Orange's boxes for non-square cameras are off by up to about ±0.65 native px in y. Fix it on the Orange side, or accept it?

## Decision log

- 2026-12-09: the user approved adding a versioned letterbox mode and asked for this design before code.
- 2026-12-09: the user's answers. (1) Labels stay in source-image coordinates; the merged export converts. (2) Registered recipes only. (3) The recipe is unproven until Palette reproduces an Orange fixture. (4) The two stretch writers refuse non-square frames without a named recipe. (5) Orange's preprocessing goes into the shared contracts repository, owned by Orange. (7) The user will handle Orange's box conversion with the orange agent. (6) Open: the user asked which mask is meant.
- 2026-12-09: PR 1 opened as #537. Two things settled while writing it: the box mapping carries a half-pixel term, and v2 starts with the rig recipe only.
- 2026-12-09: the orange agent confirmed the arithmetic from the deployed build and reported that the pad value depends on the spatial mask. The design was revised: pad 114 is the mask-off recipe only.
- 2026-12-11: PR 2 written. The sentence claiming every existing merged set keeps identical numbers was corrected to what was actually checked. PR 4 (merged export) is being written by cluster-training-workload against the functions from PR 1.
- 2026-12-19: Orange built its fixture and compared hashes with Palette's output. One pixel in five frames differed by one level, traced to the kernel's fused multiply-add. The recipe's arithmetic was changed to the kernel's form and now reproduces all six fixture outputs. Still unproven until the fixture is in agent-contracts.
- 2026-12-20: Orange's contract and fixture merged in agent-contracts (0f2a70ac, PR #156). The planes were copied to `/groups` and verified against `SHA256SUMS` (sha256 96c3cbe5…). Palette reproduced all 12 mask-off planes of the six frames with zero differing pixels; the 4 mask-on planes are informational, because the recipe is mask off. `rig_detector_letterbox_v1` is registered as proven and its reference names the contract, the commit, the fixture's `SHA256SUMS` hash and the kernel's git blob. `SHA256SUMS`, `params.json` and `check_result.json` are vendored in `tests/fixtures/orange_letterbox_fixture_v1/`. Continuous integration reproduces the synthetic frame; the five recording frames are reproduced by a test that needs the planes and is skipped where they are not mounted.
