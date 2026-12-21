# Keypoint model preprocessing for an external program (TailCycleNet)

- **Status:** draft. Implemented on branch `agent/palette/keypoint-external-model-preprocessing-20261220`; uncommitted, CI has not run, not merge-ready.
- **Owner:** eye-angles-troubleshooter session, for the user. Last reviewed 2026-12-20.
- **Builds on:** main `6d2811d89`. The TailCycleNet terminal producer is separate draft work and is not on this branch.

## Problem

A keypoint coordinate successor persists a `keypoint_coordinate_context` record whose `model_preprocessing` sub-record describes how pixels reached the model and how result coordinates return to the ROI. Its only implementation, `palette.keypoint_model_input_preparation.v1`, states facts about Ultralytics: submitted input mode, dtype, normalization, `luma_repeated_to_three_rgb_channels_v1`, `ultralytics_result_xy_postprocessed_to_submitted_input_px_v1`. For TailCycleNet those statements are false, and the resolver refused its preprocessing profile. So a TailCycleNet keypoint run could not get a coordinate successor.

## What changed

- `src/fisheye/shared/keypoint_preprocessing_runtime.py`
  - `resolve_keypoint_model_preprocessing(preprocessing)` returns `(ModelInputTransform, statement)`. The statement is a frozen, validated value: `UltralyticsSubmittedInputStatement(submitted_input_mode)` or `ExternalProgramStagedFrameStatement(...)`.
  - The preprocessing **profile** selects the implementation. `tailcyclenet_flat_cache_v1` selects the external-program statement. Every other profile takes the previous resolution path unchanged and yields the Ultralytics statement.
  - `resolve_keypoint_preprocessing_runtime` keeps its old signature and behaviour for existing profiles. It refuses the external-program profile, which has no submitted input mode.
- `src/fisheye/shared/keypoint_coordinate_publication.py`
  - `prepare_keypoint_coordinate_context` takes exactly one of `preprocessing_input_mode` (as before; the YOLO writer is unchanged) or `model_preprocessing` (a statement).
  - `_context_record` writes the Ultralytics sub-record with unchanged code, or the new sub-record.
  - The persisted reader dispatches on `model_preprocessing.implementation`. Any id other than the new one takes the old reader path unchanged.
  - The persisted sealed-successor reader also requires the context's external-program statement to equal what the source manifest's preprocessing resolves to.
- `src/fisheye/shared/zarr/keypoint_coordinate_successor.py`
  - Uses the statement resolver at all three sites and passes the statement to context preparation.
  - The dry-run plan keeps `preprocessing_input_mode` for Ultralytics sources. For external-program sources it pins `model_preprocessing_statement` instead.

## The two `model_preprocessing` implementations

Both carry the same frame mechanics: `policy` (the exact `ModelInputTransform` payload), `model_frame_ref`, `model_frame_sha256`, `inverse_transform_ref`, `inverse_transform_sha256` and `matrix`. The node layout (`coordinate_frames/model_input`, `coordinate_transforms/model_input_to_roi`, extent role `keypoint_detector_model_input`) is unchanged and not renamed.

`palette.keypoint_model_input_preparation.v1`: unchanged. Fields: `implementation`, `submitted_input_mode`, `submitted_dtype`, `submitted_value_range`, `submitted_normalization`, `submitted_input_shape_hw`, `submitted_channel_semantics`, `result_coordinate_contract`, `direction_used_for_input`, `persisted_transform_direction`, plus the frame mechanics.

`palette.keypoint_external_program_staged_frames.v1`, exact field set:

| field | value |
|---|---|
| `implementation` | `palette.keypoint_external_program_staged_frames.v1` |
| `preprocessing_profile_id` | `tailcyclenet_flat_cache_v1` |
| `preprocessing_profile_version` | `1` |
| `preprocessing_input_mode` | `flat_bin_node_scratch` |
| `model_input_frame_role` | `external_program_staged_frame_persisted_at_model_input_node_v1` (the `model_input` frame node holds the staged frame handed to the program) |
| `staged_frame_dtype` | `uint8` |
| `staged_frame_value_range` | `closed_0_255` |
| `staged_frame_shape_hw` | `[H, W]` of the source pixel cache (not fixed) |
| `staged_pixel_value_mapping` | `limited_to_full_stretch_v1` |
| `matches_roi_pixel_contract` | `false` |
| `staged_frame_channel_semantics` | `mapped_luma_staged_as_lossless_full_range_video_decoded_by_program_to_rgb24_three_equal_channels_v1` |
| `box_prompt` | `whole_crop` |
| `program_internal_preprocessing` | `program_internal_crop_and_resize_not_controlled_or_described_by_palette_v1` |
| `result_coordinate_contract` | `external_program_result_xy_in_staged_frame_px_staged_frame_is_native_roi_grid_v1` |
| `result_pixel_convention` | `inherited_from_palette_training_labels_v1` |
| `direction_used_for_input` | `roi_local_px_to_staged_frame_px` |
| `persisted_transform_direction` | `staged_frame_px_to_roi_local_px` |
| frame mechanics | as above; `policy` is the identity transform with native shape = model shape = staged shape |

The record contains no paths, commands or other mutable text. The keypoint manifest's preprocessing document binds those, and the context is bound to that manifest.

### Preprocessing document keys the TailCycleNet producer must carry

The resolver checks the profile at full strength. It requires `profile_id == "tailcyclenet_flat_cache_v1"`, `profile_version == 1` and `input_mode == "flat_bin_node_scratch"`, and these document keys:

- `coordinate_contract_mode`: `"legacy_noncanonical"`.
- `source_pixel_dtype`: `"|u1"`.
- `source_pixel_shape`: `[N, H, W]`, positive ints.
- `model_input_pixels`, an object with:
  - `mapping`: `"limited_to_full_stretch_v1"`;
  - `formula`: `"clip(round((y - 16) * 255 / 219), 0, 255)"`;
  - `applied_by`: `"palette_before_staging"`;
  - `matches_roi_pixel_contract`: `false`.
- `program_decoded_channels`: `"rgb24_three_equal_channels"`. **New key.**
- `box_prompt`: `"whole_crop"`.
- `staged_frame_to_roi_transform`: `ModelInputTransform.to_attrs()` exactly, with `name` `identity` and `native_shape_hw` = `model_shape_hw` = `[H, W]` from `source_pixel_shape`. **New key.**
- `result_coordinate_contract`: `"external_program_result_xy_in_staged_frame_px_staged_frame_is_native_roi_grid_v1"`. **New key.**
- `result_pixel_convention`: `"inherited_from_palette_training_labels_v1"`. **New key.**

The resolver refuses the document in these cases:

- it carries any Ultralytics runtime key: `model_input_transform`, `model_input_mode`, `model_input_stride`, `model_input_contract`, `model_input_runtime`, `observed_runtime` or `observed_input_mode_effective`;
- any other profile's document carries `staged_frame_to_roi_transform`, `result_coordinate_contract`, `result_pixel_convention` or `program_decoded_channels`. `box_prompt` is not in this list: it is a generic name, and an existing sealed document must not become unreadable for carrying it;
- the profile is unknown. Such a profile is still refused as before, for lacking `model_input_transform`.

## Pixel convention

The stored point frames are `continuous`, which the coordinate-spaces contract defines as pixel-edge continuous (`docs/design/2026-10-12-coordinate-spaces-contract`).

The Ultralytics path applies no half-pixel offset anywhere:

- `detect_keypoints_yolo.py` takes `keypoints.xy` and subtracts only the integer padding (`model_input_batch_to_roi` / `ModelInputTransform.invert_points_xy`).
- It then clips to `[0, roi_w - 1]`.

So the Ultralytics convention is inherited from the labels the model was trained on. No document establishes those labels as centre or corner.

The new record states the same thing explicitly: `inherited_from_palette_training_labels_v1`. This is inheritance, not a centre or corner claim. The evidence came from the model's owner on 2026-12-20, in the `upm-bb3b/pixel_convention` evidence:

- TailCycleNet's training labels equal Palette's stored `keypoints_roi` plus the whole-pixel crop origin. Over 3,712 points the largest difference was 0.00024 px (float32 rounding).
- Its eye-point offsets against mask blob centres and against the 5-point Ultralytics output show no uniform half-pixel shift.

The inherited convention is not a single one. Measured against the images on 2026-12-20, the model's training labels sit between the pixel-centre grid and half a pixel beyond it in both axes, depending on the recording: labels placed in the web editor are pixel-edge (a click on the centre of pixel `i` stores `i + 0.5`), while the labels from the 2026-01-28 recordings sit on the pixel-centre grid. That is a property of the training data. The record does not resolve it and makes no claim finer than half a pixel.

No other value is admitted, so a producer cannot store `pixel_center` output without a conversion step that does not exist.

## Versioning

- **Version 3 for the new implementation.** Records with the new implementation carry context `schema_version` 3 (`EXTERNAL_PROGRAM_KEYPOINT_COORDINATE_CONTEXT_SCHEMA_VERSION`).
- **Version 2 unchanged.** Ultralytics records are still written as version 2 (`KEYPOINT_COORDINATE_CONTEXT_SCHEMA_VERSION`, unchanged).
- **Readers have no separate version gate.** The reader rebuilds the expected record and requires exact equality, so a version and implementation mismatch in either direction is refused.
- **Today's deployed reader refuses version 3 cleanly.** It reads `model_preprocessing.submitted_input_mode`, which the new record does not have, and refuses with "Persisted keypoint context has an unsupported submitted input mode". This was checked by running the `6d2811d89` module against a new record. The version bump makes the difference explicit in the record. It is not needed to make old readers refuse.

## What stays byte-identical, and how it is tested

`tests/unit/fisheye/test_keypoint_model_preprocessing_preservation.py` compares fixtures captured on unmodified `6d2811d89`:

- the exact `model_preprocessing` record;
- the whole context record;
- its canonical-JSON SHA-256.

It covers three profiles: ordinary numpy-list, ordinary tensor and direct-hybrid. The fixtures are in `tests/fixtures/keypoint_model_preprocessing_v2_goldens/`. The tests passed before and after the change, unmodified. `test_keypoint_external_model_preprocessing.py` also checks that the new statement path writes the same golden bytes for the Ultralytics profile.

## Not claimed

- TailCycleNet's internal crop, resize and normalization. The record says only that Palette neither controls nor describes them.
- The program's reproduction of the staged pixels. The producer job checks it (decoded-sample equality, even dimensions, no rotation metadata), not Palette's coordinate publication.

## Still unverified

- No real TailCycleNet run has been through the successor.
- Reading only, not run: three parts of the successor after the resolver look likely to accept a TailCycleNet raw member built from the same sealed geometry-only crop as the YOLO path:
  - `bind_sealed_geometry_crop_successor_source`;
  - `_plan_keypoint_auxiliaries`, which requires `keypoints_img` to equal `keypoints_roi + placement origin` exactly;
  - the canonical geometry checks.
- That depends on the raw member carrying `source_crop_row_signature`, and on the crop placement origins being integers.
- Several persisted strings on the frame/transform path still name the frame `detector_model_input`. The new record's `model_input_frame_role` says what the frame is for this implementation.
