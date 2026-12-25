# A mask schema for adult Danionella: both eyes in one channel, two swim-bladder chambers

- **Status:** draft. Step 1 of 3 (the store side) is implemented on branch `agent/palette/mask-schema-union-rostral-caudal-20261224`, against `main` at `1ab00cfa3`. Not merged, not deployed, no production store carries the schema.
- **Owner:** the user. Last reviewed 2026-12-24.
- **Builds on:** `docs/subject_mask_runs_contract.md` ("Canonical Label Schema"), `docs/refined_subject_masks_runs_contract.md`, the SAM 3 mask-seed chain (seed, editable run, labeling).

## Problem

Adult Danionella masks are to be labelled with four components: the body, the eyes as one mask with no left/right, and the rostral and caudal swim-bladder chambers as two separate masks. The two named schemas (`subject_v1_union`, `subject_v1_lr`) have one `swim_bladder` and, for refined runs, require `eye_left` and `eye_right`. An editable run with other components got the id `refined_subject_v1_custom` and could never pass the refined contract validator, which required the left/right set for every run.

## The schema

- `label_schema_id = "subject_v1_eyes_rostral_caudal"`, schema version 1.
- `mask_labels`, in this order, all required: `subject_body`, `eyes_both`, `swim_bladder_rostral`, `swim_bladder_caudal`.

It is a distinct schema, as the contract requires for a different component set. Readers rely on `label_schema_id` and `mask_labels`, never on channel index.

`eyes_both` is a new name, not `eyes_union`. Under the v1 schemas `eyes_union` is raw/model output that refinement splits into left and right; it is not a refined eye authority. Existing refined runs carry an `eyes_union` component (45 in real stores, as counted by the coordinating session; not re-counted here), and the labeling Apply refuses a run whose stored QC policy differs from the current policy for that name, so the meaning and policy of `eyes_union` cannot change. In this schema `eyes_both` is the eye component itself.

`swim_bladder` stays the single v1 component. On a run of this schema a request for `swim_bladder` is refused; it is never mapped to one chamber.

Rostral and caudal are separate channels of the schema. Which blob is which chamber is decided by whatever writes the source run (step 2).

## Classification (AGENTS.md, "Preserve contracts before simplifying implementations")

A scientific/schema change: a new named schema, added beside the existing ones. Nothing existing is redefined.

Must remain identical, and is pinned by tests captured on `main` before the change:

- the `label_schema_id` every existing label set gets (`subject_v1_lr`, the `refined_subject_v1_*` partial ids, `refined_subject_v1_custom`);
- the contract validator's result for a left/right run and for partial runs (the partial runs are invalid on `main`, with the same errors, and stay so);
- the QC policy of `subject_body`, `eye_left`, `eye_right`, `swim_bladder`, `eyes_union` and of any unknown name;
- the aliases `eye`, `eyes` -> `eyes_union` and `swim_bladder`;
- the finalizer's component resolution for v1 sources;
- for v1 sources, the editable-run writer still seeds an absent component as an empty channel.

May change:

- the contract validator's report has three more keys (`label_schema_id`, `required_components`, `required_components_basis`);
- `validate_refined_subject_mask_contract(required_components=...)` now defaults to `None` (by schema) instead of the fixed tuple; passing a tuple behaves as before.

## What was built (step 1)

1. **Registry** (`fisheye.shared.zarr.subject_mask_schema`): `SUBJECT_V1_EYES_ROSTRAL_CAUDAL_COMPONENT_SCHEMA` in `SUBJECT_MASK_COMPONENT_SCHEMAS`; `REFINED_SUBJECT_MASK_COMPONENT_SCHEMAS` (left/right and the new one; `subject_v1_union` is not a refined target) and `refined_subject_mask_component_schema_for_labels`.
2. **Editable runs** (`fisheye.tune.refined_subject_mask_review`): the exact four labels give the new id; aliases `eyes-both`, `both_eyes`, `both-eyes`, and the hyphen and `rostral_swim_bladder` / `caudal_swim_bladder` forms; display colours; a refusal when a component is requested that a source of this schema does not have. No eye geometry is written (it exists only for the left/right pair).
3. **Contract validator** (`fisheye.utils.validate_refined_subject_mask_contract`): a run that declares the new schema is held to its four labels (exact labels, all available, each with a review status; `label_schema_mismatch` otherwise). Every other run is held to the fixed left/right set, as before. The validator has no check keyed on eye geometry, eye pairs or per-name metrics. Its only other name-keyed line, the `eyes_union` refusal in the legacy mask backfill, does not concern this schema, which has no `eyes_union`.
4. **Finalizer** (`fisheye.refinement.finalize_subject_masks`): refuses a source run of this schema. Without the refusal it would finalize `subject_body` alone and drop the other three without saying so; with components named it already refused them as unsupported.
   **Assembly** (`fisheye.refinement.assemble_refined_subject_masks`): refuses any component outside the four `subject_v1_lr` names. It writes those four only; before the refusal, assembling from a run of this schema named for all four components succeeded and wrote a body-only run, with no error (found in review of PR #680). Assembling the v1 components, the body alone included, is unchanged.
5. **Absent mark** (`MARKED_ABSENT_COMPONENTS`, from PR #666, on main since 2c7dc9d11): `eyes_both`, `swim_bladder_rostral` and `swim_bladder_caudal` can be marked absent (the user's decision, 2026-12-24: all three). A mark on `eyes_both` says both eyes are absent; one visible eye is a drawn row. The body cannot be marked. A `subject_v1_lr` run's stored `marked_absent_contract` lists its own three parts as before, because the list is filtered by the run's labels.
5. **QC policy** (`_component_metric_qc_policy`), which the labeling Apply QC and the labeling editor read by component name:

   | component | min area px | max pieces | max holes | min largest-piece fraction | min solidity |
   | --- | --- | --- | --- | --- | --- |
   | `swim_bladder_rostral`, `swim_bladder_caudal` | 4 | 1 | 0 | 0.95 | 0.20 |
   | `eyes_both` | 4 | 2 | 0 | 0.45 | 0.20 |

   The chambers take the `swim_bladder` values. `eyes_both` takes the single-eye values with two changes. The largest-piece fraction is the largest connected piece's pixels over the whole mask's pixels: two equal eyes give 0.5 and unequal eyes more, so the floor is just under 0.5. With at most two pieces allowed the fraction cannot fall below 0.5 without the piece-count tag also firing, so this gate adds nothing beyond the count. Solidity is measured on the contour of the largest piece only (one eye), not on the two-piece mask, so the single-eye floor of 0.20 holds.

## Known limits

- One eye plus one stray piece is not told apart from two eyes. A mask of one eye-sized disc and a 3x3 px (or 10 %-of-the-eye) stray blob gets no QC tag: it has two pieces, and the largest is well over the floor. Only a minimum area per piece would catch it, and the policy has no such field. Pinned in the tests as current behaviour.
- One eye alone in `eyes_both` is not tagged either (one piece is within the limit).
- A run with only some of the four components, or the four in another order, is `refined_subject_v1_custom` and fails the validator against the left/right set, like every custom run.

## Not done

- **Step 2: a SAM 3 seeding recipe that writes this schema.** No writer produces a `subject_mask_runs` run of this schema; the tests build one by hand. The seed writer, its validation and the seal step were not touched. The recipe decides how rostral and caudal are assigned.
- **Step 3: export projection and COCO conversion.** `export_subject_mask_training_zarr` refuses the schema ("Unsupported subject-mask source schema"); `subject_mask_training_zarr_to_coco` and the U-Net training config know only the v1 schemas.
- **Labeling app** (labeling owner): display labels and colours for the new names; Apply-QC contours, which are refreshed only for `subject_body`, `swim_bladder`, `eye_left`, `eye_right`, so the new components get metrics and QC tags but no contours; the tail refresh after a mask Apply, which runs only for `subject_body` and `swim_bladder`.
- **Analysis consumers that read left/right eyes and one swim bladder by name.** None was changed, and none can read a run of this schema as it stands. Verified to exist: eye-angle analysis (`analysis/eye_angle_analysis.py`, `analysis/eye_angle_kernel.py`, `analysis_workflows/materializers/eye_angles.py`), eye geometry (`shared/refined_subject_eye_geometry.py`), body-frame producers (`shared/zarr/body_frame_mask_producer.py`, `shared/zarr/body_frame_producer.py`, `pose/body_frame.py`), tail keypoints from masks (`training/mask_tail_keypoints.py`), subject shape (`analysis/subject_shape_runs.py`), quality metrics (`shared/zarr/subject_mask_quality_*.py`), component contours (`shared/refined_subject_component_contours.py`), the component-area support profile (`shared/subject_mask_component_support.py`, exact v1 name set), and the registry extractors (`registry/extractors/masks.py`: `eyes_both` is not grouped into the `eyes` family and the eye component mode is left unset).
- **Promotion and authority.** Nothing about `authoritative_run`, bundles or selectors was changed; promotion calls the contract validator, and that one check now passes for a complete run of this schema; promotion's other checks were not exercised with it, and no downstream consumer reads it.

## Decision log

- 2026-12-24: schema opened as "union + rostral/caudal" with `eyes_union` as the eye component.
- 2026-12-24: renamed before any commit to `subject_v1_eyes_rostral_caudal` with `eyes_both`, because existing refined runs carry `eyes_union` and its QC policy must not change. The branch name keeps the earlier wording.
- 2026-12-24: QC policy for the three new names set as in the table (requested by the labeling owner, who reads `max_component_count` to decide how many pieces the editor keeps).
