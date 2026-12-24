# Mask seeds: record the compression of the crops a seed was made from

- **Status:** draft. The code on branch `agent/palette/seed-crop-compression-record-20261224` implements it.
- **Owner:** the user. Drafted and last reviewed 2026-12-24, against `main` at `5dfce0939`.
- **Builds on:** `docs/design/2026-12-20-sam3-mask-seeds/README.md` ("The stage", "Model identity", "The chain"; that note is on branch `agent/palette/sam3-mask-seeds-design-20261220`, PR #625, not yet on `main`, which is why this change has its own folder: see "For the parent design" at the end), PR #646 (lossless and constant-QP crop runs share one pixel contract name, with the compression recorded beside it; `crop_consumer.crop_run_pixel_source`), `docs/subject_mask_runs_contract.md` ("Promptable-model mask seed runs").
- **Evidence:** problem-tree node `pal-xy9x` (`~/phd-projects/palette`), evidence `compression_november_*`.

## Problem

Since PR #646 a crop run built from constant-QP acquisition crop video has the same pixel contract name as a lossless one, `orange_mono_pynvvc_luma_uint8_v1`. The name describes the pixel representation. The compression is recorded beside it, and one reader keeps the two together: `fisheye.shared.zarr.crop_consumer.crop_run_pixel_source`, which withholds the contract when the compression is not a recorded, admitted rule.

The mask-seed sealing command took the contract from the bare resolver (`authoritative_crop_roi_pixel_contract`), compared the name with the model's `trained_on_crops`, and wrote a one-word compression into its report only. The sealed task and the seed run recorded nothing about compression. All 16 stores seeded so far (November 2026) are lossless. The next store, `2026_12_07_14_42_43_Cam2010094`, has constant QP 29, GOP 1 crops. A seed made from it would have been indistinguishable, in the task and in the run, from one made from lossless crops.

## What changes

1. **The sealing command reads the contract and the compression together.** `crop_run_facts` calls `fisheye.segmentation.subject_mask_seed_crop_source.seed_crop_source`, which reads `crop_run_pixel_source`. The cases:

   | Crop run | Before | Now |
   |---|---|---|
   | The reader names an authoritative contract (compression recorded and admitted: lossless, or constant QP under `palette.orange_crop_cqp_gop1.v1`) | sealed | sealed, source `authoritative`, compression sealed |
   | The bare resolver names an authoritative contract, the reader withholds it (`unnamed_reason` `compression_not_recorded` or `compression_not_admitted`) | sealed under the bare name | **refused**; the message names the reason, the compression status and the reader's refusal text |
   | No authoritative contract, but the run declares `roi_pixel_contract` (or only `roi_pixel_contract_name`) | sealed under the declared name | **unchanged**: sealed under the declared name, source `declared_roi_pixel_contract` or `declared_roi_pixel_contract_name`. The compression is recorded as the reader returns it: `not_recorded`/`unknown` when the run records none, and the record when it holds an admitted one. **Refused** when it records something outside the admitted rules (`not_admitted`): its record would be all nulls, so a later change of the crops could not be seen (review of PR #667) |
   | No contract at all | refused (`declares no pixel contract`, with the acquisition crop evidence verdict) | unchanged |
   | Records that contradict each other (`source_crop_compression` against `acquisition_encoder_contract`), or a declared contract that contradicts the authoritative profile | the second was refused; the first was not read | both refused |

   **Which real crop runs the second row refuses** (read-only scan of every `*_training.zarr` under the recordings root on 2026-12-24, 280 crop runs in 143 stores, with this branch's readers): 28 runs with `source_pixels` `acquisition_crop_video` and 3 with `hybrid_acquisition_crop_video_offline_supplement` (contract `orange_mono_pynvvc_luma_hybrid_uint8_v1`). The bare resolver names them and none records a compression, so they sealed before and are refused now. Only the sampled acquisition-hybrid training writer records the compression, so these kinds stay refused until their compression is recorded on the crop run (from the recording's crop recorder summary) or a new crop run is built with the current writer; the refusal says so. None of them is in a seed campaign. For comparison: 18 named-and-admitted runs seal (the 16 November stores among them, all lossless); 28 runs are refused by the bare resolver itself, before and now; 3 hybrid runs with full-frame fallback rows are unnamed as a whole until row naming (below, separate change); the rest declare a contract or none.

   The acceptance of declared-contract runs with no recorded compression is not changed by this design. The trained-on comparison (`_require_trained_on`: ROI size and contract name against the model's `trained_on_crops`) is not changed either.

2. **The sealed task carries the contract name and the compression record.** Two task keys are added to `workflows/chains/subject_mask_seed.json`:
   - `crop_pixel_contract`: the name.
   - `crop_source_compression`: canonical JSON (sorted keys, no whitespace) of the reader's record restricted to fields that do not depend on a file's location: `status`, `kind`, `rule`, `codec`, `profile_name`, `tuning`, `qp`, `resolved_gop_length`. `recorded_by`, `refusal`, `summary_path`, `summary_sha256` and the reader's schema fields are left out. The summary hash is left out because the reader gives it only when the run carries `source_crop_compression`: adding that record, consistent with what the run already says, to an older crop run (a backfill) would otherwise change the sealed value and make a sealed task and its seed run disagree with the store (review of PR #667).

   The `seed` step passes both to the seed command and its validator receives both.

3. **The seed writer reads the crop run again and records what it read.** `seed_subject_masks_promptable` calls the same `seed_crop_source`. Given the sealed values (the command line requires them), it refuses when the name or the compression record differs: the crop run changed between sealing and seeding. Nothing is written before that check. It records `seed_crop_source` on the run (shape in `docs/subject_mask_runs_contract.md`), and the same record in `run_provenance.params.crop_source`.

4. **The difference from the model's training crops is visible, not a refusal.** A model registration (`trained_on_crops`) lists crop sizes and contract names and records no compression; the registry and manifest schemas are not changed. The sealing report (per store) and the seed run record `model_trained_on_compression: "not_recorded_by_model_registration"` and `compression_note`, which is empty for lossless crops and otherwise one sentence, for example "store crops are constant QP 29 (palette.orange_crop_cqp_gop1.v1); the model registration records no compression for its training crops". The sealing command prints `note: <task id>: <note>` to stderr for every store whose crops are not lossless.

   **Sealing a constant-QP store is allowed.** The measured effect of QP 29 against lossless on 3,133 November rows, same model: mean mask IoU 0.970 for the body, 0.947 for each eye, 0.974 for the swim bladder; no eye sides swapped; 3 rows changed outcome (node `pal-xy9x`, `compression_november_summary_all_qp.json`). A seed is a candidate a person reviews, so that difference does not justify refusing the store; it justifies recording it.

5. **The validator requires the record on new runs.** `validate_subject_mask_seed_run` requires a run of the current method to carry `seed_crop_source` equal to what the crop run gives now (so a crop run changed after the write no longer validates) and, when the task's values are given, the sealed name and record, written by a command that compared them.

## Version decisions

**Seed method: v3 to v4.** The validator compares the method string for equality (`attrs["method"]` and `seed_model_binding.seed_method` against `SEED_METHOD`, `subject_mask_seed_validation.py`). Earlier bumps replaced the accepted value because earlier runs were scratch only. v3 runs are in 16 production stores, so the validator now accepts `SEED_METHOD` (v4) and `SEED_METHODS_WITHOUT_CROP_SOURCE` (v3). Without a new version there would be no way to tell an old run from a new run whose record was removed. The seeding rules are identical in v3 and v4.

Every other reader matches the prefix `promptable_subject_mask_seed_` (`shared/subject_mask_seed_validity.py`: `is_seed_run`, `seed_derived_components`; `utils/merge_subject_mask_runs.py`) or `run_semantics`/`seed_validity_contract`, so a v4 run is read by them exactly as a v3 run. The seed payload digest covers arrays only. `check_editable_run_seed_validity` and `prepare_refined_subject_run` do not read the method version or the model binding.

**Chain definition: no version field exists.** `fisheye.flow.chain` identifies a definition by the SHA-256 of its canonical JSON (`ChainDefinition.sha256`), recorded in plans and sentinels and compared by nothing. The definition grammar (`palette.flow.chain_definition.v1`) and the task grammar (`palette.flow.chain_task.v1`) are unchanged. The definition's digest changes from `d998a143…d1c7` to `f2d5d8d1…ef97`.

## What happens to what exists

- **The 16 November tasks** (`/groups/johnson/johnsonlab/jeremy/operations/subject_mask_seed_nov_20261223_v1/tasks/`) hold the 20 keys of the earlier definition. Under a deployment with this definition, `chain.load_task` refuses them (`task values must be exactly the chain's task keys`). Consequences, from `fisheye/flow/chain.py`: `plan` lists them as `skipped` and never as targets; `step` returns done from the sentinel before it reads the task; `status` reads sentinels only and shows them done. Nothing is invalidated, nothing is re-run, no file of that campaign is rewritten. Their sentinels keep the earlier definition's digest, which is what ran. A new store is sealed into a new campaign folder. **An old task with an unfinished step cannot be finished by the chain under this definition**: `run_step` on it exits with the key error, `status` keeps showing the step as not started and `plan` skips it; the routes are a new campaign with new run names, or the earlier deployment. This does not arise for the November campaign: all 48 of its sentinels exist (16 stores x `infer`, `seed`, `editable_run`; counted read-only on 2026-12-24).
- **The 16 v3 seed runs** validate as written. The validator's evidence digest for a v3 run has exactly the fields it had; on `2026_11_05_17_58_18_Cam2010094` the digest computed by this branch equals the one in the campaign's `seed.done.json` (`8d8323f3…52ac`). They are not required to carry `seed_crop_source` and are not rewritten. Their crop runs are lossless: sealing one today would give source `authoritative` and the record `{"codec":"hevc","kind":"lossless","profile_name":"external_crop_hevc_lossless_gop1","qp":0,"resolved_gop_length":1,"rule":"palette.orange_crop_lossless.v1","status":"recorded","tuning":"lossless"}`.
- **Editable runs** are untouched. No existing mechanism copies the seed's model binding or provenance into the editable run (it carries `seed_valid` and `source_subject_mask_run`/`source_subject_mask_method`), so the record is not copied there; it is reached through `source_subject_mask_run`.

## Classification (AGENTS.md, "Preserve contracts before simplifying implementations")

- **Enforcement correction:** the sealing command refuses a crop run whose authoritative contract the paired reader withholds, and one whose compression records contradict each other. The seed writer refuses a crop run with no pixel contract, with a withheld one, or that no longer matches the sealed task; before, the writer did not read the contract.
- **New recorded fields:** `crop_source_compression_record`, `model_trained_on_compression`, `compression_note` in the sealing report; `seed_crop_source` on the seed run; `crop_source` in the run provenance parameters and the command's summary.
- **Persisted-grammar change, versioned:** two task keys in the chain definition (new definition digest; old tasks handled as above); seed method v4 with v3 kept valid.
- **Identical:** the seeding rules and every array of a seed run; the model binding's fields; the payload digest; the v3 evidence digest; the trained-on rule; the acceptance of declared-contract crop runs; the report's existing keys (`crop_source_compression` is still the one-word kind, now from the paired reader); the infer step, its intermediate and its validator; the editable-run step; the registry and the registration manifest; `crop_run_pixel_source` and the bare resolver.

## Not done

- The unapplied-saves check against the labeling store is still not built (unchanged from the sealing command's own note).
- A model registration still records no compression for its training crops. Recording it is a registry and manifest change, left for a decision.
- No constant-QP store has been sealed or seeded with this code; the tests use the real November crop-run attributes with the constant-QP edit of the PR #646 tests, and stores built by the training-store chain's own code.

## Decision log

- 2026-12-24: the owner set the precondition for seeding a compressed store: the sealer takes the contract through `crop_run_pixel_source` and refuses a withheld one; the compression record goes into the sealed task; the seed writer copies it onto the seed run; a note is visible when the model's training crops and the store's compression differ. Constant-QP stores are sealed, not refused, on the `pal-xy9x` measurement.
- 2026-12-24: built. Seed method v4 (v3 kept valid); two task keys rather than one, so the contract name the trained-on check used is itself sealed and re-checked at write time; declared-contract crop runs keep their acceptance.

## For the parent design

When `docs/design/2026-12-20-sam3-mask-seeds/README.md` reaches `main`, add to its decision log: "2026-12-24: the sealed task and the seed run record the crop run's pixel contract and the compression of its crops; a crop run whose contract is withheld for its compression is refused; constant-QP crops are sealed with a note; seed method v4. See `docs/design/2026-12-24-seed-crop-compression/README.md`." Its "The stage" input line ("refuses a crop run whose pixel contract or crop size is not one the model's record lists as trained on") stays true.
