# Fish-free recordings as a recognised kind of recording

- **Status:** draft. Nothing in this document is built or approved to build.
- **Owner:** Jeremy Delahanty. Drafted by the intake-workflow agent.
- **Last reviewed:** 2026-12-24.
- **Builds on / amends:** [intake: one source of truth and one writer per fact](../2026-10-07-intake-single-writer/README.md), [canonical subject fields](../2026-10-06-canonical-subject-fields/README.md), [recording identity](../2026-09-23-recording-identity/README.md). It shares its registry step and its set-builder refusal with the draft [intake of recordings made with other Orange versions](https://github.com/jmdelahanty/palette/pull/668) (`intake_class`).
- **Reviews taken in:** the registry API agent (section 5, read against the live registry, schema 87, read-only), Orange (section 9, read from Orange production code `59f4ea15`), and the training-data agent as the consumer.
- **Basis:** Palette `origin/main` @ `1ab00cfa3` (2026-12-24). The live intake deployment is pinned at `cf3d1b64`, which has the same subject-step code. No fish-free recording was run through intake for this document. File references are relative to `src/fisheye/` unless they say otherwise.
- **Tracking:** problem-tree node `pal-bfi6`. The consumer's node is `pal-0vct`.

## Goal

Jeremy's request (2026-12-24, in the training-data session, about fish-free recordings staged like normal ones): "This is something that needs to be part of the system and it isn't quite ready yet."

A detector learns what is not a fish from frames that hold no fish. The swim-bladder detector needs at least 500 such frames from the current rig, reviewed by a person, because today's detector scores 0.3 to 0.8 on air bubbles, bare dish rim and debris. No such frames exist in Palette.

This design makes "no fish in this recording" a fact that:

1. comes from a recorded statement by a person, sealed with the recording where there is one, and never from a detector finding nothing;
2. is checked and written once, at intake;
3. can be read from the recording's store without the registry, and is in the registry;
4. cannot be mistaken for "subject information is missing";
5. keeps the recording out of anything that expects a fish.

It does not change what a fish-free recording must carry to pass intake. Every existing check stays.

## Terms

- **Recording:** one camera stream, as everywhere in Palette. A session with four cameras is four recordings.
- **Stated blank:** a camera entry `{"blank": true}` in Orange's start declaration v2. Its contract text: "this camera records no subject on purpose".
- **Undeclared:** the declaration says nothing about the camera's subject. Orange's GUI button "Blank all" produces this, not a stated blank.
- **Statement after the recording:** a named person's recorded statement, made later, that a recording holds no fish (section 10).
- **Fish-free recording:** a recording whose camera carries a stated blank that intake has checked, or a recorded statement after the recording. The two are kept apart everywhere.

## What exists today

Orange already tells three cases apart in the sealed per-camera subject reference (`shared/contracts/orange_recording_start_declaration_v2.schema.json`, `stated_blank` and `subject_references`):

| Case | Sealed reference |
|---|---|
| A dish or a count was declared | `collected`, or `not_collected` with a lookup reason |
| Nothing was declared | `not_collected`, reason `no_dish_declared` |
| The camera was stated blank | `not_collected`, reason `declared_blank` |

What Palette does with them:

- **The subject step accepts a stated blank and checks it.** The camera must be in the sealed confirmation, and "stated blank" must agree with the reference reason `declared_blank` in both directions; a mismatch refuses the import (`utils/import_recording_analysis.py:1054-1085`, reader `shared/orange_start_declaration.py:321-328`). Tests: `tests/unit/fisheye/test_zebrobot_subject_reference.py:795-803`, `814-818`, and `881-920` on a fixture from a real recording of 2026-11-20.
- **What it writes.** Three root attributes of the store: `orange_start_declaration` (who declared, from what source, the confirmation's checksum), `orange_subject_reference_status` and `orange_subject_reference_reason` (`utils/import_recording_analysis.py:768-775`). It also writes a subject record that holds only lookup statuses, and only when no other subject record exists (`:780-787`).
- **Nothing separates the three cases afterwards.** An undeclared camera and a stated blank differ only in the reason text of one root attribute.
- **The registry carries none of it.** No column, view or query under `registry/` or `intake/` reads the lookup status, its reason or the blank. In the registry's own vocabulary both cases are `subject_identity_status = 'missing'` (`registry/migration_bodies.py:6560-6569`).
- **A contradiction passes.** In a session bound to Citrus, the H5's subject record is written first (`utils/import_recording_analysis.py:1816`) and Orange's reference second (`:1832`). When Orange's reference is not `collected`, the step returns without comparing the two (`:780-788`). That is right for an undeclared camera, where the H5 is the authority. It also means an H5 that names a dish and a fish, beside a camera stated blank, is accepted with both on record. I found no other check that catches it.
- **Analysis is stopped by accident.** Cluster detection refuses a target whose expected subject count is not positive (`cluster/recording_layout.py:192-193`, `cluster/clipped_inference.py:438-440`), and a fish-free recording has no experiment setup. Nothing reads the statement itself.
- **None has been through intake.** The 174 stored recordings made since 2026-11-20 all carry `orange_subject_reference_status = collected`.

The empty-dish background capture is a different thing. Its `scene_declaration.dishes_empty` describes the capture, is the constant `true` in the capture's schema (`shared/contracts/orange_empty_background_capture_v2.schema.json:39-55`), and the capture is attached to recordings that have fish. It says nothing about the recording.

## Design

### 1. Two sources, kept apart

"No fish in this recording" can come from two places, and each gives its own value (section 2):

- **Sealed with the recording:** the stated blank for the recording's camera in the sealed start declaration v2, after the existing cross-check against the sealed subject reference has passed. This is the normal way and the only one for recordings made from now on.
- **Stated after the recording:** a named person's recorded statement about a recording whose sealed record says nothing about its subject. This exists for recordings already made without a stated blank (section 10).

Not sources, in any combination:

- the empty-dish background capture;
- an undeclared camera, a v1 declaration, or "Blank all", by themselves;
- a missing subject record;
- a detector that found nothing, or a background-subtraction check. These can be cited as supporting evidence beside a person's statement. They are never the statement.

Both sources are a person's declaration, recorded with who made it and from what. Palette checks that the statement is well formed, bound to the recording and consistent with the sealed record. Palette does not check it against the pixels. Section 7 says what that leaves open.

### 2. The fact

Intake writes one fact per recording, `subject_presence`. Two values are stored:

- `declared_absent`: the recording's camera carries a checked stated blank, sealed with the recording.
- `declared_absent_after_recording`: a recorded statement after the recording (section 10).

A recording without the fact is every other recording, and its subject information is read as it is today. No value such as "present" is stored. What is known about a present subject is already in the subject record and the registry's subject columns; a second, frozen copy could go stale when a subject is corrected later. A plain three-way reading can be computed in the registry views without storing it (section 5).

A fish-free recording has no subject count. The count is stored as missing, never as 0: no contract gives 0 a meaning, and the registry's integrity audit treats a count below 1 as an error (`registry/maintenance.py:8052-8090`).

Beside the value, the fact names its evidence, so a training store or an export can cite it:

- the source: `orange.recording_start_declaration` v2 stated blank, or the statement record of section 10;
- the camera serial;
- the checksum of the file that holds the statement: the sealed confirmation file, which `orange_start_declaration` already records, or the statement record;
- who declared it and from what, both recorded as claims.

Where it is written, once, by the intake module:

- the store's root, readable without the registry;
- a receipt, which binds the value: the import receipt for a sealed blank, the statement command's receipt for a later statement;
- the registry row (section 5).

A stored value cannot be changed. A wrong declaration, of either kind, is corrected or withdrawn by a separate recorded correction with its own approval. The stored value stays as written, and readers are given the effective state (section 5). Agreed by Jeremy, 2026-12-24.

### 3. A contradiction refuses

A stated blank and a sealed statement that a subject is there cannot both stand. Intake refuses the import when the camera is stated blank and any of these holds:

- the session's H5 declares a dish, a fish, a group or a subject count for that camera's arena. A count of 0 is included: intake does not read 0 as "blank";
- the sealed subject reference for the camera is anything but `not_collected` / `declared_blank` (already refused today).

A Citrus H5 that holds only lookup statuses, which is what Citrus writes when no dish is declared, is not a contradiction.

This is a tightened refusal, not a cleanup. It changes no recording already in the store, because none carries a stated blank.

Orange's read of its own code (2026-12-24): in a start bound to Citrus, current Orange already refuses to arm on this disagreement. A camera's stated blank must meet a blank in the Citrus plan for that camera, and the plan must come from an Orchard run plan (Orange `src/recording_subject_reference.cpp:806-810`). So current Orange should not produce the combination. The intake refusal covers older recordings and anything that slips past.

### 4. One camera, and arena groups

The start declaration states a blank per camera, and a Palette recording is one camera, so the fact needs nothing new from the contract in the layout used today.

With arena groups, one camera records several dishes and each arena is its own recording. A stated blank for the camera then makes every arena of that camera fish-free. One empty dish beside three with fish cannot be stated today. Orange has a draft of a start declaration v3 with a blank per region (branch `agent/acquisition/arena-groups-20261219`, drafted 2026-12-20). It is a draft only: not agreed with Palette, Citrus or the experiment spec, and nothing in Orange writes it. It is left out of the first version, which matches where Orange is.

A session-wide statement, "every camera of this session was stated blank", is not stored. It can be derived from the session's recordings when a consumer needs it. The training-data agent has said it does not: a training store is one recording, one camera.

### 5. The registry

Reviewed by the registry API agent against the live registry (schema 87, read-only) and `main` @ `1ab00cfa3`. Nothing in the registry was changed. The registry step is a migration and each part below is to be confirmed in that migration's own review.

Where the fact goes:

- a nullable `subject_presence` column on `recordings`, with the statement's checksum in a column beside it. It belongs on `recordings` and not in the subject tables: `recording_subjects` holds one row per recording and subject, and a placeholder row for "no subject" would be counted as a subject by every view built on it;
- carried through `recording_overview`, `recording_discovery`, `dataset_context_current` and the run-inventory view `recording_processing`. `dataset_context_current` already joins `recordings`, so every store of the recording shows the fact, which is what `query_datasets` and the negatives tool read;
- a never-null view column beside it that names NULL, so a filter that excludes fish-free recordings does not also drop every row where the column is empty. In `dataset_context_current` and `recording_discovery`, where the subject status is at hand, this column can give the plain reading, four cases with two stored values: either stored value when there is one; `subject_recorded` when the status is `explicit`, `partial`, `legacy_explicit` or `count_only`; `not_declared` otherwise. Nothing is stored twice;
- the browser metadata (`docs/registry_browser/datasette-metadata.yaml`) and the schema reference describe both columns.

What must not happen:

- **The value changing.** A trigger refuses a change of the value or of its checksum once they are set; they are written together. A second registration with a different value must abort, and that needs its own test, because the `recordings` upsert keeps an old value only when the new one is NULL (`registry/db.py:2641-2679`).
- **A subject appearing on a fish-free recording.** Nothing today stops a later writer adding a `recording_subjects` row to it: the subject snapshot upsert (`registry/db.py:3079`), subject corrections and subject backfill tools all can. A trigger on insert into `recording_subjects` aborts when the recording is fish-free, and the integrity audit checks for the pair.
- **Any writer setting the value.** The database cannot tell the intake command from another writer. The step from empty to a value is therefore checked by the trigger as well: the value is one of the two names, the checksum is set in the same write, and the recording has no `recording_subjects` row. The insert trigger on `recording_subjects` names the two values explicitly, so a later value with another meaning is not caught by accident.
- **A count of 0.** With a count of 0 and no subject row, the view's rule gives `subject_identity_status = 'count_only'` and the integrity audit raises `source_subject_count_invalid`. With a missing count the status is `missing` and the audit raises nothing (`registry/migration_bodies.py:6560-6569`). Section 2 therefore stores no count.

The existing `subject_identity_status` is left alone. It reads `missing` for a fish-free recording, and existing readers compare against its current values. The new column is what tells "declared absent" from "missing".

Lists a fish-free recording would sit on for ever, unless they read the new column:

- **"What still needs processing."** The run inventory shows one column per stage, empty when no run exists, and a fish-free recording never gets a detection, keypoint or mask run. The step-status writer (`utils/check_recording_steps.py`) records the fish stages as `na`, a status it already has, for a fish-free recording.
- **"Subject missing."** The live registry has 56 source datasets with a missing subject context. A fish-free recording would join every such list, and cohort summaries would count it under `missing` (`cohorts/registry.py:855`). Those lists filter on the new column. Not every tool that builds one has been found yet.
- **Selection by assay.** `recording_discovery` lists a fish-free recording made with a protocol under that protocol's assay family, with species and count empty. A selection by assay alone returns it, so the column has to be in that view.
- **`query_datasets`.** With a subject-count bound it drops fish-free recordings, because a comparison with a missing count is not true. Without one, which is how the training preparation tools call it, it returns them. The function of section 6 covers that; the view column also lets `query_datasets` exclude them by default.

Two points of order:

- **No fish-free recording is imported before the registry step is live.** Live intake at `cf3d1b64` already accepts a stated blank and would register the recording with no fact. Once step 1 of the rollout is deployed, the store root would carry the fact and the registry would not. Step 4 of the rollout comes after step 2 for this reason, and Jeremy's no-staging rule protects it meanwhile. With that order there is nothing to backfill.
- **Registry sync.** A registry rebuilt from the stores needs the fact, and `data_origin` already reaches the registry from the store root that way (`registry/db.py:792`). The proposal is that a sync may set the column from the store root. With the trigger, a sync writing the same value passes and a different value aborts. The sync has to write the checksum with the value, so the store root carries both and the extractor reads both. If the statement command stops between the root write and the registry write, the next sync finishes it.
- **Corrections and withdrawals.** A frozen column cannot show a correction. The registry's existing pattern is used here too (agreed by Jeremy, 2026-12-24): the stored value stays as written, a correction or withdrawal is an append-only record, and the never-null view column reads the effective state, as `recording_subjects_effective` does for fish. Clients filter on the view column, not the stored one. The shared function of section 6 reads the effective state as well, so a withdrawn statement stops admitting a recording as a source of negatives.
- **Who and when.** Only the checksum is in the registry as drafted. For a statement after the recording a client will want who stated it and when without opening the store; the append-only record above carries them, or two more nullable columns do.

If the other-Orange `intake_class` column is built, both can go in one migration: two nullable columns on `recordings` plus the checksum, the four view rebuilds, the immutability trigger and the `recording_subjects` trigger. The migration's number is agreed with the registry API agent before one is picked. Live intake needs a re-pin before the new registration can run.

### 6. What a fish-free recording is kept out of

The registry marks and does not refuse: discovery returns fish-free recordings with the fact on every row.

Refusal belongs in the tools that expect a fish:

- **Tools that gather recordings into a set** for analysis or training on fish: cohort builders and releases, analytics exports, pose and mask training exports, the training-data catalogue. A fish-free recording is refused by name. There is no option to admit one, because none of these has a use for it.
- **Pipeline stages that look for a fish** (detection for analysis, refinement, crops, keypoints, masks, kinematics): the stage refuses a fish-free recording with a message that names the fact. The existing count check stays as it is.
- **The one consumer that wants them:** a detector training set's negative examples. That tool admits a recording as a source of negatives only when it carries the fact, with either value, and writes the value and its evidence into the training store's record. It still puts every frame in front of a person; the declaration does not become reviewed negatives by itself.

**There is no shared gate today.** Read at `1ab00cfa3`, these tools choose recordings in three different ways, and no single function is called by all of them before a recording is admitted:

| Tool | How it picks recordings | Subject check today |
|---|---|---|
| Cohort plan, freeze and release (`cohorts/registry.py:84`, `:264`; `cohorts/release.py`) | registry view `dataset_context_current`, or recording ids listed in the spec | none; the subject count is only a completeness denominator |
| Cross-recording analytics export (`utils/export_cross_recording_analytics.py`) | a collection manifest, explicit stores, or a scan of the store | exactly one registry subject, for baseline and chaser tables only (`analytics_exports/registry_identity.py:240-246`) |
| Validated-behavior membership and export | explicit manifests | none; a missing subject is recorded, not refused |
| Detection, keypoint and mask training preparation (`utils/prepare_*_training_from_registry.py`) | `Registry.query_datasets` (`registry/db.py:8240`), which reads the same view | none |
| Merged training exports (`utils/export_*_training_zarr.py`) | an explicit manifest or explicit stores | none |
| Training-data catalogue (`utils/training_data_catalog.py:189`) | a scan of the store; the registry only annotates | none; it lists, it does not build a set |
| Report and montage selectors | their own queries on the same view | none |

Two consequences for the design:

- **A registry filter is not enough.** Explicit lists and store scans never pass through a registry query. The refusal has to read the fact from the store root, which is why section 2 writes it there.
- **One function, called at each tool's own per-recording point.** A single owner function answers "may this recording enter a set that expects a fish?" from the store root. Each tool calls it where it already decides on one recording (for cohorts, the existing include/exclude decision at `cohorts/registry.py:264`). The mixed-class refusal of the other-Orange draft belongs in the same function, so the two designs add one gate and not two. The view column of section 5 serves the tools that select by query, so a fish-free recording does not appear as a candidate in the first place.

The catalogue is a listing. It shows the fact on the row and refuses nothing.

Not read for this document, and to be read before step 3 of the rollout: the chaser analysis batch runners and cohort materializers that pick recordings themselves, the per-sample analytics exporters, and trainers that run directly on per-recording stores. "None" in the table rests on searches for the subject fields plus a read of each tool's selection code, not on a full read of the larger exporters.

How a negative frame is recorded today, for reference: the only reviewed-negative reason is `subject_outside_dish` (`shared/zarr/detect_frame_decisions.py:42-56`). A reason for a frame from a fish-free recording is the training-data agent's to add.

### 7. What the fact does not show

- That the dish was really empty. A person can state a blank and leave a fish in. Nothing at intake would notice. The review of each negative frame by a person is the check, and it is already required before a frame trains a detector.
- Anything about dish, water or debris. A fish-free recording has no dish geometry of its own beyond what the rig's commissioning supplies.
- That the recording is good training material. A fish-free recording on an arrangement the rig no longer uses is still fish-free.

### 8. Staging

Jeremy's standing rule is that fish-free gates and tests are never staged. This design does not lift it. It makes a fish-free recording safe to take in when Jeremy chooses to stage one.

Decided by Jeremy (2026-12-24, "for now, no"): no new field says what a fish-free recording is for. Staging one is a choice made at the rig, recording by recording, as it is for every recording. A declared purpose (for example "detector negatives" against "gate test") would be a contract change and can be taken up later.

The six fish-free recordings on the rig are not staged by this design. Jeremy said in Orange's session that they are not to be staged. The two of 2026-12-06 carry a v2 declaration with every camera stated blank, from an Orchard plan. The four of 2026-12-19 carry a v1 declaration with no subject information; section 10 is about them.

### 9. What Orange writes, and what it would have to change

From Orange's read of its production code `59f4ea15` (2026-12-24). No contract change is needed for the per-camera case.

- **Who can state a blank today.** Only a start declaration v2 can hold `{"blank": true}`. Two things write one: Orchard's `tools/declare.py` from a signed run plan (the two gates of 2026-12-06 were made this way), and an Orange experiment spec's `fixed.declaration`.
- **Not the GUI.** The Subject panel edits a dish and a count per camera and has "Blank all (no subject information)". A panel confirmation carries no declaration, so it cannot hold a stated blank. A camera without a dish comes out as undeclared.
- **Not the local-control client.** It builds a v1 declaration; its `--blank-subjects` flag gives undeclared. A hand-written v2 declaration of kind `operator` sent over the local-control socket should be accepted as the code reads. Orange has not run that route on the rig.
- **A start bound to Citrus needs the blank on both sides.** Orange refuses to arm unless its stated blank meets a blank in the Citrus plan for that camera, from an Orchard run plan. A blank stated by an operator cannot pass a Citrus-bound start today. A recording-only start has no such check.

So, as things stand, a fish-free recording is made from an Orchard run plan or an experiment spec.

**Recording-only is enough for negatives.** Decided by Jeremy (2026-12-24): the cameras cannot see the projected images, so a fish-free recording made for negatives does not need Citrus running. A recording-only start needs only Orange's declaration with each camera stated blank, and the pairing with a Citrus plan does not arise.

**A GUI control is being scoped.** Jeremy said in Orange's session (2026-12-24, relayed by Orange) about a per-camera stated blank in the GUI: "Lets make this possible". One constraint from Palette's side: the confirmation schema Palette has pinned (`shared/contracts/orange_recording_subject_confirmation_v2.schema.json`) requires a GUI panel confirmation (`confirmed_by: gui_operator`) to carry no declaration, and allows a declaration of kind `operator` only when it is confirmed through the local-control socket. A GUI start that writes a v2 declaration confirmed by `gui_operator` would be refused at intake today. Either the GUI sends its declaration through the local-control route, which the pinned schema already admits, or the contract changes, Palette vendors the new schema and live intake is re-pinned before such a recording is staged.

### 10. A statement made after the recording

**Why this section exists.** The four recordings of 2026-12-19 (`2026_12_19_16_38_17`, `16_42_47`, `16_57_16`, `17_12_03`; cameras 2010093 to 2010096) carry a v1 declaration with no subject information. Jeremy looked at their 16 full-frame videos and said, in the training-data session: "All the videos I double checked have no fish in them", and then "We need to make them usable". Both sentences reached this document through the training-data agent. Jeremy then read the rule below in the intake session and agreed to it (2026-12-24). That settles the rule. It is not a go to build the command or to record any statement.

**The rule, agreed 2026-12-24.**

- The value is `declared_absent_after_recording`. It is never merged with `declared_absent`. Every consumer records which of the two it relied on.
- It is allowed only where the sealed record says nothing about the camera's subject: the sealed reference is `not_collected` with an undeclared reason, and the session's H5 holds no more than lookup statuses for that arena. Where the sealed record names a dish, a fish or a count, the statement is refused. Changing a sealed subject is a correction and belongs to [the correction design](../2026-11-08-subject-identity-correction/README.md), not here.
- The statement is a record with a fixed form: the recording (session and camera), who states it, when, the sentence stated, where it was said, and the evidence cited.
- Evidence is cited, with a checksum wherever it is a file:
  - the video files the person looked at. The command refuses unless each checksum equals the checksum of that recording's video in the store, so the statement is about the bytes Palette holds and not about a copy that may differ;
  - supporting checks, named as supporting: here, the background-subtraction check under tree evidence `pal-i09o/nofish_20261219`;
  - context, named as context: the recording's empty-dish background capture.
- It is written by one named command inside `fisheye.intake`, started by a person, for one recording at a time, after that recording has been imported in the ordinary way. It writes the record beside the recording, the fact on the store root, a receipt and the registry row.
- Each use changes a recorded fact about an existing recording, so each needs Jeremy's approval.
- Per-frame review as negative stays the check, exactly as for a sealed blank.

**What is known about these four.** They were started as stimulus experiments bound to Citrus. Orange read the sealed Citrus bindings of all 16 arenas on the rig (2026-12-24): the acceptance carries a subject declaration with dish, fish, count and type all null, and the receipt's subject reference is `not_collected` / `no_dish_declared` for both dish and fish. Orange's own declaration is v1 with no dish and no count. So the sealed record is silent on both sides, and the rule above would admit a statement. Orange then opened the 16 Citrus H5 files read-only (2026-12-24): in every one `metadata/subject` holds exactly `subject_lookup_status = not_collected` and `subject_lookup_reason = no_dish_declared` with nothing beneath it, and the stored snapshot has dish and dish id null. No dish id, fish or count appears in any of them. (The snapshot's `snapshot_parse_status` attribute reads `invalid_json`; that is Citrus's field and was not looked into.) Intake still reads each file at import, and the rule refuses the statement for a recording whose file names a dish or a fish. Until a statement is recorded (rollout steps 5 and 6) these four register with nothing declared, like any other recording that says nothing about its subject.

**The copies Jeremy looked at.** The 16 videos were copied from the rig by the Orange session, with a checksum list beside them; the video checksums are in the tree at `evidence/pal-0vct/nofish_20261219_video_sha256.txt`. Jeremy said in the intake session that they match the originals; Orange's note says the same. The checksum rule above checks it at the time a statement is recorded.

**Staging them.** Jeremy said in the intake session (2026-12-24) that these four should be staged, which replaces what he told Orange earlier that day. Staging is done at the rig by Orange, and Orange has been told. Once staged, live intake takes them in as ordinary recordings with an undeclared subject. Until the statement command exists and a statement is recorded, each sits on every "subject missing" list and is kept out of analysis only by the count check. The two gate recordings of 2026-12-06 are not covered by this word.

**What the command checks before it writes.** Between import and the statement, other things may already have been written about the recording (registry API agent's list, 2026-12-24).

- It refuses on anything that asserts a subject, and sends the case to the correction route:
  - a `recording_subjects` row, a fish resolution or a subject trait;
  - a subject field in the provenance of any of the recording's stores (the simplest single check: every store of the recording reads `subject_identity_status = 'missing'` with no count);
  - a reviewed detection that a person accepted, or an applied label that marks a fish.
- For the rest it lists what it found in its receipt and continues:
  - detection, keypoint, mask or tracking runs in the store, read from the store itself and not from the run inventory, which has no automatic refresh;
  - derived stores that point at the recording, training runs that used its frames, and cohorts or exports that already include it.

**Two points about writing to a store that is already published.**

- The command changes the root attributes of a published store, so it consolidates the root again as its last step, as the repository's metadata policy requires, and a test reads the fact back through the consolidated path.
- The root metadata is not frozen at import: it grows with every published run (`shared/source_recording_identity.py:30-37`), and the identity claim reads named fields from it. The step that builds the command still tests that every import and identity check passes after the fact is added.

**Derived stores.** A training store built from the recording before the statement does not carry the fact on its own root. The function of section 6 therefore resolves the fact from the source recording's root or the registry, never from a copy in a derived store.

## What this does not promise

- No fish-free recording is staged, imported or registered by this design, and no statement is recorded about any recording.
- No training store is built. Building negatives stores is the training-data agent's work. It has said it will not build any until this fact exists, and that two gaps on its side are its own to close: the box tools cannot make a run with no boxes, and the only reviewed-negative reason today is `subject_outside_dish`.
- No change to how a recording with a fish is taken in.

## Standing decisions this amends

| Decision | Change |
|---|---|
| Fish-free gates and tests are never staged (Jeremy's rule at the rig) | Unchanged. A fish-free recording that Jeremy chooses to stage becomes safe to take in. |
| Only `fisheye.intake` writes intake facts | Unchanged. The new fact is written there. |
| A recording's subject comes from the H5 when the session is bound to Citrus | Unchanged, with one added refusal: a stated blank beside a declared subject. |
| Unified recordings are intake-only until analytics are approved for them | Unchanged. |

## Enforcement

Checks that go in with the code, extending the existing tests and ratchets:

- On the real intake entry point, with fixtures built from the existing declaration fixtures:
  - a recording whose camera is stated blank imports, and its store root, receipt and registry row carry `declared_absent` with the confirmation checksum;
  - an undeclared camera, a v1 declaration and a "Blank all" declaration import as today and carry no fact;
  - a stated blank beside an H5 that declares a dish or a fish is refused;
  - a stated blank beside an H5 that holds only lookup statuses imports;
  - a stated blank beside an H5 count of 0 is refused;
  - a replay changes nothing.
- The statement command of section 10:
  - records a statement for an imported recording whose sealed record is undeclared, and the store root, receipt and registry row carry `declared_absent_after_recording` with the record's checksum;
  - refuses when the sealed record names a dish, a fish or a count;
  - refuses when a cited video checksum differs from the store's;
  - refuses a recording that already carries either value.
- The registry:
  - refuses a change of `subject_presence` or of its checksum, including through a second registration;
  - refuses a `recording_subjects` row for a fish-free recording;
  - after a sync, discovery shows the fact, a missing subject count and status `missing`, the never-null column names every other row, and the integrity audit raises nothing;
  - the fish stages of a fish-free recording read `na` in the step status, and it is absent from a "needs detection" query.
- Each tool in the table of section 6 refuses a fish-free recording through its real entry point, whether the recording reached it by a registry query, an explicit list or a store scan. The negatives tool refuses a recording without the fact.
- The existing subject-step tests pass unchanged.

## Rollout

Each step is a small pull request and needs Jeremy's go. Steps 2, 4 and 6 change shared state and need his word for that specifically.

0. This document.
1. Intake writes the fact for a sealed blank to the store root and the receipt, and refuses the contradiction of section 3. Fixture tests only; nothing registered.
2. The registry columns, views and triggers (a migration, reviewed by the registry API agent), registration, and the step-status change. Live intake needs a re-pin before this runs. No fish-free recording is imported before this step is live.
3. The shared function of section 6 and its first caller, then the other tools one at a time. The tools not yet read are read first.
4. The first fish-free recording with a sealed blank, staged on Jeremy's word. It is the first real check of the whole route.
5. The statement command of section 10, with fixture tests.
6. The four recordings of 2026-12-19, which Jeremy has said are to be staged: once they are in the store and step 5 exists, a statement is recorded for each one that the rule admits, each on his approval. Their staging and ordinary import do not wait for this design.
7. The training-data agent builds the first negatives store.

Steps 5 and 6 do not wait for step 4. They do wait for steps 2 and 3.

## Open questions

None at the design level. Each rollout step still needs Jeremy's go.

Settled:

- The rule for a statement after the recording (section 10): agreed by Jeremy, 2026-12-24.
- Corrections and withdrawals: the stored value is frozen, a correction is a separate append-only record, and views show the effective state. Agreed by Jeremy, 2026-12-24.
- A declared purpose for a fish-free recording: no, for now. Jeremy, 2026-12-24.
- Bound to Citrus or recording-only: recording-only is sufficient for negatives, because the cameras cannot see the projected images. Jeremy, 2026-12-24.
- Staging the four recordings of 2026-12-19: yes, Jeremy, 2026-12-24.
- One value or three: two values are stored, and the plain reading is computed in the views (registry API agent's advice; a value on every recording would need a backfill and could go stale).
- One empty dish in an arena group: left out; Orange has it only as a draft of a later declaration version.
- The session-wide statement: not stored; the consumer does not need it.
- Starting one from the GUI: wanted (Jeremy, in Orange's session, relayed); Orange is scoping it (section 9).

## Decision log

- 2026-12-24, Jeremy (training-data session, relayed): fish-free recordings need to be part of the system; asked that the intake-workflow agent look at it.
- 2026-12-24, Jeremy (intake-workflow session): yes to this document as a draft.
- 2026-12-24, reviews: the registry API agent (section 5), Orange (section 9) and the training-data agent (sections 6, 7 and 10).
- 2026-12-24, Jeremy (training-data session, relayed, about the four recordings of 2026-12-19): "All the videos I double checked have no fish in them" and "We need to make them usable". Section 10 is the rule written for it.
- 2026-12-24, Jeremy (Orange's session, relayed, about a per-camera stated blank in the GUI): "Lets make this possible". Orange is scoping it; section 9 records what Palette's pinned schema admits.
- 2026-12-24, Jeremy (intake-workflow session): "I agree" to the rule of section 10; the 16 copies he looked at "match the originals"; yes to staging the four recordings of 2026-12-19, replacing his earlier word to Orange.
- 2026-12-24, registry API agent, second review: checks on the empty-to-value step, the sync carrying the checksum, corrections as append-only records read through the view, and the list of things the statement command checks first.
- 2026-12-24, Jeremy (intake-workflow session): agreed to corrections and withdrawals as separate records with views showing the effective state; no declared purpose "for now"; "Recording only is sufficient, remember, the cameras cannot see the projected images".
