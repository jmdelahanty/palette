# Fish-free recordings as a recognised kind of recording

- **Status:** draft. Nothing in this document is built or approved to build.
- **Owner:** Jeremy Delahanty. Drafted by the intake-workflow agent.
- **Last reviewed:** 2026-12-24.
- **Builds on / amends:** [intake: one source of truth and one writer per fact](../2026-10-07-intake-single-writer/README.md), [canonical subject fields](../2026-10-06-canonical-subject-fields/README.md), [recording identity](../2026-09-23-recording-identity/README.md). It shares its registry step and its set-builder refusal with the draft [intake of recordings made with other Orange versions](https://github.com/jmdelahanty/palette/pull/668) (`intake_class`).
- **Basis:** Palette `origin/main` @ `1ab00cfa3` (2026-12-24). The live intake deployment is pinned at `cf3d1b64`, which has the same subject-step code. No fish-free recording was run through intake for this document. File references are relative to `src/fisheye/` unless they say otherwise.
- **Tracking:** problem-tree node `pal-bfi6`. The consumer's node is `pal-0vct`.

## Goal

Jeremy's request (2026-12-24, in the training-data session, about fish-free recordings staged like normal ones): "This is something that needs to be part of the system and it isn't quite ready yet."

A detector learns what is not a fish from frames that hold no fish. The swim-bladder detector needs at least 500 such frames from the current rig, reviewed by a person, because today's detector scores 0.3 to 0.8 on air bubbles, bare dish rim and debris. No such frames exist in Palette.

This design makes "no fish in this recording" a fact that:

1. comes from the rig's own sealed statement, never from a detector finding nothing;
2. is checked and written once, at intake;
3. can be read from the recording's store without the registry, and is in the registry;
4. cannot be mistaken for "subject information is missing";
5. keeps the recording out of anything that expects a fish.

It does not change what a fish-free recording must carry to pass intake. Every existing check stays.

## Terms

- **Recording:** one camera stream, as everywhere in Palette. A session with four cameras is four recordings.
- **Stated blank:** a camera entry `{"blank": true}` in Orange's start declaration v2. Its contract text: "this camera records no subject on purpose".
- **Undeclared:** the declaration says nothing about the camera's subject. Orange's GUI button "Blank all" produces this, not a stated blank.
- **Fish-free recording:** a recording whose camera carries a stated blank that intake has checked.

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

### 1. One authority

"No fish in this recording" has one source: the stated blank for the recording's camera in the sealed start declaration v2, after the existing cross-check against the sealed subject reference has passed.

Not sources, in any combination:

- the empty-dish background capture;
- an undeclared camera, a v1 declaration, or "Blank all";
- a missing subject record;
- a detector that found nothing, or a person's review of some frames.

The statement is a person's declaration, recorded with who made it and from what (an operator, a run spec, or a signed Orchard run plan). Palette checks that it is sealed, well formed and consistent. Palette does not check it against the pixels. Section 7 says what that leaves open.

### 2. The fact

Intake writes one fact per recording, `subject_presence`, with one value in the first version:

- `declared_absent`: the recording's camera carries a checked stated blank.

A recording without the fact is every other recording, and its subject information is read as it is today. The fact is not written with a second value such as "present": what is known about a present subject is already in the subject record and the registry's subject columns, and a second copy could disagree with them.

Beside the value, the fact names its evidence, so a training store or an export can cite it:

- the authority (`orange.recording_start_declaration` v2, stated blank) and the camera serial;
- the confirmation file's checksum, which `orange_start_declaration` already records;
- who declared it and the declaration's source kind, both recorded as claims.

Where it is written, once, by the intake module:

- the store's root, readable without the registry;
- the import receipt, which binds the value;
- the registry row (section 5).

It cannot be changed afterwards. A wrong declaration is corrected the way any wrong sealed fact is: by a recorded correction with its own approval, not by editing the value.

### 3. A contradiction refuses

A stated blank and a sealed statement that a subject is there cannot both stand. Intake refuses the import when the camera is stated blank and any of these holds:

- the session's H5 declares a dish, a fish, a group or a subject count for that camera's arena;
- the sealed subject reference for the camera is anything but `not_collected` / `declared_blank` (already refused today).

A Citrus H5 that holds only lookup statuses, which is what Citrus writes when no dish is declared, is not a contradiction.

This is a tightened refusal, not a cleanup. It changes no recording already in the store, because none carries a stated blank.

### 4. One camera, and arena groups

The start declaration states a blank per camera, and a Palette recording is one camera, so the fact needs nothing new from the contract in the layout used today.

With arena groups, one camera records several dishes and each arena is its own recording. A stated blank for the camera then makes every arena of that camera fish-free. One empty dish beside three with fish cannot be stated today; that would need a per-arena entry in the declaration, which is a change in the agent-contracts repository. It is left out of the first version (open question 3).

A session-wide statement, "every camera of this session was stated blank", is not stored. It can be derived from the session's recordings when a consumer needs it. The training-data agent has said it does not: a training store is one recording, one camera.

### 5. The registry

The registry step is a migration and needs the registry API agent's review against the live schema, as in the other-Orange draft. Proposed, to be confirmed in that review:

- a nullable `subject_presence` column on `recordings`, with the confirmation checksum beside it, carried through `recording_overview`, `recording_discovery` and the cohort-context view;
- a never-null view column beside it that names NULL (for example `not_declared_absent`), so a filter that excludes fish-free recordings does not also drop every row where the column is empty;
- the existing `subject_identity_status` is left alone. It would read `missing` for a fish-free recording, and existing readers compare against its current values. The new column is what tells "declared absent" from "missing";
- a trigger that refuses a change of `subject_presence` once it is set, and a test that a second registration with a different value aborts. The `recordings` upsert keeps an old value only when the new one is NULL (`registry/db.py:2641-2679`), so without the trigger a later writer could overwrite it;
- existing rows are not touched. No recording in the store is fish-free, so there is nothing to backfill.

If the other-Orange `intake_class` column is built, both columns can go in one migration. The migration's number is agreed with the registry API agent before one is picked. Live intake needs a re-pin before the new registration can run.

### 6. What a fish-free recording is kept out of

The registry marks and does not refuse: discovery returns fish-free recordings with the fact on every row.

Refusal belongs in the tools that expect a fish:

- **Tools that gather recordings into a set** for analysis or training on fish: cohort builders and releases, analytics exports, pose and mask training exports, the training-data catalogue. A fish-free recording is refused by name. There is no option to admit one, because none of these has a use for it.
- **Pipeline stages that look for a fish** (detection for analysis, refinement, crops, keypoints, masks, kinematics): the stage refuses a fish-free recording with a message that names the fact. The existing count check stays as it is.
- **The one consumer that wants them:** a detector training set's negative examples. That tool admits a recording as a source of negatives only when it carries the fact, and writes the fact's evidence into the training store's record.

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

Proposed for the first version: no new field says what a fish-free recording is for. Staging one is a choice made at the rig, recording by recording, as it is for every recording. A declared purpose (for example "detector negatives" against "gate test") would be a contract change and is left for later (open question 2).

The six fish-free recordings on the rig are not part of this design. Jeremy said in Orange's session that they are not to be staged. Four of them (2026-12-19) carry a v1 declaration with no subject information, so under this design they can never be sources of negatives, whatever is decided about staging. Making them usable would need a rule for a statement made after the recording. That is a different fact from the one here, with a different author and time, and it is not mixed into `declared_absent`.

### 9. What Orange has to do

- Later fish-free recordings carry a start declaration v2 with each camera stated blank. An undeclared camera or "Blank all" does not make a fish-free recording.
- If fish-free recordings are to be started from the GUI, the GUI needs a way to state a blank per camera. Whether it has one today is a question for Orange; the contract text only names "Blank all".
- No contract change for the per-camera case.

## What this does not promise

- No fish-free recording is staged, imported or registered by this design.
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
  - a replay changes nothing.
- The registry refuses a change of `subject_presence`, including through a second registration.
- After a registry sync, the discovery view still shows the fact, and the never-null column names every other row.
- Each tool in the table of section 6 refuses a fish-free recording through its real entry point, whether the recording reached it by a registry query, an explicit list or a store scan. The negatives tool refuses a recording without the fact.
- The existing subject-step tests pass unchanged.

## Rollout

Each step is a small pull request and needs Jeremy's go. Steps 2 and 4 change shared state and need his word for that specifically.

0. This document.
1. Intake writes the fact to the store root and the receipt, and refuses the contradiction of section 3. Fixture tests only; nothing registered.
2. The registry column, views and trigger (a migration, reviewed by the registry API agent), and registration. Live intake needs a re-pin before this runs.
3. The shared function of section 6 and its first caller, then the other tools one at a time. The tools not yet read are read first.
4. The first fish-free recording, staged on Jeremy's word and made with a v2 declaration that states each camera blank. It is the first real check of the whole route.
5. The training-data agent builds the first negatives store from it.

## Open questions

1. **One value or three.** The draft writes only `declared_absent` and leaves every other recording without the fact. The other choice writes a value on every recording (`declared_absent`, `declared_present`, `not_declared`), which reads more plainly in the registry and duplicates what the subject record already says. Which?
2. **A declared purpose.** Should a fish-free recording say what it is for (detector negatives, gate test), so that gates and tests can be told from training material without relying on what was staged? It needs a contract change with Orange.
3. **One empty dish in an arena group.** Needed, or is "the whole camera is blank" enough for negatives?
4. **The GUI.** Does Orange's GUI let a person state a blank per camera? If not, fish-free recordings can only be started from a run spec or an Orchard plan.
5. **Bound to Citrus or not.** The two fish-free gate recordings of 2026-12-06 are, as Orange reports them, stimulus experiments with a Citrus binding. Should fish-free recordings for negatives be made that way, so the stimulus is on the screen as in a real experiment, or as recording-only?

## Decision log

- 2026-12-24, Jeremy (training-data session, relayed): fish-free recordings need to be part of the system; asked that the intake-workflow agent look at it.
- 2026-12-24, Jeremy (intake-workflow session): yes to this document as a draft.
