# Intake of recordings made with other Orange versions

- **Status:** the design for rollout steps 0 to 3. Steps 0 and 1 are merged (this document, and PR #684, read-only). Step 2 is built (PR #696). Step 3 is built (section 11), step 4 is built (migration 088 and section 12) and the code half of step 5 is built in the change that carries this revision (section 13); all have run on fixtures only. Steps 6 and 7 are not approved and not built. Open questions 4 and 6 are open. No real recording has been imported and nothing has been registered.
- **Owner:** Jeremy Delahanty. Drafted by the intake-workflow agent.
- **Last reviewed:** 2026-12-25.
- **Builds on / amends:** [intake: one source of truth and one writer per fact](../2026-10-07-intake-single-writer/README.md) (its Goal sentence, see "Standing decisions this amends"), [workflow runner](../2026-10-07-workflow-runner/README.md), [recording identity](../2026-09-23-recording-identity/README.md), [frame clock, declared TAI](../2026-10-12-frame-clock-declared-tai/README.md).
- **Basis:** Palette `origin/main` @ `36004437a` (2026-12-24); Orange branch `rob_minimal` of `moments-behavior/orange` @ `34d00212` (2026-10-01); one real recording read without changing it (see "The sample"). File references are relative to `src/fisheye/` unless they name another repository.
- **Tracking:** problem-tree node `pal-4g5n`.

## Goal

People in the lab record with Orange versions other than the one Palette's intake was built for. Those versions write a video and a frame table and almost nothing else. Jeremy's request (2026-12-23): let such recordings run through the pipeline anyway, with the missing provenance shown as missing.

This design adds a second, named way into Palette for those recordings. It does not loosen any check on the existing way in.

Decisions already made by Jeremy (2026-12-23 and 2026-12-24):

1. These recordings share the recording store and the registry with sealed ones, marked by class.
2. The first scope is behavior only: detection, refinement, crops, keypoints, masks, kinematics. Stimulus analyses are out.
3. Facts the recording does not carry (session id, camera settings, Orange version, rig, dish, subject) are stored as missing for now. No person is asked to declare them in the first version.
4. `rob_minimal` is the primary other version in use, so it is the first and only producer profile.

## Terms

- **Sealed route:** today's intake. Orange and Citrus write a transfer with a completion marker, a snapshot, `recording_session.json`, per-camera contexts and a finalization file; `fisheye.intake` verifies and imports it.
- **External route:** the new way in described here.
- **Intake class:** a label on the recording saying which route admitted it.
- **Producer profile:** Palette's own description of what one Orange version writes and what each column means.

## What the other Orange writes

Read from `rob_minimal` @ `34d00212` (`moments-behavior/orange`):

| Item | What it is | Source |
|---|---|---|
| Folder | `<recording root>/exp/unsorted/<YYYY_MM_DD_HH_MM_SS>/`, named for the local start time | `src/orange.cpp:847-849`, `src/utils.cpp:299-312` |
| `Cam<serial>.mp4` | one HEVC or H.264 video per camera | `src/gpu_video_encoder.cpp:72-104` |
| `Cam<serial>_meta.csv` | one row per encoded frame: `frame_id,timestamp,timestamp_sys,ptp_offset` | `src/gpu_video_encoder.cpp:53-69, 197-198` |
| `Cam<serial>_keyframe.csv` | keyframe positions | `src/gpu_video_encoder.cpp:84-85` |
| Pixels | a mono camera frame is copied into four channels and handed to the encoder as a colour (ABGR) frame; the encoder makes the luma plane from it. The source sets no colour-range field. | `src/gpu_video_encoder.cpp:31, 189-196` |

Column meanings:

| Column | Meaning in `rob_minimal` | Source |
|---|---|---|
| `frame_id` | Orange's count of frames it received from the camera, from 0. It is not the camera's frame number. | `src/video_capture.cpp:281` |
| `timestamp` | the camera's own timestamp for the frame, in nanoseconds | `src/video_capture.cpp:280` |
| `timestamp_sys` | `clock_gettime(CLOCK_MONOTONIC_RAW)`: nanoseconds since the computer started. It is not a date. | `src/video_capture.cpp:245-247` |
| `ptp_offset` | the camera's `PtpOffset` parameter, read after each frame | `src/video_capture.cpp:237-238` |

How a lost frame shows up:

- A frame the camera dropped leaves no gap in `frame_id`. It shows as a doubled step in `timestamp`.
- A frame the encoder queue refused leaves a gap in `frame_id` (`src/gpu_video_encoder.cpp:269-312`).
- The dropped-frame count Orange keeps is printed to the terminal and not written to any file (`src/video_capture.cpp:104-112`).

Not written at all: a session or recording id, camera settings (gain, exposure, offsets), the Orange version or commit, rig, dish, subject, checksums, a completion marker.

## The sample

`/groups/johnson/johnsonlab/jeremy/forMarzia`, a Danionella recording by a colleague. Read on 2026-12-23; nothing was changed, imported or registered.

| Measured | Value |
|---|---|
| Files | `Cam2002743.mp4` (794 GB), `Cam2002743_meta.csv` (75 MB). The keyframe file and the dated folder name did not come with the copy. |
| Video header | HEVC Main, 6400 x 6400, `yuv420p`, color range `tv`, 30 frames a second, 1,588,695 frames, 14.7 hours |
| Frame table | 1,588,695 rows; `frame_id` 0 to 1,588,694 with every step 1 |
| Camera timestamp step | 33.3334 to 33.3346 ms, median 33.3338 ms: no dropped frame |
| First camera timestamp | reads as 2026-11-11 23:05:57 if the clock is UTC, 23:05:20 UTC if it is TAI. The recording does not say which. |
| `ptp_offset` | -1245 to -50 ns, median -505 ns |
| `timestamp_sys` | starts at 6,069 s, which is time since start-up, as the source says |
| Picture | one fish in one round dish that fills the frame |
| Luma values (measured 2026-12-24) | six frames, two each at 0 h, 7.2 h and 14.4 h, read with no range conversion: lowest 18, highest 227, no pixel below 16 or above 235; 1st / 50th / 99th percentile 25 / 143 / 206 to 212. Chroma is 128 everywhere. |

Palette's frame-clock parser reads this table as it is: `parse_acquisition_frame_clock_csv` accepts `frame_id` as the frame column (`shared/acquisition_frame_clock.py:722-773`) and returned 1,588,695 rows on the real file.

A separate scratch trial by the sam3-finetune agent on the same video (problem-tree `pal-ileg`) found that the dish shifts during the recording. That matters for dish geometry below.

## Why the sealed route refuses it

There is no list of accepted Orange versions. A folder like the sample fails at the first file the sealed route requires and the other Orange does not write:

- the transfer completion marker and its snapshot (`intake/discovery.py:66-98`);
- `recording_session.json`, schema `orange.recording_session` v1 (`shared/recording_transfer_snapshot.py:1323-1327`);
- per-camera recording contexts, the frame CSV in its sealed form, and the video's `finalization.json` v2 (same file, 672-745, 1229-1256, 1504-1570).

These refusals are correct for the sealed route and stay.

## A trap the existing clock path would fall into

When Palette publishes a frame clock it records the meaning of `timestamp_sys` itself, as a fixed statement: `clock_gettime(CLOCK_REALTIME)`, a wall-clock date, `producer_declared_by_orange_code` (`shared/acquisition_frame_clock.py:688-700`). That is true for the lab's Orange, which names `CLOCK_REALTIME` as its host clock. It is false for `rob_minimal`, where the same column name holds time since start-up.

So the same column name carries different clocks in different Orange versions, and the recording does not say which version made it. Feeding the sample through the existing clock path would store a false statement about it. This is the main reason the external route needs producer profiles and cannot be "the sealed route with checks switched off".

Since step 2 the existing path cannot fall into it for a known producer: the sealed route's loader refuses a frame table whose columns are exactly a producer profile's (section 5).

## Design

### 1. A second route in the same module

`fisheye.intake` stays the only module that writes intake facts. It gains one more entry point beside `import_delivery`, built in step 3 as `import_external(source_dir, producer_profile_id, store_root=, run_dir=)` and exposed as `scripts/py -m fisheye.intake import-external` (section 11).

- It is started by a person, for one folder. There is no marker to discover, so `discover` and the cron poller do not look for these.
- It uses the same claim (the intake lock, taken before any side effect), the same exit codes (0, 65, 75, 1), the same import receipt and the same registration step and gateway as the sealed route. The runner contract keeps its shape. Step 3 built the claim, the exit codes and the receipt; registration is step 4, and the registry's receipt verifier cannot verify an external recording until then (section 11). Step 4b built both (section 12).
- The two routes refuse each other's input:
  - the external route refuses a folder that holds a sealed marker, a snapshot or `recording_session.json` (that recording belongs on the sealed route);
  - the sealed route keeps refusing a folder without them.

### 2. Producer profiles

A producer profile is a small, versioned table inside Palette. The first one is `orange_rob_minimal_v1`:

- the files it expects per camera and their name pattern;
- the exact frame-table header;
- the meaning of each column, as in "What the other Orange writes";
- the Orange branch and commit the profile was read from.

The recording does not name its Orange version, so the profile is chosen by the person who starts the import and is recorded as chosen at intake, not as proven. Intake checks what it can: the file names and the header must match the profile exactly, and `timestamp_sys` must behave like the profile says (for `rob_minimal`: far too small to be a date). A folder that does not fit is refused, not guessed at.

**Pixels** (decided 2026-12-25). The profile also states what the producer's code does to a camera frame, and names the pixel contract a store made from it records. For `orange_rob_minimal_v1`, read from the source at the profile's commit:

| Statement | Value | Where |
|---|---|---|
| Buffer handed to the hardware encoder | `NV_ENC_BUFFER_FORMAT_ABGR` | `src/gpu_video_encoder.cpp:31` |
| Monochrome camera frame | copied to four channels | `:192` |
| Colour camera frame | debayered to RGBA | `:189` |
| What chooses the path | the camera config's `color`; the recording does not keep it | `:188`, `src/video_capture.cpp:31` |
| Luma and chroma | made by the encoder from that buffer | |
| Colour range | not set by the producer's code; the mapping from camera intensity to luma is **not established** | |
| What a store holds | the decoded luma as recorded, with no change of range | |
| Pixel contract name | `orange_rob_minimal_abgr_encoder_luma_uint8_v1` | defined in `shared/roi_pixel_contract.py` by its owner (palette-training-data) |

The name says neither "full" nor "limited". The sample's luma runs from 18 to 227 with nothing below 16 or above 235, which is consistent with limited range and proves nothing about the producer; public reports say the encoder's built-in conversion from a colour buffer gives limited range, and no official statement was found. Nothing made from an external recording carries the lab Orange's labels (`orange_mono_pynvvc_luma_uint8_v1`, `orange.camera.mono8.full_frame.v1`, range `0_255`). Whether values are rescaled before a model sees them is a separate, later choice.

The contract describes the monochrome path. Since the recording does not say which path ran, the import measures it: neutral chroma planes mean the monochrome path, and a recording with colour in its chroma is refused for this contract (step 3; what is measured is in section 11). The container's range tag is recorded per recording as measured.

A different Orange version gets its own profile, read from its own source. No profile means no intake.

### 3. Where each fact comes from

Every intake fact of an external recording is stored with one of three origins. A fourth, `declared_by_person`, is reserved for a later version and is not written by the first one.

| Fact | Origin in the first version | Note |
|---|---|---|
| Video checksum, size, codec, frame size, frame rate, frame count, color range | measured by Palette | the same measurements the sealed route makes |
| Camera serial | read from their file name (`Cam<serial>`) | |
| Frame table (frame id, camera timestamp, PTP offset) | read from their file, with its checksum | |
| Frame continuity | measured by Palette | see section 5 |
| Recording start time | read from their file: the first camera timestamp, in its own named field with its epoch marked not established | It is not written to the registry's `started_utc` (section 8). The dated folder name is recorded when it is present. |
| Acquisition session id | missing in the source; Palette mints one | see section 4 |
| Camera settings (gain, exposure, offsets) | missing | |
| Orange version and commit | missing; the chosen profile is recorded separately | |
| Rig, arena | missing | |
| Dish | missing | see section 6 |
| Subject (species, genotype, age, count) | missing | No MetaZebrobot call is made at import and no usage link is sent (decided 2026-12-25). |
| Experiment context | missing: `experiment_context_status=absent`, the status Palette already has | |
| Free or embedded | the route's default: free | Decided 2026-12-25: nobody is asked to declare it. Recorded as the route's default, not as a declaration. |

"Missing" is a stored value with a reason, never an empty field that a reader could mistake for a default. Nothing fills a missing fact in later by a side door: a later declaration goes through the intake module, adds a new record with its author and date, and does not rewrite the first one.

### 4. Identity

The recording does not carry a session id, and Palette's identity needs one: `recording_id` is a hash of the session id and the camera id (`shared/source_recording_identity.py:136-149`, profile `palette.source_recording_identity.v2`).

Decided 2026-12-24: Palette mints the session id from the recording's own bytes, one camera at a time, so importing the same recording twice gives the same identity and a different recording never collides.

- Session id = a hash over (camera serial, that camera's frame-table checksum), under a new named mapping profile. Each camera is minted on its own. Built in step 3: the profile is `palette.external_session_id.camera_serial_frame_table_sha256.v1` and the id reads `external_session_<sha256>` (section 11).
- Recording id = the existing mapping from (session id, camera id), unchanged.
- Cameras delivered in one folder are grouped by a separate delivery field, not by a shared session id.
- The identity claim names the minting profile, so a reader of the evidence can see that the session id was minted and from what. Before step 3 a claim carried only the verified source roles and the recording-id mapping profile. Since step 3 an external recording's claim carries one more block, `session_id_minting`; a sealed recording's claim is byte for byte what it was (section 11).
- A frame table already registered under a different recording id is refused (for example the same file renamed to another camera serial). Under the same recording id it is a replay and changes nothing. The replay is built in step 3. The refusal is a registry lookup and belongs to step 4: step 3 scans no store, so the same table under another serial still imports as another recording. Step 4b refuses its registration (section 12).

The frame table is a good anchor: it is small, and its nanosecond camera timestamps make two recordings' tables differ. The video's checksum is still measured and bound in the receipt.

Why per camera: `recording_id` is the only key the registry has. If the session id were a hash of the whole folder, importing some cameras now and the rest later would give the same video a second `recording_id`, and nothing would catch it. The cost is that two cameras recorded together do not share a session id, as they do on the sealed route; the delivery field carries that link instead.

The external recording therefore has identity v2 like any other. It is not a "legacy" store, and the existing refusal "legacy intake is forbidden" (`utils/import_recording_analysis.py:415, 473`) keeps its meaning.

### 5. Frame clock and continuity

- **Camera timestamps** are published as the camera clock with `producer_passthrough_epoch_not_established`, the status Palette already uses when it cannot show the epoch (`shared/acquisition_frame_clock.py:677-685`). The PTP offsets are kept as evidence. They show the camera was locked to some master; they do not show which time scale that master kept.
- **`timestamp_sys`** must not be published under the wall-clock statement. Decided 2026-12-24 for the first version: publish the system timestamps as not valid for this class, and keep the source file and its checksum so nothing is lost. This needs no change to the persisted clock grammar. Publishing them with a correct "time since start-up" meaning is a possible later step, and needs a versioned change to the clock record.
- **Continuity** is measured, not assumed:
  - the frame table must have exactly as many rows as the video has frames (the existing rule);
  - `frame_id` must be contiguous (the existing rule), which shows the encoder queue refused no frame;
  - the camera timestamp step must stay within a stated tolerance of the nominal frame period, which shows the camera dropped no frame.

  The first version refuses a recording that fails any of the three. Admitting recordings with gaps, with the gaps recorded, waits for a real example.

  The stated values for `orange_rob_minimal_v1` (they live in the profile and are printed in every report):

  | Rule | Value |
  |---|---|
  | Nominal frame period | 1 / the frame rate the video's container states. A video that states none does not fit. |
  | Each camera timestamp step | within 50% of the nominal period |
  | Median camera timestamp step | within 1% of the nominal period: the camera ran at the rate the video states |
  | `timestamp_sys` | present in every row, never negative, never decreasing, and below 10^18 ns (2001-09-09 as a date): a counter since start-up |
  | Every column | exactly the header's four values per row, none blank, each an integer |
  | Camera serial in a file name | letters, digits and hyphens |
  | Files | regular files in the folder itself; a symbolic link is reported and not followed |

  What these rules do at the edges, as measured in review of step 1 (pr-monitor, 2026-12-24). They are intended for the first version unless a real recording shows otherwise:

  - One frame dropped by the camera (one doubled step) refuses the whole recording. Admitting such recordings with the gap recorded waits for a real example, as above.
  - The 1% rule compares the camera's median step with the frame rate the container states. `rob_minimal` stamps the container with the configured rate, so a camera whose true rate differs from the configured one by more than 1% is refused even with perfectly even steps, and so is a container whose duration reflects gaps. 30000/1001 against 30 per second fits. The real sample fits: median step 1.0000154 times the nominal period.
  - `timestamp_sys` may repeat a value; it may not go down.
  - A trailing blank line or a trailing comma in the frame table is refused.
  - "Integer" is the producer's own form since step 2: decimal digits with an optional minus sign and no leading zero. Step 1 read it leniently (`+480`, digit-group underscores and padded values were accepted).
  - "Not followed" applies to the camera files. A folder that is itself a symbolic link, or sits below one, is entered; a hard link cannot be told apart from the file.
  - The inspection writes nothing in the inspected folder and nothing in any store. On an account where the GPU array library has never run, importing it creates its empty cache folder in the home directory, as other Palette commands do.

The clock meaning comes from the producer profile. The fixed statements in `_clock_semantics` stay as they are for the sealed route.

#### What step 2 built

The profile carries one statement per timestamp column, and `load_external_acquisition_frame_clock_source` (`shared/acquisition_frame_clock.py`) builds a clock source from them. The caller names the profile; there is no default and none is chosen from the data. The record is published by the unchanged `publish_acquisition_frame_clock`, under the unchanged grammar and validator, with `source.kind = external_producer_frame_table_csv` and the profile id, the Orange commit the profile was read from, the frame table's locator, size, checksum and header in its evidence.

What a published record states for `orange_rob_minimal_v1`, verbatim:

| Field | `camera_timestamp_ns` | `system_timestamp_ns` |
|---|---|---|
| `source_field` | `timestamp` | `timestamp_sys` |
| `source_api` | `Emergent::CEmergentFrame.timestamp` | `clock_gettime(CLOCK_MONOTONIC_RAW)` |
| `producer` | `camera_firmware_via_emergent_esdk` | `orange_acquisition_thread` |
| `capture_point` | (none) | `after_EVT_CameraGetFrame_returns_and_the_PtpOffset_read` |
| `clock_role` | `camera_embedded_frame_time` | `host_monotonic_counter` |
| `clock_domain` | `camera_hardware_clock` | `host_CLOCK_MONOTONIC_RAW` |
| `unit` | `nanosecond` | `nanosecond` |
| `time_reference_kind` | `device_defined_unknown_epoch` | `elapsed_time_since_host_start_up` |
| `origin` | `unspecified` | `host_start_up_instant_not_recorded` |
| `timescale` | `unspecified` | `none_not_a_calendar_time` |
| `semantic_status` | `producer_passthrough_epoch_not_established` | `producer_profile_declared_values_not_published` |
| values | published | every row not valid, holding the missing sentinel |

The system column's statement was read from `rob_minimal` `src/video_capture.cpp:234-247`; the camera column's from `:280`. No PTP or TAI inference is made for this class, whatever the numbers look like.

Three refusals keep the two routes apart:

- The external loader refuses a recording that carries the lab Orange's `recording_session.json` or `ptp_sync_summary.json`, a table whose header is not the profile's, a table that does not start at frame 0, and a table outside the recording.
- The sealed route's CSV loader refuses a table whose column names are exactly a producer profile's, whether a manifest declares it or it is the conventional sibling file. This is a deliberate tightening: before it, such a table published as a lab clock, with `timestamp_sys` stated as a wall clock and, when a PTP summary sat beside it, the camera surface inferred as TAI.
  - Only names are compared, as the parser reads them: stripped, in order, with their case. No value is read. A table of that producer with its columns reordered, renamed or added to still loads as a lab clock, exactly as before; that matters only for another Orange version, which gets its own profile.
  - The clock module holds the refused columns as its own constant, checked by a test against the profiles' headers, so the sealed route never loads the profiles module and a fault there cannot stop a lab import.
  - Frame-table headers were read on 2026-12-25 (header line only, nothing changed): all 1,026 tables in the lab's recording store, and 615 more in the folders beside it (staging 429, staging_hold 24, old_videos 3, scratch and smoke folders 153, and the two folders of other-Orange recordings 6). Seven distinct lab headers that carry the clock columns, none with a `ptp_offset` column; the only tables with the profile's four columns are the six made with the other Orange. The seven are pinned in a test and none is refused, and a test fails if a later profile's columns equal one of them.
  - If the lab's own Orange ever wrote exactly `frame_id,timestamp,timestamp_sys,ptp_offset`, its recordings would be refused until the code changed.
- The publisher refuses to replace a selected clock across the two routes, in either direction.

What the external loader does not check (measured in review of step 2, pr-monitor, 2026-12-25). It checks only what the clock record requires: one row per video frame, frame ids contiguous from 0, camera time that never goes down. It does not apply the rules in the table above, and nothing in it checks that the inspection ran. Called on its own it accepts tables the inspection refuses:

- a dropped camera frame (a doubled step), any other uneven step, a camera rate that differs from the video's, equal consecutive camera timestamps;
- a `timestamp_sys` that is blank, negative, decreasing or date-like; a `ptp_offset` that is blank or not a number; extra values in a row; a trailing blank line;
- a camera file that is a symbolic link staying inside the recording;
- a folder that holds a sealed delivery's marker files (`_citrus_transfer_complete.json`, `_citrus_transfer/`); it refuses only `recording_session.json` and `ptp_sync_summary.json`;
- a `camera_id` that is not the serial in the file name.

Nothing calls the loader yet, so no recording can reach a store this way. **Condition on step 3:** the import either calls the inspection in the same code path and publishes only when the same files (by checksum) fit the profile, or the profile's rules move into one checker that the loader calls itself. Step 3's tests must show each case above refused at the import's entry point. A frame table that cannot be read or decoded is refused by the loader with its own error; a video or folder error at import must also end as a refusal with an exit code, not a traceback.

Known and left as they are:

- Under record version 2 the camera surface also carries `semantic_authority: palette_inferred` and `tai_minus_utc_seconds: null`. The grammar allows only `orange_declared` and `palette_inferred`; nothing was inferred here, and a third value needs a versioned change to the record.
- The record's `frame_domain` text describes `recording_frame_id` in the lab Orange's words.
- A producer whose columns equal one of the lab Orange's own forms (the oldest is `frame_id,timestamp,timestamp_sys`) cannot be told apart by columns. No such profile exists.
- A recording with a profile's columns and the lab Orange's PTP summary is refused by both loaders and gets no clock.

Callers that still use only the sealed loader, and what each needs before an external recording can pass it:

- `utils/import_recording_analysis.py:674`, the sealed route's recording importer. Step 3's import calls the external loader and never this.
- `utils/import_sampled_training_pynvvc.py:708`, the training-store base publisher. Before step 2, a training import of a `rob_minimal` video with its `_meta.csv` beside it published a wrongly labelled clock. It now stops with the sealed route's refusal, which that tool does not catch. Its owner (palette-training-data) will make it call the external loader when the recording's manifest names the class and a profile. Step 3 fixed the field names: `intake_class` and `producer_profile_id`, at the top level of `recording_manifest.json` and of the analysis Zarr's root. A training store built that way before step 2 would refuse on replay.
- `registry/recording_identity_authority.py:907`, which rebuilds the clock source and compares its digest with the published clock. It will refuse an external recording until step 4 teaches it the class. Step 4b did: for an external import it rebuilds the clock with the external loader (section 12).

### 6. Dish geometry

The external recording has no dish geometry source. Palette's geometry loaders take theirs from the producer's folder, from the Citrus H5, or from a recovery receipt (`shared/recording_geometry.py`); none exists here. The first version stores dish geometry as missing.

Stages that need the dish cannot run on such a recording until it has a geometry source. That source is a separate piece of work and a separate decision, because it is a measurement, not a missing file:

- it would be a dish outline measured from the recording's own frames and accepted by a person through the existing geometry review;
- in the sample the dish shifts during the recording, so one outline for 14.7 hours would be wrong for part of it. The source has to either describe a dish that moves or refuse a recording where it does.

Until that exists, an external recording is intake-only: stored, registered, visible, and not analysed.

### 7. The intake class

One label, `intake_class`, with two values to start:

- `sealed_transfer_v2`: admitted by the sealed route;
- `external_unsealed_v1`: admitted by the external route.

Rules:

- It is written once, by the intake module, into the store's root, the import receipt and the registry row. Step 3 writes it to the root and the manifest; the receipt binds it through the digest of the root's `external_intake` record, because the receipt's own grammar is closed (section 11). The registry row is step 4; step 4b writes it (section 12).
- It cannot be changed. A recording admitted as external can never become sealed, whatever is declared about it later. The registry refuses the change; the receipt binds the value.
- Every product derived from the recording, every export and every catalogue row carries it.
- The registry marks and does not refuse: discovery returns external recordings with the class on every row and no default filter. Refusal belongs where a set is built for analysis or training (cohort release, analytics export, training-set and catalogue builders): a mixed set is refused by default, and a named option admits it and is recorded in the output's manifest (decided 2026-12-24, "for now").
- Existing recordings are not relabelled. A row with no class is exactly that: admitted before the label existed. Labelling history would be a backfill and needs its own approval.

### 8. The registry

Reviewed by the registry API agent against the live registry (schema 87) and `main` @ `36004437a`; the code points below were checked again for this document. Nothing in the registry was changed.

Nothing breaks structurally. `recordings` has no NOT NULL column, the overview and discovery views use LEFT JOINs, and a minted session id satisfies the identity tables. What can go wrong is meaning:

- **NULL already means something else.** For older recordings a NULL means "never recorded". "Missing, with a reason" cannot be told apart from that in the existing columns. Subject has a status column already (`subject_identity_status = 'missing'`); rig, arena, dish and camera settings do not. The reason needs a stored place, and the registry step must say where.
- **The registry has side doors today.** Corrected 2026-12-25 from the registry owner's review of step 4. The first version of this paragraph said that the `recordings` upsert (`upsert_recording`, `COALESCE(excluded.x, recordings.x)`) lets any later writer fill a NULL. That is true only for a recording that has no identity row. A recording bound to a verified import, which every external recording is, is never written by `upsert_recording`: `refuse_verified_source_recording_change` writes nothing and returns when every supplied value agrees with the row, and raises when a supplied value differs from the row, a stored NULL included. The writer of a bound row is the mirror, `_update_current_source_recording_metadata`: on every sync of the recording's own store it overwrites the row's descriptive fields (20 before step 4b) with what the registry's extractor reads from that store, NULL included. The row itself is created by `project_regular_source_recording_identity`, in the same savepoint as its identity pointer. So for an external recording the side door is not a later writer; it is the extractor, which reads the store's root attributes, its session context and its manifest. Step 4b closes it there (section 12). `recording_overview` falls back to other tables for rig, arena, camera, protocol, canvas and dish when the `recordings` column is NULL, and subject fields can come from provenance attributes. If any stage wrote a default rig or species into an external store, the views would show it as known. This contradicts section 3 and has to be closed for this class, with a test at view level: after a registry sync, `recording_discovery` still shows NULL for those fields on an external recording.
- **Start time.** `recording_discovery` derives `recording_date` and `started_utc_iso` from `recordings.started_utc` (`registry/recording_discovery.py:222-232`), and clients sort and filter on them. A camera timestamp with an unestablished epoch written there would be shown as a UTC date. `started_utc` stays NULL for this class; the first camera timestamp goes in a separately named field with its epoch status. The registry's context extractor fills `started_utc` from the store root attribute `session_start_iso8601_utc` or `started_utc` (`registry/db.py:774`), so an external store must carry neither attribute, or a sync would write the camera time there.
- **`data_origin` is a different axis.** It exists on `recordings` with the producer-declared values `acquired` and `synthetic` (`shared/recording_transfer_snapshot.py:723`). The producer declared nothing here, so it stays NULL for an external recording. It is not reused for the class.

Where the class goes:

- a nullable `intake_class` column on `recordings`, carried through `recording_overview`, `recording_discovery`, the run-inventory views, the browser metadata and the schema reference;
- beside it, a never-null view column that names NULL (for example `unlabelled_before_class`). All existing rows would be NULL, so a filter such as `intake_class <> 'external_unsealed_v1'` would otherwise return none of them. Stored history is not changed;
- immutability in the database: the existing trigger `recordings_reject_bound_identity_context_update` already refuses changes to the path and camera of a recording with an identity row. A sibling trigger refuses a change of `intake_class` once it is set, and refuses to give a class to a row that already has an identity row. So the class has to be written by the statement that creates the row, and a second registration with another class must abort, with its own test (both built in step 4b, section 12).

Two more points for the rollout:

- the run inventory has no automatic refresh, so an external recording's runs appear in the run views only after a refresh;
- the migration is additive: at least one column, the overview and discovery view rebuilds and one trigger. It is more if any of these are stored in the registry and not only in the store root and the receipt: the reason for a missing fact, the camera start time with its epoch status, the delivery field, and the frame-table checksum (needed there if the refusal above is a registry lookup and not a scan of stores). The run-inventory views are further rebuilds if they carry the class. Deciding registry or store for each belongs in rollout step 4. The migration's number has to be agreed with the registry API agent before one is picked, and live intake needs a re-pin before a new registration path can run. Both need Jeremy's word.

### 9. Storage

Decided by Jeremy (2026-12-24): the video is moved into the recording store, not copied.

- This is what the sealed route already does: it hard-links the delivered file into the store and then retires the delivery (`utils/organize_transfer_recordings.py:942-960`), copying only when a link is not possible. On one filesystem that costs no extra space and no second 794 GB.
- The source is retired only after the import receipt is published and verified, so a failed import leaves the source where it was.
- A linked file keeps its owner. Intake must check that the file in the store cannot be changed afterwards by whoever recorded it, and refuse or copy when it can. Step 3 refuses: a source file owned by another account stops the import before anything is written, and every file in the store is read-only and owned by the importing account.
- Checksumming a file of this size takes a while and should be measured on the first import, not estimated.

**Not in this design: referencing a video where it lies.** Jeremy wants intake and the registry to be able, later, to point at raw video on a rig or another store without bringing it into the recording store. That is possible but is its own design. Today the video is found by a path relative to the recording folder, the registry recognises a recording by its path under the store (`registry/db.py:635-640`), and more than a dozen tools resolve the video path on their own. Referencing in place needs one shared way to locate a video, a stored reference (where, how large, which checksum, when last verified), a check before each use, and a stated behavior when the file has gone, changed or cannot be reached from a cluster node. Nothing in this design should make that harder: the facts and the class are bound to the video's checksum, not to where it sits.

### 10. What a training store needs from an external recording

Read by palette-training-data's explorer (code only, nothing run; problem-tree `pal-0vct`) and spot-checked by intake-workflow at main `1ab00cfa3`. The training-store chain is owned by palette-training-data; this section records what an external recording's store must offer it, and what the chain cannot take today.

What the task sealer requires (`utils/seal_training_store_tasks.py`), all from the recording's analysis Zarr, which is its only input:

- Root attributes `recording_path` and `camera_id`, and the Zarr inside `<recording>/zarr/` (`:336-341`). The recording folder's name is the recording name. No timestamp-and-camera name form is required.
- A video layout it knows: a one-member clipped collection, or a single video with a recording-relative locator that stays inside the recording folder (`:342-359`).
- For a single video: the declared acquisition frame domain and an exact frame-count proof from a complete detection run (`:212-328`, `:366-373`).
- **An acquisition crop stream.** Every seal validates the crop-stream ledger (`:360`) and needs the crop video, its metadata and its summary file, with the crop frame count equal to the full video's (`:361-387`); a task with an empty value is refused (`flow/chain.py:594-597`). The other Orange records no crop video, so no external recording can be sealed into a training store today. Changing that is a change to the training chain, not to intake.
- Not required: `recording_manifest.json`, a registry row.

Identity:

- The chain writes no recording id itself. The store's root `recording_id` and `session_uuid` come only from `recording_manifest.json` (`utils/import_sampled_training_pynvvc.py:284-324`).
- Detector instance keys are minted from the root `recording_id` and checked again at every validation (`shared/zarr/sampled_training_detection_publication.py:680-747, 818`). The id must be on the store's root before the detect step, and an id that changes later invalidates the detector run.
- With no session id the registry files the store under `path-<hash of its path>` (`registry/db.py:586-591`).
- So the id minted at external intake (section 4) must be the id a training store sees from its first write. Step 3 has to say how it gets there; a `recording_manifest.json` written by the import is the only route the chain reads today. Step 3 writes that manifest with the minted ids (section 11).

Frame clock: the base publisher takes the video's sibling `<stem>_meta.csv` as the frame clock when a camera id is given, with the meanings Palette's own Orange uses. `Cam2002743_meta.csv` has that name. This is the trap of the section above reached by a second path; step 2 has to cover it as well.

Pixels:

- No frame-size limit was found in the publisher, image storage, detection publication or the box editor. At 6400 pixels a full frame is stored uncompressed at 41 MB, the decoder runs from frame 0 (frames spread over the recording mean decoding most of the 794 GB file), and the box editor shows only the 640-pixel image, so the fish is drawn at one tenth scale.
- The publisher labels every store `source_pixel_contract = orange.camera.mono8.full_frame.v1`, range `0_255`, and records the container's range tag without converting (`utils/import_sampled_training_pynvvc.py:435-447`). That label states the lab Orange's contract: camera values written to the luma plane unchanged, full range.
- The other Orange does not do that. It hands the encoder a colour frame, and the sample's luma stays inside 16 to 235 in every frame measured, with a `tv` range tag. That is what a compressed-range conversion produces. It is not proven from this recording alone: a scene with no very dark or very bright pixel would look the same. A frame known to be saturated, or a test recording of a covered and an over-exposed lens with that Orange, would settle it.
- If the range is compressed, the stored values are not camera values (camera 0 is stored near 16, camera 255 near 235), and a store labelled with the lab contract would be wrong. See open question 7.

### 11. What step 3 built

The import of one folder, in `intake/external_import.py`:

```
scripts/py -m fisheye.intake import-external SOURCE_DIR \
    --producer-profile ID --store-root PATH --run-dir PATH [--status-path PATH] [--json]
```

- Exit codes: 0 done, 65 refused, 75 held by another attempt, 1 failed. One JSON document is printed. A traceback is printed only with exit code 1.
- Every camera in the folder becomes one recording. No source name is retired until every camera of the folder has a verified receipt.
- Nothing is registered. No registry file is opened and no MetaZebrobot call is made.
- It has run on fixtures in temporary folders only. It has not been run on the sample.

**Store root.** The caller names it; there is no default. It must exist (the import does not create it), contain no symbolic link, and sit below a folder named `recordings`, which the identity owner requires of every source recording. Step 3 refused the lab's recording store (`external_import_into_the_lab_store_not_approved`). The first-import change (section 13) removes that refusal for the store itself and keeps one for a folder inside it.

**Order.** Everything before the claim only reads.

1. Inspect the folder against the profile (`inspect_external`). Refuse a folder that does not fit, with the inspection's problem codes in the refusal.
2. Check that the checkout is clean, mint each camera's identity, check the store root and the run directory.
3. Take one intake lock per recording. A second attempt on the same folder exits 75 having created nothing.
4. Under the locks, for each camera that has no receipt yet: inspect the folder again, measure the chroma planes, checksum every file, and require that no file changed in between.
5. Link the files into the store, write the manifest, the analysis Zarr, the frame clock and the receipt, then verify the store against the receipt and the record, file by file.
6. Retire the source names.

**How the profile's rules are enforced in the import** (the condition of section 5). The import calls the inspection itself, twice: before the claim and under it. It goes on only when:

- the second inspection fits the profile;
- the frame table's checksum is the one the identity was minted from, in both inspections, in the checksum taken for the store, and in the published clock's evidence;
- the video's identity on disk (device, inode, size, both change times) is the same before the second inspection and after its checksum is taken. The video is bound this way and not by a checksum in the inspection, which reads only the container.

Each case listed in section 5 has a test at the import's entry point. Three notes:

- A camera id that is not the serial in the file name cannot be given: the import takes no camera id. A table named for another serial leaves the video without a table and is refused.
- `ptp_sync_summary.json` in the folder is refused by the import as belonging on the sealed route. The inspection alone does not report it.
- An unreadable or undecodable table, video or folder is a refusal with exit code 65.

**Identity.** `shared/source_recording_identity.py`:

| Name | Value |
|---|---|
| Minting profile | `palette.external_session_id.camera_serial_frame_table_sha256.v1` |
| Session id | `external_session_<sha256>` over the canonical JSON of `{schema_id: <minting profile>, camera_serial, frame_table_sha256}` |
| Recording id | the existing mapping from (session id, camera id), unchanged |
| Camera id | the serial in the file name |
| Claim block | `session_id_minting` = `{profile, camera_serial, frame_table_sha256}` |

The block sits at the top level of the identity claim, beside `identity`, and only in an external recording's claim. The claim's schema id and its source roles are unchanged. A claim without the block has the bytes and the digest it had before; a test pins both for a sealed fixture. The registry's step-4 lookup reads `$.session_id_minting.frame_table_sha256`. The block is also on the manifest and on the Zarr root, where the claim is collected from.

Importing the same recording again mints the same ids, changes nothing in the store and reports `already_imported`. That covers a second copy of the folder, and the folder itself when an earlier attempt stopped before retiring it; in that case the attempt finishes the retirement.

**Store layout.**

```
<store root>/<session id>_Cam<serial>/
    recording_manifest.json
    cams/Cam<serial>.mp4
    cams/Cam<serial>_meta.csv
    cams/Cam<serial>_keyframe.csv        (when the folder has one)
    zarr/<session id>_Cam<serial>_analysis.zarr
```

**`recording_manifest.json`**, the operator form. `validate_recording_manifest_context` accepts it unchanged. It has no `preflight` block and no start date.

| Key | Value |
|---|---|
| `source_recording_identity_profile`, `recording_id`, `session_uuid`, `camera_id`, `recording_id_mapping_profile` | identity v2 |
| `session_id_minting` | the block above |
| `recording_name` | the folder name |
| `recording_type`, `recording_subtype`, `behavior_mode` | `behavior`, `free`, `free` |
| `recording_context_origin` | `external_route_default_not_declared` |
| `artifact_schema_id` | `video_only_v1` |
| `intake_class` | `external_unsealed_v1` |
| `producer_profile_id` | `orange_rob_minimal_v1` |
| `external_delivery` | `{schema_id, delivery_id, camera_ids, source_folder_name, dated_folder_name}`; the delivery id is `external_delivery_<sha256>` over the folder's cameras and their frame-table checksums |
| `video_streams.streams.full` | `{output_kind: "full", video, frame_clock_metadata}`, paths relative to the recording folder (`output_kind` added by the first-import change, section 13) |

**Analysis Zarr root.** Written by the existing owner (`ensure_analysis_archive`, `apply_video_metadata`): the identity fields, `recording_path`, `camera_id`, `source_video_metadata` (v2) and the acquisition frame record, whose frame domain is `external_video_sequential_frame_index_v1` from frame 0. Written by the import, once: `intake_class`, `producer_profile_id` and the record `external_intake`. There is no acquisition crop stream group and neither `session_start_iso8601_utc` nor `started_utc`.

**The `external_intake` record** (schema `palette.external_intake_record.v1`) holds what the import took in:

| Key | Holds |
|---|---|
| `intake_class`, `producer_profile_id`, `producer_profile`, `producer_profile_selection` | the class; the whole profile as used; that a person chose it |
| `identity`, `delivery` | as in the manifest |
| `files` | per file: name in the source, path in the store, size, sha256, and `materialization` (`hard_link` or `copy_across_filesystems`) |
| `facts` | the table of section 3, each fact with its origin; a missing fact has `origin: missing` and a `reason` |
| `recording_context` | the route's default and its origin |
| `pixels` | the pixel contract name, the container's range tag, the chroma measurement |
| `dish_geometry` | missing, with a reason |
| `frame_clock`, `acquisition_frame` | the published clock's digest, source kind, table checksum and row count; the frame record's digest |
| `not_done_by_this_import` | registration, the frame-count proof, dish geometry, any behavior run, any MetaZebrobot call |

**Receipt.** The existing `palette.recording_import_receipt.v2`, published by the existing publisher, with a second producer id, `fisheye.intake.external_import.import_external`. The grammar is closed, so the class, the video's sha256, link or copy, the chroma measurement and the clock are bound in one place: `producer.config_sha256` is the digest of the `external_intake` record. The receipt also binds the identity claim (with the minting block), the acquisition frame record and the producer's commit, as on the sealed route. `verify_external_import` checks the store against all of it: a changed record, a changed class and a changed or writable file each fail it (tested), and it compares the published clock with the record and rebuilds it from the stored frame table.

**Storage.**

- A file is hard-linked into the store. It is copied only when the store is on another filesystem, and the record says which happened, per file.
- Every file in the store is made read-only, and must be owned by the importing account. A source file owned by another account is refused before the claim.
- The source names are retired only after every camera's receipt is published and the store verified against it. A name is removed only when it is the store's own file (the same inode) or, after a copy across filesystems, a file with the checksum the store's copy has. A second copy of a recording that is already imported is left where it lies.
- A failed import leaves the source names, bytes and permissions as they were. What reached the store stays there, and the next attempt goes on from it.
- The video's sha256 is taken by the import, from every byte, once. As on the sealed route (the digest memo), later checks in the same import accept that checksum while the file's identity on disk (device, inode, size, both change times) has not moved, and read the file again when it has. A link or a permission change the import made itself does not count as a move. `verify_external_import` run on its own reads every byte.

**Chroma.** `measure_chroma_planes` decodes three frames (at 0, 0.5 and 0.95 of the container's duration; decoding starts at the keyframe before each) in the video's own pixel format and reads both chroma planes. Every sample must equal 128; the tolerance is 0. Anything else is refused (`external_video_chroma_not_neutral`). Only 8-bit planar 4:2:0 is read (`yuv420p`, `yuvj420p`); another format is refused. The function can be replaced by the caller, which is how the tests run without a decoder. The record states that frames not sampled were not measured.

**Changed shared interfaces**, and what stays identical:

| Module | Change | Identical |
|---|---|---|
| `shared/source_recording_identity.py` | the optional `session_id_minting` block, `minted_session_id` | every identity and claim without the block, in bytes and digest |
| `shared/recording_import_receipt.py` | a second accepted producer id | every existing receipt; the schema id and the fields |
| `shared/import_video_metadata.py`, `utils/import_recording_analysis.py` (`apply_video_metadata`) | optional `container_metadata`: the importer hands over the container reading its inspection judged | behavior without the argument |
| `shared/intake_class.py` | new: the two class values and the two attribute names | |
| `pyproject.toml` | one import contract, `external-intake-import-owner` | the two existing contracts |

**Left for later steps**, each as one added call or one removed refusal:

- Registration, the registry's receipt verifier for this class and the registry lookup of a frame table (step 4). `registry/recording_identity_authority.py:775` (`load_verified_recording_import_receipt`) rebuilds the clock with the sealed loader (`:907`) and refuses an external recording. The import verifies with `verify_external_import`, which reuses that module's receipt check and rebuilds the clock with the external loader.
- The `acquisition_frame_count_proof` record: one call after the clock is published, marked in the code.
- The refusal of the lab's store root (step 5).
- Dish geometry and behavior runs (steps 6 and 7).

**Not proven by step 3:**

- Nothing was run on a real video of this producer. The chroma measurement ran only on small synthetic videos (64 by 64, `mpeg4`); the happy-path tests use a placeholder video with an injected container reading.
- How long the checksum of a 794 GB video takes was not measured (section 9). A linked video is read in full once. A video copied across filesystems is read several times: for its checksum, for the copy, and for the checks of the copy.
- A crash between removing the video's source name and the table's leaves a source folder that no longer fits the profile. The store is complete at that point; the leftover names have to be removed by hand. There is no retirement journal.
- A second copy of an already imported folder is recognised by its frame table's checksum. Its video is compared with the store's by size only, not by checksum, and its names are left in place. The result says so.
- The locks are per recording. A second attempt on a folder that shares only some cameras with a running one can create a lock file for another camera before it is held.

### 12. What step 4b built

Step 4b is the code that registers a recording `import-external` wrote. It adds no migration: the column, the triggers and the views are migration 088 (step 4a). It was run on fixtures under temporary folders only. Nothing was registered in the lab's registry, and `import-external` still refuses the lab's store (step 5).

**A finding first.** Before step 4b, the registry would already have registered an external store, with no class and without checking its files or its clock: `Registry.synchronize_recording_import` ran the check of the store's files and clock only for a clipped recording, and the one place that always ran it, `load_verified_recording_import_receipt`, is not on the registration path. This was seen with a probe at commit `c4ef2b03d`. No external store existed outside test folders, so nothing was registered that way.

**Which route an import belongs to.** `import_intake_class` (`registry/recording_identity_authority.py`) reads two things: whether the identity claim carries the `session_id_minting` block, and whether the import receipt was issued under the external importer's producer id. Both: the import is `external_unsealed_v1`. Neither: it is a sealed import. One without the other is refused as neither. A root attribute is never read for this decision.

**The class is written by the INSERT.** `project_regular_source_recording_identity` writes `intake_class` in the INSERT that creates the `recordings` row: `external_unsealed_v1` for an external import, NULL for a sealed one. A sealed import is deliberately not labelled `sealed_transfer_v2`: the existing sealed rows have no label and nothing relabels them (section 7), so a sealed recording registered today looks the same as one registered before. The class is written nowhere else. If a row already exists under the recording id without a class, an external registration is refused and writes nothing: such a row was created by another store that named the recording before its import was registered (a training Zarr beside the analysis Zarr, scanned first), and what that store stated about protocol, rig and subject is on the row and on the rows that hang from it. An earlier form of this step gave that row the class by an UPDATE, and the review found that the recording then read as external with a planted subject. The existing row is removed by the registry's owner before the recording can be registered; that is a change to registry history and needs Jeremy's word. If the row exists with another class, the registration is refused with a message that names both classes, before the trigger would abort it.

**One frame table, one recording.** Before the identity revision is inserted, a lookup finds any other recording id whose claim carries the same frame-table checksum and refuses with a message that names that recording id, its camera serial and the new one. The trigger of migration 088 stays behind it.

**Every sync compares the class.** `intake_class` is in the mirror's field list and in what the extractor returns. Three values are compared before a sync writes anything about the recording: `_refuse_class_other_than_the_verified_import` compares the row's class with the class of the verified import (claim and receipt), and `_update_current_source_recording_metadata` compares the row's class with the root attribute of the store. If they differ, the sync stops with a message that names the values. An external store whose root lost or changed the attribute is stopped even earlier, by verification (next paragraph).

**What is verified for an external import.** The sealed route checks that the manifest's full-frame video is the acquisition record's, then finds the frame table beside the video and reads it with the lab Orange's column meanings. For an external import `_verify_current_import_surfaces` checks in their place:

1. the `external_intake` record on the root is the one the receipt binds (`canonical_json_sha256(record)` equals the receipt's `producer.config_sha256`, and the receipt's producer id is the external one), it states the external class, and it agrees with the root, the manifest, the identity claim and the claim's minting block; the consolidated metadata carries the same record;
2. the manifest's full stream names the video and the frame table the record lists;
3. every file the record lists is a read-only regular file of the recorded size, with the recorded modification time, or with the recorded sha256 when the caller asks for a full read;
4. the frame table's recorded checksum is the one the session id was minted from;
5. the clock source is rebuilt from that frame table by the external loader, under the producer profile the record names, and gives the digest of the published clock, and the published clock is the one the record names.

Check 1 runs on every verification of an external import. Checks 2 to 5 run at registration, at the replay boundary (`load_verified_recording_import_receipt`) and in the importer's own read-back. The registry never reads the video again: only the importer's read-back, straight after writing, asks for the sha256. `verify_external_import` in the importer now calls this verifier instead of carrying a second copy of the checks.

A consumer outside the registry and the intake package (the training base step, for example) calls the public `verify_external_recording_import(zarr_path, hash_files=False)` in `registry/recording_identity_authority.py`: one receipt of the external producer, a claim with the minting block, then checks 1 to 5. It returns the identity claim, the receipt, the recording directory and the record, and raises when any check fails. The importer's `verify_external_import` is this call with its own error type and result document. The external producer id is `EXTERNAL_RECORDING_IMPORT_PRODUCER_ID` in `fisheye/shared/recording_import_receipt.py`.

The names a reader of the record needs are in `fisheye/shared/external_intake_record.py` (a names-only module): `EXTERNAL_INTAKE_RECORD_ATTR`, `EXTERNAL_INTAKE_RECORD_SCHEMA`, `EXTERNAL_DELIVERY_ATTR`, `EXTERNAL_CHROMA_METHOD`, `EXTERNAL_CHROMA_NEUTRAL_VALUE`, `EXTERNAL_CHROMA_NEUTRAL_TOLERANCE`. The importer keeps its own names as aliases of these; no stored value changed. The class names have one owner, `fisheye/shared/intake_class.py`; the registry module takes them from there, and the trigger text of migration 088 is kept as a literal so it cannot change.

**Unknown facts stay NULL.** `registry/db.py` is at its line budget (`scripts/check_file_size_ratchet.py`), so the logic of this paragraph lives in the identity authority's mixin (`declared_intake_class_context`, `_external_projection`, `without_intake_class`) and `registry/db.py` calls it; the file has the same number of lines as before. For a root that declares the external class, `_extract_recording_context` returns a value only for the fields the store itself states: the identity, the path, the camera serial, the route's default recording type, the experiment-context status and the class. Start time, rig, arena, canvas, protocol, dish, context source, intent and data origin are returned as NULL, whatever a root attribute, the session context or the manifest says. For such a store, and for any other store that names a recording whose row has the external class, the registry also projects no protocol, no session context, no camera settings, no dish, no subject and no fish resolution. Tests plant values in the root, in the session context, in the manifest, in a provenance row and in a derived store, and read NULL in `recordings`, `recording_overview` and `recording_discovery`.

**Registration.** `register_external` (`fisheye/intake/registration.py`, beside `register_delivery`) and the command `register-external ZARR_PATH...` register the recordings in one publication through the same gateway call as the sealed route (`shadow_synchronize_recording_imports`), on the registry writer host only, under a register claim per recording. It is a separate command, as `register-delivery` is separate from `import-delivery`. `import-external` is unchanged: it registers nothing and its result says `"registered": false`, which describes that command's run, not the state of the registry. The result of `register-external` says `"registered": true` and lists, per recording, the class the registry holds. Registering again publishes nothing. It refuses a sealed import, a store that does not verify, and the canonical registry for a recording outside the lab's store.

**Changed in existing code and tests:**

| Where | What changed | What stays as it was |
| --- | --- | --- |
| `registry/recording_identity_authority.py` | the route decision, the class in the INSERT, the two lookups, the mirror's comparison, the external branch of the verifier | every sealed import: the rows, the receipt check and the replay check are pinned by `tests/unit/fisheye/test_registry_sealed_route_registration_preservation.py`, captured before the change |
| `registry/db.py` | the extractor and the projection call the identity mixin for the external class; the acquisition is now read before the protocol and the subject snapshot (all three only read the store) | what the extractor returns for a root without the attribute (pinned by the same test); the file's line count |
| `registry/recording_intake_class.py` | takes the class names from the shared owner; the allow-list of fields; a read-only reader of the stored class | the trigger and view text of migration 088 (its sha256 is pinned by a step 4a test) |
| `intake/external_import.py` | `verify_external_import` calls the registry's verifier; names come from the shared module | its messages, its result and its exit codes |
| `tests/unit/fisheye/test_intake_external_import.py` | one test: the registry's verifier is now a named reader of the external clock loader and the producer id | every other step 3 test |

**Limits:**

- Run on fixtures only. No real external recording was registered, and nothing was applied to the lab's registry.
- `recording_overview` shows camera settings (exposure, gain, frame rate, pixel format, binning, ADC, camera model and serial) and the encoder columns from the provenance row of the recording's acquisition dataset for every class; the view of migration 088 does not guard them for an external recording. Step 4b closes the write side: no sync writes them for an external recording or for a derived store of one. A value written straight into the `provenance` table with SQL would be shown until the next sync of that store. Closing that in the view needs a migration.
- The fields the extractor still returns for an external root (recording name, recording type, experiment-context status) are read from root attributes. The receipt binds the `external_intake` record, not those attributes; the verifier checks only that the three recording-type attributes equal the manifest.
- `scan_paths` in `registry/db.py` has no handling of a store that raises; the two maintained scan loops (`registry/reconcile_sweep.py` and `utils/registry_rescan.py`) record the error for that store and go on, and that is what the test covers.
- The run-inventory views and `recording_processing` do not carry the class (section 8); nothing here changes them.
- A store without a class that names an external recording's id and is scanned before the registration still creates a row under that id, as for any lab recording, with label `not_recorded` and whatever the store states. The registration is then refused (above); the row stays until it is removed.
- A sealed store whose root states any `intake_class`, even `sealed_transfer_v2`, is refused at registration and at a sync, because the sealed route writes no class to the row. None of the 696 store roots in the lab's recording store carried the attribute on 2027-01-01. If the sealed importer ever writes the label to the root, its registration must write the row's class in the same change.
- Verification without re-hashing holds each file to its recorded size, modification time and read-only mode. A file whose bytes were changed and whose size, time and mode were put back passes it; only `hash_files=True` finds that.
- The check that the canonical registry takes recordings of the lab's store only compares resolved paths, so a name that reaches a recording kept elsewhere through a symbolic link inside the lab's store is refused.
- Second layers not pinned by a test of their own: for an external store the protocol, the session context and the fish resolutions are each held NULL twice (where they are read, and where the recording's fields are returned), and the manifest's stream is compared with the record after the stream inventory has already read it. Removing one layer of each pair leaves the tests green. The frame-table checksum against the minting block, the published clock against the record's named clock, the record's identity against the claim, the consolidated copy of the record and the refusal of a clipped external layout sit behind the receipt's binding of the record, or need a store the importer cannot write; no test reaches them on their own.
- The frame-count proof record and the lab-store refusal in `import-external` are not part of this step (section 13 is). Labelling of existing rows and any backfill are not part of any step here.

### 13. What the first-import change built

This is the code half of rollout step 5. It does two things and runs nothing: the sample was not imported by it, and it was run on fixtures under temporary folders only.

**The frame-count proof.** No detector has decoded an external recording's video, so something else must stand behind its frame count before frames are chosen by index. `import-external` now declares it, once per camera, before the `external_intake` record and the receipt are written:

- The record is `acquisition_frame_count_proof` on `analysis/acquisition_camera_frames/<camera>`, built and read by `fisheye.shared.acquisition_frame_count_proof` (owned by the training chain). Its method is `container_frame_count_equals_contiguous_frame_table_rows_v1`: the container's frame count (ffprobe's stream `nb_frames`, the reading the inspection judged), the data rows of the frame table and the frame domain record's count are one number, and the table's ids are 0 to n-1. It states `decoded_count: false`. It is not a decoded count.
- The importer is the only writer of that record in `src`; a test names the one file.
- After stamping it, the import reads it back through the same reader every consumer uses, against the published clock's row count and frame-table checksum. An import never leaves a proof its own readers would refuse.
- The `external_intake` record gains one top-level entry, `frame_count_proof = {proof, record_sha256, attr, node}`. The receipt binds the record, so it binds the proof's digest. The schema id stays `palette.external_intake_record.v1`: no published record exists without the entry outside test folders.
- The registry's verifier (and so `register-external` and `verify_external_recording_import`) now requires it: the entry must be present, the proof on the node must verify, and it must be the one the record names, for the video checksum the record lists. A store without it gets no registry row.
- A video whose container has no frame count (fragmented MP4, Matroska) cannot be declared this way and is refused (`external_frame_count_not_provable`); in practice the inspection refuses it first.

**The lab's store.** `import-external` now accepts the lab's recording store as the named store root. A folder inside the lab's store is refused (`external_store_root_inside_the_lab_store`). Every other rule of the store root stands: it is named by the caller, exists, holds no symbolic link, sits below `recordings`, and is not the retired store. `register-external` already required the lab's store for the canonical registry.

**Three tightenings before the lab's store is opened** (from the recheck of step 3; until this change an import could exist only in a scratch store):

- A replay that is about to retire a source name reads every file in full first. A source name that is still the store's own file means an earlier attempt published its receipt and did not finish, so its last check may never have passed. Before, such a replay verified by size and modification time, and a video changed just before the receipt, with its time put back, would have been accepted and its folder emptied. A replay that retires nothing (another copy of an imported folder) still does not read the video again.
- At the read-back before the receipt, a linked store file must have exactly two names (the store's and the source's) and a copied one exactly one. A hard link made before that read-back is refused (`external_source_has_another_hard_link`) and no receipt is written. The read-back cannot see a link made after it. So the count is taken again once the source names are retired, when every store file must have one name: a second one is reported with the same code, and `register-external` refuses a recording with such a file (`external_store_file_has_another_name`). This last refusal is the one case where `import-external` exits 65 for a recording that IS imported: its receipt is written and its source names are retired. Its message and its details (`recording_imported: true`, the recording id) say so. What to do is remove the other name and then run `register-external`; running `import-external` again finds an empty folder and refuses it as not fitting the profile. The review of this change found that the first form of this sentence ("at any time before the receipt") claimed more than the code did.
- Tests pin the remaining guards the recheck found unpinned: the built-in lab root when the environment names another, the read-back's mode check and checksum check separately, the link count and the inode of a store file left by an interrupted attempt, and the frame table and keyframe file in the hard-link check.

**The video's path in the registry.** The manifest's one stream now states `output_kind: "full"`. Step 3 wrote the stream without it. Registration then wrote the stream row (path, existence, frame-table row count) with `output_kind` NULL, and `recording_discovery` and `recording_overview` select a recording's video `WHERE output_kind = 'full'`: a registered external recording read as having no video (found by the registry owner on a copy of the lab's registry). With the word declared, `recording_discovery` shows `full_video_path`, `full_video_exists`, `full_video_bytes` and `full_stream_rows = 1`; `recording_overview` counts one encoder row with no summary read, because this producer writes no recorder summary. It means what it means for a lab recording: the camera's whole-frame stream, not a moving crop. It was changed here because no external store exists yet outside test folders; afterwards it would change stored manifests. A consequence to hold in mind: a query that finds a recording's full video through the registry now finds this one, so the class filter (section 8) is what keeps an external recording out of a list nobody asked it to be in. The whole-video detection planner still refuses it, before and after this change: it takes a full stream only with the authoritative full-frame role or as a clip collection, and this stream states no role (`cluster/whole_video_detection.py`). Whether an external stream ever carries that role is a statement about what intake verified; it belongs to the step that first runs detection on such a recording. The stream's `camera_id`, `frame_clock`, `source` and `role` stay unstated.

**What the review of this change added** (before the lab's store is opened):

- **`register-external` reads every file in full before a first registration.** The import's last check (every file by checksum, after the receipt) can fail or never run: a file changed after the receipt, an attempt killed before the check, a copy on another filesystem whose re-run verifies by size and time. The receipt then still stands in the store, and size and modification time alone registered that recording. Now a recording the registry does not hold yet is verified with `hash_files=True` and must have one name per store file; a recording already registered is answered from the registry and not read again. For the sample this is a second full read of the video at registration (about 25 minutes, by the same one measurement). This amends section 12's sentence that the registry side never reads the video: the registry's own sync still does not; the registration command does, once.
- **A retirement stopped half way is finished by the next attempt.** An attempt killed between two retirements left a folder that no longer fitted the profile, so the re-run was refused and store files kept a name in the delivered folder, which section 9 forbids. Now, when the folder does not fit, the import looks for names in it that are a store file of an external recording (by inode; nothing is read). For each such recording that has its receipt, it verifies the recording with every file read in full under the recording's lock, retires exactly the names that are the store's own files under the source name the import recorded, checks that every store file has one name, and reports `already_imported` with `finished_interrupted_retirement: true`. A name that is another hard link under another name is refused, not retired. A folder with no such name is refused as before.
- **The finishing step acts only on the delivered folder.** It removes names, so it must not take a second name someone keeps on purpose for a leftover. The recheck of this change found that it did: a folder that never was a delivery, holding a hard link to a store video under the recorded name, had that name removed, and names of two different recordings in one folder were both removed. (No bytes were lost; the store file is read in full first.) Now every recording named in the folder must be of one delivery, and that delivery's recorded folder name (`delivery.source_folder_name`) must be the folder's name. Otherwise the import is refused with `external_folder_is_not_the_delivered_folder`, nothing is removed, and the message says what to do: give a renamed delivered folder its recorded name back and run again, or remove the names by hand. The check is made before the lock and again on the fully verified recordings. Its limit: the record holds the folder's name, not its path, so another folder of the same name that holds such a name under the recorded source name passes.
- **A store folder without a readable receipt is not an import.** A name that is a file of an `external_session_*` folder with no receipt, or with anything under `.imports` that is not a receipt, is left as it is, like any other name; it no longer turns the refusal into a fault (exit 1), and it no longer stops a true leftover of another recording in the same folder from being finished.
- Tests for the guards the review found unpinned: the link count for a copied file and for the frame table at the read-back, and a replay that reads in full when any source name (not only the video's) is still the store's own file. For the finishing step: the receipt requirement, the lock, the lock checked again before the first removal, the search that looks only under `external_session_*` (what keeps a sealed recording's files out of it), and the one-name check after its removals.

Limits this review found and that stay:

- **The frame count is the container's, not a decoder's.** A video whose edit list trims frames imports with a proof of the container count while a default decode returns fewer frames. The importer does not read the edit list. The sample was checked by hand on 2027-01-01 (read-only): one edit-list entry, media time 0, duration 4,766,085,000 at a 1/90,000 time base, which is exactly 1,588,695 frames at 30 per second, the container's count; no B-frames. Before another external recording is imported, its edit list is checked the same way, until the importer does it.
- An import made with code older than this change has no proof; it is refused at verification and at registration and cannot be imported again in place. None exists outside test folders.
- A folder whose recording name collides with an existing store folder of another recording is refused only after its files were linked into that folder.
- **The full read before a first registration lives in the `register-external` command, not in the registry gateway.** A direct call of `Registry.synchronize_recording_import` or `shadow_synchronize_recording_import` with the receipt still registers a store whose video changed after the receipt, or whose file has two names, by size and modification time. No command reaches that for an external store: `import_organized_recordings_analysis` finds nothing to do for one, and both scan loops refuse an unregistered external store. A new caller of those two functions for an external store must make the full read itself.
- The second of the finishing step's two delivered-folder checks (on the fully verified recordings) has no test of its own; the first refuses before it.
- Second layers not pinned by a test of their own: the proof's video checksum against the record, the exact keys of the record's proof entry and its `attr` and `node`, the clock's frame-table checksum passed to the proof reader, and the container count taken from the probe. Each sits behind the receipt's binding of the record or behind the inspection, which refuses first; removing one leaves the tests green. The two places that pass the clock's source kind read it from the published clock; a literal of the same value would behave the same.

Known limits, unchanged: the test that no module outside `fisheye.intake` names the importer reads import statements in `src/fisheye` only (not `importlib` strings, a star import, or a file under `scripts/`); relative imports are held by the import-linter contract. An empty `PALETTE_RECORDINGS_ROOT` means the working directory to the sealed route, and so to this check.

**What the real import needs, in order.** None of these is done by merging this change:

1. Steps 3, 4a and 4b, the proof module and this change are on main.
2. Migration 088 is applied to the lab's registry by the registry owner, on Jeremy's word. The recording-finding skill's line that keeps an external recording out of "what still needs processing" (PR #722) merges after that, because its query names a column the registry has only from schema 88, and before the import.
3. A commit-pinned deployment of that main commit is made for this one job (`scripts/deploy_palette_cluster_worktree.sh`). The intake cron is not re-pinned for it: the external import is run by hand and the cron never calls it. This corrects step 4's sentence that live intake needs a re-pin.
4. `import-external` is run on the sample with the lab's store as the store root, then `register-external` on the store it wrote. The import reads the 794 GB video in full once (about 25 minutes, from one measured 4 GiB slice) and moves the two files by hard link: they leave the delivered folder. `register-external` reads it in full once more before it writes the row.
5. **Nothing derived from the recording is built or scanned before `register-external` has run.** A store that names the recording and carries no class (a training Zarr beside the analysis Zarr, even one that states no subject), swept by `reconcile_roots`, `scan_zarr`, `registry_rescan` or `python -m fisheye.registry.scan` before the registration, creates the `recordings` row, and the registration is then refused (`external_registration_refused`) until that row is gone. To recover: the store that was scanned is deleted or moved, and the row is removed. In the review's scratch run, deleting the training Zarr and `prune_stale_datasets --include-temp-root all-temp` cleared it; that covers stores under a temporary root only. For a store in the lab's recording store no tool removes the row: the registry's owner removes it and what hangs from it, on Jeremy's word. Scanning the unregistered analysis Zarr itself creates nothing (its root states the class and is refused), and a store built after the registration is fine. No scheduled job scans the lab's store (crontab read 2026-12-31).

**Moving a recording later.** With `hash_files=False` the verifier holds each file to "read-only regular file, recorded size, recorded modification time". A recording whose bytes are unchanged but whose times or modes were not kept (a plain copy, a restore) fails that check. No move between stores is defined for an external recording; one would need a full-hash verification and a new receipt, and its own design.

## What this does not promise

- **That the models work.** The detector, pose and mask models were trained on larval zebrafish on the lab's rigs. The sample is another species in a 6400-pixel frame. Intake working says nothing about detection working. The sam3-finetune trial (`pal-ileg`) is the first look at that and has no ground truth yet.
- **A training store.** The training-store chain requires an acquisition crop stream, which this producer does not record (section 10).
- **Stimulus analyses.** There is no stimulus record to read.
- **Frame-exact timing against anything outside the camera.** The camera clock's epoch is not established and the host clock is not a date.
- **Camera settings, rig geometry lineage or a confirmed subject.** They are missing and stay shown as missing.

## Standing decisions this amends

| Decision | Change |
|---|---|
| "Every new recording enters Palette through one path: Orange/Citrus transfer-v2" (intake single-writer, Goal) | Becomes two routes in one module. One owner and one authority per fact still hold on both. |
| Only `fisheye.intake` writes intake facts | Unchanged. The external route is inside it. |
| A non-unified H5 is refused for new intake (`utils/organize_transfer_recordings.py:236`) | Unchanged. The external route reads no H5 at all in the first version. |
| No adapter from the new layout to the old one (2026-10-12) | Unchanged. Nothing is converted into the legacy layout; the external recording gets a current-layout store. |
| `intake_video_only_recording` writes training stores only (`utils/intake_video_only_recording.py:262-271`) | Unchanged. It is not the external route and is not extended. |

## Enforcement

Checks that go in with the code, extending the existing ratchets:

- The import contracts that allow only `fisheye.intake` to call the owner functions cover the new entry point; no new exception is added. Corrected in step 3: no such contract existed in `pyproject.toml` (it held the layer contract and the retired-wrapper contract). Step 3 added one, `external-intake-import-owner`: only `fisheye.intake` may load the external importer. Tests on the source tree add that only the importer and the owner modules use the external clock loader, the session id mint and the external receipt producer id. Changed in step 4b: the registry's import verifier (`registry/recording_identity_authority.py`) now also reads the clock loader and the producer id, to verify an external import; the test names it and checks that it uses no function that publishes a clock or a receipt.
- Tests on the real entry points. Built in step 3 unless marked; the ones marked step 4 need the registry and were built in step 4b (`tests/unit/fisheye/test_registry_external_intake_registration.py`):
  - a `rob_minimal`-shaped fixture imports, and a replay changes nothing; it registers and probes true (step 4);
  - the sealed route still refuses that fixture;
  - the external route refuses a sealed delivery;
  - a wrong header, a row count that differs from the video, a `frame_id` gap, a doubled camera step and a date-like `timestamp_sys` are each refused, and so is every other case listed in section 5;
  - the published clock never states `CLOCK_REALTIME` for this class;
  - a second concurrent attempt exits 75 and leaves no new file;
  - the registry refuses a change of `intake_class`, including through a second registration (step 4);
  - after a registry sync, the discovery view still shows the missing fields as missing and `started_utc` as NULL for an external recording (step 4);
  - a frame table already registered under a different recording id is refused (step 4), and under the same recording id it is a replay that changes nothing.
- The sealed route's existing tests must pass unchanged. That is the proof that nothing was loosened.

## Rollout

Each step is a small pull request and needs Jeremy's go. Steps 4 and 5 also change shared state and need his word for that specifically.

0. This document.
1. The producer profile and a read-only `inspect-external` command that prints the fact table of section 3 for a folder and writes nothing in it. Run it on the sample. **Built: PR #684** (approved 2026-12-24). The sample fits.
2. Clock publication takes its column meanings from the profile for the external class. **Built** (approved 2026-12-25), see "What step 2 built" in section 5. It also carries the small follow-ups from the review of step 1. Nothing calls the new loader yet; step 3 is its first caller.
3. `import-external` into a scratch store root, with the fixture tests above. Nothing registered. It carries the condition stated in section 5: the profile's rules are enforced in the import's own code path, not left to a separate inspection. **Built** (approved 2026-12-25), see section 11. Run on fixtures only.
4. The registry changes of section 8 (a migration, reviewed by the registry API agent against the live schema) and registration through the existing gateway. Live intake needs a re-pin before this path can run. Split in two: 4a is migration 088 (the column, its triggers and the two views); 4b is the registration, **built on a branch**, see section 12. Step 4b applied nothing to the live registry and deployed nothing.
5. The first real import: the sample, on Jeremy's word (given 2026-12-26 for the remaining steps). Its code half, the frame-count proof and the lab store as a store root, is **built on a branch**, see section 13. The import itself has not been run.
6. Dish geometry for external recordings: its own design.
7. A first behavior run on one external recording, as a canary, once 6 exists.

## Open questions

1. **Settled 2026-12-24:** identity is minted per camera; cameras delivered together are linked by a delivery field (section 4).
2. **Settled 2026-12-24:** the video is moved into the store (section 9). Referencing in place is future work.
3. **Settled 2026-12-24:** `timestamp_sys` is published as not valid for this class; the source file is kept (section 5).
4. **Which recordings.** Is there a list of the other-Orange recordings people want run, or does each one get asked for as it comes?
5. **Settled 2026-12-24, for now:** the registry marks, and set builders refuse a mixed set unless a named option admits it (section 7).
6. **Other versions.** `rob_minimal_line_time` and `minimal` exist in the same repository. They get profiles only if someone records with them.
7. **Settled 2026-12-25:** a store made from this producer carries the producer's own pixel contract, named by the profile; values are stored as recorded and the range mapping is stated as not established (section 2). Raised by palette-training-data.
8. **Training stores without a crop stream.** The chain cannot seal one today (section 10). Answered in the training chain owner's session (2026-12-24, relayed by palette-training-data): Jeremy, "yes, we should make it possible to make crops just from the full frame video". That change is palette-training-data's to build in its chain and is not started; it is not part of this design's rollout. Until it exists, boxes on the sample cannot be drawn through the canonical workflow.
9. **Settled 2026-12-25:** nobody declares free or embedded for an external recording; the route writes `behavior` and `free` as its default, recorded as a default (section 3). The manifest check every later tool runs (`shared/recording_manifest_context.py`) requires both.

## Decision log

- 2026-12-23, Jeremy: wants recordings from other Orange versions to run through the pipeline "albeit with an immense amount of provenance missing".
- 2026-12-23, Jeremy: shared store and registry, marked by class. Behavior-only is the right first scope.
- 2026-12-24, Jeremy: `rob_minimal` is the primary other version in use. Facts the recording lacks "can be set to missing for now". Asked for this document as a draft.
- 2026-12-24, Jeremy: the registry API agent must know about this. Its review is section 8; it also changed the identity proposal to one mint per camera and the pooling proposal to "registry marks, set builders refuse". These are proposals, not decisions.
- 2026-12-24, Jeremy: move the video into the store, do not copy it. Later he wants intake and the registry able to reference raw video in places outside the store; recorded as future work in section 9.
- 2026-12-24, Jeremy: agreed to all three remaining proposals. Identity is minted per camera. Their system-clock column is left out of the published clock (marked not valid, source file kept). Tools that build a set stop on a mix of sealed and external recordings unless told to allow it, "for now".
- 2026-12-24, Jeremy: "You have go for step 1" (the producer profile and the read-only inspection, PR #684).
- 2026-12-25, Jeremy: step 2 (clock handling) "can start with a new subagent".
- 2026-12-25, Jeremy, in the merge queue's session (relayed by pr-monitor): this document and PR #684 merge together once this document's final version has a full green run.
- 2026-12-25: this document and PR #684 merged (`e2fe70c7f`).
- 2026-12-25, Jeremy: "For versions of orange that aren't mine, they won't be linked anywhere for the time being". An external recording gets no MetaZebrobot usage link and no MetaZebrobot call at import; its subject stays stored as missing (section 3).
- 2026-12-25, Jeremy: "you have go for this", on the pixel statement: the producer profile states what the producer does to pixels and names its own pixel contract, `orange_rob_minimal_abgr_encoder_luma_uint8_v1`, which claims neither full nor limited range.
- 2026-12-25, Jeremy, on free or embedded: "we won't expect them to declare. but by default we should say freely swimming".
- 2026-12-25, Jeremy: go for step 3 (the import into a scratch store root, nothing registered), relayed by the intake owner.
- 2026-12-25, registry owner's review of step 3, relayed by the intake owner: no new claim schema and no new source role; one optional claim block, `session_id_minting`, with the keys `profile`, `camera_serial` and `frame_table_sha256`.
