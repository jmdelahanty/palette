# Intake of recordings made with other Orange versions

- **Status:** the design for rollout steps 0 to 2. Steps 0 and 1 are merged (this document, and PR #684, read-only). Step 2 is built in the change that carries this revision. Steps 3 to 7 are not approved and not built; each needs Jeremy's go. Open questions 4 and 6 are open. Nothing has been imported or registered.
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

`fisheye.intake` stays the only module that writes intake facts. It gains one more entry point beside `import_delivery`, proposed as `import_external(source_dir, producer_profile, run_dir)`, exposed as `scripts/py -m fisheye.intake import-external`.

- It is started by a person, for one folder. There is no marker to discover, so `discover` and the cron poller do not look for these.
- It uses the same claim (the intake lock, taken before any side effect), the same exit codes (0, 65, 75, 1), the same import receipt and the same registration step and gateway as the sealed route. The runner contract keeps its shape.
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

The contract describes the monochrome path. Since the recording does not say which path ran, the import measures it: neutral chroma planes mean the monochrome path, and a recording with colour in its chroma is refused for this contract (step 3). The container's range tag is recorded per recording as measured.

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

- Session id = a hash over (camera serial, that camera's frame-table checksum), under a new named mapping profile. Each camera is minted on its own.
- Recording id = the existing mapping from (session id, camera id), unchanged.
- Cameras delivered in one folder are grouped by a separate delivery field, not by a shared session id.
- The identity claim names the minting profile, so a reader of the evidence can see that the session id was minted and from what. Today's claims carry only the verified source roles and the recording-id mapping profile.
- A frame table already registered under a different recording id is refused (for example the same file renamed to another camera serial). Under the same recording id it is a replay and changes nothing.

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
- `utils/import_sampled_training_pynvvc.py:708`, the training-store base publisher. Before step 2, a training import of a `rob_minimal` video with its `_meta.csv` beside it published a wrongly labelled clock. It now stops with the sealed route's refusal, which that tool does not catch. Its owner (palette-training-data) will make it call the external loader when the recording's manifest names the class and a profile; the field names are fixed in step 3. A training store built that way before step 2 would refuse on replay.
- `registry/recording_identity_authority.py:907`, which rebuilds the clock source and compares its digest with the published clock. It will refuse an external recording until step 4 teaches it the class.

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

- It is written once, by the intake module, into the store's root, the import receipt and the registry row.
- It cannot be changed. A recording admitted as external can never become sealed, whatever is declared about it later. The registry refuses the change; the receipt binds the value.
- Every product derived from the recording, every export and every catalogue row carries it.
- The registry marks and does not refuse: discovery returns external recordings with the class on every row and no default filter. Refusal belongs where a set is built for analysis or training (cohort release, analytics export, training-set and catalogue builders): a mixed set is refused by default, and a named option admits it and is recorded in the output's manifest (decided 2026-12-24, "for now").
- Existing recordings are not relabelled. A row with no class is exactly that: admitted before the label existed. Labelling history would be a backfill and needs its own approval.

### 8. The registry

Reviewed by the registry API agent against the live registry (schema 87) and `main` @ `36004437a`; the code points below were checked again for this document. Nothing in the registry was changed.

Nothing breaks structurally. `recordings` has no NOT NULL column, the overview and discovery views use LEFT JOINs, and a minted session id satisfies the identity tables. What can go wrong is meaning:

- **NULL already means something else.** For older recordings a NULL means "never recorded". "Missing, with a reason" cannot be told apart from that in the existing columns. Subject has a status column already (`subject_identity_status = 'missing'`); rig, arena, dish and camera settings do not. The reason needs a stored place, and the registry step must say where.
- **The registry has side doors today.** The `recordings` upsert keeps the old value only when the new one is NULL (`COALESCE(excluded.x, recordings.x)`, `registry/db.py:2641-2679`), so any later writer that supplies a value fills a NULL with no record. `recording_overview` falls back to other tables for rig, arena, camera, protocol, canvas and dish when the `recordings` column is NULL, and subject fields can come from provenance attributes. If any stage wrote a default rig or species into an external store, the views would show it as known. This contradicts section 3 and has to be closed for this class, with a test at view level: after a registry sync, `recording_discovery` still shows NULL for those fields on an external recording.
- **Start time.** `recording_discovery` derives `recording_date` and `started_utc_iso` from `recordings.started_utc` (`registry/recording_discovery.py:222-232`), and clients sort and filter on them. A camera timestamp with an unestablished epoch written there would be shown as a UTC date. `started_utc` stays NULL for this class; the first camera timestamp goes in a separately named field with its epoch status. The registry's context extractor fills `started_utc` from the store root attribute `session_start_iso8601_utc` or `started_utc` (`registry/db.py:774`), so an external store must carry neither attribute, or a sync would write the camera time there.
- **`data_origin` is a different axis.** It exists on `recordings` with the producer-declared values `acquired` and `synthetic` (`shared/recording_transfer_snapshot.py:723`). The producer declared nothing here, so it stays NULL for an external recording. It is not reused for the class.

Where the class goes:

- a nullable `intake_class` column on `recordings`, carried through `recording_overview`, `recording_discovery`, the run-inventory views, the browser metadata and the schema reference;
- beside it, a never-null view column that names NULL (for example `unlabelled_before_class`). All existing rows would be NULL, so a filter such as `intake_class <> 'external_unsealed_v1'` would otherwise return none of them. Stored history is not changed;
- immutability in the database: the existing trigger `recordings_reject_bound_identity_context_update` already refuses changes to the path and camera of a recording with an identity row. A sibling trigger refuses a change of `intake_class` once it is set. Because of the upsert above, a second registration with another class must abort, and that needs its own test.

Two more points for the rollout:

- the run inventory has no automatic refresh, so an external recording's runs appear in the run views only after a refresh;
- the migration is additive: at least one column, the overview and discovery view rebuilds and one trigger. It is more if any of these are stored in the registry and not only in the store root and the receipt: the reason for a missing fact, the camera start time with its epoch status, the delivery field, and the frame-table checksum (needed there if the refusal above is a registry lookup and not a scan of stores). The run-inventory views are further rebuilds if they carry the class. Deciding registry or store for each belongs in rollout step 4. The migration's number has to be agreed with the registry API agent before one is picked, and live intake needs a re-pin before a new registration path can run. Both need Jeremy's word.

### 9. Storage

Decided by Jeremy (2026-12-24): the video is moved into the recording store, not copied.

- This is what the sealed route already does: it hard-links the delivered file into the store and then retires the delivery (`utils/organize_transfer_recordings.py:942-960`), copying only when a link is not possible. On one filesystem that costs no extra space and no second 794 GB.
- The source is retired only after the import receipt is published and verified, so a failed import leaves the source where it was.
- A linked file keeps its owner. Intake must check that the file in the store cannot be changed afterwards by whoever recorded it, and refuse or copy when it can.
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
- So the id minted at external intake (section 4) must be the id a training store sees from its first write. Step 3 has to say how it gets there; a `recording_manifest.json` written by the import is the only route the chain reads today.

Frame clock: the base publisher takes the video's sibling `<stem>_meta.csv` as the frame clock when a camera id is given, with the meanings Palette's own Orange uses. `Cam2002743_meta.csv` has that name. This is the trap of the section above reached by a second path; step 2 has to cover it as well.

Pixels:

- No frame-size limit was found in the publisher, image storage, detection publication or the box editor. At 6400 pixels a full frame is stored uncompressed at 41 MB, the decoder runs from frame 0 (frames spread over the recording mean decoding most of the 794 GB file), and the box editor shows only the 640-pixel image, so the fish is drawn at one tenth scale.
- The publisher labels every store `source_pixel_contract = orange.camera.mono8.full_frame.v1`, range `0_255`, and records the container's range tag without converting (`utils/import_sampled_training_pynvvc.py:435-447`). That label states the lab Orange's contract: camera values written to the luma plane unchanged, full range.
- The other Orange does not do that. It hands the encoder a colour frame, and the sample's luma stays inside 16 to 235 in every frame measured, with a `tv` range tag. That is what a compressed-range conversion produces. It is not proven from this recording alone: a scene with no very dark or very bright pixel would look the same. A frame known to be saturated, or a test recording of a covered and an over-exposed lens with that Orange, would settle it.
- If the range is compressed, the stored values are not camera values (camera 0 is stored near 16, camera 255 near 235), and a store labelled with the lab contract would be wrong. See open question 7.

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

- The import contracts that allow only `fisheye.intake` to call the owner functions cover the new entry point; no new exception is added.
- Tests on the real entry points:
  - a `rob_minimal`-shaped fixture imports, registers and probes true, and a replay changes nothing;
  - the sealed route still refuses that fixture;
  - the external route refuses a sealed delivery;
  - a wrong header, a row count that differs from the video, a `frame_id` gap, a doubled camera step and a date-like `timestamp_sys` are each refused;
  - the published clock never states `CLOCK_REALTIME` for this class;
  - a second concurrent attempt exits 75 and leaves no new file;
  - the registry refuses a change of `intake_class`, including through a second registration;
  - after a registry sync, the discovery view still shows the missing fields as missing and `started_utc` as NULL for an external recording;
  - a frame table already registered under a different recording id is refused, and under the same recording id it is a replay that changes nothing.
- The sealed route's existing tests must pass unchanged. That is the proof that nothing was loosened.

## Rollout

Each step is a small pull request and needs Jeremy's go. Steps 4 and 5 also change shared state and need his word for that specifically.

0. This document.
1. The producer profile and a read-only `inspect-external` command that prints the fact table of section 3 for a folder and writes nothing in it. Run it on the sample. **Built: PR #684** (approved 2026-12-24). The sample fits.
2. Clock publication takes its column meanings from the profile for the external class. **Built** (approved 2026-12-25), see "What step 2 built" in section 5. It also carries the small follow-ups from the review of step 1. Nothing calls the new loader yet; step 3 is its first caller.
3. `import-external` into a scratch store root, with the fixture tests above. Nothing registered. It carries the condition stated in section 5: the profile's rules are enforced in the import's own code path, not left to a separate inspection.
4. The registry changes of section 8 (a migration, reviewed by the registry API agent against the live schema) and registration through the existing gateway. Live intake needs a re-pin before this path can run.
5. The first real import: the sample, on Jeremy's word.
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
