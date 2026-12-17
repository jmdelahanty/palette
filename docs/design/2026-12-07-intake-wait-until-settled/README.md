# Intake: wait once for linked files to settle; the frame-map parser holds one inode

- **Status:** implemented on branch `agent/palette/intake-wait-until-settled-20261207` off `main` 6d11a845; not merged, not deployed.
- **Owner:** intake-duration-investigation session (for the user); written 2026-12-07.
- **Requested by:** the user ("Who owns this? Can we do it?") after the 2026-12-07 intake timing report.
- **Builds on:** [2026-11-05 verify-once memo](../2026-11-05-intake-verify-once-memo/README.md) (PR #430) and [2026-11-06 unsettled instrumentation + frame-map memo](../2026-11-06-intake-unsettled-and-frame-map-memo/README.md) (PR #433).

## What was measured

Every live delivery since PR #430 reports about 1,200 `unsettled` digest-memo entries on a 4-arena delivery (1,227; 1,234) and 327 on a 2-camera one (2026_12_06_17_24_56). The #433 instrumentation gives their ages: 0.004 to 4.99 s, all positive. The hard-linked replay bench reproduced it on the workstation: 1,699 entries over 251 files.

Cause: hard-linking a staged file into its parent directory moves the inode's ctime (source and copy are one inode). The memo refuses to keep a digest whose ctime is younger than the 5 s settle window. About seven verification passes run inside that window after the last link (the materialize check, then each builder's opening whole-delivery verification), so every one of them hashes every non-attested file again and keeps nothing. That is 5 to 7 full passes over the CSV/JSONL inventory (3.3 to 6.6 GB) for nothing, roughly 1 to 3 minutes of a job.

## Decisions

| Question | Decision |
|---|---|
| Where to wait | Once, in `materialize_transfer_organization`, after the last `_materialize_file` and before the whole-delivery checks that follow. `_materialize_file` now returns the destination's final stat; the newest ctime across all destinations is the reference. |
| How long | `wait_until_settled(newest_ctime_ns)` in `fisheye.shared.recording_transfer_snapshot` sleeps the remainder of `DIGEST_MEMO_SETTLE_NS` and never more than the window. A ctime that is already settled (a replay of an organized delivery, a cross-device copy made long ago) waits nothing. |
| Outside a memo | No wait. Without a `digest_memo` block nothing is kept, so there is nothing to wait for. |
| Not at retirement | Unlinking the staging names moves ctime again, and one `_verify_materialized_files` follows. No pass comes after it, so a wait there would save nothing. |
| Where it is recorded | `execution.digest_memo.settle_wait_s` (total seconds) and `settle_waits: [{label, waited_s}]` in the job status. Additive keys; schema id unchanged. |
| Frame-map parser | `_frame_map_rows(..., before=)` requires the opened file to be the inode of the stat the memo will bind the result to, and the same stat signature once the rows are read, exactly as `_sha256_of_regular_file` does for hashed bytes. This closes the gap triage noted on PR #433 (lstat before/after a path-based parse, no check of the open handle). A metadata file replaced between the stat and the open, or rewritten under the parser, is now refused by verification instead of silently not memoized. Outside a memo the parser is unchanged. |

## What must remain identical, and does

- Every byte written by intake and every refusal of the organizer, the snapshot verifier and the builders. The wait only moves time; the parser check only adds refusals for a file mutating during verification, which the hash primitive already refused.
- The settle rule itself (`DIGEST_MEMO_SETTLE_NS`, `_settled`), stat-signature binding and sealer attestation.
- `_frame_map_rows` positional signature; the new `before` is keyword-only and optional.

## Enforcement correction, stated

A metadata CSV replaced between the pre-parse stat and the open, or rewritten while being parsed, under a digest memo, is now `TransferSnapshotError` ("metadata replaced during open" / "metadata mutated while parsing") where before the result was returned and merely not memoized. The next pass would have parsed and compared it anyway; this makes the mutating pass itself refuse, as hashing does.

## Tests

`tests/unit/fisheye/test_transfer_digest_memo.py` (+9): nothing waits outside a memo; the wait covers only the rest of the window and the file then counts as settled; an already-settled ctime waits nothing; the wait is bounded by the window even for a future ctime; organizing a delivery waits exactly once after the last link, labelled with the staging folder, and every inventory inode read after the wait is read exactly once; with the sleep neutralized the same delivery hashes linked files again; a replay of an organized delivery does not wait; a metadata file replaced during open is refused; a metadata file rewritten under the parser is refused and parses normally outside a memo. `test_intake_parent_parallelism.py`: status keys. Fake clock = real clock + an offset that the stubbed sleep advances.

506 tests pass across the memo, parallelism, organizer, parent frame index, snapshot, intake and Citrus poller files. File-size and access ratchets pass; baselines unchanged.

## Measured effect, and a corrected attribution

Replay bench (hard-linked rebuild of 2026_11_05_17_00_17, 257 inventory files, staging settled for 6 s before the run), memo counters phase by phase:

| Phase | misses | unsettled | note |
|---|---|---|---|
| plan | 241 | 0 | one hash per non-attested file |
| materialize, before the wait | 1,448 | 1,207 | see below |
| wait | | | 4.99 s |
| materialize, two whole-delivery checks after the wait | +0 | +0 | 740 destination checks, all hits |
| a further `_verify_materialized_files` and two source snapshot verifications | +0 | +0 | all hits |

So the wait does what it claims: every pass after it reuses its digests. But the 1,207 unsettled entries, which match the live counts (1,227; 1,234; 327 on a 2-camera delivery), arise **inside** materialization, before any whole-delivery pass:

- 161 of the 257 files have four destinations (session-level files linked into every parent; 0.78 GB). `_materialize_file` verifies the source before each link and the destination after it. The first link moves the inode's ctime, so the source check before the second, third and fourth links is unsettled and rehashes (161 × 3 = 483), and every post-link destination check is unsettled (740, of which 16 were hits).
- The 96 single-destination files (the large realtime products) are rehashed once each after their link.

That is about 8 GB of hashing (the 0.78 GB hashed seven times, plus one pass over the 2.5 GB of single-destination non-attested files) and is the live job's 30 s "hard link" phase. The whole-delivery passes that follow linking were, on the live cluster, mostly already settled because linking itself took 30 s; the earlier reading that "about 7 passes run inside the window" was wrong in attribution. The wait therefore saves only the hashing of files linked in the last 5 s of the link phase, times the passes that follow, for a pause of at most 5 s. It is kept because it is cheap, bounded and makes the post-link passes deterministic hits, but it is not the fix for the unsettled count.

The remaining fix is a verification-semantics change and needs the user's word: after `os.link` succeeds, the destination *is* the source inode. The post-link check could prove the claim by identity (same device, inode, size and mtime as the source stat taken immediately after its bytes were hashed, link count increased by one) instead of rehashing, and the pre-link source check for a second destination of the same inode could reuse the digest computed moments earlier in the same call under the same identity. Threat model is the memo's accepted limit (a same-tick rewrite with a forged mtime). Estimated saving: about 25 s of the 30 s link phase on a 4-arena delivery. Not built.

Bench wall time on this branch was 1,000 s against 163 s for PR #433 in November; the difference is the keyframe-median background step (PR #475) that main now runs on each parent's full-frame video, not anything in this change.

## Handoff

- Worktree `/home/delahantyj@hhmi.org/gitrepos/palette-worktrees/intake-wait-settled`.
- Changed interfaces: `wait_until_settled`, `_DigestMemo.note_settle_wait`/`settle_waits`, report keys `settle_wait_s`/`settle_waits`; `_materialize_file` returns `os.stat_result`; `_frame_map_rows(..., *, before=None)`.
- Live intake is unaffected until PR-monitor merges and the user approves a re-pin in the "Palette H5 import readiness" session.
