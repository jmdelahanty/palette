# Intake: carry a verified digest across the job's own hard links, mode changes and unlinks

- **Status:** implemented on branch `agent/palette/intake-link-identity-20261208` off `main` 00b68060; not merged, not deployed.
- **Owner:** intake-duration-investigation session (for the user); written 2026-12-08.
- **Requested by:** the user ("We can start working on that", 2026-12-08) after the corrected attribution in [2026-12-07 wait-until-settled](../2026-12-07-intake-wait-until-settled/README.md) (PR #515).
- **Builds on:** [2026-11-05 verify-once memo](../2026-11-05-intake-verify-once-memo/README.md) (PR #430), [2026-11-06 unsettled instrumentation](../2026-11-06-intake-unsettled-and-frame-map-memo/README.md) (PR #433), PR #515.

## Problem

PR #515 measured where the ~1,200 `unsettled` memo entries of a 4-arena delivery come from: inside `_materialize_file`. The memo binds a verified digest to the inode's (device, inode, size, mtime, ctime). Hard-linking a staged file into a parent directory and clearing its write bits both move that inode's ctime, so

- the source check before the second, third and fourth link of a session-level file (161 of 257 files) misses and hashes the file again,
- the destination check after every link misses and hashes the copy again (740 on the bench), and the memo refuses to keep the result because the ctime is seconds old,
- the retirement unlink of the staged name moves the ctime once more, so the final whole-delivery check hashes everything again.

About 8 GB of hashing per 4-arena delivery, the live job's 30 s "hard link" phase, for files whose bytes the same job had already read.

## Classification

Performance optimization with one explicitly stated change of residual trust (below). No persisted grammar, receipt, digest or layout changes. No refusal that fired before is removed: a rewritten, truncated, replaced, symlinked or missing artifact is still read again or refused, and the tests that assert this were kept and extended.

## Decisions

| Decision | Choice | Why |
|---|---|---|
| Where the identity proof lives | `_DigestMemo.carry(before, after)` on the existing memo, exposed as `recording_transfer_snapshot.carry_digest` | The memo owns digest-to-stat binding. Adding a second identity helper in the organizer would be the competing-helper pattern AGENTS.md forbids. |
| What is carried | The digest entry and any frame-map entries bound to exactly `before`'s signature, rebound to `after`'s | Same claim for both: the bytes did not change across an operation that only touches ctime, link count or mode. |
| When it is refused | No entry, entry bound to a different signature than `before`, or `after` differs from `before` in device, inode, size or mtime | Each of these means something other than our own operation happened; the next check reads the file in full, as today. Refusal here never raises. |
| Call sites | `_materialize_file`: after `os.link` and after `_make_sealed_media_read_only`, and on the replay path after the mode change. `finalize_transfer_staging`: around `_retire_source_file`, observing a surviving organized copy. | These are the only places the job itself moves an inventory inode's ctime. |
| Cross-filesystem copy | Not carried | A new inode; its bytes are read, as before. |
| Reporting | `carried` and `not_carried` counters in the memo report (job status `execution.digest_memo`) | So the drop in `misses`/`unsettled` is explained. `not_carried` counts only memoized inodes whose stat changed in a way the job did not make, so `not_carried > 0` on a live job flags something touching staged files; inodes that were never memoized (sealer-attested media, files unsettled when read) are not counted. |

## Residual trust, stated

The memo's accepted limit (2026-10-07 option A, PR #430) is a rewrite within the same timestamp tick as the recorded ctime that also restores the mtime. `carry` concedes a similar adversary with a slightly different window: a writer with write permission on the staged file who rewrites it **between the job's verification and the job's own link or chmod**, restoring size and mtime, would have the rewrite carried, where the previous full read after the link would have caught it. The window is the microseconds between `_matches_file(source)` and `os.link`. Staged files are owned by the sealer, read-only after the first link, and nothing else writes to staging during intake. This is the "identity-based post-link check" the user approved on 2026-12-08 with the threat model stated in the #515 design note. A content change that moves the mtime, changes the size or replaces the inode is refused (tests below).

## Tests (`tests/unit/fisheye/test_transfer_digest_memo.py`)

- `test_carry_keeps_the_digest_across_an_own_mode_change`: one read, carry, hit; counters and report keys.
- `test_carry_keeps_the_digest_across_an_own_hard_link_for_both_names`: carry after `os.link`; both names hit; one read.
- `test_carry_keeps_a_frame_map_bound_to_the_same_signature`: a frame map bound to an older signature than the digest is not carried; once both are bound to the current signature both are.
- `test_carry_refuses_when_the_inode_size_or_mtime_differ` (rewritten, truncated, replaced-inode): `False`, `not_carried`, and the next check reads the file.
- `test_carry_refuses_a_before_stat_the_digest_is_not_bound_to`: a ctime move the job did not observe is not carried; an unhashed inode is not carried; outside a memo nothing is carried.
- `test_organizer_refuses_a_source_rewritten_between_its_check_and_the_link` and `..._replaced_...`: `os.link` is hooked to tamper with the source first; the delivery is refused with "differs".
- `test_organizing_under_a_memo_reports_the_fresh_digests_and_reads_each_file_at_most_twice` (tightened): every delivered inode is read exactly once in the whole job; `carried > 0`, `not_carried == 0`.
- The #515 wait tests are unchanged: under a young clock nothing is memoized at plan time, so nothing can be carried and the wait still does its work; the wait is kept.

## Measured effect

Replay bench (hard-linked rebuild of 2026_11_05_17_00_17, 257 inventory files, 2 cameras, one job each on the workstation; staging left to settle 6 s after the rebuild, as live staging always has). Memo counters are the job status `execution.digest_memo`.

| Branch | wall | user+sys CPU | hits | misses | unsettled (files) | carried |
|---|---|---|---|---|---|---|
| main 00b68060 (#515 + #516) | 191.5 s | 317 s | 22,485 | 2,114 | 1,431 (251) | n/a |
| this branch | 167.7 s | 300 s | 24,332 | 267 | 14 (9) | 1,689 |

- Misses fall from 2,114 to 267: 241 are the plan-time read of each non-attested file, the rest are the job's own index, receipt and clip-projection files hashed after they were written. The remaining 14 unsettled entries are those same job-written files; no inventory file is unsettled.
- Wall time falls by 24 s on a 2-camera delivery, within the 25 s estimated in the #515 note for the hashing removed; the live 4-arena delivery links 161 session-level files four times, so the saving there should be at least this.
- Before the branch count was fixed, 48 non-carries appeared per run: the 16 sealer-attested media files times their three own operations (link, chmod, retirement unlink). They are never memoized, so there was nothing to carry; they are no longer counted.
- A first run without the 6 s settle (staging rebuilt seconds before the import) showed 140 unsettled on 133 files for this branch and 1,669 for main: files younger than the settle window at plan time cannot be memoized or carried, as designed. Live staging is hours old at intake.

## Handoff

- Worktree `/home/delahantyj@hhmi.org/gitrepos/palette-worktrees/intake-link-identity`, branch `agent/palette/intake-link-identity-20261208`.
- Changed: `src/fisheye/shared/recording_transfer_snapshot.py` (`_DigestMemo.carry`, `carry_digest`, report keys), `src/fisheye/utils/organize_transfer_recordings.py` (`_materialize_file`, retirement loop), tests, this note.
- Not deployed. Re-pin is the user's word in the intake-workflow session.
