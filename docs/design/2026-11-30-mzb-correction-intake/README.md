# Reading MetaZebrobot fish corrections at intake

- **Status:** draft for Jeremy's review. No code yet.
- **Owner:** Palette intake session; Jeremy decides.
- **Last reviewed:** 2026-11-30
- **Builds on:** agent-contracts #145 (merged `a10b928`,
  `citrus-palette/subject_identity_v4_2026-10-14.md`, section "Corrections:
  MetaZebrobot owns them"). Also Palette #489, the reader
  `fisheye.shared.zebrobot_usage_link_correction` and the MetaZebrobot pin
  `f5cdb96`.
- **Supersedes:** the ownership part of
  [`2026-11-08-subject-identity-correction`](../2026-11-08-subject-identity-correction/README.md).
  Palette keeps no correction record of its own (Jeremy, 2026-11-23).

## Problem

An operator who picks the wrong fish in Citrus seals that fish into the H5.
MetaZebrobot now records corrections, and six are live (2026-11-30):

| Recording | Arena | Sealed | Effective |
|---|---|---|---|
| 2026_11_06_15_48_57 | arena_3 | Z5 `5a50397a` (also arena_2) | Z6 `a21ac2c1`, correction 1 |
| 2026_11_06_17_16_17 | arena_3 | Z9 `f3fce668` (also arena_4) | Z10 `efb06650`, correction 2 |
| 2026_10_17_15_57_07 | arena_1, arena_3 | Z5 `784c1937` in both | unknown, corrections 3–4 |
| 2026_10_16_17_28_25 | arena_3, arena_4 | `5870527e` in both | unknown, corrections 5–6 |

Palette can read these corrections (#489) but doesn't use them yet. Intake's
one-fish-one-arena check (`_require_distinct_individual_fish`) still compares
the sealed fish, so it refuses both 11-06 deliveries. The registry still has
10-17 registered with Z5 in two arenas.

## Change classification

This is a scientific identity change, and it is additive. The sealed H5,
the as-recorded `subject_metadata_runs` record, the import receipts and the
as-recorded `recording_subjects` rows keep their bytes. What changes is the
effective fish that per-fish consumers read and that the intake check
compares.

## Design

### 1. Archive record (per parent, additive)

After the parents import, and before the one-fish-one-arena check, intake
resolves each parent whose admitted v4 snapshot seals a usage link.
`resolve_usage_link_corrections` reads it, using the `recording_ref` that
admission checked. The result is written as one immutable JSON document in a
new group, `analysis/subject_fish_resolution/<resolution_id>`. It holds:

- the sealed link fields corrections bind to, plus the snapshot's H5 sha256
  and unified reference sha256;
- per place: the sealed fish, the effective fish and its source, and the
  served correction verbatim;
- `status` (`served` or `link_not_found`), `resolved_at_utc`, and
  MetaZebrobot's `/version` (`service_commit`, dirty flag, consumer schema
  digest);
- `resolution_id`: the `sha256:` of the RFC 8785 bytes without that field.

A later resolution, at reconcile, adds a new document. Nothing is
overwritten. The newest document is the current one, and each document names
the one before it.

A new `resolve_recording_fish(root)` returns the effective fish of the
current resolution and its source, or the sealed fish when no resolution
exists. Every per-fish consumer moves to it: the intake check, registry
projection and cohort selection.

**Check before building.** The import receipt and the manifest seal must not
cover an analysis group added after import. #435 noted that the seal covers
`recording_manifest.json`, not the zarr tree. This needs a test, not an
assumption.

### 2. The one-fish-one-arena check

The check compares effective fish:

- **No sealed repeat:** nothing waits on MetaZebrobot. A resolution is
  attempted, but if MetaZebrobot is unreachable the parent is recorded as
  unresolved and registers with its sealed fish. Reconcile resolves it later.
- **Sealed repeat:** MetaZebrobot must be readable. If it is unreachable, the
  delivery stays refused with a retryable code
  (`delivery_duplicate_fish_unresolved`). Otherwise the delivery is admitted
  only when every known effective fish is distinct. A place whose fish is
  unknown names no fish, so it can't repeat.
- **Refused correction:** a `UsageLinkCorrectionRefused` correction, where
  the served values contradict the sealed ones, refuses the delivery with
  `usage_link_correction_refused`. An operator then sorts it out with
  MetaZebrobot.

### 3. Registry projection (one additive migration)

The migration adds the table `recording_fish_resolutions`:

- `recording_id`, `dataset_id`, `resolution_id`;
- place (`link` or member fish id);
- sealed fish id and revision;
- effective fish id (NULL means unknown), revision, dish and unit;
- source, MetaZebrobot correction id, `supersedes`, `attested_by`,
  `corrected_at`, `resolved_at_utc`.

It also adds the view `recording_subjects_effective`. That view overlays
the current resolution on `recording_subjects` and returns the source with
the answer. `upsert_subject_snapshot_entities` and the as-recorded rows are
unchanged. Registration projects the archive's current resolution. Per-fish
queries read the view.

### 4. MetaZebrobot base URL

The URL comes from the parent's resolved Orange subject reference
(`zebrobot_base_url`), which is already sealed for bound sessions. Otherwise
it comes from a `zebrobot_base_url` intake config key. If neither is
available, the parent is unresolved, and a sealed repeat stays refused.

### 5. Existing recordings

- **2026-11-06 pair:** after merge and Jeremy's re-pin, copy each delivery
  from `staging_hold/` into `staging/`. Don't move them: these are the only
  copies. Keep `staging_hold/` until registration is confirmed and the raw
  files are verified in the store.
- **2026_10_17_15_57_07** is already registered. A tool run writes a
  resolution into its four archives. Then a registry reconcile runs, after a
  registry backup and Jeremy's approval of that write.
- **2026_10_16_17_28_25:** not in the store, so nothing to do.

## Tests

- Sealed repeat with corrections that make the fish distinct is admitted.
  Without corrections it is refused. With MetaZebrobot unreachable it gets a
  retryable refusal.
- No repeat plus MetaZebrobot unreachable registers sealed and is marked
  unresolved.
- A refused correction refuses the delivery.
- "Fish unknown" admits the arena with no effective individual.
- As-recorded subject-run bytes, import receipts and `recording_subjects`
  rows are unchanged after a resolution. The manifest seal still verifies.
- The registry view returns the effective fish and its source. Migration is
  tested on a copy of the live registry, and integrity is checked with
  `fisheye.utils.registry_integrity`.

## Decisions for Jeremy

1. Should Palette resolve every delivery that has a usage link (one GET per
   arena, never blocking), or only deliveries with a sealed repeat?
   Recommended: every delivery, so corrections made before intake are never
   missed.
2. Approve the additive registry migration (table plus view).
3. For the 11-06 pair: copy, not move (recommended).
