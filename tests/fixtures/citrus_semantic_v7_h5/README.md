# Semantic v7 H5 fixtures (for agent-contracts admission rev 8)

- `v7_admitted_recording.h5.gz`: recorded by the GPU harness case
  `v7_admitted_recording_fixture` (PrepareStart/FinalizeStart with video
  logging) on a **synthetic rig at 120 Hz**: its `protocol_semantic_json` has
  `stimulus_render_rate_hz` 120 and its hash is the 120 Hz one. It tests the
  admission rules, not omnifin0's render rate (240 Hz).
- `manifest_derived_h5py.json`: the refused files derived from it by
  `tools/generate_v7_h5_fixtures.py derive`.
- `v6_case.json`: the v6 case, derived from pilot S2 2026_11_20_12_48_31
  (source sha recorded, the file itself is not vendored).
