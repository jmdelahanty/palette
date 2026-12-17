# Citrus offline seal witnesses (agent-contracts ac#144)

Copied byte-for-byte from agent-contracts `citrus-palette/offline_seal_v1/fixtures/no_orange/`
(ac#144, merged 0af4ca51). Citrus produced them at bc241a4 (Citrus #141):
`headless_h5_core_writer_fixture --case full_bound_pair_deferred_killed --experimental-bound-pair`,
then `citrus_offline_seal` sealed the file in place.

| File | sha256 (gzip) | sha256 (inner H5) | What Palette must do |
|---|---|---|---|
| `pre_seal.h5.gz` | `b20d07e645c5f8b992cbbb5ee5bb8cbf5b3b3ed22b98d60a8dca8d09f9ffb173` | `8c6d49d8ac8f7c5fc02cc7ad4397507321c55577bee9b645ce609043934594cb` | Refuse: `session_status` ACTIVE, `unified_session_not_complete`. No offline seal group, so the seal refusal does not fire. |
| `sealed.h5.gz` | `0071eae9d9a59e1235db285031e3f0db628e82c181bd2350eb6f1875e4ae333d` | `39f75d76c426843162db9b32b7204d3baf123a851248fbb90292a21a635262b6` | Refuse with `unified_offline_seal_not_admitted`, reported before the status refusal (`session_status` FAILED). |

Neither file is COMPLETE. The test that shows the seal refusal working alone adds the group to
the pinned COMPLETE `unified_h5_v1/base` fixture instead (see `test_unified_h5_offline_seal.py`).
