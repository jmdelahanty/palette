Vendored from agent-contracts commit 0f2a70ac958abb2c5a83ca13131d5319bbd55f27,
`orange-palette/rig_detector_letterbox_v1/fixture/`, unchanged: `SHA256SUMS`
(sha256 96c3cbe5c440d0e3e56fe9a34f07925d7606b3fae04fbac602e7a52b1a3009a3),
`params.json` and `check_result.json`.

The 22 image planes that `SHA256SUMS` lists under `inputs/` and `outputs/`
(73 MB) are in neither repository. A verified copy is at
`/groups/johnson/johnsonlab/jeremy/agent_review_evidence/orange-letterbox-fixture-v1/`.
`tests/unit/fisheye/test_training_image_transform_v2.py` reads them from there,
or from the folder named by `PALETTE_ORANGE_LETTERBOX_FIXTURE_PLANES`, and
skips the planes test where they are not mounted.
