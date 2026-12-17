# Citrus 0deb1c1 fixture: the dish_underside case

Citrus bytes, copied unchanged. Synthetic and fish-free: the H5 holds only the two calibration
groups, written by Citrus's test `ImagingStartRev19/FrostedH5AttributeTypes` through the session
logger's writer. Never for intake.

- Citrus: `0deb1c1` (branch `agent/citrus/dish-carried-screen`, on the installed f972fee); the
  test binary run at `2541084`, which differs from `0deb1c1` only in that test's assertion.
- Rig file: omnifin0 rig.yml rev 19 draft, pancakebatter `omnifin0-frosted-solid-shelf` @
  5a30325 (sha256 deeb98c9…), configuration `frosted_dish_on_solid_shelf`.
- Parts: hardware_library `tank.fish_imaging.palm2_frosted` draft @ 1da5653 (sha256 13727c3f…),
  the others e203017.
- Tank design: Citrus `targets/tank_designs/palm2_frosted.json`.
- Release: keyed to frosted_dish_on_solid_shelf at -0.35, naming palm2_frosted on all four arenas.

Regenerate with `CITRUS_IMAGING_REV19_H5_OUT=<dir> citrus_tests`.
