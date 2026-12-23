"""Sealing a mask-seed task on a store built by the real training_store chain (review finding M1).

Today the full-frame crop writer's run declares no pixel contract that the
sealing command can read: ``crop_run_facts`` raises
``SealRefused("crop_runs/<run> declares no pixel contract")``
(``authoritative_crop_roi_pixel_contract`` returns ``None`` and the run has no
``roi_pixel_contract`` attribute). The fix belongs to the crop resolver's
owner; this test flips to passing when it lands.
"""

from __future__ import annotations

import pytest
import zarr

from fisheye.registry import promptable_mask_models as models
from fisheye.registry.db import Registry
from fisheye.utils import seal_subject_mask_seed_tasks as sealer
from tests.unit.fisheye import _promptable_model_fixtures as mfx
from tests.unit.fisheye import test_training_store_chain as chain_fixtures
from tests.unit.fisheye.test_seal_subject_mask_seed_tasks import DEFINITION_PATH, _seed_store
from tests.unit.fisheye.test_training_store_chain import _node_scratch_outside_tmp  # noqa: F401


@pytest.mark.xfail(strict=True, raises=sealer.SealRefused,
                   reason="crop resolver fix owned by palette-training-data")
def test_a_store_built_by_the_training_store_chain_seals(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sealer, "DEFINITION_PATH", DEFINITION_PATH)
    (tmp_path / "chain").mkdir()
    store, _ = chain_fixtures._store_with_detector_run(tmp_path / "chain", monkeypatch)
    chain_fixtures._seed_review(store)
    chain_fixtures._review_and_accept(store, monkeypatch)
    chain_fixtures._add_crops(store, tmp_path / "chain")
    assert "roi_images" in zarr.open_group(str(store), mode="r", use_consolidated=False)[
        "crop_runs"][chain_fixtures.CROP_RUN]

    facts = sealer.crop_run_facts(store, chain_fixtures.CROP_RUN)  # raises SealRefused today

    world = mfx.make_world(tmp_path / "w", make_store=_seed_store)
    world["manifest"]["trained_on_crops"] = [{key: facts[key] for key in ("roi_height", "roi_width", "pixel_contract")}]
    registry = Registry(world["registry"])
    try:
        models.plan_and_register_promptable_mask_model(registry.conn, world["manifest"])
    finally:
        registry.close()
    mfx.insert_dataset(world["registry"], "rec_chain_store", store, kind="source_recording", use="training")
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    result = sealer.seal(
        registry=world["registry"], campaign_dir=tmp_path / "campaign", intermediate_dir=jobs,
        stores=[store], crop_run=chain_fixtures.CROP_RUN, model_run_id=mfx.RUN_ID,
        model_weights_sha256=mfx.sha(world["weights"]), seed_run="seed_001", editable_run="refined_seed_001",
    )
    assert result["sealed"][0]["crop_rows"] == facts["rows"]
