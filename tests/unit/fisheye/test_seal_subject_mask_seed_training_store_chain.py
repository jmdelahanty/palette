"""Sealing a mask-seed task on stores built by the real training_store chain (review finding M1).

Hand-set crop attributes hid that the chain's crop runs declared no pixel
contract the sealing command could read. These stores are made by the chain's
own code: the acquisition crop provider (the one the November stores used)
and the full-frame provider. The sealing command follows whatever the crop
resolver returns: a named run seals, an unnamed one is refused with the
evidence verdict in the message.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fisheye.registry import promptable_mask_models as models
from fisheye.registry.db import Registry
from fisheye.utils import seal_subject_mask_seed_tasks as sealer
from tests.unit.fisheye import _promptable_model_fixtures as mfx
from tests.unit.fisheye import _promptable_seed_fixtures as sfx
from tests.unit.fisheye import test_training_store_chain as chain_fixtures
from tests.unit.fisheye.test_seal_subject_mask_seed_tasks import DEFINITION_PATH, _seed_store
from tests.unit.fisheye.test_training_store_chain import _node_scratch_outside_tmp  # noqa: F401
from tests.unit.fisheye.training_acquisition_crop_store_fixture import (
    build_acquisition_crop_training_store,
)

STANDARD_CONTRACT = "orange_mono_pynvvc_luma_uint8_v1"


def _seal(tmp_path: Path, store: Path, crop_run: str, facts: dict) -> dict:
    world = mfx.make_world(tmp_path / "w", make_store=_seed_store)
    world["manifest"]["trained_on_crops"] = [
        {key: facts[key] for key in ("roi_height", "roi_width", "pixel_contract")}]
    registry = Registry(world["registry"])
    try:
        models.plan_and_register_promptable_mask_model(registry.conn, world["manifest"])
    finally:
        registry.close()
    mfx.insert_dataset(world["registry"], "rec_chain_store", store, kind="source_recording", use="training")
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    return sealer.seal(
        registry=world["registry"], campaign_dir=tmp_path / "campaign", intermediate_dir=jobs,
        stores=[store], crop_run=crop_run, model_run_id=mfx.RUN_ID,
        model_weights_sha256=mfx.sha(world["weights"]), seed_run="seed_001", editable_run="refined_seed_001",
    )


def test_a_lossless_acquisition_crop_store_seals_under_the_standard_contract(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sealer, "DEFINITION_PATH", DEFINITION_PATH)
    (tmp_path / "chain").mkdir()
    built = build_acquisition_crop_training_store(tmp_path / "chain", monkeypatch)
    monkeypatch.delenv("PALETTE_DISABLE_REGISTRY_WRITES", raising=False)

    facts = sealer.crop_run_facts(built.store, built.crop_run)

    assert facts["pixel_contract"] == STANDARD_CONTRACT
    assert facts["pixel_contract_source"] == "authoritative"
    assert facts["source_compression"] == "lossless"
    result = _seal(tmp_path, built.store, built.crop_run, facts)
    sealed = result["sealed"][0]
    assert sealed["crop_rows"] == facts["rows"]
    assert sealed["pixel_contract"] == STANDARD_CONTRACT
    assert sealed["crop_source_compression"] == "lossless"
    # The current writer stamps source_crop_compression with the crop summary's
    # sha256, so the record carries it (the November runs predate the stamp).
    record = {**sfx.LOSSLESS_COMPRESSION, "summary_sha256": facts["compression"]["summary_sha256"]}
    assert len(record["summary_sha256"]) == 64
    assert sealed["crop_source_compression_record"] == facts["compression"] == record
    assert sealed["compression_note"] == ""
    task = json.loads(Path(sealed["task"]).read_text())
    assert json.loads(task["values"]["crop_source_compression"]) == record
    assert task["values"]["crop_pixel_contract"] == STANDARD_CONTRACT


def test_a_constant_qp_acquisition_crop_store_seals_under_the_same_contract_with_its_qp(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(sealer, "DEFINITION_PATH", DEFINITION_PATH)
    (tmp_path / "chain").mkdir()
    built = build_acquisition_crop_training_store(tmp_path / "chain", monkeypatch, lossy_qp=29)
    monkeypatch.delenv("PALETTE_DISABLE_REGISTRY_WRITES", raising=False)

    facts = sealer.crop_run_facts(built.store, built.crop_run)

    assert facts["pixel_contract"] == STANDARD_CONTRACT
    assert facts["pixel_contract_source"] == "authoritative"
    assert facts["source_compression"] == "constant_qp"
    record = {**sfx.cqp_compression(29), "summary_sha256": facts["compression"]["summary_sha256"]}
    assert len(record["summary_sha256"]) == 64 and facts["compression"] == record
    sealed = _seal(tmp_path, built.store, built.crop_run, facts)["sealed"][0]
    task = json.loads(Path(sealed["task"]).read_text())
    assert json.loads(task["values"]["crop_source_compression"]) == record
    assert sealed["compression_note"].startswith(
        "store crops are constant QP 29 (palette.orange_crop_cqp_gop1.v1); ")


def test_an_acquisition_crop_run_with_a_fallback_row_is_refused_with_its_verdict(tmp_path, monkeypatch) -> None:
    (tmp_path / "chain").mkdir()
    built = build_acquisition_crop_training_store(tmp_path / "chain", monkeypatch, fallback_row=True)

    with pytest.raises(sealer.SealRefused, match="fallback_row"):
        sealer.crop_run_facts(built.store, built.crop_run)


def test_the_full_frame_crop_provider_follows_the_resolver(tmp_path, monkeypatch) -> None:
    """Whatever the resolver says of a full-frame crop run decides; nothing is named here."""

    (tmp_path / "chain").mkdir()
    store, _ = chain_fixtures._store_with_detector_run(tmp_path / "chain", monkeypatch)
    chain_fixtures._seed_review(store)
    chain_fixtures._review_and_accept(store, monkeypatch)
    chain_fixtures._add_crops(store, tmp_path / "chain")

    from fisheye.shared.zarr.crop_consumer import authoritative_crop_roi_pixel_contract
    from fisheye.shared.zarr_helpers import open_zarr_group_direct

    crop = open_zarr_group_direct(store, mode="r")["crop_runs"][chain_fixtures.CROP_RUN]
    resolved = authoritative_crop_roi_pixel_contract(crop, run_id=chain_fixtures.CROP_RUN)
    declared = crop.attrs.get("roi_pixel_contract_name") or (crop.attrs.get("roi_pixel_contract") or {}).get("name")
    if resolved is None and not declared:
        with pytest.raises(sealer.SealRefused, match="declares no pixel contract"):
            sealer.crop_run_facts(store, chain_fixtures.CROP_RUN)
    else:
        facts = sealer.crop_run_facts(store, chain_fixtures.CROP_RUN)
        assert facts["pixel_contract"] == ((resolved or {}).get("name") or declared)
