"""Acquisition-hybrid training crops: named only when every row is lossless crop video.

A training crop run written by the ``sampled_acquisition_crop_video_hybrid``
provider resolves to ``orange_mono_pynvvc_luma_uint8_v1`` when its persisted
evidence says every stored row came from the lossless acquisition crop video,
whether or not the run predates the writer stamping ``roi_pixel_contract``.
A run with a full-frame fallback row, a constant-QP source, or missing or
contradicting evidence stays unnamed.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import zarr
from zarr.storage import MemoryStore

from fisheye.flow import probes
from fisheye.shared.crop_image_source import CropImageSource
from fisheye.shared.crop_pixel_work_package import (
    build_crop_pixel_work_package,
    open_crop_pixel_work_package,
)
from fisheye.shared.roi_pixel_contract import (
    ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
    SOURCE_PIXELS_ACQUISITION_CROP_VIDEO,
    SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
    orange_mono_pynvvc_luma_hybrid_pixel_contract,
    orange_mono_pynvvc_luma_pixel_contract,
)
from fisheye.shared.orange_crop_compression import (
    classify_crop_summary,
    crop_run_source_compression,
)
from fisheye.shared.zarr.crop_consumer import (
    CROP_RUN_REFERENCE_UNVERSIONED_LEGACY_PROFILE,
    authoritative_crop_roi_pixel_contract,
    build_crop_run_reference,
    crop_run_pixel_source,
)
from fisheye.shared.zarr.training_crop_materialization import (
    TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE,
    bind_training_crop_materialization,
    build_training_crop_materialization_binding,
    acquisition_crop_pixel_contract_evidence,
    sampled_acquisition_crop_roi_pixel_contract,
    validate_sampled_acquisition_crop_hybrid_materialization,
    PixelSourceCodeMapError,
    declared_pixel_source_code_map,
)
from fisheye.shared.zarr.training_dataset_composition import (
    bind_training_dataset_composition,
)

from tests.unit.fisheye.training_acquisition_crop_store_fixture import (
    CROP_RUN,
    build_acquisition_crop_training_store,
    crop_video_frame,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_ATTRS_PATH = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "nov_2026_acquisition_crop_run_attrs_v1"
    / "crop_run_attributes.json"
)
STAMPED_ATTRS = ("roi_pixel_contract", "roi_pixel_contract_name")
# Stamped by the writer since 2026-12-23 on every run, named or not.
COMPRESSION_ATTR = "source_crop_compression"
REAL_CQP_SUMMARY = json.loads(
    (REPO_ROOT / "tests" / "fixtures" / "orange_crop_summary_cqp29_2026_12_07_v1"
     / "crop_external_summary.json").read_text(encoding="utf-8")
)
CANONICAL = orange_mono_pynvvc_luma_pixel_contract(
    source_pixels=SOURCE_PIXELS_ACQUISITION_CROP_VIDEO
)


def _real_attrs() -> dict:
    return json.loads(REAL_ATTRS_PATH.read_text(encoding="utf-8"))


def _run(built) -> zarr.Group:
    root = zarr.open_group(str(built.store), mode="r", use_consolidated=False)
    return root[f"crop_runs/{built.crop_run}"]


def _assert_store_validates(built) -> None:
    run = _run(built)
    validate_sampled_acquisition_crop_hybrid_materialization(run)
    bound = bind_training_crop_materialization(built.store, run_id=built.crop_run)
    assert dict(bound.binding) == build_training_crop_materialization_binding(run)
    composition = bind_training_dataset_composition(
        built.store,
        crop_run_id=built.crop_run,
        detect_run_id=built.detect_run,
        refined_run_id=built.refined_run,
    )
    assert composition.crop.binding == bound.binding
    gate_values = {**built.values, probes.GATE_EVIDENCE_KEY: built.gate}
    assert probes.training_store_crop_run(gate_values) == composition.binding["payload_digest"]


def _memory_run(attrs: dict, *, codes: list[int], with_roi_images: bool = True) -> zarr.Group:
    """An in-memory crop run carrying ``attrs`` and the arrays the rule reads."""

    group = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=3)
    group.attrs.update(attrs)
    if with_roi_images:
        group.create_array("roi_images", shape=(len(codes), 4, 4), dtype="uint8")
    group.create_array("pixel_source_codes", data=np.asarray(codes, dtype=np.uint8))
    return group


# --- runs written by the real writer, through the chain's publish_crops command ----


def test_a_lossless_run_without_fallback_rows_is_named_and_stamped(
    tmp_path: Path, monkeypatch
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch)
    run = _run(built)

    np.testing.assert_array_equal(run["pixel_source_codes"][:], [0, 0, 0])
    assert authoritative_crop_roi_pixel_contract(run, run_id=built.crop_run) == CANONICAL
    assert CANONICAL["name"] == ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME
    # The declaration agrees with the resolver.
    assert dict(run.attrs["roi_pixel_contract"]) == CANONICAL
    assert run.attrs["roi_pixel_contract_name"] == ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME
    report = acquisition_crop_pixel_contract_evidence(run)
    assert report["verdict"] == "named" and report["unnamed_reasons"] == []
    assert report["source_compression"] == "lossless"
    assert (report["row_count"], report["fallback_row_count"]) == (3, 0)
    # The stored pixels are the crop-video frames the decoder returned.
    video_rows = np.asarray(run["source_crop_video_frame_indices"][:])
    for row, frame in enumerate(video_rows.tolist()):
        np.testing.assert_array_equal(run["roi_images"][row], crop_video_frame(frame))
    _assert_store_validates(built)
    # The stamped attrs are outside the materialization binding.
    binding = dict(run.attrs[TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE])
    assert ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME not in json.dumps(binding)


def test_a_run_with_a_fallback_row_is_unnamed_and_not_stamped(
    tmp_path: Path, monkeypatch
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, fallback_row=True)
    run = _run(built)

    codes = np.asarray(run["pixel_source_codes"][:])
    assert np.any(codes == 1) and np.any(codes == 0)
    assert authoritative_crop_roi_pixel_contract(run, run_id=built.crop_run) is None
    report = acquisition_crop_pixel_contract_evidence(run)
    assert report["verdict"] == "fallback_row"
    assert report["unnamed_reasons"] == ["fallback_row"]
    assert report["missing"] == [] and report["conflicting"] == []
    assert report["source_compression"] == "lossless"
    assert report["fallback_row_count"] == int(np.count_nonzero(codes == 1))
    for attr in STAMPED_ATTRS:
        assert attr not in run.attrs
    _assert_store_validates(built)


def test_an_admitted_constant_qp_run_is_named_with_its_compression_recorded(
    tmp_path: Path, monkeypatch
) -> None:
    # Reverses #643, which left constant-QP runs unnamed: maintainer decision
    # 2026-12-23, the name describes the pixel representation and the
    # compression is provenance recorded beside it.
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, lossy_qp=29)
    run = _run(built)

    assert run.attrs["source_pixels"] == "cqp_acquisition_crop_or_explicit_full_frame_fallback"
    np.testing.assert_array_equal(run["pixel_source_codes"][:], [0, 0, 0])
    assert authoritative_crop_roi_pixel_contract(run, run_id=built.crop_run) == CANONICAL
    assert dict(run.attrs["roi_pixel_contract"]) == CANONICAL
    assert run.attrs["roi_pixel_contract_name"] == ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME
    # The compression record is the owner function's output for the real summary.
    record = dict(run.attrs[COMPRESSION_ATTR])
    owner = classify_crop_summary(REAL_CQP_SUMMARY)
    assert {k: v for k, v in record.items() if k not in ("summary_path", "summary_sha256")} == owner
    assert owner == {"rule": "palette.orange_crop_cqp_gop1.v1",
                     "profile_name": "external_crop_hevc_cqp_gop1",
                     "tuning": "hq", "qp": 29, "lossless": False}
    assert record["summary_path"] == run.attrs["acquisition_crop_summary_path"]
    assert record["summary_sha256"] == run.attrs["acquisition_crop_summary_sha256"]
    report = acquisition_crop_pixel_contract_evidence(run)
    assert report["verdict"] == "named"
    assert report["source_compression"] == "constant_qp" and report["constant_qp"] == 29
    # The paired reader gives the contract and the compression together.
    paired = crop_run_pixel_source(run, run_id=built.crop_run)
    assert paired["contract"] == CANONICAL and paired["unnamed_reason"] is None
    assert {k: paired["compression"][k] for k in
            ("status", "kind", "rule", "codec", "profile_name", "tuning", "qp",
             "resolved_gop_length")} == {
        "status": "recorded", "kind": "constant_qp",
        "rule": "palette.orange_crop_cqp_gop1.v1", "codec": "hevc",
        "profile_name": "external_crop_hevc_cqp_gop1", "tuning": "hq", "qp": 29,
        "resolved_gop_length": 1,
    }
    _assert_store_validates(built)


def test_lossless_and_constant_qp_runs_share_the_name_but_not_the_compression(
    tmp_path: Path, monkeypatch
) -> None:
    lossless = _run(build_acquisition_crop_training_store(tmp_path / "a", monkeypatch))
    constant = _run(build_acquisition_crop_training_store(tmp_path / "b", monkeypatch, lossy_qp=29))
    a = crop_run_pixel_source(lossless, run_id=CROP_RUN)
    b = crop_run_pixel_source(constant, run_id=CROP_RUN)

    assert a["contract"] == b["contract"] == CANONICAL
    assert (a["compression"]["kind"], a["compression"]["rule"], a["compression"]["qp"]) == (
        "lossless", "palette.orange_crop_lossless.v1", 0)
    assert (b["compression"]["kind"], b["compression"]["rule"], b["compression"]["qp"]) == (
        "constant_qp", "palette.orange_crop_cqp_gop1.v1", 29)


def _strip_stamped_attrs(built) -> None:
    """Make the run what the writer wrote before 2026-12-23: no stamped pixel
    contract and no stamped compression record."""

    root = zarr.open_group(str(built.store), mode="r+", use_consolidated=False)
    run = root[f"crop_runs/{built.crop_run}"]
    for attr in (*STAMPED_ATTRS, COMPRESSION_ATTR):
        del run.attrs[attr]
    zarr.consolidate_metadata(str(built.store))


def test_an_old_shape_run_resolves_to_the_contract_and_still_validates(
    tmp_path: Path, monkeypatch
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch)
    stamped_binding = dict(_run(built).attrs[TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE])
    _strip_stamped_attrs(built)
    run = _run(built)

    # The attribute keys the 16 real November runs carry, plus the code-map
    # version every run written since 2026-12-23 declares (v2).
    assert set(run.attrs) == set(_real_attrs()) | {"pixel_source_code_map_version"}
    assert authoritative_crop_roi_pixel_contract(run, run_id=built.crop_run) == CANONICAL
    # Same binding bytes with or without the stamp.
    assert build_training_crop_materialization_binding(run) == stamped_binding
    _assert_store_validates(built)


def test_an_old_shape_constant_qp_run_resolves_from_its_encoder_contract(
    tmp_path: Path, monkeypatch
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, lossy_qp=29)
    stamped_binding = dict(_run(built).attrs[TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE])
    _strip_stamped_attrs(built)
    run = _run(built)

    assert COMPRESSION_ATTR not in run.attrs
    assert authoritative_crop_roi_pixel_contract(run, run_id=built.crop_run) == CANONICAL
    compression = crop_run_source_compression(run)
    assert compression["recorded_by"] == ["acquisition_encoder_contract"]
    assert (compression["kind"], compression["qp"]) == ("constant_qp", 29)
    assert build_training_crop_materialization_binding(run) == stamped_binding
    _assert_store_validates(built)


@pytest.mark.parametrize(
    "case",
    ["qp above range", "qp zero", "wrong profile", "wrong rule", "gop not 1",
     "encoder qp disagrees", "rate control not cqp", "source_pixels says lossless"],
)
def test_a_constant_qp_run_outside_the_admitted_rule_is_unnamed(
    tmp_path: Path, monkeypatch, case: str
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, lossy_qp=29)
    attrs = copy.deepcopy(dict(_run(built).attrs))
    for attr in (*STAMPED_ATTRS, COMPRESSION_ATTR):
        attrs.pop(attr)
    encoder_contract = attrs["acquisition_encoder_contract"]
    encoder, record = encoder_contract["encoder"], encoder_contract["crop_compression"]
    if case == "qp above range":
        record["qp"] = encoder["qp"] = 52
    elif case == "qp zero":
        record["qp"] = encoder["qp"] = 0
    elif case == "wrong profile":
        record["profile_name"] = encoder["profile_name"] = "external_crop_hevc_vbr"
    elif case == "wrong rule":
        record["rule"] = "palette.orange_crop_cqp_gop1.v2"
    elif case == "gop not 1":
        encoder["resolved_gop_length"] = 25
    elif case == "encoder qp disagrees":
        encoder["qp"] = 30
    elif case == "rate control not cqp":
        encoder["rate_control_strategy"] = "vbr"
    elif case == "source_pixels says lossless":
        attrs["source_pixels"] = "lossless_acquisition_crop_or_explicit_full_frame_fallback"
    run = _memory_run(attrs, codes=[0, 0, 0])

    report = acquisition_crop_pixel_contract_evidence(run)
    expected = (
        "evidence_conflicting" if case == "source_pixels says lossless"
        else "compression_not_admitted"
    )
    assert report["verdict"] == expected
    assert authoritative_crop_roi_pixel_contract(run, run_id="run") is None
    paired = crop_run_pixel_source(run, run_id="run")
    assert paired["contract"] is None


def test_a_constant_qp_run_with_a_fallback_row_stays_unnamed(
    tmp_path: Path, monkeypatch
) -> None:
    built = build_acquisition_crop_training_store(
        tmp_path, monkeypatch, lossy_qp=29, fallback_row=True
    )
    run = _run(built)
    report = acquisition_crop_pixel_contract_evidence(run)

    assert report["unnamed_reasons"] == ["fallback_row"]
    assert report["source_compression"] == "constant_qp"
    assert authoritative_crop_roi_pixel_contract(run, run_id=built.crop_run) is None
    for attr in STAMPED_ATTRS:
        assert attr not in run.attrs
    # The compression is recorded on every run, named or not.
    assert run.attrs[COMPRESSION_ATTR]["rule"] == "palette.orange_crop_cqp_gop1.v1"
    _assert_store_validates(built)


def test_a_stamped_compression_record_must_match_the_encoder_contract(
    tmp_path: Path, monkeypatch
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, lossy_qp=29)
    attrs = copy.deepcopy(dict(_run(built).attrs))
    attrs[COMPRESSION_ATTR]["qp"] = 28
    run = _memory_run(attrs, codes=[0, 0, 0])

    with pytest.raises(ValueError, match="source_crop_compression"):
        authoritative_crop_roi_pixel_contract(run, run_id="run")
    with pytest.raises(ValueError, match="disagrees"):
        crop_run_source_compression(run)


def test_the_real_november_attributes_resolve_to_the_contract() -> None:
    attrs = _real_attrs()
    assert attrs["source_pixels"] == "lossless_acquisition_crop_or_explicit_full_frame_fallback"
    for attr in STAMPED_ATTRS:
        assert attr not in attrs
    run = _memory_run(attrs, codes=[0] * 5)

    report = acquisition_crop_pixel_contract_evidence(run)
    assert report["verdict"] == "named"
    assert all(piece["status"] == "present" for piece in report["pieces"].values())
    assert report["declared_container_color_range"] == "pc"
    assert authoritative_crop_roi_pixel_contract(
        run, run_id="crop_acquisition_384_nov_20261220_v1"
    ) == CANONICAL


# --- what readers do with these runs -----------------------------------------------


@pytest.mark.parametrize("old_shape", [False, True])
def test_readers_serve_the_stored_pixels_under_the_named_contract(
    tmp_path: Path, monkeypatch, old_shape: bool
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch)
    if old_shape:
        _strip_stamped_attrs(built)
    root = zarr.open_group(str(built.store), mode="r", use_consolidated=False)
    run = root[f"crop_runs/{built.crop_run}"]

    source = CropImageSource.open(root, crop_run=built.crop_run, zarr_path=built.store)
    try:
        # Read from roi_images: nothing is decoded again from the crop video.
        assert source.frame_source_kind == "roi_images"
        assert source.roi_read_mode == "materialized_crop_run"
        assert source.roi_pixel_contract == CANONICAL
        np.testing.assert_array_equal(source.read_indices([0, 1, 2]), run["roi_images"][:])
    finally:
        source.close()

    # Work packages compare the reader's contract with the resolver's.
    manifest = tmp_path / "packages" / "rows.json"
    built_package = build_crop_pixel_work_package(
        zarr_path=built.store,
        crop_run=built.crop_run,
        target_crop_rows=[0, 2],
        manifest_path=manifest,
    )
    assert built_package["pixel_contract"] == CANONICAL
    package = open_crop_pixel_work_package(
        manifest, expected_archive_path=built.store, expected_crop_run=built.crop_run
    )
    try:
        np.testing.assert_array_equal(package.pixels[:], run["roi_images"].get_orthogonal_selection(([0, 2], slice(None), slice(None))))
    finally:
        package.close()

    # Consumers that need a signed crop reference still refuse these runs
    # before they reach the pixel contract; the opt-in reference is unchanged.
    with pytest.raises(ValueError, match="explicit compatibility opt-in"):
        build_crop_run_reference(run, run_id=built.crop_run)
    reference = build_crop_run_reference(
        run, run_id=built.crop_run, allow_unversioned_legacy=True
    )
    assert reference["profile"] == CROP_RUN_REFERENCE_UNVERSIONED_LEGACY_PROFILE


def test_a_fallback_run_keeps_the_materialized_reader_contract(
    tmp_path: Path, monkeypatch
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, fallback_row=True)
    root = zarr.open_group(str(built.store), mode="r", use_consolidated=False)
    source = CropImageSource.open(root, crop_run=built.crop_run, zarr_path=built.store)
    try:
        assert source.roi_pixel_contract["name"] == "materialized_legacy_uint8_grayscale"
    finally:
        source.close()


# --- missing or contradicting evidence -----------------------------------------------


def _drop(path: tuple[str, ...]):
    def edit(attrs: dict) -> None:
        node = attrs
        for key in path[:-1]:
            node = node[key]
        node.pop(path[-1])

    return edit


def _set(path: tuple[str, ...], value):
    def edit(attrs: dict) -> None:
        node = attrs
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return edit


_ENCODER = ("acquisition_encoder_contract", "encoder")
_PIXEL = ("acquisition_encoder_contract", "source_pixel_contract")

_M, _C = "missing", "conflicting"
_NOT_ADMITTED, _MISSING, _CONFLICTING = (
    "compression_not_admitted", "evidence_missing", "evidence_conflicting"
)
_ENC = "acquisition_encoder_contract"
_ENC_E = f"{_ENC}.encoder"
_ENC_P = f"{_ENC}.source_pixel_contract"

# case: (edit, piece that must be named, its status, verdict)
_GAPS = {
    "schema missing": (_drop(("training_materialization_schema",)),
                       "training_materialization_schema", _M, _MISSING),
    "artifact class differs": (_set(("artifact_class",), "materialized_crops"),
                               "artifact_class", _C, _CONFLICTING),
    "not materialized": (_set(("crop_storage_mode",), "geometry_only"),
                         "crop_storage_mode", _C, _CONFLICTING),
    "storage mode missing": (_drop(("crop_storage_mode",)), "crop_storage_mode", _M, _MISSING),
    "source_pixels missing": (_drop(("source_pixels",)), "source_pixels", _M, _MISSING),
    "source_pixels is the lossy value": (
        _set(("source_pixels",), "cqp_acquisition_crop_or_explicit_full_frame_fallback"),
        "source_pixels", _C, _CONFLICTING),
    "source_pixels unknown": (_set(("source_pixels",), "acquisition_crop_or_something"),
                              "source_pixels", _C, _CONFLICTING),
    "range missing": (_drop(("source_pixel_range",)), "source_pixel_range", _M, _MISSING),
    "range limited": (_set(("source_pixel_range",), "16_235"), "source_pixel_range", _C, _CONFLICTING),
    "decode backend missing": (_drop(("decode_backend",)), "decode_backend", _M, _MISSING),
    "decode backend not pynvvc": (_set(("decode_backend",), "fake_exact_gop1"),
                                  "decode_backend", _C, _CONFLICTING),
    "no crop rows decoded": (_set(("decode_backend",), "not_run_no_acquisition_rows"),
                             "decode_backend", _C, _CONFLICTING),
    "decode evidence differs": (
        _set(("decode_evidence", "backend"), "pynvvc_luma_exact_gop1_seek_cupy"),
        "decode_evidence.backend", _C, _CONFLICTING),
    "decode evidence missing": (_drop(("decode_evidence",)), "decode_evidence.backend", _M, _MISSING),
    "encoder contract missing": (_drop((_ENC,)), f"{_ENC}.schema_id", _M, _MISSING),
    "encoder schema differs": (_set((_ENC, "schema_id"), "other"), f"{_ENC}.schema_id", _C, _CONFLICTING),
    "crop compression declared": (_set((_ENC, "crop_compression"), {"qp": 29}),
                                  "compression", _C, _NOT_ADMITTED),
    "codec differs": (_set((*_ENCODER, "codec"), "h264"), f"{_ENC_E}.codec", _C, _NOT_ADMITTED),
    "codec missing": (_drop((*_ENCODER, "codec")), f"{_ENC_E}.codec", _M, _NOT_ADMITTED),
    "encoder tuning lossy": (_set((*_ENCODER, "tuning"), "hq"), f"{_ENC_E}.tuning", _C, _NOT_ADMITTED),
    "rate control cqp": (_set((*_ENCODER, "rate_control_strategy"), "cqp"),
                         f"{_ENC_E}.rate_control_strategy", _C, _NOT_ADMITTED),
    "profile differs": (_set((*_ENCODER, "profile_name"), "external_crop_hevc_cqp_gop1"),
                        f"{_ENC_E}.profile_name", _C, _NOT_ADMITTED),
    "encoder qp nonzero": (_set((*_ENCODER, "qp"), 29), f"{_ENC_E}.qp", _C, _NOT_ADMITTED),
    "encoder qp missing": (_drop((*_ENCODER, "qp")), f"{_ENC_E}.qp", _M, _NOT_ADMITTED),
    "encoder qp as bool": (_set((*_ENCODER, "qp"), False), f"{_ENC_E}.qp", _C, _NOT_ADMITTED),
    "encoder gop not 1": (_set((*_ENCODER, "resolved_gop_length"), 25),
                          f"{_ENC_E}.resolved_gop_length", _C, _NOT_ADMITTED),
    "encoder gop missing": (_drop((*_ENCODER, "resolved_gop_length")),
                            f"{_ENC_E}.resolved_gop_length", _M, _NOT_ADMITTED),
    "encoder resizes": (_set((*_ENCODER, "resize_enabled"), True),
                        f"{_ENC_E}.resize_enabled", _C, _CONFLICTING),
    "encoder source format differs": (_set((*_ENCODER, "source_format"), "mono16"),
                                      f"{_ENC_E}.source_format", _C, _CONFLICTING),
    "pixel contract id differs": (_set((*_PIXEL, "id"), "orange.crop.mono16.v1"),
                                  f"{_ENC_P}.id", _C, _CONFLICTING),
    "pixel contract id missing": (_drop((*_PIXEL, "id")), f"{_ENC_P}.id", _M, _MISSING),
    "pixel value range differs": (_set((*_PIXEL, "value_range"), "16_235"),
                                  f"{_ENC_P}.value_range", _C, _CONFLICTING),
    "pixel verification missing": (_drop(("pixel_verification",)), "pixel_verification", _M, _MISSING),
    "pixel verification differs": (_set(("pixel_verification",), "sampled_rows_v1"),
                                   "pixel_verification", _C, _CONFLICTING),
    "code map missing": (_drop(("pixel_source_code_map",)), "pixel_source_code_map", _M, _MISSING),
    "code map differs": (
        _set(("pixel_source_code_map",),
             {"0": "acquisition_crop_video", "1": "sampled_images_full_fallback"}),
        "pixel_source_code_map", _C, _CONFLICTING),
}


@pytest.mark.parametrize("case", sorted(_GAPS))
def test_missing_or_contradicting_evidence_is_never_named_and_says_why(case: str) -> None:
    edit, piece, status, verdict = _GAPS[case]
    attrs = copy.deepcopy(_real_attrs())
    edit(attrs)
    run = _memory_run(attrs, codes=[0, 0, 0])

    report = acquisition_crop_pixel_contract_evidence(run)
    assert report["pieces"][piece]["status"] == status
    assert piece in report[status]
    assert report["verdict"] == verdict
    assert report["contract_name"] is None
    assert authoritative_crop_roi_pixel_contract(run, run_id="run") is None
    # A declaration on such a run is refused, and the refusal names the piece.
    attrs["roi_pixel_contract_name"] = ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME
    with pytest.raises(ValueError, match=f"verdict {verdict}.*{piece}"):
        authoritative_crop_roi_pixel_contract(_memory_run(attrs, codes=[0, 0, 0]), run_id="run")


def test_a_run_of_this_provider_with_nothing_but_its_provider_lists_every_piece_missing() -> None:
    run = _memory_run(
        {"training_materialization_provider": "sampled_acquisition_crop_video_hybrid"},
        codes=[0],
    )
    report = acquisition_crop_pixel_contract_evidence(run)

    assert report["verdict"] == "evidence_missing"
    assert {
        "artifact_class", "source_pixels", "source_pixel_range", "decode_backend",
        f"{_ENC_E}.codec", f"{_ENC_E}.qp", f"{_ENC_E}.tuning",
        f"{_ENC_E}.resolved_gop_length", f"{_ENC_P}.id", "pixel_verification",
        "pixel_source_code_map",
    } <= set(report["missing"])
    assert authoritative_crop_roi_pixel_contract(run, run_id="run") is None


@pytest.mark.parametrize(
    "codes, with_roi_images, verdict, fallback_rows",
    [
        ([0, 1, 0], True, "fallback_row", 1),
        ([1, 1, 1], True, "fallback_row", 3),
        ([0, 2, 0], True, "evidence_conflicting", None),
        ([0, 0, 0], False, "evidence_missing", None),
    ],
)
def test_rows_that_are_not_all_crop_video_are_never_named(
    codes: list[int], with_roi_images: bool, verdict: str, fallback_rows: int | None
) -> None:
    run = _memory_run(_real_attrs(), codes=codes, with_roi_images=with_roi_images)

    report = acquisition_crop_pixel_contract_evidence(run)
    assert report["verdict"] == verdict
    assert report["fallback_row_count"] == fallback_rows
    assert report["source_compression"] == "lossless"
    assert authoritative_crop_roi_pixel_contract(run, run_id="run") is None


def test_fallback_unadmitted_compression_and_missing_evidence_are_told_apart() -> None:
    # #643 called the second case lossy_source; an admitted constant-QP source
    # is now named, so only a compression outside both rules is refused.
    not_admitted = copy.deepcopy(_real_attrs())
    not_admitted["acquisition_encoder_contract"]["encoder"]["qp"] = 29
    missing = {k: v for k, v in _real_attrs().items() if k != "decode_backend"}
    reports = {
        "fallback": acquisition_crop_pixel_contract_evidence(_memory_run(_real_attrs(), codes=[0, 1])),
        "not_admitted": acquisition_crop_pixel_contract_evidence(_memory_run(not_admitted, codes=[0, 1])),
        "missing": acquisition_crop_pixel_contract_evidence(_memory_run(missing, codes=[0, 0])),
    }
    assert reports["fallback"]["unnamed_reasons"] == ["fallback_row"]
    assert reports["not_admitted"]["unnamed_reasons"] == [
        "compression_not_admitted", "evidence_conflicting", "fallback_row"]
    assert reports["not_admitted"]["source_compression"] == "unknown"
    assert reports["missing"]["unnamed_reasons"] == ["evidence_missing"]
    assert reports["missing"]["missing"] == ["decode_backend"]
    assert len({report["verdict"] for report in reports.values()}) == 3


def test_codes_must_be_one_uint8_per_stored_row() -> None:
    group = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=3)
    group.attrs.update(_real_attrs())
    group.create_array("roi_images", shape=(3, 4, 4), dtype="uint8")
    group.create_array("pixel_source_codes", data=np.zeros(2, dtype=np.uint8))
    assert authoritative_crop_roi_pixel_contract(group, run_id="run") is None

    wide = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=3)
    wide.attrs.update(_real_attrs())
    wide.create_array("roi_images", shape=(3, 4, 4), dtype="uint8")
    wide.create_array("pixel_source_codes", data=np.zeros(3, dtype=np.int16))
    assert authoritative_crop_roi_pixel_contract(wide, run_id="run") is None

    absent = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=3)
    absent.attrs.update(_real_attrs())
    absent.create_array("roi_images", shape=(3, 4, 4), dtype="uint8")
    assert authoritative_crop_roi_pixel_contract(absent, run_id="run") is None


def test_the_cupy_host_copy_of_the_same_decode_is_named() -> None:
    attrs = _real_attrs()
    attrs["decode_backend"] = "pynvvc_luma_exact_gop1_seek_cupy"
    attrs["decode_evidence"]["backend"] = "pynvvc_luma_exact_gop1_seek_cupy"
    run = _memory_run(attrs, codes=[0, 0])

    assert authoritative_crop_roi_pixel_contract(run, run_id="run") == CANONICAL


def test_a_declaration_must_agree_with_the_evidence() -> None:
    named = _real_attrs()
    named["roi_pixel_contract"] = CANONICAL
    named["roi_pixel_contract_name"] = CANONICAL["name"]
    assert authoritative_crop_roi_pixel_contract(
        _memory_run(named, codes=[0, 0]), run_id="run"
    ) == CANONICAL
    # A JSON-string declaration of the same contract is the same declaration.
    as_text = {**named, "roi_pixel_contract": json.dumps(CANONICAL)}
    assert authoritative_crop_roi_pixel_contract(
        _memory_run(as_text, codes=[0, 0]), run_id="run"
    ) == CANONICAL

    other_contract = {**named, "roi_pixel_contract": orange_mono_pynvvc_luma_hybrid_pixel_contract()}
    with pytest.raises(ValueError, match="differs from the crop-video PyNvVC luma contract"):
        authoritative_crop_roi_pixel_contract(_memory_run(other_contract, codes=[0]), run_id="run")
    other_name = {**named, "roi_pixel_contract_name": "orange_mono_pynvvc_luma_hybrid_uint8_v1"}
    with pytest.raises(ValueError, match="declares roi_pixel_contract_name"):
        authoritative_crop_roi_pixel_contract(_memory_run(other_name, codes=[0]), run_id="run")
    # A name the evidence does not support (a fallback row) is refused.
    with pytest.raises(ValueError, match="evidence does not establish"):
        authoritative_crop_roi_pixel_contract(_memory_run(named, codes=[0, 1]), run_id="run")
    # source_pixels naming constant QP over a lossless encoder contradicts itself.
    contradicting = {**named, "source_pixels": "cqp_acquisition_crop_or_explicit_full_frame_fallback"}
    with pytest.raises(ValueError, match="evidence does not establish"):
        authoritative_crop_roi_pixel_contract(_memory_run(contradicting, codes=[0]), run_id="run")
    # A compression outside both admitted rules is refused too.
    unadmitted = copy.deepcopy(named)
    unadmitted["acquisition_encoder_contract"]["encoder"]["qp"] = 29
    with pytest.raises(ValueError, match="verdict compression_not_admitted"):
        authoritative_crop_roi_pixel_contract(_memory_run(unadmitted, codes=[0]), run_id="run")
    # The reader refuses the same contradiction rather than reporting it.
    with pytest.raises(ValueError, match="evidence does not establish"):
        sampled_acquisition_crop_roi_pixel_contract(_memory_run(named, codes=[1]))


# --- every other crop run resolves as before ---------------------------------------


def test_runs_of_other_providers_are_not_touched_by_this_rule() -> None:
    attrs = _real_attrs()
    # Without the provider, the same evidence names nothing (as on main).
    no_provider = {key: value for key, value in attrs.items()
                   if key != "training_materialization_provider"}
    assert authoritative_crop_roi_pixel_contract(
        _memory_run(no_provider, codes=[0]), run_id="run"
    ) is None
    full_frame = {**attrs, "training_materialization_provider": "sampled_training_images_full"}
    assert authoritative_crop_roi_pixel_contract(
        _memory_run(full_frame, codes=[0]), run_id="run"
    ) is None
    # Even a stray declaration on another provider's run is not judged here.
    assert sampled_acquisition_crop_roi_pixel_contract(
        _memory_run({**full_frame, "roi_pixel_contract_name": "x"}, codes=[0])
    ) is None


def test_the_two_existing_source_profiles_take_precedence_unchanged() -> None:
    # A run that declares the acquisition crop-video source keeps that branch,
    # whatever else it carries.
    acquisition = {**_real_attrs(), "source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO}
    assert authoritative_crop_roi_pixel_contract(
        _memory_run(acquisition, codes=[1]), run_id="run"
    ) == CANONICAL
    hybrid_contract = orange_mono_pynvvc_luma_hybrid_pixel_contract()
    hybrid = {
        **_real_attrs(),
        "source_pixels": SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
        "roi_pixel_contract": hybrid_contract,
    }
    assert authoritative_crop_roi_pixel_contract(
        _memory_run(hybrid, codes=[0]), run_id="run"
    ) == hybrid_contract


# --- the one compression reader, for every kind of crop run ------------------------


def _export_record(summary: dict) -> dict:
    """What export_acquisition_crop_pose_training_zarr.crop_source_compression
    records: the owner's classification plus the summary path and SHA-256."""

    return {**classify_crop_summary(summary), "summary_path": "/rec/summary.json",
            "summary_sha256": "0" * 64}


def test_the_reader_reads_older_export_records_of_either_compression() -> None:
    lossless_summary = {"tuning": "lossless", "video_metadata": {"encoder": {"tuning": "lossless"}}}
    for summary, kind, qp in ((REAL_CQP_SUMMARY, "constant_qp", 29), (lossless_summary, "lossless", None)):
        run = _memory_run(
            {"source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO,
             "roi_pixel_contract_name": ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME,
             "source_crop_compression": _export_record(summary)},
            codes=[0],
        )
        compression = crop_run_source_compression(run)
        assert compression["status"] == "recorded"
        assert compression["recorded_by"] == ["source_crop_compression"]
        assert (compression["kind"], compression["qp"]) == (kind, qp)
        # Those exports record no encoder block: codec and GOP stay unrecorded.
        assert compression["codec"] is None and compression["resolved_gop_length"] is None
        assert compression["summary_sha256"] == "0" * 64


def test_the_reader_says_unknown_when_nothing_is_recorded() -> None:
    # An analysis acquisition crop-video run records no compression.
    run = _memory_run({"source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO}, codes=[0])
    compression = crop_run_source_compression(run)

    assert (compression["status"], compression["kind"], compression["rule"]) == (
        "not_recorded", "unknown", None)
    # The bare resolver keeps naming it; the paired reader does not.
    assert authoritative_crop_roi_pixel_contract(run, run_id="run") == CANONICAL
    paired = crop_run_pixel_source(run, run_id="run")
    assert paired["contract"] is None
    assert paired["unnamed_reason"] == "compression_not_recorded"


def test_the_reader_refuses_a_record_outside_the_admitted_rules() -> None:
    bad = _export_record(REAL_CQP_SUMMARY)
    bad["qp"] = 60
    run = _memory_run({"source_crop_compression": bad}, codes=[0])
    compression = crop_run_source_compression(run)

    assert compression["status"] == "not_admitted" and compression["kind"] == "unknown"
    assert "palette.orange_crop_cqp_gop1.v1" in compression["refusal"]


# --- the keypoint export names old and stamped runs alike ---------------------------


def test_keypoint_export_names_old_shape_and_stamped_runs_alike(
    tmp_path: Path, monkeypatch
) -> None:
    from fisheye.utils.export_keypoint_training_zarr import _resolve_roi_pixel_contract

    stamped = build_acquisition_crop_training_store(tmp_path / "a", monkeypatch, lossy_qp=29)
    old = build_acquisition_crop_training_store(tmp_path / "b", monkeypatch)
    _strip_stamped_attrs(old)

    for built in (stamped, old):
        contract, name = _resolve_roi_pixel_contract(_run(built))
        assert name == ORANGE_MONO_PYNVVC_LUMA_CONTRACT_NAME
        assert contract == CANONICAL


def test_keypoint_export_resolution_is_unchanged_for_every_other_run() -> None:
    from fisheye.utils.export_keypoint_training_zarr import _resolve_roi_pixel_contract

    declared = {"roi_pixel_contract_name": "orange_mono_pynvvc_luma_hybrid_uint8_v1"}
    assert _resolve_roi_pixel_contract(_memory_run(declared, codes=[0])) == (
        None, "orange_mono_pynvvc_luma_hybrid_uint8_v1")
    # An acquisition crop-video run without a declared name is not resolved here.
    bare = {"source_pixels": SOURCE_PIXELS_ACQUISITION_CROP_VIDEO}
    assert _resolve_roi_pixel_contract(_memory_run(bare, codes=[0])) == (None, None)
    # Another training provider keeps the binding-derived name.
    binding = {"payload": {"schema_id": "palette.training_crop_materialization_binding",
                           "schema_version": 1,
                           "array_declarations": {"roi_images": {"dtype": "|u1", "shape": [1, 4, 4]}}},
               "payload_digest": "d" * 64}
    full_frame = {"training_materialization_provider": "sampled_training_images_full",
                  "training_crop_materialization_binding": binding}
    contract, name = _resolve_roi_pixel_contract(_memory_run(full_frame, codes=[0]))
    assert name == "palette_training_crop_materialization_gray_uint8_v1"
    assert contract["source_binding_digest"] == "d" * 64


# --- version 2 of the per-row pixel source code map ---------------------------------

V1_MAP = {"0": "acquisition_crop_video_lossless", "1": "sampled_images_full_fallback"}
V2_MAP = {"0": "acquisition_crop_video", "1": "sampled_images_full_fallback"}


@pytest.mark.parametrize("lossy_qp", [None, 29])
def test_new_runs_carry_the_v2_code_map_whatever_their_compression(
    tmp_path: Path, monkeypatch, lossy_qp
) -> None:
    built = build_acquisition_crop_training_store(tmp_path, monkeypatch, lossy_qp=lossy_qp)
    run = _run(built)

    assert dict(run.attrs["pixel_source_code_map"]) == V2_MAP
    assert run.attrs["pixel_source_code_map_version"] == 2
    assert declared_pixel_source_code_map(run.attrs) == (2, V2_MAP)
    # The row signatures bind the v2 map and its version.
    context = run.attrs["source_row_signature_spec"]["compatibility_context"]
    assert context["pixel_source_code_map"] == V2_MAP
    assert context["pixel_source_code_map_version"] == 2
    report = acquisition_crop_pixel_contract_evidence(run)
    assert report["verdict"] == "named" and report["pixel_source_code_map_version"] == 2
    _assert_store_validates(built)


def test_a_v1_run_resolves_and_reads_exactly_as_before() -> None:
    attrs = _real_attrs()
    assert attrs["pixel_source_code_map"] == V1_MAP
    assert "pixel_source_code_map_version" not in attrs
    run = _memory_run(attrs, codes=[0] * 4)

    assert declared_pixel_source_code_map(run.attrs) == (1, V1_MAP)
    report = acquisition_crop_pixel_contract_evidence(run)
    assert report["verdict"] == "named" and report["pixel_source_code_map_version"] == 1
    assert "pixel_source_code_map_version" not in report["pieces"]
    assert authoritative_crop_roi_pixel_contract(run, run_id="run") == CANONICAL
    # The v1 label says "lossless"; the compression is read from the encoder
    # contract, never from that label.
    assert crop_run_source_compression(run)["kind"] == "lossless"
    v1_cqp = copy.deepcopy(attrs)
    v1_cqp["source_pixels"] = "cqp_acquisition_crop_or_explicit_full_frame_fallback"
    v1_cqp["acquisition_encoder_contract"]["crop_compression"] = {
        "rule": "palette.orange_crop_cqp_gop1.v1", "profile_name": "external_crop_hevc_cqp_gop1",
        "tuning": "hq", "qp": 29}
    v1_cqp["acquisition_encoder_contract"]["encoder"].update(
        tuning="hq", rate_control_strategy="cqp", profile_name="external_crop_hevc_cqp_gop1", qp=29)
    assert crop_run_source_compression(_memory_run(v1_cqp, codes=[0]))["kind"] == "constant_qp"


def test_the_materialization_validator_takes_either_version_by_its_declaration(
    tmp_path: Path, monkeypatch
) -> None:
    from fisheye.shared.zarr.training_crop_materialization import (
        TrainingCropMaterializationError,
    )

    built = build_acquisition_crop_training_store(tmp_path, monkeypatch)
    root = zarr.open_group(str(built.store), mode="r+", use_consolidated=False)
    run = root[f"crop_runs/{built.crop_run}"]
    validate_sampled_acquisition_crop_hybrid_materialization(run)  # v2, declared

    # A run as main wrote it: the v1 map and no version attr.
    del run.attrs["pixel_source_code_map_version"]
    run.attrs["pixel_source_code_map"] = V1_MAP
    validate_sampled_acquisition_crop_hybrid_materialization(run)

    for version, code_map in ((3, V2_MAP), ("2", V2_MAP), (True, V1_MAP), (2, V1_MAP), (None, V2_MAP)):
        if version is None:
            run.attrs.pop("pixel_source_code_map_version", None)
        else:
            run.attrs["pixel_source_code_map_version"] = version
        run.attrs["pixel_source_code_map"] = code_map
        with pytest.raises(TrainingCropMaterializationError, match="pixel_source_code_map"):
            validate_sampled_acquisition_crop_hybrid_materialization(run)


@pytest.mark.parametrize(
    "version, code_map",
    [(3, V2_MAP), ("2", V2_MAP), (True, V1_MAP), (1.0, V1_MAP), (2, V1_MAP), (None, V2_MAP)],
)
def test_an_unknown_or_mismatched_code_map_version_is_refused_by_name(version, code_map) -> None:
    attrs = {**_real_attrs(), "pixel_source_code_map": code_map}
    if version is not None:
        attrs["pixel_source_code_map_version"] = version
    run = _memory_run(attrs, codes=[0, 0])

    with pytest.raises(PixelSourceCodeMapError, match="pixel_source_code_map"):
        declared_pixel_source_code_map(run.attrs)
    report = acquisition_crop_pixel_contract_evidence(run)
    assert "pixel_source_code_map" in report["conflicting"]
    assert report["pixel_source_code_map_version"] is None
    assert authoritative_crop_roi_pixel_contract(run, run_id="run") is None


@pytest.mark.parametrize("version", [1, 2])
def test_fallback_rows_count_the_same_under_both_versions(version: int) -> None:
    attrs = _real_attrs()
    if version == 2:
        attrs.update(pixel_source_code_map=V2_MAP, pixel_source_code_map_version=2)
    report = acquisition_crop_pixel_contract_evidence(_memory_run(attrs, codes=[0, 1, 1, 0]))

    assert (report["row_count"], report["fallback_row_count"]) == (4, 2)
    assert report["verdict"] == "fallback_row"
