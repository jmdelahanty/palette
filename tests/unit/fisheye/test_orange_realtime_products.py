"""Orange realtime products: declaration, model blocks and v2 event logs.

The fixture is cut from the reference delivery d830510c (camera 2010093): the
session_header plus three frame lines of each v2 log, with its declaration
rewritten for those three frames.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from fisheye.shared import orange_realtime_products as rp

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "orange_realtime_products_v2"
CAMERA = "2010093"
LOGS = {"detections": "Cam2010093_yolo_events.jsonl", "pose": "Cam2010093_pose_events.jsonl"}


def _copy(tmp_path: Path) -> Path:
    return Path(shutil.copytree(FIXTURE, tmp_path / "fixture"))


def _block(root: Path) -> dict:
    return json.loads((root / "realtime_products.json").read_text())


def _models(root: Path) -> dict:
    return json.loads((root / "models.json").read_text())[CAMERA]


def _recording_id(root: Path) -> str:
    return json.loads((root / LOGS["detections"]).read_text().splitlines()[0])["recording_id"]


def _check(root: Path, product: str, *, declared: dict | None = None) -> rp.EventLogSummary:
    block = _block(root)
    declared = declared or block["cameras"][CAMERA][product]
    summary = rp.scan_event_log(
        root / LOGS[product], product=product,
        line_schema_version=declared["line_schema"]["schema_version"],
    )
    rp.check_product(
        product, declared, summary, camera_serial=CAMERA, recording_id=_recording_id(root),
        snapshot_model_digests=rp.model_digests(_models(root)[rp.PRODUCT_MODEL_KEY[product]]),
    )
    return summary


def _rewrite_line(path: Path, index: int, change) -> None:
    lines = path.read_text().splitlines()
    line = json.loads(lines[index])
    change(line)
    lines[index] = json.dumps(line, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n")


def test_the_reference_declaration_validates_and_names_its_cameras(tmp_path):
    root = _copy(tmp_path)
    session = {"realtime_products": _block(root)}
    assert rp.realtime_products_declaration(session, cameras=[CAMERA])["schema_id"] == rp.REALTIME_PRODUCTS_SCHEMA_ID
    assert rp.realtime_products_declaration({}, cameras=[CAMERA]) is None
    with pytest.raises(rp.RealtimeProductsError, match="declares cameras"):
        rp.realtime_products_declaration(session, cameras=[CAMERA, "2010094"])


def test_a_malformed_declaration_is_refused(tmp_path):
    block = _block(_copy(tmp_path))
    block["cameras"][CAMERA]["detections"]["unexpected"] = 1
    with pytest.raises(rp.RealtimeProductsError, match="violates its schema"):
        rp.realtime_products_declaration({"realtime_products": block}, cameras=[CAMERA])


def test_model_blocks_validate_against_the_newest_pinned_schema(tmp_path):
    models = _models(_copy(tmp_path))
    assert rp.model_block_schema("detect", models["detect"]) == "detect_model_v1"
    assert rp.model_block_schema("pose", models["pose"]) == "pose_model_v2"
    assert rp.model_block_schema("detect", {"enabled": True}) is None
    assert rp.model_digests(models["detect"])["engine_sha256"].startswith("479e82d2")


@pytest.mark.parametrize("product", rp.PRODUCTS)
def test_every_v2_line_validates_and_matches_the_declaration(tmp_path, product):
    summary = _check(_copy(tmp_path), product)
    assert summary.validation == "every_line_v2"
    assert (summary.frame_rows, summary.header_rows) == (3, 1)
    assert (summary.first_recording_frame_id, summary.last_recording_frame_id) == (1, 3)
    assert summary.rows_by_kind == {"result": 3, "no_result": 0, "failed": 0, "other": 0}


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("row_count", 4, "declared row_count 4 but the log has 3"),
        ("last_recording_frame_id", 4, "declared last_recording_frame_id"),
        ("rows_by_kind", {"result": 2, "no_result": 0, "failed": 1, "other": 0}, "declared rows_by_kind"),
        ("header_rows", 0, "declared header_rows 0"),
    ],
)
def test_a_declaration_that_disagrees_with_its_log_is_refused(tmp_path, field, value, message):
    root = _copy(tmp_path)
    declared = _block(root)["cameras"][CAMERA]["detections"]
    declared[field] = value
    with pytest.raises(rp.RealtimeProductsError, match=message):
        _check(root, "detections", declared=declared)


def test_a_model_ref_that_disagrees_with_the_snapshot_is_refused(tmp_path):
    root = _copy(tmp_path)
    declared = _block(root)["cameras"][CAMERA]["pose"]
    declared["model_ref"]["engine_sha256"] = "0" * 64
    with pytest.raises(rp.RealtimeProductsError, match="model_ref engine_sha256"):
        _check(root, "pose", declared=declared)


@pytest.mark.parametrize(
    ("index", "change", "message"),
    [
        (2, lambda line: line.update(event_sequence=5), "event_sequence 5 is not 2"),
        (3, lambda line: line["frame"].update(recording_frame_id=2), "does not increase"),
        (1, lambda line: line.update(unexpected=True), "violates yolo_event_v2"),
        (0, lambda line: line.update(event_kind="yolo_result"), "violates yolo_event_v2|first line is not a session_header"),
    ],
)
def test_a_bad_v2_line_is_refused(tmp_path, index, change, message):
    root = _copy(tmp_path)
    _rewrite_line(root / LOGS["detections"], index, change)
    with pytest.raises(rp.RealtimeProductsError, match=message):
        rp.scan_event_log(root / LOGS["detections"], product="detections", line_schema_version=2)


def test_a_header_for_another_camera_is_refused(tmp_path):
    root = _copy(tmp_path)
    block = _block(root)
    summary = rp.scan_event_log(root / LOGS["pose"], product="pose", line_schema_version=2)
    with pytest.raises(rp.RealtimeProductsError, match="another camera or recording"):
        rp.check_product(
            "pose", block["cameras"][CAMERA]["pose"], summary, camera_serial=CAMERA,
            recording_id="some_other_recording",
            snapshot_model_digests=rp.model_digests(_models(root)["pose"]),
        )


def test_a_v1_log_is_counted_not_validated(tmp_path):
    log = tmp_path / "Cam1_yolo_events.jsonl"
    log.write_text('{"anything": 1}\n{"anything": 2}\n')
    summary = rp.scan_event_log(log, product="detections", line_schema_version=1)
    assert (summary.validation, summary.frame_rows, summary.header_rows) == ("file_level_v1", 2, 0)


def test_pinned_schemas_detect_drift(monkeypatch):
    rp._validator.cache_clear()
    monkeypatch.setitem(rp._SCHEMAS, "yolo_event_v2", ("orange_yolo_event_v2.schema.json", "0" * 64))
    try:
        with pytest.raises(rp.RealtimeProductsError, match="packaged_contract_drift"):
            rp._validator("yolo_event_v2")
    finally:
        rp._validator.cache_clear()


def _variants(line: dict) -> list[dict]:
    """A valid line and three ways to break it."""

    missing = json.loads(json.dumps(line)); missing.pop("schema_version", None)
    wrong_type = json.loads(json.dumps(line)); wrong_type["camera_serial"] = 2010093
    extra = json.loads(json.dumps(line)); extra["unexpected"] = True
    return [line, missing, wrong_type, extra]


@pytest.mark.parametrize("product", rp.PRODUCTS)
def test_the_compiled_line_validator_agrees_with_the_reference(tmp_path, product):
    pytest.importorskip("jsonschema_rs")
    rp._line_validator.cache_clear()
    name = rp.LINE_SCHEMAS[(product, 2)]
    is_valid, which = rp._line_validator(name)
    assert which == "jsonschema-rs"
    reference = rp._validator(name)
    lines = [json.loads(raw) for raw in (FIXTURE / LOGS[product]).read_text().splitlines()]
    cases = [variant for line in lines for variant in _variants(line)]
    assert [is_valid(case) for case in cases] == [reference.is_valid(case) for case in cases]
    assert sum(not is_valid(case) for case in cases) == 3 * len(lines)


def test_scans_report_their_line_validator_and_fall_back_without_jsonschema_rs(tmp_path, monkeypatch):
    import sys

    root = _copy(tmp_path)
    rp._line_validator.cache_clear()
    fast = rp.scan_event_log(root / LOGS["pose"], product="pose", line_schema_version=2)
    monkeypatch.setitem(sys.modules, "jsonschema_rs", None)
    rp._line_validator.cache_clear()
    try:
        slow = rp.scan_event_log(root / LOGS["pose"], product="pose", line_schema_version=2)
    finally:
        rp._line_validator.cache_clear()
    assert slow.line_validator == "jsonschema"
    assert fast.line_validator in ("jsonschema-rs", "jsonschema")
    assert (fast.frame_rows, fast.rows_by_kind) == (slow.frame_rows, slow.rows_by_kind)


# Detections v5 (Orange ca8c94f9, agent-contracts citrus-orange/target_filter_v1):
# v3 plus an optional target filter and a spatial-mask block of policy v1 or v2.
# Orange writes v5 when the spatial mask or the target filter is on, and never
# wrote v4. No real v5 log exists yet, so these lines are the reference
# fixture's lines carried through v3 (frame.stream_frame_id, no ipc_frame_id)
# into v5 with schema-shaped spatial_mask and target_filter blocks.

_POLICY_GENERATION = 1


def _rim_source(rim_version: int = 3) -> dict:
    return {
        "artifact_id": "dishrim-2010093",
        "artifact_schema_id": "orange.calibration.dish_top_rim_observation",
        "artifact_schema_version": rim_version,
        "artifact_fingerprint": "fp-1",
        "path": "/orange/immutable/observation.json",
        "recording_relative_path": "recording_geometry_assets/cameras/Cam2010093/rim_observation/observation.json",
        "sha256": "sha256:" + "a" * 64,
    }


def _circle(radius: float) -> dict:
    return {"type": "circle", "coordinate_space": "camera_native_pixels", "cx": 2256.0, "cy": 2256.0, "radius": radius}


def _spatial_mask_policy(mode: str = "audit", *, rim_version: int = 3) -> dict:
    """An active orange.analytics.spatial_mask_runtime v2 policy."""

    return {
        "schema_id": "orange.analytics.spatial_mask_runtime",
        "schema_version": 2,
        "mode": mode,
        "camera_serial": CAMERA,
        "arena_id": "arena_1",
        "registration_id": "dailyreg-1",
        "source_raster": {"width": 4512, "height": 4512},
        "input_mask": {"enabled": mode == "gate_and_input_mask", "outside_tensor_value": 0.0,
                       "input_context_outset_px": 40.0, "geometry": _circle(2100.0)},
        "centroid_gate": {"evaluated": True, "enforced": mode != "audit", "geometry": _circle(2060.0)},
        "source": _rim_source(rim_version),
    }


def _target_filter_policy_block(mode: str = "audit") -> dict:
    return {
        "mode": mode,
        "rule_version": 1,
        "policy_generation": _POLICY_GENERATION,
        "config_digest": "sha256:" + "c" * 64,
        "config_hash_hex": "c" * 16,
        "parameters": {
            "target_filter_version": 1,
            "gate_min_mm": 3,
            "max_speed_mm_per_s": 60,
            "relocate_persist_ms": 500,
            "relocate_cluster_mm": 2,
            "candidate_gap_ms": 100,
            "acquire_persist_ms": 200,
            "hold_ms": 1000,
        },
        "registration_id": "dailyreg-1",
        "pixels_per_mm": 45.5,
        "region_count": 1,
        "applied": {
            "gate_min_px": 136.5,
            "max_speed_px_per_ms": 2.73,
            "cluster_px": 91.0,
            "candidate_gap_ns": 100_000_000,
            "relocate_persist_ns": 500_000_000,
            "acquire_persist_ns": 200_000_000,
            "hold_ns": 1_000_000_000,
        },
    }


def _frame_target_filter(line: dict, index: int) -> dict:
    if index == 1:
        return {"policy_generation": _POLICY_GENERATION, "state": "acquiring",
                "decision": "no_box", "rejected_this_frame": False}
    box = line["detections"][0]
    return {
        "policy_generation": _POLICY_GENERATION,
        "state": "fresh",
        "decision": "acquired" if index == 2 else "accepted",
        "rejected_this_frame": False,
        "distance_mm": 0.25,
        "gate_radius_mm": 3.0,
        "published": {
            "x_px": box["x_px"], "y_px": box["y_px"],
            "width_px": box["width_px"], "height_px": box["height_px"],
            "confidence": box["confidence"],
            "source_stream_frame_id": line["frame"]["stream_frame_id"],
            "source_recording_frame_id": line["frame"]["recording_frame_id"],
            "source_camera_timestamp_ns": line["timestamps"]["camera_timestamp"],
            "age_ns": 0,
        },
    }


def _as_version(line: dict, version: int) -> dict:
    line = json.loads(json.dumps(line))
    line["schema_version"] = version
    frame = line.get("frame")
    if line.get("event_kind") == "yolo_result":
        frame["stream_frame_id"] = frame.pop("local_frame_id")
        frame.pop("ipc_frame_id")
    return line


def _policy_line(event_kind: str, block_key: str, block: dict, frame_id: int, version: int = 5) -> dict:
    return {
        "schema_id": "orange.yolo_event", "schema_version": version,
        "event_kind": event_kind, "camera_serial": CAMERA,
        "frame": {"recording_frame_id": frame_id}, block_key: block,
    }


def _write_detections(root: Path, version: int, *, target_filter: bool = False) -> dict:
    """Rewrite the detections log as ``version`` (3 or 5); returns its declaration.

    v5 carries an active spatial-mask policy v2 on its session_header and on a
    spatial_mask_policy line; with ``target_filter`` it also carries the filter
    on the header and every frame line, and a target_filter_policy line.
    """

    path = root / LOGS["detections"]
    source = [json.loads(raw) for raw in path.read_text().splitlines()]
    lines = [_as_version(line, version) for line in source]
    if version == 5:
        mask = dict(_spatial_mask_policy(), policy_generation=_POLICY_GENERATION)
        lines[0]["spatial_mask"] = mask
        policies = [_policy_line("spatial_mask_policy", "spatial_mask", mask, lines[2]["frame"]["recording_frame_id"])]
        if target_filter:
            lines[0]["target_filter"] = _target_filter_policy_block()
            for index, line in enumerate(lines[1:], start=1):
                line["target_filter"] = _frame_target_filter(line, index)
            policies.append(_policy_line(
                "target_filter_policy", "target_filter", _target_filter_policy_block(),
                lines[2]["frame"]["recording_frame_id"],
            ))
        lines[2:2] = policies
    path.write_text("".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines))
    declared = _block(root)["cameras"][CAMERA]["detections"]
    declared["line_schema"]["schema_version"] = version
    declared["header_rows"] = 1 + (version == 5) + (version == 5 and target_filter)
    return declared


def test_a_v3_detections_log_still_validates(tmp_path):
    root = _copy(tmp_path)
    summary = _check(root, "detections", declared=_write_detections(root, 3))
    assert summary.validation == "every_line_v3"
    assert (summary.frame_rows, summary.header_rows) == (3, 1)


def test_a_v5_mask_only_log_validates(tmp_path):
    # The mask on (policy v2, a v3 rim) and the filter off: no target_filter anywhere.
    root = _copy(tmp_path)
    summary = _check(root, "detections", declared=_write_detections(root, 5))
    assert summary.validation == "every_line_v5"
    assert (summary.frame_rows, summary.header_rows) == (3, 2)
    assert summary.header["spatial_mask"]["schema_version"] == 2
    assert "target_filter" not in summary.header
    assert summary.rows_by_kind == {"result": 3, "no_result": 0, "failed": 0, "other": 0}


def test_a_v5_mask_and_filter_log_validates_and_counts_its_policy_lines(tmp_path):
    root = _copy(tmp_path)
    summary = _check(root, "detections", declared=_write_detections(root, 5, target_filter=True))
    assert summary.validation == "every_line_v5"
    assert (summary.frame_rows, summary.header_rows) == (3, 3)
    assert (summary.first_recording_frame_id, summary.last_recording_frame_id) == (1, 3)
    assert summary.rows_by_kind == {"result": 3, "no_result": 0, "failed": 0, "other": 0}
    assert summary.header["target_filter"]["mode"] == "audit"


def test_the_v5_fixture_spatial_mask_is_a_runtime_v2_policy(tmp_path):
    # The header block is open in the line schema; the fixture is also a valid
    # policy under Orange's own runtime v2 schema, so the tests above are realistic.
    assert rp.schema_error("spatial_mask_runtime_v2", _spatial_mask_policy()) is None
    assert rp.schema_error("spatial_mask_runtime_v2", _spatial_mask_policy("gate_and_input_mask")) is None
    assert rp.schema_error("spatial_mask_runtime_v2", _spatial_mask_policy(rim_version=4)) is not None


def test_a_v5_declaration_that_misses_a_policy_line_is_refused(tmp_path):
    root = _copy(tmp_path)
    declared = _write_detections(root, 5, target_filter=True)
    declared["header_rows"] = 2
    with pytest.raises(rp.RealtimeProductsError, match="declared header_rows 2 but the log has 3"):
        _check(root, "detections", declared=declared)


@pytest.mark.parametrize(
    ("index", "change"),
    [
        (1, lambda line: line["target_filter"].pop("rejected_this_frame")),
        (5, lambda line: line["target_filter"].update(state="tracking")),
        (3, lambda line: line["target_filter"].update(mode="off")),
        (1, lambda line: line["frame"].update(ipc_frame_id=1)),
        (0, lambda line: line["spatial_mask"].update(schema_version=3)),
        (2, lambda line: line["spatial_mask"].update(schema_version=3)),
    ],
    ids=["frame_without_rejected", "unknown_state", "policy_mode_off", "v2_frame_field",
         "header_mask_policy_v3", "mask_policy_line_v3"],
)
def test_a_bad_v5_line_is_refused(tmp_path, index, change):
    root = _copy(tmp_path)
    _write_detections(root, 5, target_filter=True)
    _rewrite_line(root / LOGS["detections"], index, change)
    with pytest.raises(rp.RealtimeProductsError, match="violates yolo_event_v5"):
        rp.scan_event_log(root / LOGS["detections"], product="detections", line_schema_version=5)


# Line indices in the mask+filter v5 log: 0 header, 1 frame, 2 spatial_mask_policy,
# 3 target_filter_policy, 4-5 frames.
@pytest.mark.parametrize(
    ("target_filter", "index", "change", "message"),
    [
        (True, 0, lambda line: line.pop("target_filter"), r":2: target_filter is on this frame line but not on"),
        (True, 4, lambda line: line.pop("target_filter"), r":5: target_filter is missing from this frame line"),
        (False, 1, lambda line: line.update(target_filter={
            "policy_generation": 1, "state": "acquiring", "decision": "no_box", "rejected_this_frame": False}),
         r":2: target_filter is on this frame line but not on"),
    ],
    ids=["header_without_filter", "one_frame_without_filter", "frame_filter_without_header"],
)
def test_a_v5_log_with_the_filter_on_some_lines_only_is_refused(tmp_path, target_filter, index, change, message):
    root = _copy(tmp_path)
    _write_detections(root, 5, target_filter=target_filter)
    _rewrite_line(root / LOGS["detections"], index, change)
    with pytest.raises(rp.RealtimeProductsError, match=message):
        rp.scan_event_log(root / LOGS["detections"], product="detections", line_schema_version=5)


def test_a_v5_target_filter_policy_line_without_the_filter_is_refused(tmp_path):
    root = _copy(tmp_path)
    _write_detections(root, 5)
    path = root / LOGS["detections"]
    lines = path.read_text().splitlines()
    lines.insert(3, json.dumps(_policy_line("target_filter_policy", "target_filter", _target_filter_policy_block(), 2)))
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(rp.RealtimeProductsError, match=":4: target_filter_policy line but the session_header"):
        rp.scan_event_log(path, product="detections", line_schema_version=5)


def test_a_target_filter_policy_line_is_refused_in_v3(tmp_path):
    root = _copy(tmp_path)
    _write_detections(root, 3)
    path = root / LOGS["detections"]
    lines = path.read_text().splitlines()
    policy = _policy_line("target_filter_policy", "target_filter", _target_filter_policy_block(), 2, version=3)
    lines.insert(2, json.dumps(policy, separators=(",", ":")))
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(rp.RealtimeProductsError, match="violates yolo_event_v3"):
        rp.scan_event_log(path, product="detections", line_schema_version=3)


def test_a_v5_line_declared_as_v3_is_refused(tmp_path):
    root = _copy(tmp_path)
    _write_detections(root, 5)
    with pytest.raises(rp.RealtimeProductsError, match="violates yolo_event_v3"):
        rp.scan_event_log(root / LOGS["detections"], product="detections", line_schema_version=3)


@pytest.mark.parametrize(
    ("product", "version"), [("detections", 4), ("detections", 6), ("pose", 4)],
    ids=["detections_v4_never_written", "detections_v6", "pose_v4"],
)
def test_an_unknown_line_schema_version_is_refused(tmp_path, product, version):
    root = _copy(tmp_path)
    with pytest.raises(rp.RealtimeProductsError, match=f"unsupported line schema version {version}"):
        rp.scan_event_log(root / LOGS[product], product=product, line_schema_version=version)


def test_the_compiled_v5_line_validator_agrees_with_the_reference(tmp_path):
    pytest.importorskip("jsonschema_rs")
    root = _copy(tmp_path)
    _write_detections(root, 5, target_filter=True)
    rp._line_validator.cache_clear()
    is_valid, which = rp._line_validator("yolo_event_v5")
    assert which == "jsonschema-rs"
    reference = rp._validator("yolo_event_v5")
    lines = [json.loads(raw) for raw in (root / LOGS["detections"]).read_text().splitlines()]
    cases = [variant for line in lines for variant in _variants(line)]
    assert [is_valid(case) for case in cases] == [reference.is_valid(case) for case in cases]
    assert sum(not is_valid(case) for case in cases) == 3 * len(lines)


TARGET_FILTER_OFF = {
    "schema_id": "orange.analytics.target_filter_recording_arm",
    "schema_version": 1,
    "status": "off",
    "mode": "off",
    "configuration_source": "default_off",
}


def test_the_target_filter_arm_record_schema_is_pinned():
    assert rp.schema_error("target_filter_arm_v1", TARGET_FILTER_OFF) is None
    failed = dict(TARGET_FILTER_OFF, status="failed", mode="audit")
    assert rp.schema_error("target_filter_arm_v1", failed) is not None  # failed needs error
    assert rp.schema_error("target_filter_arm_v1", dict(failed, error="no spatial mask")) is None
    armed = dict(TARGET_FILTER_OFF, status="armed", mode="audit")
    assert rp.schema_error("target_filter_arm_v1", armed) is not None  # armed needs its parameters


def test_the_spatial_mask_arm_record_resolves_its_runtime_policy():
    # analytics_runtime.yolo_spatial_mask names each camera's runtime v2 policy
    # by file-name $ref; the pinned registry resolves it.
    arm = {
        "schema_id": "orange.analytics.spatial_mask_recording_arm",
        "schema_version": 2,
        "status": "armed",
        "mode": "audit",
        "configuration_source": "gui",
        "input_context_outset_px": 40.0,
        "outside_tensor_value": 0.0,
        "apply_timeout_ms": 5000,
        "immutable_for_recording": True,
        "armed_camera_count": 1,
        "cameras": {CAMERA: dict(_spatial_mask_policy(), policy_generation=1, status="armed")},
    }
    error = rp.schema_error("spatial_mask_arm_v2", arm)
    rim_v4 = json.loads(json.dumps(arm))
    rim_v4["cameras"][CAMERA]["source"]["artifact_schema_version"] = 4
    assert error is None, error
    assert rp.schema_error("spatial_mask_arm_v2", rim_v4) is not None
