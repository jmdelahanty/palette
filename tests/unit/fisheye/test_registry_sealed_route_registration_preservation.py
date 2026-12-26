"""What the registry holds for a sealed-route recording, pinned.

docs/design/2026-12-24-external-orange-intake, rollout step 4b, adds the
registration of an external recording. The sealed route must not change: these
tests pin every value the registry stores and shows for a sealed single-video
import, as captured at commit c4ef2b03d, before any step 4b code existed.

The fixture is the real importer's output (``process_recording_import``) for a
placeholder video, registered through ``Registry.synchronize_recording_import``,
the call the shadow-publication gateway makes for each recording. Values that
differ between runs (the temporary folder, the path hash, the two random ids,
times, and digests that cover a file's modification time) are replaced by
named placeholders; every other value is compared exactly.

One more test registers the pinned sealed Citrus transfer (``encoded_rolling``,
two clipped recordings) through ``register_delivery`` and the gateway, and
checks that no class is written for either recording.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import zarr

from fisheye.registry.db import (
    DatasetMetadata,
    Registry,
    _extract_acquisition,
    _extract_recording_context,
    _extract_session_context,
)
from fisheye.registry.recording_identity_authority import (
    canonical_dataset_path_hash,
    load_verified_recording_import_receipt,
)
from tests.unit.fisheye.test_fisheye_intake import (
    _import as _import_sealed_delivery,
    _registry as _empty_registry,
    _writer,
    needs_media_tools,
)
from tests.unit.fisheye.test_recording_import_authority_integration import (
    _publish_current_import,
)

TABLES = (
    "recordings",
    "datasets",
    "provenance",
    "recording_identity_evidence",
    "recording_identity_revisions",
    "recording_identity_current",
    "dataset_recording_identity_current",
    "recording_import_receipt_bindings",
    "recording_overview",
    "recording_discovery",
)
TIME_COLUMNS = {
    "created_utc", "updated_utc", "last_seen_utc", "decided_at_utc", "updated_at_utc",
    "projected_at_utc", "bound_at_utc",
}
# A manifest that declares every recording field the registry mirrors.
DECLARED_CONTEXT = {
    "session_start_iso8601_utc": "2026-06-23T16:01:09Z",
    "rig_id": "omnifin0",
    "arena_id": "arena-3",
    "canvas_name": "shadow",
    "protocol_name": "phototaxis_v2",
    "dish_design": "palm2",
    "context_source": "orange_recording_context",
    "recording_context_schema_version": 2,
    "recording_intent": "stimulus",
    "data_origin": "acquired",
}

# Captured at c4ef2b03d (schema 88), before step 4b existed.
CAPTURE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "registry_sealed_route_registration"
        / "sealed_single_video_before_step_4b.json"
    ).read_text(encoding="utf-8")
)
PLAIN_ROWS = CAPTURE["plain_rows"]
DECLARED_ROWS = CAPTURE["declared_rows"]
PLAIN_CONTEXT = CAPTURE["plain_context"]
DECLARED_CONTEXT_EXTRACTED = CAPTURE["declared_context"]
RECEIPT_STABLE_FIELDS = CAPTURE["receipt_stable_fields"]


def _normalizer(tmp_path: Path, zarr_path: Path, registry: Registry):
    """Replace this run's folder, path hash, random ids and times by names."""

    path_hash = canonical_dataset_path_hash(zarr_path)
    current = registry.conn.execute(
        "SELECT identity_scope_id, identity_snapshot_id FROM recording_identity_current;"
    ).fetchone()
    receipt = registry.conn.execute(
        "SELECT receipt_sha256 FROM recording_import_receipt_bindings;"
    ).fetchone()
    replacements = [
        (str(tmp_path.resolve()), "<tmp>"),
        (path_hash, "<path_hash>"),
        (path_hash[:12], "<path_hash_12>"),
        (current["identity_scope_id"], "<scope_id>"),
        (current["identity_snapshot_id"], "<snapshot_id>"),
        (receipt["receipt_sha256"], "<receipt_sha256>"),
    ]

    def normalize(name: str, value):
        if name in TIME_COLUMNS:
            # ``datasets.created_utc`` is NULL on a row the authority created.
            return None if value is None else "<utc>"
        if type(value) is str:
            for old, new in replacements:
                value = value.replace(old, new)
        return value

    return normalize


def _rows(registry: Registry, tmp_path: Path, zarr_path: Path) -> dict[str, list[dict]]:
    normalize = _normalizer(tmp_path, zarr_path, registry)
    captured = {}
    for table in TABLES:
        cursor = registry.conn.execute(f"SELECT * FROM {table};")
        names = [item[0] for item in cursor.description]
        captured[table] = [
            {name: normalize(name, value) for name, value in zip(names, row)}
            for row in cursor.fetchall()
        ]
    return captured


def _extracted_context(tmp_path: Path, zarr_path: Path) -> dict:
    """What the registry's extractor returns for the store's root."""

    root = zarr.open_group(str(zarr_path), mode="r", zarr_format=3, use_consolidated=False)
    metadata = DatasetMetadata(
        dataset_id="dataset", session_uuid="session-a", recording_id="recording-a",
        zarr_use="analysis", zarr_purpose="analysis", source_layout=None,
        source_frame_index_path=None, source_recording_frame_index_path=None,
        source_frame_index_schema=None,
    )
    context = _extract_recording_context(
        root, zarr_path, metadata, context=_extract_session_context(root),
        acquisition=_extract_acquisition(root), protocol_name=None,
    )
    return json.loads(json.dumps(context).replace(str(tmp_path.resolve()), "<tmp>"))


def _declared(_recording_dir: Path) -> dict[str, object]:
    return dict(DECLARED_CONTEXT)


def _registered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, declared: bool):
    plan, receipt = _publish_current_import(
        tmp_path, monkeypatch, manifest_extra=_declared if declared else None
    )
    registry = Registry(tmp_path / "registry.sqlite")
    dataset_id = registry.synchronize_recording_import(
        zarr_path=plan.zarr_path, receipt=receipt, decided_by="pytest"
    )
    return plan, receipt, registry, dataset_id


@pytest.mark.parametrize(
    ("declared", "expected_rows", "expected_context"),
    [(False, PLAIN_ROWS, PLAIN_CONTEXT), (True, DECLARED_ROWS, DECLARED_CONTEXT_EXTRACTED)],
    ids=["manifest_with_identity_and_type_only", "manifest_declaring_every_mirrored_field"],
)
def test_a_sealed_import_registers_with_the_rows_it_had_before_step_4b(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declared: bool, expected_rows: dict,
    expected_context: dict,
) -> None:
    plan, receipt, registry, dataset_id = _registered(tmp_path, monkeypatch, declared=declared)
    try:
        rows = _rows(registry, tmp_path, plan.zarr_path)
        assert rows == expected_rows
        # No class is written for the sealed route, and the label says so.
        (recording,) = rows["recordings"]
        assert recording["intake_class"] is None
        for view in ("recording_overview", "recording_discovery"):
            (shown,) = rows[view]
            assert (shown["intake_class"], shown["intake_class_label"]) == (None, "not_recorded")
        assert dataset_id == rows["datasets"][0]["dataset_id"].replace(
            "<path_hash_12>", canonical_dataset_path_hash(plan.zarr_path)[:12]
        )

        # A refresh from the bound receipt changes no row.
        assert registry.synchronize_recording_import(
            zarr_path=plan.zarr_path, receipt=None, decided_by="pytest"
        ) == dataset_id
        assert _rows(registry, tmp_path, plan.zarr_path) == expected_rows
        # Registering the same receipt again is an exact replay.
        assert registry.synchronize_recording_import(
            zarr_path=plan.zarr_path, receipt=receipt, decided_by="pytest"
        ) == dataset_id
        assert _rows(registry, tmp_path, plan.zarr_path) == expected_rows
    finally:
        registry.close()

    assert _extracted_context(tmp_path, plan.zarr_path) == expected_context


def test_a_sealed_receipt_and_its_replay_verification_are_what_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, receipt = _publish_current_import(tmp_path, monkeypatch)
    document = receipt.as_dict()
    stable = {
        "schema_id": document["schema_id"],
        "canonicalization": document["canonicalization"],
        "identity_profile": document["identity_profile"],
        "producer": document["producer"],
        "target_relative_path": document["target_relative_path"],
        "identity_claim": document["identity_claim"],
        "acquisition_ownership_ref": document["acquisition_ownership"]["ref"],
        "acquisition_frame_ref": document["acquisition_frame"]["ref"],
    }
    assert stable == RECEIPT_STABLE_FIELDS
    # The sealed replay boundary (identity, acquisition records, manifest,
    # full-frame stream and the clock rebuilt by the sealed loader) accepts it.
    assert load_verified_recording_import_receipt(plan.zarr_path) == receipt


def test_the_captured_rows_hold_every_recordings_column(tmp_path: Path) -> None:
    """A column added to ``recordings`` later must be added to the capture."""

    registry = Registry(tmp_path / "registry.sqlite")
    try:
        columns = [row[1] for row in registry.conn.execute("PRAGMA table_info(recordings);")]
    finally:
        registry.close()
    assert sorted(columns) == sorted(PLAIN_ROWS["recordings"][0])
    assert sorted(columns) == sorted(DECLARED_ROWS["recordings"][0])


@needs_media_tools
def test_a_sealed_delivery_registered_through_the_gateway_has_no_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fisheye.intake import register_delivery

    _session, sha, destination, _imported = _import_sealed_delivery(tmp_path, monkeypatch)
    registry_path = _empty_registry(tmp_path)
    registered = register_delivery(
        sha, writer=_writer(tmp_path, registry_path), destination_root=destination,
        allow_synthetic=True,
    )
    assert registered.verdict and len(registered.bindings) == 2

    registry = Registry(registry_path)
    try:
        stored = registry.conn.execute(
            "SELECT recording_id, intake_class FROM recordings ORDER BY recording_id;"
        ).fetchall()
        assert len(stored) == 2 and [row["intake_class"] for row in stored] == [None, None]
        for view in ("recording_overview", "recording_discovery"):
            shown = registry.conn.execute(
                f"SELECT intake_class, intake_class_label FROM {view};"
            ).fetchall()
            assert [tuple(row) for row in shown] == [(None, "not_recorded")] * 2
    finally:
        registry.close()


def _print_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # pragma: no cover
    """How the pinned values above were produced (not collected as a test)."""

    for name, declared in (("PLAIN", False), ("DECLARED", True)):
        base = tmp_path / name.lower()
        base.mkdir()
        plan, receipt, registry, _dataset_id = _registered(base, monkeypatch, declared=declared)
        try:
            print(f"CAPTURE {name}_ROWS", json.dumps(_rows(registry, base, plan.zarr_path)))
        finally:
            registry.close()
        print(f"CAPTURE {name}_CONTEXT", json.dumps(_extracted_context(base, plan.zarr_path)))
        if not declared:
            document = receipt.as_dict()
            print("CAPTURE RECEIPT", json.dumps({
                "schema_id": document["schema_id"],
                "canonicalization": document["canonicalization"],
                "identity_profile": document["identity_profile"],
                "producer": document["producer"],
                "target_relative_path": document["target_relative_path"],
                "identity_claim": document["identity_claim"],
                "acquisition_ownership_ref": document["acquisition_ownership"]["ref"],
                "acquisition_frame_ref": document["acquisition_frame"]["ref"],
            }))
