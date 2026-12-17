"""A recording camera's dish design, from Orange's recording geometry contract.

Unified (v2) recordings carry no ``dish_design`` in their manifest. Orange
records it per camera in ``raw/recording_geometry_bundle/recording_geometry_contract.json``
(agent-contracts orange-palette/dish_rim_registration_v4):

- ``cameras.<serial>.tank_design.tank_design_id`` with status ``referenced``;
- every rim observation under that camera repeats it as
  ``physical_geometry.dish_design_id``.

``recording_dish_design`` returns that value, or None when the recording has
no geometry contract or the camera's contract names no dish design. It refuses
an unsupported contract version, a malformed tank design, rim observations
that disagree with the tank design, and a caller-supplied value that disagrees
with the contract. It never guesses.

The one exception is a recorded label correction
(``recording_dish_design_corrections_v1.json``): rim labels that Orange sealed
stale, bound to one camera of one exact contract (sha256 of its bytes). The
disagreement is accepted only when every disagreeing label sits at exactly the
recorded paths with exactly the recorded stale value, and the tank design is
the corrected one. ``recording_dish_design_correction`` names the correction a
camera's design relied on. Sealed files are never edited.
"""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional

from fisheye.shared.recording_geometry import (
    GEOMETRY_CONTRACT_VERSIONS,
    RECORDING_GEOMETRY_CONTRACT_SCHEMA_ID,
    RecordingGeometryError,
)

GEOMETRY_CONTRACT_RELATIVE = Path("raw/recording_geometry_bundle/recording_geometry_contract.json")
CORRECTIONS_PATH = Path(__file__).with_name("recording_dish_design_corrections_v1.json")
CORRECTION_SCHEMA_ID = "palette.recording_dish_design_correction"
CORRECTION_SCHEMA_VERSION = 1
_CORRECTION_KEYS = frozenset({
    "correction_id", "recording_session", "camera_serial", "geometry_contract_sha256",
    "stale_dish_design_id", "dish_design_id", "stale_label_paths", "evidence",
    "approved_by", "approved_on",
})
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _dish_design_labels(node: Any, path: str, found: dict[str, Any]) -> dict[str, Any]:
    """Every ``dish_design_id`` under ``node``, by its dotted path."""

    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{path}.{key}"
            if key == "dish_design_id":
                found[child] = value
            else:
                _dish_design_labels(value, child, found)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _dish_design_labels(value, f"{path}[{index}]", found)
    return found


def _load_corrections(path: Path) -> dict[tuple[str, str], Mapping[str, Any]]:
    """The correction records, keyed by (camera serial, contract sha256); validated whole."""

    doc = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(doc, dict)
        or doc.get("schema_id") != CORRECTION_SCHEMA_ID
        or doc.get("schema_version") != CORRECTION_SCHEMA_VERSION
        or set(doc) != {"schema_id", "schema_version", "description", "corrections"}
        or not isinstance(doc["corrections"], list)
    ):
        raise RecordingGeometryError(f"{path.name} is not {CORRECTION_SCHEMA_ID} v{CORRECTION_SCHEMA_VERSION}")
    records: dict[tuple[str, str], Mapping[str, Any]] = {}
    ids: set[str] = set()
    for record in doc["corrections"]:
        if not isinstance(record, dict) or set(record) != _CORRECTION_KEYS:
            raise RecordingGeometryError(f"{path.name}: a correction must have exactly {sorted(_CORRECTION_KEYS)}")
        texts = {key: record[key] for key in _CORRECTION_KEYS - {"stale_label_paths"}}
        paths = record["stale_label_paths"]
        if (
            not all(isinstance(value, str) and value and value.strip() == value for value in texts.values())
            or not _SHA256.fullmatch(record["geometry_contract_sha256"])
            or record["stale_dish_design_id"] == record["dish_design_id"]
            or not isinstance(paths, list)
            or not paths
            or len(set(paths)) != len(paths)
            or not all(
                isinstance(item, str)
                and item.startswith(f"cameras.{record['camera_serial']}.")
                and item.endswith(".dish_design_id")
                for item in paths
            )
        ):
            raise RecordingGeometryError(f"{path.name}: malformed correction {record.get('correction_id')!r}")
        key = (record["camera_serial"], record["geometry_contract_sha256"])
        if key in records or record["correction_id"] in ids:
            raise RecordingGeometryError(f"{path.name}: duplicate correction {record['correction_id']!r}")
        records[key] = record
        ids.add(record["correction_id"])
    return records


@lru_cache(maxsize=None)
def _corrections() -> dict[tuple[str, str], Mapping[str, Any]]:
    return _load_corrections(CORRECTIONS_PATH)


def _matching_correction(
    camera_id: str, contract_sha256: str, design: str, labels: Mapping[str, Any]
) -> Optional[Mapping[str, Any]]:
    """The correction that explains every disagreeing label exactly, else None."""

    record = _corrections().get((str(camera_id), contract_sha256))
    if record is None or record["dish_design_id"] != design:
        return None
    stale = {path: value for path, value in labels.items() if value != design}
    expected = {path: record["stale_dish_design_id"] for path in record["stale_label_paths"]}
    return record if stale == expected else None


def _dish_design_ids(node: Any, found: set) -> set:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "dish_design_id":
                found.add(value)
            else:
                _dish_design_ids(value, found)
    elif isinstance(node, list):
        for value in node:
            _dish_design_ids(value, found)
    return found


def recording_dish_design(
    recording_dir: Path | str | None,
    camera_id: Optional[str],
    *,
    declared: Optional[str] = None,
) -> Optional[str]:
    """The contract's dish design for ``camera_id``, else ``declared``.

    ``declared`` is a value from another on-disk source (manifest, attrs). It
    is returned unchanged when there is no contract value, and must agree with
    the contract when there is one.
    """

    return _resolve(recording_dir, camera_id, declared=declared)[0]


def recording_dish_design_correction(
    recording_dir: Path | str | None, camera_id: Optional[str]
) -> Optional[str]:
    """The ``correction_id`` the camera's dish design relied on, or None.

    Raises exactly when ``recording_dish_design`` would.
    """

    return _resolve(recording_dir, camera_id, declared=None)[1]


def recording_dish_design_and_correction(
    recording_dir: Path | str | None,
    camera_id: Optional[str],
    *,
    declared: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """``(recording_dish_design(...), recording_dish_design_correction(...))`` in one read."""

    return _resolve(recording_dir, camera_id, declared=declared)


def recording_dish_design_fields(
    recording_dir: Path | str | None,
    camera_id: Optional[str],
    *,
    declared: Optional[str] = None,
) -> dict[str, Optional[str]]:
    """``dish_design`` and ``dish_design_correction_id`` for a registry ``recordings`` row."""

    design, correction_id = _resolve(recording_dir, camera_id, declared=declared)
    return {"dish_design": design, "dish_design_correction_id": correction_id}


def _resolve(
    recording_dir: Path | str | None,
    camera_id: Optional[str],
    *,
    declared: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    path = Path(recording_dir) / GEOMETRY_CONTRACT_RELATIVE if recording_dir else None
    if path is None or not camera_id or not path.is_file():
        return declared, None
    label = str(GEOMETRY_CONTRACT_RELATIVE)
    raw = path.read_bytes()
    try:
        contract = json.loads(raw)
    except ValueError as exc:
        raise RecordingGeometryError(f"{label} is not JSON: {exc}") from exc
    version = contract.get("schema_version") if isinstance(contract, dict) else None
    if (
        not isinstance(contract, dict)
        or contract.get("schema_id") != RECORDING_GEOMETRY_CONTRACT_SCHEMA_ID
        or type(version) is not int
        or version not in GEOMETRY_CONTRACT_VERSIONS
    ):
        raise RecordingGeometryError(
            f"{label} must be {RECORDING_GEOMETRY_CONTRACT_SCHEMA_ID!r} version "
            f"{' or '.join(str(v) for v in sorted(GEOMETRY_CONTRACT_VERSIONS))}."
        )
    cameras = contract.get("cameras")
    camera = cameras.get(str(camera_id)) if isinstance(cameras, dict) else None
    if not isinstance(camera, dict):
        return declared, None
    tank = camera.get("tank_design")
    observed = _dish_design_ids(camera, set())
    if tank is None:
        if observed:
            raise RecordingGeometryError(
                f"{label} camera {camera_id} has rim dish_design_id {sorted(map(str, observed))} "
                "but no tank_design."
            )
        return declared, None
    design = tank.get("tank_design_id") if isinstance(tank, dict) else None
    if not isinstance(tank, dict) or tank.get("status") != "referenced" or not (
        isinstance(design, str) and design.strip() == design and design
    ):
        raise RecordingGeometryError(
            f"{label} camera {camera_id} tank_design must be status 'referenced' "
            f"with a tank_design_id: {tank!r}"
        )
    correction_id = None
    if observed - {design}:
        labels = _dish_design_labels(camera, f"cameras.{camera_id}", {})
        record = _matching_correction(
            str(camera_id), hashlib.sha256(raw).hexdigest(), design, labels
        )
        if record is not None:
            correction_id = record["correction_id"]
    if observed - {design} and correction_id is None:
        raise RecordingGeometryError(
            f"{label} camera {camera_id} rim dish_design_id {sorted(map(str, observed))} "
            f"disagrees with tank_design_id {design!r}."
        )
    if declared is not None and declared != design:
        raise RecordingGeometryError(
            f"dish_design {declared!r} disagrees with {label} camera {camera_id} "
            f"tank_design_id {design!r}."
        )
    return design, correction_id


__all__ = [
    "CORRECTIONS_PATH",
    "GEOMETRY_CONTRACT_RELATIVE",
    "recording_dish_design",
    "recording_dish_design_and_correction",
    "recording_dish_design_correction",
    "recording_dish_design_fields",
]
