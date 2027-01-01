"""The record of a box run that starts with no boxes and no detector run.

A reviewable box run on a training store normally starts from a detector run:
``refine_detect`` copies the detector's boxes into ``refined_detect_runs`` and
a person corrects them. ``fisheye.utils.start_refined_detect_from_scratch`` is
the start for a store no detector has run on: it writes a complete run with no
boxes, and a person draws every box in the box review app.

The run says so in one record, ``source_from_scratch_start``. The record is
what lets the crop gate (``validate_training_detection_review_base``) accept a
store with no ``detect_runs``. So it is checked against the run it is on, and
holds only for a run with nothing from a detector in it:

- the run names no source detector run;
- its ``source_detections`` table, the copy of a detector's rows, is empty;
- every box was drawn by a person: source kind ``manual``, no detector row
  behind it, and an instance key minted when it was drawn.

A run made from a detector run fails all three, so the record cannot be used
to take such a run past the gate without its detector run.

The record is not a review. The run is an unreviewed candidate until a person
has decided every frame (a box, or a reviewed negative) and
``accept_detect_review`` has accepted it.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from fisheye.shared.instance_keys import INSTANCE_KEY_ORIGIN_ARRAY, INSTANCE_KEY_ORIGIN_CODE_MAP
from fisheye.shared.refined_detect_curation import REFINED_SOURCE_KIND_CODE_MAP
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

FROM_SCRATCH_START_ATTR = "source_from_scratch_start"
FROM_SCRATCH_START_SCHEMA_ID = "palette.refined_detect_from_scratch_start"
FROM_SCRATCH_START_SCHEMA_VERSION = 1
FROM_SCRATCH_START_KIND = "from_scratch_no_boxes_no_detector_run"
FROM_SCRATCH_OPERATION = "from_scratch_start"
_FIELDS = frozenset(
    {
        "schema_id",
        "schema_version",
        "start",
        "review_state",
        "detector_run",
        "reason",
        "box_count_at_start",
        "frame_count",
    }
)


class FromScratchStartError(ValueError):
    """The run's from-scratch record is malformed or the run contradicts it."""


def from_scratch_start_record(*, reason: str, frame_count: int) -> dict[str, Any]:
    """The record written on a run that starts with no boxes."""

    text = str(reason or "").strip()
    if not text:
        raise FromScratchStartError(
            "A from-scratch start needs a reason: who decided to draw the boxes "
            "from scratch, and when."
        )
    if int(frame_count) <= 0:
        raise FromScratchStartError("A from-scratch start needs at least one frame.")
    return {
        "schema_id": FROM_SCRATCH_START_SCHEMA_ID,
        "schema_version": FROM_SCRATCH_START_SCHEMA_VERSION,
        "start": FROM_SCRATCH_START_KIND,
        "review_state": "unreviewed_candidate",
        # Stated, not left out: nothing made boxes for this run.
        "detector_run": None,
        "reason": text,
        "box_count_at_start": 0,
        "frame_count": int(frame_count),
    }


def declares_from_scratch_start(refined_run: Any) -> bool:
    """True when the run carries a from-scratch record, valid or not."""

    return FROM_SCRATCH_START_ATTR in dict(refined_run.attrs)


def _column(table: Any, name: str, rows: int) -> np.ndarray:
    if name not in table:
        raise FromScratchStartError(f"The run's instances hold no {name}.")
    values = np.asarray(table[name][:]).reshape(-1)
    if values.shape[0] != rows:
        raise FromScratchStartError(
            f"The run's instances/{name} has {values.shape[0]} rows for {rows} boxes."
        )
    return values


def require_from_scratch_start(refined_run: Any, *, frame_count: int) -> dict[str, Any]:
    """Verify the run's from-scratch record against the run; return it with its digest.

    ``frame_count`` is the store's frame count. The result holds the record
    and ``record_sha256``, the digest a crop run's composition record keeps.
    """

    attrs = dict(refined_run.attrs)
    record = attrs.get(FROM_SCRATCH_START_ATTR)
    if not isinstance(record, Mapping) or set(record) != _FIELDS:
        raise FromScratchStartError(
            f"The run carries no well-formed {FROM_SCRATCH_START_SCHEMA_ID} record "
            f"({FROM_SCRATCH_START_ATTR})."
        )
    reason = record.get("reason")
    if (
        record.get("schema_id") != FROM_SCRATCH_START_SCHEMA_ID
        or record.get("schema_version") != FROM_SCRATCH_START_SCHEMA_VERSION
        or record.get("start") != FROM_SCRATCH_START_KIND
        or record.get("detector_run") is not None
        or record.get("box_count_at_start") != 0
        or not isinstance(reason, str)
        or not reason.strip()
    ):
        raise FromScratchStartError(
            f"The run's {FROM_SCRATCH_START_ATTR} record is not a "
            f"{FROM_SCRATCH_START_SCHEMA_ID} version {FROM_SCRATCH_START_SCHEMA_VERSION} "
            "record of a start with no boxes and no detector run."
        )
    if record.get("frame_count") != int(frame_count):
        raise FromScratchStartError(
            f"The run was started on {record.get('frame_count')} frames, but the "
            f"store holds {int(frame_count)}."
        )
    for name in ("source_detect_run", "source_detect_path"):
        if str(attrs.get(name) or "").strip():
            raise FromScratchStartError(
                f"The run declares a from-scratch start and also names a detector "
                f"run ({name}={attrs.get(name)!r})."
            )
    projection = refined_run.get("source_detections")
    if projection is not None and "source_detect_row_index" in projection:
        copied = int(projection["source_detect_row_index"].shape[0])
        if copied:
            raise FromScratchStartError(
                f"The run declares a from-scratch start but holds {copied} "
                "detector rows (source_detections)."
            )
    table = refined_run.get("instances")
    if table is None or "frame_indices" not in table or "instance_key" not in table:
        raise FromScratchStartError(
            "The run holds no keyed instances table (instances/frame_indices, "
            "instances/instance_key)."
        )
    rows = int(table["frame_indices"].shape[0])
    source_rows = _column(table, "source_detect_row_index", rows)
    kinds = _column(table, "source_kind_codes", rows)
    origins = _column(table, INSTANCE_KEY_ORIGIN_ARRAY, rows)
    not_drawn = (
        (source_rows.astype(np.int64) >= 0)
        | (kinds.astype(np.int64) != int(REFINED_SOURCE_KIND_CODE_MAP["manual"]))
        | (origins.astype(np.int64) != int(INSTANCE_KEY_ORIGIN_CODE_MAP["minted_at_curation"]))
    )
    if bool(np.any(not_drawn)):
        first = np.flatnonzero(not_drawn)[:5].tolist()
        raise FromScratchStartError(
            f"The run declares a from-scratch start, but {int(np.count_nonzero(not_drawn))} "
            f"of its {rows} boxes were not drawn by a person (rows {first}): a box "
            "from a detector needs its detector run."
        )
    plain = dict(record)
    return {"record": plain, "record_sha256": canonical_json_sha256(plain), "box_count": rows}


__all__ = [
    "FROM_SCRATCH_OPERATION",
    "FROM_SCRATCH_START_ATTR",
    "FROM_SCRATCH_START_KIND",
    "FROM_SCRATCH_START_SCHEMA_ID",
    "FROM_SCRATCH_START_SCHEMA_VERSION",
    "FromScratchStartError",
    "declares_from_scratch_start",
    "from_scratch_start_record",
    "require_from_scratch_start",
]
