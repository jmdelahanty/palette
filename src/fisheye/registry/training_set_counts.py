"""Subject and dish counts of a training set, recorded when the set is written.

``Registry.upsert_training_set`` calls :func:`record` after it writes the
set's dataset list. The counts are read from the registry rows of the listed
datasets at that moment; callers cannot supply them. They are a snapshot of
what the registry knew when the set was recorded, not a live view: later
subject or dish corrections do not change them until the set is written again.

Per listed dataset id:

* registered subjects are the ``recording_subjects`` rows of the dataset's
  recording (``rs.recording_id = datasets.recording_id``) or rows naming the
  dataset itself (``rs.dataset_id``);
* dishes are those rows' ``dish_id`` plus ``provenance.dish_id``;
* ``provenance.subject_count`` is the number of fish in the recording.

Columns written on ``training_sets`` (migration that adds them: see
``fisheye.registry.migrations``):

``distinct_subject_count``
    distinct registered subject ids across the set.
``unidentified_subject_count``
    fish counted by ``subject_count`` without a registered id, per recording
    (``subject_count`` minus that recording's registered ids, when positive).
    Multi-fish recordings are imported without inventing fish ids, so their
    fish appear here, never in ``distinct_subject_count``.
``distinct_dish_count``
    distinct dish ids across the set.
``datasets_without_subject_count``
    listed datasets with no registered subject id, including count-only
    multi-fish datasets and unregistered ids.
``datasets_without_dish_count``
    listed datasets with no dish id, including unregistered ids.
``unregistered_dataset_count``
    listed ids that have no ``datasets`` row. They are counted, not refused:
    legacy sets list ids that are no longer (or were never) registered, and
    they are also counted as missing a subject and a dish.

A trigger clears the columns whenever ``dataset_ids_json`` changes, so a
writer that predates them (or any direct ``UPDATE``) leaves NULL, meaning
"not counted for this list", never counts for a different list.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Dict, Iterable, Optional

COUNT_COLUMNS = (
    "distinct_subject_count",
    "unidentified_subject_count",
    "distinct_dish_count",
    "datasets_without_subject_count",
    "datasets_without_dish_count",
    "unregistered_dataset_count",
)


def _text(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _positive_int(value: object) -> Optional[int]:
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if number >= 1 else None


def compute(conn: sqlite3.Connection, dataset_ids: Iterable[str]) -> Dict[str, int]:
    """Count subjects and dishes of ``dataset_ids`` from registry rows."""

    listed = sorted({text for text in (_text(item) for item in dataset_ids) if text})
    ids_json = json.dumps(listed)
    datasets = conn.execute(
        """
        SELECT l.value, d.dataset_id, d.recording_id, p.subject_count, p.dish_id
        FROM json_each(?) AS l
        LEFT JOIN datasets AS d ON d.dataset_id = l.value
        LEFT JOIN provenance AS p ON p.dataset_id = d.dataset_id;
        """,
        (ids_json,),
    ).fetchall()
    subject_rows = conn.execute(
        """
        SELECT DISTINCT d.dataset_id, rs.subject_id, rs.dish_id
        FROM json_each(?) AS l
        JOIN datasets AS d ON d.dataset_id = l.value
        JOIN recording_subjects AS rs
          ON rs.recording_id = d.recording_id OR rs.dataset_id = d.dataset_id;
        """,
        (ids_json,),
    ).fetchall()

    subjects_by_dataset: Dict[str, set] = {}
    dishes_by_dataset: Dict[str, set] = {}
    for dataset_id, subject_id, dish_id in subject_rows:
        subject, dish = _text(subject_id), _text(dish_id)
        if subject:
            subjects_by_dataset.setdefault(dataset_id, set()).add(subject)
        if dish:
            dishes_by_dataset.setdefault(dataset_id, set()).add(dish)

    all_subjects: set = set()
    all_dishes: set = set()
    # Fish per recording (a recording listed through two datasets counts once).
    fish_by_recording: Dict[str, int] = {}
    ids_by_recording: Dict[str, set] = {}
    counts = dict.fromkeys(COUNT_COLUMNS, 0)
    for _listed, dataset_id, recording_id, subject_count, provenance_dish in datasets:
        if dataset_id is None:
            counts["unregistered_dataset_count"] += 1
        subjects = subjects_by_dataset.get(dataset_id, set())
        dishes = set(dishes_by_dataset.get(dataset_id, set()))
        if _text(provenance_dish):
            dishes.add(_text(provenance_dish))
        all_subjects |= subjects
        all_dishes |= dishes
        counts["datasets_without_subject_count"] += 0 if subjects else 1
        counts["datasets_without_dish_count"] += 0 if dishes else 1
        if dataset_id is None:
            continue
        key = _text(recording_id) or f"dataset:{dataset_id}"
        ids_by_recording.setdefault(key, set()).update(subjects)
        fish = _positive_int(subject_count)
        if fish is not None:
            fish_by_recording[key] = max(fish, fish_by_recording.get(key, 0))
    counts["distinct_subject_count"] = len(all_subjects)
    counts["distinct_dish_count"] = len(all_dishes)
    counts["unidentified_subject_count"] = sum(
        max(fish - len(ids_by_recording[key]), 0)
        for key, fish in fish_by_recording.items()
    )
    return counts


def record(conn: sqlite3.Connection, *, set_id: str, dataset_ids: Iterable[str]) -> Dict[str, int]:
    """Compute the counts for ``dataset_ids`` and write them on ``set_id``'s row."""

    counts = compute(conn, dataset_ids)
    conn.execute(
        f"UPDATE training_sets SET {', '.join(f'{name} = :{name}' for name in COUNT_COLUMNS)} "
        "WHERE set_id = :set_id;",
        {**counts, "set_id": str(set_id)},
    )
    return counts


__all__ = ["COUNT_COLUMNS", "compute", "record"]
