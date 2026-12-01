"""Training-set subject and dish counts recorded by ``upsert_training_set``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

from fisheye.registry import training_set_counts
from fisheye.registry.db import Registry
from fisheye.registry.migrations import ADDITIVE_MIGRATIONS, MIGRATION_METHODS

COUNT_VERSION = next(
    version for version, name, _ in MIGRATION_METHODS if name == "training_set_subject_counts"
)


def _add_dataset(
    registry: Registry,
    dataset_id: str,
    *,
    recording_id: Optional[str] = None,
    subject_ids: Sequence[str] = (),
    dish_id: Optional[str] = None,
    subject_count: Optional[int] = None,
    provenance: bool = True,
) -> None:
    recording_id = recording_id or f"rec_{dataset_id}"
    conn = registry.conn
    conn.execute("INSERT OR IGNORE INTO recordings (recording_id) VALUES (?);", (recording_id,))
    conn.execute(
        "INSERT INTO datasets (dataset_id, zarr_path, recording_id) VALUES (?, ?, ?);",
        (dataset_id, f"/tmp/{dataset_id}.zarr", recording_id),
    )
    if provenance:
        conn.execute(
            "INSERT INTO provenance (dataset_id, subject_count, dish_id) VALUES (?, ?, ?);",
            (dataset_id, subject_count, dish_id),
        )
    if dish_id:
        conn.execute("INSERT OR IGNORE INTO dishes (dish_id) VALUES (?);", (dish_id,))
    for subject_id in subject_ids:
        conn.execute("INSERT OR IGNORE INTO subjects (subject_id, dish_id) VALUES (?, ?);", (subject_id, dish_id))
        conn.execute(
            "INSERT OR IGNORE INTO recording_subjects (recording_id, subject_id, dataset_id, dish_id) "
            "VALUES (?, ?, ?, ?);",
            (recording_id, subject_id, dataset_id, dish_id),
        )
    conn.commit()


def _upsert(registry: Registry, dataset_ids: Sequence[str], set_id: str = "set_v001") -> None:
    registry.upsert_training_set(
        set_id=set_id,
        name="set",
        task_type="pose",
        query_filter=None,
        dataset_ids=dataset_ids,
    )


def _counts(registry: Registry, set_id: str = "set_v001") -> dict:
    row = registry.conn.execute(
        f"SELECT {', '.join(training_set_counts.COUNT_COLUMNS)} FROM training_sets WHERE set_id = ?;",
        (set_id,),
    ).fetchone()
    return dict(zip(training_set_counts.COUNT_COLUMNS, row))


def _expected(**overrides: int) -> dict:
    return {**dict.fromkeys(training_set_counts.COUNT_COLUMNS, 0), **overrides}


def test_migration_is_registered_and_additive() -> None:
    assert (COUNT_VERSION, "training_set_subject_counts", "_migration_081_training_set_subject_counts") in MIGRATION_METHODS
    assert COUNT_VERSION in ADDITIVE_MIGRATIONS


def test_single_fish_datasets_count_distinct_subjects_and_dishes(tmp_path: Path) -> None:
    registry = Registry(tmp_path / "registry.sqlite")
    # The same fish recorded twice (two recordings), one other fish, two dishes.
    _add_dataset(registry, "d1", subject_ids=["fish_a"], dish_id="dish_1", subject_count=1)
    _add_dataset(registry, "d2", subject_ids=["fish_a"], dish_id="dish_1", subject_count=1)
    _add_dataset(registry, "d3", subject_ids=["fish_b"], dish_id="dish_2", subject_count=1)
    # A second dataset of d3's recording (e.g. a crop) adds nothing.
    _add_dataset(registry, "d3_crop", recording_id="rec_d3", provenance=False)
    _upsert(registry, ["d1", "d2", "d3", "d3_crop", "d1"])

    assert _counts(registry) == _expected(distinct_subject_count=2, distinct_dish_count=2)
    registry.close()


def test_multi_fish_datasets_count_fish_separately_from_ids(tmp_path: Path) -> None:
    registry = Registry(tmp_path / "registry.sqlite")
    _add_dataset(registry, "single", subject_ids=["fish_a"], dish_id="dish_1", subject_count=1)
    _add_dataset(registry, "five", dish_id="dish_5", subject_count=5)
    _add_dataset(registry, "ten", dish_id="dish_10", subject_count=10)
    # A second dataset of the five-fish recording does not count its fish again.
    _add_dataset(registry, "five_crop", recording_id="rec_five", subject_count=5)
    # Two of three fish identified: one fish is unidentified.
    _add_dataset(registry, "partial", subject_ids=["fish_p", "fish_q"], dish_id="dish_p", subject_count=3)
    _upsert(registry, ["single", "five", "five_crop", "ten", "partial"])

    assert _counts(registry) == _expected(
        distinct_subject_count=3,
        unidentified_subject_count=5 + 10 + 1,
        distinct_dish_count=4,
        datasets_without_subject_count=3,
        datasets_without_dish_count=1,
    )
    registry.close()


def test_datasets_without_subject_or_dish_records_are_counted_missing(tmp_path: Path) -> None:
    registry = Registry(tmp_path / "registry.sqlite")
    _add_dataset(registry, "complete", subject_ids=["fish_a"], dish_id="dish_1", subject_count=1)
    _add_dataset(registry, "no_subject", dish_id="dish_2")
    _add_dataset(registry, "no_dish", subject_ids=["fish_b"])
    _add_dataset(registry, "nothing", provenance=False)
    _upsert(registry, ["complete", "no_subject", "no_dish", "nothing"])

    assert _counts(registry) == _expected(
        distinct_subject_count=2,
        distinct_dish_count=2,
        datasets_without_subject_count=2,
        datasets_without_dish_count=2,
    )
    registry.close()


def test_unknown_dataset_ids_are_counted_missing_not_refused(tmp_path: Path) -> None:
    registry = Registry(tmp_path / "registry.sqlite")
    _add_dataset(registry, "known", subject_ids=["fish_a"], dish_id="dish_1", subject_count=1)
    _upsert(registry, ["known", "never_registered", "legacy-session-uuid"])

    assert _counts(registry) == _expected(
        distinct_subject_count=1,
        distinct_dish_count=1,
        datasets_without_subject_count=2,
        datasets_without_dish_count=2,
        unregistered_dataset_count=2,
    )
    registry.close()


def test_reupsert_recomputes_counts_from_registry_rows(tmp_path: Path) -> None:
    registry = Registry(tmp_path / "registry.sqlite")
    _add_dataset(registry, "d1", subject_ids=["fish_a"], dish_id="dish_1", subject_count=1)
    _add_dataset(registry, "d2")
    _upsert(registry, ["d1", "d2"])
    assert _counts(registry) == _expected(
        distinct_subject_count=1, distinct_dish_count=1,
        datasets_without_subject_count=1, datasets_without_dish_count=1,
    )

    # Same list, but the registry now knows d2's fish: re-upsert recomputes.
    registry.conn.execute("INSERT INTO dishes (dish_id) VALUES ('dish_2');")
    registry.conn.execute("INSERT INTO subjects (subject_id) VALUES ('fish_b');")
    registry.conn.execute(
        "INSERT INTO recording_subjects (recording_id, subject_id, dish_id) VALUES ('rec_d2', 'fish_b', 'dish_2');"
    )
    registry.conn.commit()
    _upsert(registry, ["d1", "d2"])
    assert _counts(registry) == _expected(distinct_subject_count=2, distinct_dish_count=2)

    # A changed list recomputes too.
    _upsert(registry, ["d2"])
    assert _counts(registry) == _expected(distinct_subject_count=1, distinct_dish_count=1)
    registry.close()


def test_direct_dataset_list_update_clears_counts(tmp_path: Path) -> None:
    """A writer that predates the columns cannot leave counts for another list."""

    registry = Registry(tmp_path / "registry.sqlite")
    _add_dataset(registry, "d1", subject_ids=["fish_a"], dish_id="dish_1", subject_count=1)
    _upsert(registry, ["d1"])
    # Rewriting the same list leaves the counts.
    registry.conn.execute("UPDATE training_sets SET dataset_ids_json = '[\"d1\"]', name = 'x';")
    assert _counts(registry)["distinct_subject_count"] == 1
    registry.conn.execute("UPDATE training_sets SET dataset_ids_json = '[\"d1\", \"d2\"]';")
    assert _counts(registry) == dict.fromkeys(training_set_counts.COUNT_COLUMNS)
    # An old-style upsert (no count write) of a changed list also leaves NULL.
    _upsert(registry, ["d1"])
    registry.conn.execute(
        "INSERT INTO training_sets (set_id, dataset_ids_json) VALUES ('set_v001', '[\"d9\"]') "
        "ON CONFLICT(set_id) DO UPDATE SET dataset_ids_json = excluded.dataset_ids_json;"
    )
    assert _counts(registry) == dict.fromkeys(training_set_counts.COUNT_COLUMNS)
    registry.close()


def test_remap_recomputes_counts(tmp_path: Path) -> None:
    from fisheye.registry.maintenance import _remap_training_set_dataset_ids

    registry = Registry(tmp_path / "registry.sqlite")
    _add_dataset(registry, "src_1", subject_ids=["fish_a"], dish_id="dish_1", subject_count=1)
    registry.conn.execute(
        "UPDATE datasets SET session_uuid = 'uuid-1', artifact_kind = 'source_recording' WHERE dataset_id = 'src_1';"
    )
    registry.conn.commit()
    _upsert(registry, ["uuid-1"])
    assert _counts(registry)["unregistered_dataset_count"] == 1

    summary = _remap_training_set_dataset_ids(registry, dry_run=False)
    assert summary["ids_remapped"] == 1
    assert _counts(registry) == _expected(distinct_subject_count=1, distinct_dish_count=1)
    registry.close()


def test_migration_applies_on_previous_schema_registry_and_old_rows_read_null(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "registry.sqlite"
    original = Registry._schema_migrations

    def _before_counts(self):
        return [item for item in original(self) if item[0] < COUNT_VERSION]

    monkeypatch.setattr(Registry, "_schema_migrations", _before_counts)
    old = Registry(path)
    columns = {row["name"] for row in old.conn.execute("PRAGMA table_info(training_sets);")}
    assert not columns & set(training_set_counts.COUNT_COLUMNS)
    assert old.conn.execute("SELECT MAX(version) FROM schema_version;").fetchone()[0] == COUNT_VERSION - 1
    old.conn.execute(
        "INSERT INTO training_sets (set_id, name, dataset_ids_json, created_utc) VALUES ('old_set', 'old', ?, 't');",
        (json.dumps(["d1"]),),
    )
    old.conn.commit()
    old.close()
    monkeypatch.setattr(Registry, "_schema_migrations", original)

    registry = Registry(path)
    version_row = registry.conn.execute(
        "SELECT version, additive FROM schema_version WHERE version = ?;", (COUNT_VERSION,)
    ).fetchone()
    assert tuple(version_row) == (COUNT_VERSION, 1)
    assert _counts(registry, "old_set") == dict.fromkeys(training_set_counts.COUNT_COLUMNS)
    _upsert(registry, ["d1"], set_id="old_set")
    assert _counts(registry, "old_set") == _expected(
        datasets_without_subject_count=1, datasets_without_dish_count=1, unregistered_dataset_count=1
    )
    registry.close()
