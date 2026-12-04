"""Registry migration numbers form one gapless, ordered sequence.

Migrations are applied by version above ``MAX(version)`` in ``schema_version``
(``Registry._current_schema_version``). A registry migrated by code holding a
later number while an earlier one is still on another branch would never run
that earlier migration. Two branches that each add "the next" migration must
therefore land in order and with distinct numbers; these checks make a gap,
a duplicate or a misnamed body fail CI instead of a live registry.
"""

from __future__ import annotations

from fisheye.registry.db import Registry
from fisheye.registry.migrations import (
    ADDITIVE_MIGRATIONS,
    LATEST_MIGRATION_VERSION,
    MIGRATION_METHODS,
)


def test_migration_versions_are_gapless_unique_and_ordered() -> None:
    versions = [version for version, _name, _method in MIGRATION_METHODS]
    assert versions == list(range(1, LATEST_MIGRATION_VERSION + 1)), (
        "migration versions must run 1..LATEST with no gap or duplicate; "
        f"missing {sorted(set(range(1, LATEST_MIGRATION_VERSION + 1)) - set(versions))}"
    )


def test_migration_bodies_are_named_for_their_version_and_exist() -> None:
    for version, _name, method in MIGRATION_METHODS:
        assert method.startswith(f"_migration_{version:03d}_"), (version, method)
        assert callable(getattr(Registry, method, None)), method
    names = [name for _version, name, _method in MIGRATION_METHODS]
    assert len(names) == len(set(names))


def test_additive_migrations_are_known_versions() -> None:
    versions = {version for version, _name, _method in MIGRATION_METHODS}
    assert set(ADDITIVE_MIGRATIONS) <= versions
