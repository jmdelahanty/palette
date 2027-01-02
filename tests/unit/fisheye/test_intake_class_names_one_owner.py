"""The intake class names have one owner: ``fisheye.shared.intake_class``.

The registry module ``recording_intake_class`` takes the names from it. The
text migration 088 stored for the two value triggers is a literal there, so
this file also keeps that literal equal to the shared names as they are today.
"""

from __future__ import annotations

import ast
from pathlib import Path

from fisheye.registry import recording_intake_class as registry_names
from fisheye.shared import intake_class as owner

REPO = Path(__file__).resolve().parents[3]
CLASS_NAMES = ("sealed_transfer_v2", "external_unsealed_v1")


def test_the_registry_module_takes_the_class_names_from_the_shared_owner() -> None:
    assert (owner.INTAKE_CLASS_SEALED, owner.INTAKE_CLASS_EXTERNAL) == CLASS_NAMES
    assert registry_names.SEALED_TRANSFER_INTAKE_CLASS is owner.INTAKE_CLASS_SEALED
    assert registry_names.EXTERNAL_UNSEALED_INTAKE_CLASS is owner.INTAKE_CLASS_EXTERNAL
    assert registry_names.INTAKE_CLASSES == owner.INTAKE_CLASSES


def test_the_text_migration_088_stored_names_exactly_the_shared_classes() -> None:
    # A third shared class does not reach the stored triggers by itself: this
    # fails first, and the class then needs a migration that replaces them.
    assert registry_names._ALLOWED_SQL == ", ".join(f"'{name}'" for name in owner.INTAKE_CLASSES)
    for sql in (registry_names.VALUE_INSERT_TRIGGER_SQL, registry_names.VALUE_UPDATE_TRIGGER_SQL):
        assert "NOT IN ('sealed_transfer_v2', 'external_unsealed_v1')" in sql


def test_no_other_source_file_spells_a_class_name_as_a_value() -> None:
    """A string constant that is exactly a class name exists in the owner only."""

    package = REPO / "src" / "fisheye"
    spelled = set()
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and node.value in CLASS_NAMES:
                spelled.add(path.relative_to(package).as_posix())
    assert spelled == {"shared/intake_class.py"}
