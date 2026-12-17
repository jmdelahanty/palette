"""``registry.write_policy`` is the only owner of the registry-write switch.

Stages read ``PALETTE_DISABLE_REGISTRY_WRITES`` through
``registry_writes_disabled`` and name it through
``REGISTRY_WRITES_DISABLED_ENV``. A private copy of the literal can drift from
the owner's truthy-value grammar, so Python sources under ``src/fisheye`` must
not spell it outside ``write_policy.py``. Shell launchers export it and are
out of scope.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from fisheye.detection import detect_keypoints_yolo
from fisheye.refinement import refine_keypoints
from fisheye.registry.write_policy import REGISTRY_WRITES_DISABLED_ENV
from fisheye.tracking import crop

_SRC_ROOT = Path(__file__).resolve().parents[3] / "src" / "fisheye"
_OWNER = _SRC_ROOT / "registry" / "write_policy.py"


def _string_literal_uses(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value == REGISTRY_WRITES_DISABLED_ENV
    ]


def test_only_write_policy_spells_the_registry_write_switch() -> None:
    offenders = {
        str(path.relative_to(_SRC_ROOT)): lines
        for path in sorted(_SRC_ROOT.rglob("*.py"))
        if path != _OWNER and (lines := _string_literal_uses(path))
    }
    assert offenders == {}, (
        "Use fisheye.registry.write_policy (registry_writes_disabled / "
        f"REGISTRY_WRITES_DISABLED_ENV) instead of private copies: {offenders}"
    )


@pytest.mark.parametrize("module", [detect_keypoints_yolo, refine_keypoints, crop])
def test_stage_writers_read_the_switch_through_the_owner(module) -> None:
    assert not hasattr(module, "_registry_writes_disabled")
    assert not hasattr(module, "_DISABLE_REGISTRY_WRITES_ENV")
    assert "registry_writes_disabled" in vars(module)


@pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
def test_crop_status_write_is_deferred_for_every_owner_truthy_value(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(REGISTRY_WRITES_DISABLED_ENV, value)
    assert crop.registry_writes_disabled() is True
    assert detect_keypoints_yolo.registry_writes_disabled() is True
    assert refine_keypoints.registry_writes_disabled() is True
