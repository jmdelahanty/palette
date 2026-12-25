"""Eye geometry is measured through ``eye_geometry_recipe_kernel``, never a raw kernel.

The raw darkness-weighted kernels do not check the recipe they are handed
against the ruler they store: the raster kernel given recipe v2 returns raster
centres, and the edge kernel given recipe v1 returns edge centres (the edge
kernel's v1 default is deliberate: it is the crosswalk for stored raster-index
outputs, see ``test_mask_geometry_edge_ruler.py``).  Only
``eye_geometry_recipe_kernel(recipe)`` pairs a recipe with its kernel, so
Python sources under ``src/fisheye`` must not reference either raw kernel
outside ``shared/mask_geometry.py``, which owns both and the pairing.

The scan uses ``ast``: comments and docstrings that mention the names are
ignored.  A name, attribute or import of either kernel is an offence, and so is
a string literal that is exactly a kernel's name or a dotted path ending in it
(``getattr``/``importlib`` spellings); prose strings that merely contain a
name are not.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from fisheye.shared.mask_geometry import (
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2,
    STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE,
    STORED_POINT_CONVENTION_RASTER_INDEX,
    eye_geometry_recipe_kernel,
    measure_mask_ellipse_darkness_weighted,
    measure_mask_ellipse_darkness_weighted_edge,
    raster_index_points_to_pixel_edge,
)
from tests.unit.fisheye.test_mask_geometry_darkness_weighted import _random_eye

_SRC_ROOT = Path(__file__).resolve().parents[3] / "src" / "fisheye"
_OWNER = _SRC_ROOT / "shared" / "mask_geometry.py"
_RAW_KERNELS = frozenset(
    {
        measure_mask_ellipse_darkness_weighted.__name__,
        measure_mask_ellipse_darkness_weighted_edge.__name__,
    }
)


def _is_raw_kernel_spelling(value: str) -> bool:
    return value in _RAW_KERNELS or (" " not in value and value.rsplit(".", 1)[-1] in _RAW_KERNELS)


def _raw_kernel_references(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _RAW_KERNELS:
            found.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute) and node.attr in _RAW_KERNELS:
            found.append((node.lineno, node.attr))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name.rsplit(".", 1)[-1] in _RAW_KERNELS:
                    found.append((node.lineno, alias.name))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _is_raw_kernel_spelling(node.value):
            found.append((node.lineno, repr(node.value)))
    return sorted(found)


def test_only_mask_geometry_references_the_raw_eye_geometry_kernels() -> None:
    offenders = {
        str(path.relative_to(_SRC_ROOT)): refs
        for path in sorted(_SRC_ROOT.rglob("*.py"))
        if path != _OWNER and (refs := _raw_kernel_references(path))
    }
    assert offenders == {}, (
        "Measure eye geometry through fisheye.shared.mask_geometry.eye_geometry_recipe_kernel(recipe), "
        "which pairs each registered recipe with the kernel of its stored point convention; the raw "
        "kernels measure_mask_ellipse_darkness_weighted(_edge) do not check the recipe they are given "
        f"and would store centres on the wrong ruler. Raw-kernel references outside mask_geometry.py: {offenders}"
    )


def test_the_scan_sees_the_owner_references() -> None:
    """The owner defines and pairs both kernels, so a scan that finds nothing
    there is broken, not clean."""

    names = {name for _line, name in _raw_kernel_references(_OWNER)}
    assert _RAW_KERNELS <= names


def test_the_scan_ignores_comments_and_docstrings_and_flags_code_and_exact_strings(tmp_path: Path) -> None:
    source = tmp_path / "sample.py"
    source.write_text(
        '"""Uses measure_mask_ellipse_darkness_weighted via the recipe."""\n'
        "# measure_mask_ellipse_darkness_weighted_edge in a comment\n"
        "from fisheye.shared.mask_geometry import measure_mask_ellipse_darkness_weighted\n"
        "import fisheye.shared.mask_geometry as mg\n"
        "mg.measure_mask_ellipse_darkness_weighted_edge\n"
        'getattr(mg, "measure_mask_ellipse_darkness_weighted")\n'
        'message = "call measure_mask_ellipse_darkness_weighted through the recipe"\n',
        encoding="utf-8",
    )
    assert _raw_kernel_references(source) == [
        (3, "measure_mask_ellipse_darkness_weighted"),
        (5, "measure_mask_ellipse_darkness_weighted_edge"),
        (6, "'measure_mask_ellipse_darkness_weighted'"),
    ]


def test_raw_kernels_do_not_check_the_recipe_point_convention() -> None:
    """Why the guard exists: each raw kernel stores its own ruler whatever
    recipe it is handed (current behaviour, asserted, not endorsed)."""

    assert DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.stored_point_convention == STORED_POINT_CONVENTION_RASTER_INDEX
    assert (
        DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2.stored_point_convention
        == STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE
    )
    rng = np.random.default_rng(11)
    for _ in range(4):
        _angle, _coverage, image, mask = _random_eye(rng)
        v1 = eye_geometry_recipe_kernel(DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1)(
            image, mask, None, None, DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1
        )
        assert v1.success
        # Raster kernel handed v2: v1's raster centres, not v2's edge centres.
        raster_with_v2 = measure_mask_ellipse_darkness_weighted(
            image, mask, None, None, DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2
        )
        np.testing.assert_array_equal(raster_with_v2.ellipse, v1.ellipse)
        np.testing.assert_array_equal(raster_with_v2.centroid, v1.centroid)
        # Edge kernel handed v1: edge centres (v1 + 0.5 px) under the v1 recipe.
        edge_with_v1 = measure_mask_ellipse_darkness_weighted_edge(
            image, mask, None, None, DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1
        )
        np.testing.assert_array_equal(edge_with_v1.ellipse[:2], raster_index_points_to_pixel_edge(v1.ellipse[:2]))
        np.testing.assert_array_equal(edge_with_v1.ellipse[2:], v1.ellipse[2:])
        assert not np.array_equal(edge_with_v1.ellipse[:2], v1.ellipse[:2])
