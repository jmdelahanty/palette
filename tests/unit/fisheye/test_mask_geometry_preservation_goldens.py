"""Golden outputs of the existing mask-ellipse estimators.

These pin the exact bytes ``measure_mask_ellipse`` (the contour fit stored by
subject shape) and ``measure_mask_ellipse_moments`` return on fixed inputs, and
the two method strings, so that later work on darkness-weighted eye geometry
can prove both are unchanged.  The goldens were recorded on the source before
that work began; never regenerate them to make a change pass.
"""

from __future__ import annotations

import hashlib
from typing import Callable

import cv2
import numpy as np
import pytest

from fisheye.shared.mask_geometry import (
    DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS,
    MASK_ELLIPSE_METHOD,
    MASK_ELLIPSE_MOMENTS_METHOD,
    measure_mask_ellipse,
    measure_mask_ellipse_moments,
)


def _drawn(angle: int, semi_axes=(9, 6), center=(40, 40)) -> np.ndarray:
    mask = np.zeros((80, 80), dtype=np.uint8)
    cv2.ellipse(mask, center, semi_axes, angle, 0, 360, 1, -1)
    return mask.astype(bool)


def _coverage(center_xy, semi_major, semi_minor, angle_deg, size=40, supersample=8) -> np.ndarray:
    theta = np.radians(angle_deg)
    offsets = (np.arange(supersample) + 0.5) / supersample - 0.5
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    dx = xx[..., None, None] + offsets[:, None] - center_xy[0]
    dy = yy[..., None, None] + offsets[None, :] - center_xy[1]
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = -dx * np.sin(theta) + dy * np.cos(theta)
    return ((u / semi_major) ** 2 + (v / semi_minor) ** 2 <= 1.0).mean(axis=(2, 3))


def _line(length: int) -> np.ndarray:
    mask = np.zeros((40, 40), dtype=bool)
    mask[20, 5 : 5 + length] = True
    return mask


def _two_components() -> np.ndarray:
    mask = np.zeros((60, 60), dtype=bool)
    mask[10:16, 10:20] = True
    mask[10:16, 40:44] = True
    return mask


def _holed() -> np.ndarray:
    mask = np.zeros((60, 60), dtype=bool)
    mask[10:30, 10:30] = True
    mask[15:25, 15:25] = False
    return mask


def _soft() -> tuple[np.ndarray, np.ndarray]:
    coverage = _coverage((20.3, 19.6), 9.0, 5.75, 37.2)
    return coverage > 0, coverage


def _graded() -> tuple[np.ndarray, np.ndarray]:
    mask = _drawn(30)
    yy, xx = np.indices(mask.shape)
    return mask, 1.0 + 0.05 * xx + 0.02 * yy


CASES: dict[str, Callable[[], tuple[np.ndarray, np.ndarray | None]]] = {
    **{f"drawn_{angle}": (lambda angle=angle: (_drawn(angle), None)) for angle in (0, 30, 60, 90, 135)},
    "subpixel_binary": lambda: (_coverage((20.3, 19.6), 9.0, 5.75, 37.2) >= 0.5, None),
    "soft_coverage_weights": _soft,
    "graded_weights": _graded,
    "empty": lambda: (np.zeros((20, 20), dtype=bool), None),
    "twelve_pixel_line": lambda: (_line(12), None),
    "thirteen_pixel_line": lambda: (_line(13), None),
    "collinear_twenty": lambda: (_line(20), None),
    "two_components": lambda: (_two_components(), None),
    "holed": lambda: (_holed(), None),
}


def _digest_result(result) -> str:
    success, ellipse, centroid, contour, reason = result
    digest = hashlib.sha256()
    digest.update(repr((bool(success), reason)).encode())
    for array in (ellipse, centroid):
        array = np.asarray(array)
        digest.update(f"{array.dtype.str}{array.shape}".encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    if contour is None:
        digest.update(b"contour:none")
    else:
        contour = np.asarray(contour)
        digest.update(f"{contour.dtype.str}{contour.shape}".encode())
        digest.update(np.ascontiguousarray(contour).tobytes())
    return digest.hexdigest()


# (measure_mask_ellipse, measure_mask_ellipse_moments) result digests, recorded
# at 6a1e61fd3 with OpenCV 4.12.0 and NumPy 2.2.6.
GOLDEN: dict[str, tuple[str, str]] = {
    "drawn_0": (
        "921d1f7ce816f5003414171b5f312661863f696e3e94f5a97be1cdb36b014af8",
        "649243b10968ed2681f9d089894dc5b3e19aca705260f2e78fd6f918533873cd",
    ),
    "drawn_30": (
        "06f7492073c8e1bce4777764a46c2044a6c0edf40a2cbfd68f4ee2f0c3b94810",
        "822d2e18d9bd68af49fb9e4e2de5c466d9200f8f97d721f2658cd98c96cf614e",
    ),
    "drawn_60": (
        "fcd137d192c0e37c634dd14e0fafff95bc6358ea2173e04fb3dcf4cf5cfcd4ff",
        "5f4c2497a2dbd872585d54a01ebe2517f500cc2e96bff2cec93f2ceaa42c4514",
    ),
    "drawn_90": (
        "d4333245583f739b52854b655f8283e1b7b0de507a12ae819c760c901eb21ede",
        "7a3c8babbc8650cdae68f4d0b034c73b7a3cf85356a748ca9d0f0d54f0a634e2",
    ),
    "drawn_135": (
        "4eeb112d64a3343c91400a18da4aaa4af1a26afd0a33d761a90cf81fc32ae48f",
        "f1417e73b78aeed696b3e104d799d0394fd39338db4b8557cd989e00ed9266bb",
    ),
    "subpixel_binary": (
        "cf440a34bf7a97041f622a0176363c74a2eb3b519c18b568f53cd2f6311c32df",
        "e499b80cb8aa7a96ff7495ecea5008039a7093fc70a41072d5209ece4e8ba487",
    ),
    "soft_coverage_weights": (
        "42b99f5b7895a0d128c719af2dcf3bc6a1f321f1dcfcdc2f23bb8193c409286b",
        "cd49cfbc69260671ccbdfebbb15f2f1cd09aaa1729397f305973abdef21e4b74",
    ),
    "graded_weights": (
        "06f7492073c8e1bce4777764a46c2044a6c0edf40a2cbfd68f4ee2f0c3b94810",
        "4d7e4a93fe61ef563811c0474fcd88d2a347e470ca532321d9e84745753872e2",
    ),
    "empty": (
        "decd539fbc84c4e1cd716336d004a01132be2152dd414144989488e8bb3b8698",
        "decd539fbc84c4e1cd716336d004a01132be2152dd414144989488e8bb3b8698",
    ),
    "twelve_pixel_line": (
        "c9df546af3249215a9a4b85efcdbaa4425b21663901c847b0b5be991f32823c3",
        "9119f0ca98ee5e730af4d8f008797ceb5e2777f74a65ad2e09df3cca1f003837",
    ),
    "thirteen_pixel_line": (
        "e157be228f9c1aee6a1ce1275a5e4aecb65d9b67a3e719e55633ee21055c30ed",
        "b038b47374bd7a5b4e714e01eb48dba404181c617654c2f17887e453c9e4b720",
    ),
    "collinear_twenty": (
        "11b5a62aa89ae081631e4e446c618b94982e6a3afa4d021b0a57f2f953c6931c",
        "366f1683155d9720f401c3a098f2560c211aa22820e58ba1f4a85b719cc4e29b",
    ),
    "two_components": (
        "4861c65ecc5fc03dd709349c94278eec1954c16b64e0371765be7e50fd61fbbe",
        "4b01b6604b94be258b72bf33f2eea63f194e678317856c8461b0d0c6d40f911c",
    ),
    "holed": (
        "abb45c67fdc32989184e50db0b74c0a0dbc488ba272bbddccf135617d88d1b23",
        "26fd22aa044019e4d349ba1e31f45989d809a896fa95936a1f8ec135fa55b14b",
    ),
}


def test_method_strings_are_unchanged() -> None:
    assert MASK_ELLIPSE_METHOD == "cv2.fitEllipse_component_contour_min_13_foreground_pixels_v2"
    assert MASK_ELLIPSE_MOMENTS_METHOD == "second_moments_all_mask_pixels_min_13_foreground_pixels_v1"
    assert DEFAULT_MIN_ELLIPSE_FOREGROUND_PIXELS == 13


def test_every_case_has_a_golden() -> None:
    assert set(GOLDEN) == set(CASES)


@pytest.mark.parametrize("name", sorted(CASES))
def test_contour_fit_matches_golden(name: str) -> None:
    mask, _weights = CASES[name]()
    assert _digest_result(measure_mask_ellipse(mask)) == GOLDEN[name][0]


@pytest.mark.parametrize("name", sorted(CASES))
def test_moments_fit_matches_golden(name: str) -> None:
    mask, weights = CASES[name]()
    assert _digest_result(measure_mask_ellipse_moments(mask, weights)) == GOLDEN[name][1]
