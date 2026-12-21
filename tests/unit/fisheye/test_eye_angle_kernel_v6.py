"""eye_angle_analysis.v6 arithmetic that moved into eye_angle_kernel with _process_chunk.

Companion to test_eye_angle_kernel.py (PR #572): the v6 names are re-exported
from eye_angle_analysis as the same objects, and the kernel still imports with
dask, rich and h5py blocked.
"""

from __future__ import annotations

from fisheye.analysis import eye_angle_analysis as writer
from fisheye.analysis import eye_angle_kernel as kernel

V6_MOVED_NAMES = (
    "REASON_BODY_FRAME_KEYPOINT_FALLBACK",
    "REASON_CODE_MAP_V6",
    "EYE_ANGLE_BODY_FRAME_SOURCE_NONE",
    "EYE_ANGLE_BODY_FRAME_SOURCE_SUPPLIED",
    "EYE_ANGLE_BODY_FRAME_SOURCE_KEYPOINT_FALLBACK",
    "_supplied_body_frame_usable",
    "_process_chunk_v6",
    "_merge_supplied_body_frame",
    "_process_chunk_with_supplied_body_frame",
    "_process_chunk_with_body_frame",
)


def test_v6_names_are_reexported_as_the_kernel_objects() -> None:
    assert [n for n in V6_MOVED_NAMES if getattr(writer, n) is not getattr(kernel, n)] == []


def test_v6_reason_map_extends_the_v5_map() -> None:
    assert kernel.REASON_CODE_MAP_V6 == {
        **kernel.REASON_CODE_MAP,
        64: "body_frame_keypoint_fallback",
    }
    assert int(kernel.REASON_BODY_FRAME_KEYPOINT_FALLBACK) == 64
