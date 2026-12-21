"""Per-point keypoint origin codes, one codebook for every keypoint run.

A keypoint run that carries a ``keypoint_origin`` array (shape ``(rows,
points)``) records where each point came from, and declares the codes it
uses in its ``keypoint_origin_codes`` attr. Every run draws its codes from
this one codebook, so a code means the same thing in every run and a merged
set can combine runs without remapping.

Origin says only where a point came from. Whether a person reviewed it is a
separate fact: the run's review state plus the row's ``usable_keypoints``.
An untouched ``model_prediction`` or ``mask_derived`` point on an approved,
usable row is reviewed, and keeps its origin.

Codes are append-only. Never renumber or reuse one: stored runs and their
review-contract digests bind the codebook they declared.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

MISSING = "missing"
RECOVERED_HEAD = "recovered_head"
MASK_DERIVED = "mask_derived"
MANUAL = "manual"
EXISTING_KEYPOINT = "existing_keypoint"
MODEL_PREDICTION = "model_prediction"
MANUAL_NOT_VISIBLE = "manual_not_visible"

KEYPOINT_ORIGIN_CODES: Mapping[str, int] = MappingProxyType(
    {
        # No point: never labelled, or not derivable. A point a person clears is manual, not missing.
        MISSING: 0,
        # Head point carried from a recovered training sample.
        RECOVERED_HEAD: 1,
        # Derived from a subject mask (tail stations, snout tip).
        MASK_DERIVED: 2,
        # Placed, moved or cleared by a person in the editor.
        MANUAL: 3,
        # Carried by name from a native source keypoint run; that run's own
        # origin is not known here.
        EXISTING_KEYPOINT: 4,
        # Predicted by a keypoint model and not changed by a person.
        MODEL_PREDICTION: 5,
        # A person marked this point not visible (occluded or outside the crop). The point is NaN; this is a label, not a gap.
        MANUAL_NOT_VISIBLE: 6,
    }
)

MANUAL_CODE = KEYPOINT_ORIGIN_CODES[MANUAL]
EXISTING_KEYPOINT_CODE = KEYPOINT_ORIGIN_CODES[EXISTING_KEYPOINT]
MODEL_PREDICTION_CODE = KEYPOINT_ORIGIN_CODES[MODEL_PREDICTION]
MANUAL_NOT_VISIBLE_CODE = KEYPOINT_ORIGIN_CODES[MANUAL_NOT_VISIBLE]


def keypoint_origin_codebook(*names: str) -> dict[str, int]:
    """The ``keypoint_origin_codes`` attr for a run that uses ``names``.

    Entries come out in code order, so the attr is the same whichever order
    the names are given in. Unknown names are refused.
    """
    unknown = sorted(set(names) - set(KEYPOINT_ORIGIN_CODES))
    if unknown:
        raise ValueError(f"Unknown keypoint origin name(s): {', '.join(unknown)}")
    wanted = set(names)
    return {name: code for name, code in KEYPOINT_ORIGIN_CODES.items() if name in wanted}
