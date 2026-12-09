"""The one vocabulary for keypoint run review, and the one writer of it.

A refined keypoint run carries ``attrs["keypoint_review_status"]``, a mapping
whose ``state`` says how a person (or an algorithmic policy) judged the whole
run. Rows inside a run are judged separately by the ``usable_keypoints``
array, which export and training read; this module does not cover rows.

States:

``approved``
    The run was reviewed and may be used for its ``intended_use``.
``needs_review``
    The run still needs a person to look at it.
``rejected``
    A reviewer or admin flagged the run as unusable.

``pending`` was accepted by older tools but no stored keypoint run or
registry row uses it; it means the same as ``needs_review`` and may no
longer be written. Readers that meet it should treat it as not approved.

``scripts/check_keypoint_review_vocabulary.py`` keeps writes of the status
attribute inside this module and stops new copies of the state list.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

KEYPOINT_REVIEW_STATUS_ATTR = "keypoint_review_status"

APPROVED = "approved"
NEEDS_REVIEW = "needs_review"
REJECTED = "rejected"

KEYPOINT_REVIEW_STATES: tuple[str, ...] = (APPROVED, NEEDS_REVIEW, REJECTED)
RETIRED_KEYPOINT_REVIEW_STATES: tuple[str, ...] = ("pending",)


class KeypointReviewStateError(ValueError):
    """A keypoint review state outside the allowed vocabulary."""


def require_keypoint_review_state(state: object) -> str:
    """Return ``state`` if it may be written, else raise."""

    if isinstance(state, str) and state in KEYPOINT_REVIEW_STATES:
        return state
    if isinstance(state, str) and state in RETIRED_KEYPOINT_REVIEW_STATES:
        raise KeypointReviewStateError(
            f"Keypoint review state {state!r} is retired; use {NEEDS_REVIEW!r}."
        )
    raise KeypointReviewStateError(
        f"Unsupported keypoint review state {state!r}; expected one of "
        f"{', '.join(KEYPOINT_REVIEW_STATES)}."
    )


def write_keypoint_review_status(
    attrs: MutableMapping[str, Any], payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate ``payload["state"]`` and store ``payload`` in ``attrs``.

    ``attrs`` may be a zarr attributes object or a plain dict that the caller
    later writes back with ``attrs.put``. Returns the stored mapping.
    """

    if not isinstance(payload, Mapping):
        raise KeypointReviewStateError(
            f"Keypoint review status must be a mapping, got {type(payload).__name__}."
        )
    require_keypoint_review_state(payload.get("state"))
    stored = dict(payload)
    attrs[KEYPOINT_REVIEW_STATUS_ATTR] = stored
    return stored
