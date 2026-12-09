from __future__ import annotations

import pytest

from fisheye.shared.keypoint_review_state import (
    KEYPOINT_REVIEW_STATES,
    KEYPOINT_REVIEW_STATUS_ATTR,
    KeypointReviewStateError,
    require_keypoint_review_state,
    write_keypoint_review_status,
)


def test_vocabulary_matches_the_historical_four_states() -> None:
    # Same words and order as the CLI choices before the owner existed.
    assert KEYPOINT_REVIEW_STATES == ("approved", "pending", "rejected", "needs_review")


@pytest.mark.parametrize("state", KEYPOINT_REVIEW_STATES)
def test_allowed_states_pass_unchanged(state: str) -> None:
    assert require_keypoint_review_state(state) == state


@pytest.mark.parametrize("state", [None, "", "Approved", " approved", "accepted", 1])
def test_other_states_are_refused(state: object) -> None:
    with pytest.raises(KeypointReviewStateError):
        require_keypoint_review_state(state)


def test_write_stores_a_copy_of_the_payload() -> None:
    attrs: dict[str, object] = {"other": 1}
    payload = {"state": "rejected", "reviewer": "admin", "notes": "eyes swapped"}
    stored = write_keypoint_review_status(attrs, payload)
    assert attrs[KEYPOINT_REVIEW_STATUS_ATTR] == payload
    assert stored == payload and stored is not payload
    assert attrs["other"] == 1


@pytest.mark.parametrize("payload", [{"state": "accepted"}, {"method": "manual"}, "approved"])
def test_refused_write_leaves_attrs_untouched(payload: object) -> None:
    attrs = {KEYPOINT_REVIEW_STATUS_ATTR: {"state": "approved"}}
    with pytest.raises(KeypointReviewStateError):
        write_keypoint_review_status(attrs, payload)  # type: ignore[arg-type]
    assert attrs == {KEYPOINT_REVIEW_STATUS_ATTR: {"state": "approved"}}
