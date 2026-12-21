from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fisheye.shared.sampled_training_frame_list import (
    SAMPLED_TRAINING_FRAME_LIST_SCHEMA_ID,
    read_sampled_training_frame_list,
    read_sampled_training_frame_list_document,
    sampled_training_frame_list_document,
    validate_sampled_training_frame_list,
)


def _document(indices: object, **overrides: object) -> dict[str, object]:
    document: dict[str, object] = {
        "schema_id": SAMPLED_TRAINING_FRAME_LIST_SCHEMA_ID,
        "schema_version": 1,
        "source_frame_indices": indices,
    }
    document.update(overrides)
    return document


def test_a_valid_frame_list_becomes_the_exact_int32_array_a_base_stores() -> None:
    validated = validate_sampled_training_frame_list(
        [0, 25, 75, 1000], source_frame_count=1010, skip_tail_frames=9
    )

    assert validated.dtype == np.dtype("int32")
    assert validated.tolist() == [0, 25, 75, 1000]


@pytest.mark.parametrize(
    "indices,reason",
    [
        ([], "empty"),
        ([3, 3], "strictly increasing"),
        ([5, 2], "strictly increasing"),
        ([-1, 2], "negative"),
        ([1, 2.0], "whole numbers"),
        ([1, True], "whole numbers"),
        ([1, "2"], "whole numbers"),
        ([0, 1001], "last frame that may be selected is 1000"),
    ],
)
def test_a_frame_list_that_cannot_be_decoded_as_asked_is_refused(
    indices: list[object], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        validate_sampled_training_frame_list(
            indices, source_frame_count=1010, skip_tail_frames=9
        )


def test_a_frame_list_document_is_read_back_as_its_indices(tmp_path: Path) -> None:
    path = tmp_path / "frames.json"
    path.write_text(json.dumps(_document([0, 25, 75])), encoding="utf-8")

    assert read_sampled_training_frame_list(path) == [0, 25, 75]


@pytest.mark.parametrize(
    "document,reason",
    [
        ([0, 25], "must be a JSON object"),
        (_document([0], schema_id="something.else"), "must declare schema_id"),
        (_document([0], schema_version=3), "must declare schema_version 1 or 2"),
        (_document([0], schema_version=True), "must declare schema_version 1 or 2"),
        # A version 1 list has no place for a selection block.
        (
            _document([0], selection={"method_id": "m", "method_version": 1}),
            "unknown fields",
        ),
        # A version 2 list must say how its frames were chosen.
        (_document([0], schema_version=2), "must say how its frames were chosen"),
        (_document([0], schema_version=2, selection="by hand"), "as a JSON object"),
        (
            _document([0], schema_version=2, selection={"method_version": 1}),
            "must name its method_id",
        ),
        (
            _document([0], schema_version=2, selection={"method_id": "m"}),
            "must state method_version",
        ),
        (
            _document(
                [0],
                schema_version=2,
                selection={"method_id": "m", "method_version": 0},
            ),
            "must state method_version",
        ),
        (
            _document(
                [0],
                schema_version=2,
                selection={"method_id": "m", "method_version": 1},
                note="x",
            ),
            "unknown fields",
        ),
        (_document([0], frame_step=5), "unknown fields"),
        (_document("0,25"), "as a JSON array"),
        (_document([0, 2.5]), "whole numbers"),
    ],
)
def test_a_malformed_frame_list_document_is_refused(
    tmp_path: Path, document: object, reason: str
) -> None:
    path = tmp_path / "frames.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match=reason):
        read_sampled_training_frame_list(path)


def test_a_frame_list_file_that_is_not_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "frames.json"
    path.write_text("0\n25\n75\n{", encoding="utf-8")

    with pytest.raises(ValueError, match="not valid JSON"):
        read_sampled_training_frame_list(path)


def test_a_version_1_document_reads_back_with_no_selection(tmp_path: Path) -> None:
    path = tmp_path / "frames.json"
    path.write_text(json.dumps(_document([0, 25, 75])), encoding="utf-8")

    document = read_sampled_training_frame_list_document(path)

    assert document.schema_version == 1
    assert document.source_frame_indices == (0, 25, 75)
    assert document.selection is None


def test_a_version_2_document_carries_how_the_frames_were_chosen(
    tmp_path: Path,
) -> None:
    selection = {
        "method_id": "palette.some_method",
        "method_version": 3,
        "parameters": {"threshold": 12.0},
    }
    built = sampled_training_frame_list_document([4, 9], selection=selection)
    path = tmp_path / "frames.json"
    path.write_text(json.dumps(built), encoding="utf-8")

    document = read_sampled_training_frame_list_document(path)

    assert built["schema_version"] == 2
    assert document.schema_version == 2
    assert document.source_frame_indices == (4, 9)
    assert document.selection == selection
    # The indices-only reader still works on a version 2 list.
    assert read_sampled_training_frame_list(path) == [4, 9]


def test_a_document_built_without_a_selection_is_the_version_1_form() -> None:
    assert sampled_training_frame_list_document([0, 25]) == _document([0, 25])


def test_a_selection_that_names_no_method_cannot_be_built() -> None:
    with pytest.raises(ValueError, match="must name its method_id"):
        sampled_training_frame_list_document([0], selection={"method_version": 1})
    with pytest.raises(ValueError):  # NaN is not JSON
        sampled_training_frame_list_document(
            [0],
            selection={"method_id": "m", "method_version": 1, "x": float("nan")},
        )
