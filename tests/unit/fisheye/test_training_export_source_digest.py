"""The digest of what a merged training export read from a source store, and its record.

``palette.training_export_source_rows_sha256.v1`` /
``palette.training_export_source_run_digests.v1``
(``fisheye.shared.training_export_source_digest``).
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from zarr.core.dtype import VariableLengthUTF8

from fisheye.shared import training_export_source_digest as sd
from fisheye.shared.detect_reason_codec import decode_reason_bytes, encode_reason_bytes

MASK_PATH = "refined_subject_masks_runs/run_a/masks_roi"
IMAGE_PATH = "crop_runs/crop_a/roi_images"


def _values(shape=(5, 2, 3), dtype=np.uint8, seed=3) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 200, size=shape).astype(dtype)


def _digest(part: str, values: np.ndarray, *, path: str = MASK_PATH, blocks=None) -> dict:
    hasher = sd.SourceRowsHasher(part)
    if blocks is None:
        hasher.add(path, values, rows="all")
    else:
        hasher.begin(path, values.dtype, values.shape, rows="all")
        start = 0
        for size in blocks:
            hasher.update(values[start:start + size])
            start += size
        hasher.end()
    return hasher.result()


def _hashers(labels: np.ndarray | None = None, images: np.ndarray | None = None):
    label_hasher = sd.SourceRowsHasher("labels")
    label_hasher.add(MASK_PATH, _values() if labels is None else labels, rows="all")
    image_hasher = sd.SourceRowsHasher("images")
    image_hasher.add(IMAGE_PATH, _values(seed=4) if images is None else images, rows="all")
    return label_hasher, image_hasher


def _record(source_index: int = 0, **overrides) -> dict:
    labels, images = _hashers()
    arguments = dict(
        source_index=source_index,
        dataset_id=f"rec_{source_index}",
        store_path=f"/data/rec_{source_index}_training.zarr",
        label_runs=[{"path": "refined_subject_masks_runs/run_a", "edit_revision": 4}],
        image_runs=[{"path": "crop_runs/crop_a", "edit_revision": None}],
        labels=labels,
        images=images,
    )
    arguments.update(overrides)
    return sd.build_source_record(**arguments)


def _payload(count: int = 2) -> dict:
    return sd.build_source_run_digests([_record(index) for index in range(count)], export_tool="tests.exporter")


# --- the hasher ---------------------------------------------------------------


def test_the_digest_layout_is_seed_then_header_then_bytes_per_array() -> None:
    masks = np.arange(12, dtype="<i2").reshape(3, 2, 2)
    channels = np.asarray([True, False])
    hasher = sd.SourceRowsHasher("labels")
    hasher.add("runs/a/masks_roi", masks, rows="all")
    hasher.add("runs/a/available_channels", channels, rows="all")

    assert sd.array_header_bytes("runs/a/masks_roi", masks.dtype, masks.shape) == b"runs/a/masks_roi\0<i2\0[3, 2, 2]\0"
    expected = hashlib.sha256(b"palette.training_export_source_rows_sha256.v1\0labels\0")
    expected.update(b"runs/a/masks_roi\0<i2\0[3, 2, 2]\0" + masks.tobytes(order="C"))
    expected.update(b"runs/a/available_channels\0|b1\0[2]\0" + channels.tobytes(order="C"))
    assert hasher.result() == {
        "sha256": expected.hexdigest(),
        "byte_count": 26,
        "arrays": [
            {"path": "runs/a/masks_roi", "dtype": "<i2", "shape": [3, 2, 2], "rows": "all", "read": "stored"},
            {"path": "runs/a/available_channels", "dtype": "|b1", "shape": [2], "rows": "all", "read": "stored"},
        ],
    }


@pytest.mark.parametrize("blocks", [(5,), (1, 1, 1, 1, 1), (2, 3), (4, 1), (0, 5)])
def test_block_boundaries_do_not_change_the_digest(blocks) -> None:
    values = _values()
    assert _digest("labels", values, blocks=blocks) == _digest("labels", values)


def test_a_non_contiguous_block_hashes_its_values_in_c_order() -> None:
    values = _values(shape=(4, 3, 6))
    view = values[:, :, ::2]
    assert not view.flags["C_CONTIGUOUS"]
    assert _digest("labels", view) == _digest("labels", np.ascontiguousarray(view))


def test_the_part_is_in_the_seed() -> None:
    values = _values()
    labels, images = _digest("labels", values), _digest("images", values)
    assert labels["sha256"] != images["sha256"]
    assert labels["arrays"] == images["arrays"] and labels["byte_count"] == images["byte_count"]


def test_one_changed_value_changes_the_digest() -> None:
    values = _values()
    changed = values.copy()
    changed[4, 1, 2] ^= 1
    assert _digest("labels", changed)["sha256"] != _digest("labels", values)["sha256"]


def test_dtype_shape_and_path_are_part_of_the_digest() -> None:
    values = _values(shape=(4, 2), dtype=np.int16)
    base = _digest("labels", values)["sha256"]
    same_bytes_other_dtype = values.view(np.uint16)
    same_bytes_other_shape = values.reshape(2, 4)
    assert same_bytes_other_dtype.tobytes() == values.tobytes() == same_bytes_other_shape.tobytes()
    assert _digest("labels", same_bytes_other_dtype)["sha256"] != base
    assert _digest("labels", same_bytes_other_shape)["sha256"] != base
    assert _digest("labels", values, path="other/run/masks_roi")["sha256"] != base


def test_rows_and_read_are_recorded_but_not_hashed() -> None:
    values = _values(shape=(3, 2, 4, 4))
    stored = sd.SourceRowsHasher("labels")
    stored.add(MASK_PATH, values, rows="all", read="stored")
    dense = sd.SourceRowsHasher("labels")
    dense.add(MASK_PATH, values, rows="selected", read="mask_store_dense")
    assert stored.result()["sha256"] == dense.result()["sha256"]
    assert dense.result()["arrays"][0]["rows"] == "selected"
    assert dense.result()["arrays"][0]["read"] == "mask_store_dense"


def test_end_refuses_short_input_and_update_refuses_long_input() -> None:
    values = _values()
    short = sd.SourceRowsHasher("labels")
    short.begin(MASK_PATH, values.dtype, values.shape, rows="all")
    short.update(values[:4])
    with pytest.raises(sd.SourceDigestError, match="24 bytes were hashed, not the declared 30"):
        short.end()

    long = sd.SourceRowsHasher("labels")
    long.begin(MASK_PATH, values.dtype, values.shape, rows="all")
    long.update(values)
    with pytest.raises(sd.SourceDigestError, match="more than the declared 30 bytes"):
        long.update(values[:1])
    # The refused block was not hashed: the array still ends at its declared size.
    long.end()
    assert long.result() == _digest("labels", values)


def test_update_refuses_another_dtype_or_row_shape() -> None:
    values = _values()
    hasher = sd.SourceRowsHasher("labels")
    hasher.begin(MASK_PATH, values.dtype, values.shape, rows="all")
    with pytest.raises(sd.SourceDigestError, match="block dtype <i8 is not the declared \\|u1"):
        hasher.update(values.astype(np.int64))
    with pytest.raises(sd.SourceDigestError, match="block dtype \\|b1"):
        hasher.update(values.astype(bool))
    with pytest.raises(sd.SourceDigestError, match="is not rows of"):
        hasher.update(values.reshape(5, 3, 2))
    with pytest.raises(sd.SourceDigestError, match="is not rows of"):
        hasher.update(values[0])
    hasher.update(values)
    hasher.end()
    assert hasher.result() == _digest("labels", values)


def test_the_hasher_refuses_misuse() -> None:
    values = _values()
    with pytest.raises(sd.SourceDigestError, match="part must be one of"):
        sd.SourceRowsHasher("masks")
    hasher = sd.SourceRowsHasher("images")
    with pytest.raises(sd.SourceDigestError, match="no array was hashed"):
        hasher.result()
    with pytest.raises(sd.SourceDigestError, match="no array is open"):
        hasher.update(values)
    with pytest.raises(sd.SourceDigestError, match="no array is open"):
        hasher.end()
    with pytest.raises(sd.SourceDigestError, match="rows must be one of"):
        hasher.begin(IMAGE_PATH, values.dtype, values.shape, rows="some")
    with pytest.raises(sd.SourceDigestError, match="read must be one of"):
        hasher.begin(IMAGE_PATH, values.dtype, values.shape, rows="all", read="decoded")
    with pytest.raises(sd.SourceDigestError, match="store-relative"):
        hasher.begin("/abs/path", values.dtype, values.shape, rows="all")
    with pytest.raises(sd.SourceDigestError, match="object dtype"):
        hasher.begin(IMAGE_PATH, object, (2,), rows="all")
    with pytest.raises(sd.SourceDigestError, match="mask_store_dense read is uint8"):
        hasher.begin(IMAGE_PATH, np.bool_, (2, 1, 4, 4), rows="all", read="mask_store_dense")
    hasher.begin(IMAGE_PATH, values.dtype, values.shape, rows="all")
    with pytest.raises(sd.SourceDigestError, match="still open"):
        hasher.begin("crop_runs/crop_a/other", values.dtype, values.shape, rows="all")
    with pytest.raises(sd.SourceDigestError, match="still open"):
        hasher.result()
    hasher.update(values)
    hasher.end()
    with pytest.raises(sd.SourceDigestError, match="already hashed"):
        hasher.add(IMAGE_PATH, values, rows="all")
    assert hasher.result() == _digest("images", values, path=IMAGE_PATH)


def test_an_array_with_no_rows_is_hashed_as_its_header() -> None:
    hasher = sd.SourceRowsHasher("labels")
    hasher.begin(MASK_PATH, np.uint8, (0, 3, 4, 4), rows="all", read="mask_store_dense")
    hasher.end()
    assert hasher.result()["byte_count"] == 0
    assert hasher.result()["arrays"][0]["shape"] == [0, 3, 4, 4]


# --- run references and review states ------------------------------------------


def test_run_reference_gives_none_without_a_revision_and_the_int_with_one(tmp_path: Path) -> None:
    root = zarr.open_group(str(tmp_path / "store.zarr"), mode="w", use_consolidated=False)
    plain = root.create_group("crop_runs").create_group("crop_a")
    edited = root.create_group("refined_subject_masks_runs").create_group("run_a")
    edited.attrs["edit_revision"] = 7
    untouched = root["refined_subject_masks_runs"].create_group("run_b")
    untouched.attrs["edit_revision"] = 0

    assert sd.run_reference(plain, "crop_runs/crop_a") == {"path": "crop_runs/crop_a", "edit_revision": None}
    assert sd.run_reference(edited, "refined_subject_masks_runs/run_a") == {
        "path": "refined_subject_masks_runs/run_a", "edit_revision": 7}
    # Revision 0 is a revision; it is not the same as carrying none.
    assert sd.run_reference(untouched, "x")["edit_revision"] == 0
    assert sd.run_reference(untouched, "x")["edit_revision"] is not None


def test_run_reference_records_an_unparsed_revision_instead_of_failing() -> None:
    bad = SimpleNamespace(attrs={"edit_revision": "not a revision"})
    reference = sd.run_reference(bad, "refined_detect_runs/run_a")
    assert reference == {
        "path": "refined_detect_runs/run_a",
        "edit_revision": None,
        "edit_revision_unparsed": "'not a revision'",
    }
    assert sd.run_reference(SimpleNamespace(attrs={"edit_revision": [3]}), "x")["edit_revision_unparsed"] == "[3]"
    # A parsed revision carries no such key.
    assert set(sd.run_reference(SimpleNamespace(attrs={"edit_revision": 3}), "x")) == {"path", "edit_revision"}
    labels, images = _hashers()
    record = _record(label_runs=[reference], labels=labels, images=images)
    sd.build_source_run_digests([record], export_tool="tests.exporter")


def test_run_reference_asks_the_nearer_groups_first(tmp_path: Path) -> None:
    root = zarr.open_group(str(tmp_path / "store.zarr"), mode="w", use_consolidated=False)
    run = root.create_group("refined_detect_runs").create_group("run_a")
    instances = run.create_group("instances")
    instances.create_array("bbox_norm_coords", data=np.zeros((2, 4), dtype=np.float32))
    run.create_array("frame_counts", data=np.zeros((2,), dtype=np.int32))
    path = "refined_detect_runs/run_a"
    boxes = f"{path}/instances/bbox_norm_coords"

    assert sd.run_reference(run, path, nearer_groups=[instances])["edit_revision"] is None
    run.attrs["edit_revision"] = 2
    assert sd.run_reference(run, path, nearer_groups=[instances])["edit_revision"] == 2
    instances.attrs["edit_revision"] = 5
    assert sd.run_reference(run, path, nearer_groups=[instances])["edit_revision"] == 5
    assert sd.run_reference(run, path)["edit_revision"] == 2

    # The groups inside the run that hold the arrays read are the nearer groups.
    assert sd.run_reference_for_arrays(root, path, [boxes]) == {"path": path, "edit_revision": 5}
    assert sd.run_reference_for_arrays(root, path, [f"{path}/frame_counts"])["edit_revision"] == 2
    assert sd.run_reference_for_arrays(root, f"/{path}/", ["other_runs/x/instances/a", boxes])["edit_revision"] == 5
    instances.attrs["edit_revision"] = "v5"
    assert sd.run_reference_for_arrays(root, path, [boxes]) == {
        "path": path, "edit_revision": None, "edit_revision_unparsed": "'v5'"}


def test_component_review_states() -> None:
    labels = ["subject_body", "eye_left"]
    absent = SimpleNamespace(attrs={"mask_labels": labels})
    assert sd.component_review_states(absent, labels) == {}
    reviewed = SimpleNamespace(attrs={
        "mask_labels": labels,
        "component_review_statuses": {"subject_body": {"state": " Approved "}, "other": {"state": "approved"}},
    })
    assert sd.component_review_states(reviewed, labels) == {"subject_body": "approved", "eye_left": ""}
    assert sd.component_review_states(reviewed) == {"subject_body": "approved", "eye_left": ""}


# --- the record ---------------------------------------------------------------


def test_the_record_holds_one_entry_per_source_and_validates() -> None:
    payload = _payload(2)
    assert payload["schema"] == "palette.training_export_source_run_digests.v1"
    assert payload["digest_schema_id"] == "palette.training_export_source_rows_sha256.v1"
    assert payload["taken"] == "at_export" and payload["export_tool"] == "tests.exporter"
    assert [source["source_index"] for source in payload["sources"]] == [0, 1]
    source = payload["sources"][0]
    assert set(source) == {"source_index", "dataset_id", "store_path", "label_runs", "image_runs",
                           "labels", "images"}
    assert source["labels"]["selected_rows"] is None and source["images"]["selected_rows"] is None
    assert source["labels"]["sha256"] == _digest("labels", _values())["sha256"]
    assert sd.validate_source_run_digests(payload) == payload
    assert sd.SOURCE_RUN_DIGESTS_KEY == "source_run_digests"


def test_a_source_record_carries_selected_rows_and_extra_keys() -> None:
    labels = sd.SourceRowsHasher("labels")
    labels.add("keypoint_runs/run_a/keypoints", _values(shape=(3, 4, 2), dtype=np.float32), rows="selected")
    labels.add("keypoint_runs/run_a/visibility_scheme", np.asarray([1, 2], dtype=np.int8), rows="all")
    _, images = _hashers()
    selected = {"export_array": "source_index/source_roi_idx", "source_member_array": "source_index/source_dataset_idx"}
    record = _record(labels=labels, images=images, labels_selected_rows=selected,
                     extra={"component_review_states": {"subject_body": "approved"}, "approval_gate_bypassed": False})
    assert record["labels"]["selected_rows"] == selected
    assert record["component_review_states"] == {"subject_body": "approved"}
    assert record["approval_gate_bypassed"] is False
    sd.build_source_run_digests([record], export_tool="tests.exporter")

    with pytest.raises(sd.SourceDigestError, match="extra must not replace 'labels'"):
        _record(extra={"labels": {}})
    with pytest.raises(sd.SourceDigestError, match="selected_rows must name exactly"):
        _record(labels_selected_rows={"export_array": "a"})
    with pytest.raises(sd.SourceDigestError, match="must be a SourceRowsHasher\\('labels'\\)"):
        _record(labels=_hashers()[1])
    # Selected rows with no word on where the export records them.
    with pytest.raises(sd.SourceDigestError, match="selected rows but no selected_rows"):
        sd.build_source_run_digests([_record(labels=labels, images=images)], export_tool="tests.exporter")


def _mutations():
    def at_source(key, value):
        return lambda payload: payload["sources"][0].__setitem__(key, value)

    def at_labels(key, value):
        return lambda payload: payload["sources"][0]["labels"].__setitem__(key, value)

    def at_array(key, value):
        return lambda payload: payload["sources"][0]["labels"]["arrays"][0].__setitem__(key, value)

    return {
        "not a mapping": (lambda payload: None, "record schema must be"),
        "wrong schema": (lambda payload: payload.__setitem__("schema", "palette.other.v1"), "record schema must be"),
        "missing top key": (lambda payload: payload.pop("export_tool"), "must have exactly"),
        "unknown top key": (lambda payload: payload.__setitem__("note", "x"), "must have exactly"),
        "wrong digest schema": (lambda payload: payload.__setitem__("digest_schema_id", "sha256"), "digest_schema_id"),
        "wrong taken": (lambda payload: payload.__setitem__("taken", "later"), "taken must be"),
        "empty tool": (lambda payload: payload.__setitem__("export_tool", " "), "export_tool is empty"),
        "no sources": (lambda payload: payload.__setitem__("sources", []), "names no sources"),
        "missing source key": (lambda payload: payload["sources"][0].pop("image_runs"), "lacks \\['image_runs'\\]"),
        "duplicate source_index": (lambda payload: payload["sources"][1].__setitem__("source_index", 0),
                                   "source_index must be 1"),
        "gap in source_index": (lambda payload: payload["sources"][1].__setitem__("source_index", 2),
                                "source_index must be 1"),
        "source_index not from 0": (at_source("source_index", 1), "source_index must be 0"),
        "bool source_index": (at_source("source_index", False), "source_index must be 0"),
        "empty store path": (at_source("store_path", ""), "store_path is empty"),
        "no label runs": (at_source("label_runs", []), "label_runs must be a list of run references"),
        "run reference keys": (at_source("label_runs", [{"path": "a"}]), "a run reference has"),
        "run reference unknown key": (
            at_source("label_runs", [{"path": "a", "edit_revision": 1, "updated_at": "x"}]), "a run reference has"),
        "unparsed beside a revision": (
            at_source("label_runs", [{"path": "a", "edit_revision": 1, "edit_revision_unparsed": "'1'"}]),
            "beside a null edit_revision"),
        "unparsed empty": (
            at_source("label_runs", [{"path": "a", "edit_revision": None, "edit_revision_unparsed": ""}]),
            "beside a null edit_revision"),
        "strings read of another shape": (
            at_array("read", "strings_utf8_null_terminated"), "is uint8 \\(strings, width\\)"),
        "revision zero as text": (at_source("label_runs", [{"path": "a", "edit_revision": "0"}]),
                                  "edit_revision must be an int or null"),
        "revision bool": (at_source("label_runs", [{"path": "a", "edit_revision": True}]),
                          "edit_revision must be an int or null"),
        "part keys": (lambda payload: payload["sources"][0]["labels"].pop("selected_rows"), "must have exactly"),
        "short sha256": (at_labels("sha256", "abc123"), "64 lowercase hex"),
        "upper case sha256": (at_labels("sha256", "A" * 64), "64 lowercase hex"),
        "non hex sha256": (at_labels("sha256", "g" * 64), "64 lowercase hex"),
        "no arrays": (at_labels("arrays", []), "names no arrays"),
        "byte count": (at_labels("byte_count", 1), "byte_count is not the size"),
        "unknown rows": (at_array("rows", "some"), "rows must be one of"),
        "unknown read": (at_array("read", "decoded"), "read must be one of"),
        "selected without selected_rows": (at_array("rows", "selected"), "selected rows but no selected_rows"),
        "bad dtype": (at_array("dtype", "not-a-dtype"), "is not a dtype"),
        "dtype not dtype.str": (at_array("dtype", "uint8"), "must be a numpy dtype.str"),
        "negative shape": (at_array("shape", [5, -2, 3]), "non-negative ints"),
        "selected_rows keys": (at_labels("selected_rows", {"export_array": "a"}), "selected_rows must be null or name"),
    }


@pytest.mark.parametrize("name", sorted(_mutations()))
def test_validate_refuses_a_malformed_record(name: str) -> None:
    mutate, message = _mutations()[name]
    payload = copy.deepcopy(_payload(2))
    replaced = mutate(payload)
    if name == "not a mapping":
        payload = replaced
    with pytest.raises(sd.SourceDigestError, match=message):
        sd.validate_source_run_digests(payload)


def test_validate_refuses_a_path_named_twice_in_a_part() -> None:
    payload = copy.deepcopy(_payload(1))
    part = payload["sources"][0]["labels"]
    part["arrays"].append(dict(part["arrays"][0]))
    part["byte_count"] *= 2
    with pytest.raises(sd.SourceDigestError, match="twice"):
        sd.validate_source_run_digests(payload)


# --- string arrays -------------------------------------------------------------


def test_strings_are_hashed_in_the_reason_bytes_encoding() -> None:
    labels = np.asarray(["clean", "manual_edit", ""], dtype=object)
    encoded = sd.strings_as_bytes(labels)
    assert encoded.dtype == np.uint8 and encoded.shape == (3, 64)
    assert np.array_equal(encoded, encode_reason_bytes(labels))
    assert decode_reason_bytes(encoded).tolist() == ["clean", "manual_edit", ""]
    assert sd.is_string_array(labels) and not sd.is_string_array(encoded)
    # Wider than 64 only when a string needs it; no strings is still (0, 64).
    assert sd.strings_as_bytes(np.asarray(["x" * 70], dtype=object)).shape == (1, 71)
    assert sd.strings_as_bytes(np.asarray([], dtype=object)).shape == (0, 64)

    hasher = sd.SourceRowsHasher("labels")
    hasher.add("runs/a/reason", encoded, rows="all", read="strings_utf8_null_terminated")
    assert hasher.result()["arrays"] == [
        {"path": "runs/a/reason", "dtype": "|u1", "shape": [3, 64], "rows": "all",
         "read": "strings_utf8_null_terminated"}]
    assert hasher.result()["byte_count"] == 3 * 64
    with pytest.raises(sd.SourceDigestError, match="object dtype"):
        sd.SourceRowsHasher("labels").add("runs/a/reason", labels, rows="all")
    with pytest.raises(sd.SourceDigestError, match="is uint8 \\(strings, width\\)"):
        sd.SourceRowsHasher("labels").add("runs/a/codes", np.zeros((2,), np.uint8), rows="all",
                                          read="strings_utf8_null_terminated")
    with pytest.raises(sd.SourceDigestError, match="covers the whole array"):
        sd.SourceRowsHasher("labels").add("runs/a/reason", encoded, rows="selected",
                                          read="strings_utf8_null_terminated")


def test_recompute_reads_a_variable_length_string_array(tmp_path: Path) -> None:
    path = tmp_path / "source.zarr"
    root = zarr.open_group(str(path), mode="w", use_consolidated=False)
    run = root.create_group("detect_runs").create_group("run_a")

    def write(values: list[str]) -> None:
        array = run.create_array("reason", shape=(len(values),), dtype=VariableLengthUTF8(), fill_value="",
                                 chunks=(2,), overwrite=True)
        array[:] = np.asarray(values, dtype=object)

    write(["clean", "manual_edit", ""])
    stored = np.asarray(zarr.open_group(str(path), mode="r", use_consolidated=False)["detect_runs/run_a/reason"][:])
    assert sd.is_string_array(stored)
    hasher = sd.SourceRowsHasher("labels")
    hasher.add("detect_runs/run_a/reason", sd.strings_as_bytes(stored), rows="all",
               read="strings_utf8_null_terminated")
    part = {**hasher.result(), "selected_rows": None}

    def now() -> dict:
        return sd.recompute_source_part(_open(path), part, part="labels")

    assert now()["sha256"] == part["sha256"]
    write(["clean", "manual_edit", "x"])
    assert now()["sha256"] not in (None, part["sha256"])
    write(["clean", "manual_edit", "y" * 64])
    assert now()["differences"] == ["detect_runs/run_a/reason: was |u1 [3, 64], is |u1 [3, 65]"]
    write(["clean", "manual_edit"])
    assert now()["differences"] == ["detect_runs/run_a/reason: was |u1 [3, 64], is |u1 [2, 64]"]
    run.create_array("reason", data=np.asarray([1, 2, 3], dtype=np.int16), overwrite=True)
    assert now()["differences"] == ["detect_runs/run_a/reason: was strings, is <i2 [3]"]


# --- re-reading a part ---------------------------------------------------------


def _store(tmp_path: Path, values: np.ndarray, extra: np.ndarray) -> Path:
    path = tmp_path / "source.zarr"
    root = zarr.open_group(str(path), mode="w", use_consolidated=False)
    run = root.create_group("keypoint_runs").create_group("run_a")
    run.create_array("keypoints", data=values, chunks=(2, *values.shape[1:]))
    run.create_array("names", data=extra)
    return path


def _open(path: Path, mode: str = "r"):
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def test_recompute_reads_all_rows_and_selected_rows_in_the_given_order(tmp_path: Path, monkeypatch) -> None:
    values = _values(shape=(7, 4, 2), dtype=np.float32)
    names = np.asarray([3, 1, 2, 0], dtype=np.int16)
    path = _store(tmp_path, values, names)
    rows = [5, 0, 3, 3]
    hasher = sd.SourceRowsHasher("labels")
    hasher.add("keypoint_runs/run_a/keypoints", values[rows], rows="selected")
    hasher.add("keypoint_runs/run_a/names", names, rows="all")
    part = {**hasher.result(), "selected_rows": {"export_array": "a", "source_member_array": "b"}}

    # One row per block, so the block boundaries of the re-read differ from the export's.
    monkeypatch.setattr(sd, "_BLOCK_BYTES", 1)
    now = sd.recompute_source_part(_open(path), part, part="labels", selected_rows=rows)
    assert now == {"sha256": part["sha256"], "byte_count": part["byte_count"], "differences": [], "notes": []}
    assert sd.recompute_source_part(_open(path), part, part="labels",
                                    selected_rows=[5, 3, 0, 3])["sha256"] != part["sha256"]
    assert sd.recompute_source_part(_open(path), part, part="images", selected_rows=rows)["sha256"] != part["sha256"]
    with pytest.raises(sd.SourceDigestError, match="pass selected_rows"):
        sd.recompute_source_part(_open(path), part, part="labels")

    # A row outside the selection may change; a selected row may not.
    _open(path, "r+")["keypoint_runs/run_a/keypoints"][1, 0, 0] += 1
    assert sd.recompute_source_part(_open(path), part, part="labels", selected_rows=rows)["sha256"] == part["sha256"]
    _open(path, "r+")["keypoint_runs/run_a/keypoints"][3, 0, 0] += 1
    assert sd.recompute_source_part(_open(path), part, part="labels", selected_rows=rows)["sha256"] != part["sha256"]


def test_recompute_reports_a_changed_dtype_shape_or_absent_array_as_a_change(tmp_path: Path) -> None:
    values = _values(shape=(4, 3), dtype=np.int16)
    names = np.asarray([1, 0], dtype=np.int16)
    path = _store(tmp_path, values, names)
    hasher = sd.SourceRowsHasher("labels")
    hasher.add("keypoint_runs/run_a/keypoints", values, rows="all")
    hasher.add("keypoint_runs/run_a/names", names, rows="all")
    part = {**hasher.result(), "selected_rows": None}
    assert sd.recompute_source_part(_open(path), part, part="labels")["sha256"] == part["sha256"]

    run = _open(path, "r+")["keypoint_runs/run_a"]
    run.create_array("keypoints", data=values.view(np.uint16), overwrite=True)
    now = sd.recompute_source_part(_open(path), part, part="labels")
    assert now["sha256"] is None
    assert now["differences"] == ["keypoint_runs/run_a/keypoints: was <i2 [4, 3], is <u2 [4, 3]"]

    run.create_array("keypoints", data=np.concatenate([values, values[:1]]), overwrite=True)
    del run["names"]
    now = sd.recompute_source_part(_open(path), part, part="labels")
    assert now["sha256"] is None
    assert now["differences"] == [
        "keypoint_runs/run_a/keypoints: was <i2 [4, 3], is <i2 [5, 3]",
        "keypoint_runs/run_a/names: array is absent",
    ]

    selected = {**part, "arrays": [dict(part["arrays"][0], rows="selected"), part["arrays"][1]],
                "selected_rows": {"export_array": "a", "source_member_array": "b"}}
    now = sd.recompute_source_part(_open(path), selected, part="labels", selected_rows=[0, 1, 2, 9])
    assert now["differences"][0] == "keypoint_runs/run_a/keypoints: selected rows lie outside its 5 rows"

    with pytest.raises(sd.SourceDigestError, match="must have exactly"):
        sd.recompute_source_part(_open(path), {"sha256": part["sha256"]}, part="labels")


def test_recompute_reads_mask_store_dense_arrays_through_the_mask_store(tmp_path: Path) -> None:
    masks = np.zeros((3, 2, 4, 4), dtype=np.uint8)
    masks[1, 0, 1:3, 1:3] = 255  # stored 255, binarised to 1 by MaskStore.read_dense
    path = tmp_path / "source.zarr"
    root = zarr.open_group(str(path), mode="w", use_consolidated=False)
    run = root.create_group("subject_mask_runs").create_group("run_a")
    run.attrs["mask_labels"] = ["subject_body", "swim_bladder"]
    run.create_array("masks_roi", data=masks)

    dense = sd.SourceRowsHasher("labels")
    dense.add("subject_mask_runs/run_a/masks_roi", (masks > 0).astype(np.uint8), rows="all",
              read="mask_store_dense")
    dense_part = {**dense.result(), "selected_rows": None}
    stored = sd.SourceRowsHasher("labels")
    stored.add("subject_mask_runs/run_a/masks_roi", masks, rows="all", read="stored")
    stored_part = {**stored.result(), "selected_rows": None}
    assert dense_part["sha256"] != stored_part["sha256"]

    assert sd.recompute_source_part(_open(path), dense_part, part="labels")["sha256"] == dense_part["sha256"]
    assert sd.recompute_source_part(_open(path), stored_part, part="labels")["sha256"] == stored_part["sha256"]

    # 255 -> 1 changes the stored bytes and not the values the mask store gives.
    _open(path, "r+")["subject_mask_runs/run_a/masks_roi"][1, 0, 1, 1] = 1
    assert sd.recompute_source_part(_open(path), dense_part, part="labels")["sha256"] == dense_part["sha256"]
    assert sd.recompute_source_part(_open(path), stored_part, part="labels")["sha256"] != stored_part["sha256"]

    # Selected rows, in export order, also go through the mask store.
    rows = [2, 1, 1]
    picked = sd.SourceRowsHasher("labels")
    picked.add("subject_mask_runs/run_a/masks_roi", (masks[rows] > 0).astype(np.uint8), rows="selected",
               read="mask_store_dense")
    picked_part = {**picked.result(), "selected_rows": {"export_array": "a", "source_member_array": "b"}}
    assert sd.recompute_source_part(_open(path), picked_part, part="labels",
                                    selected_rows=rows)["sha256"] == picked_part["sha256"]
    assert sd.recompute_source_part(_open(path), picked_part, part="labels",
                                    selected_rows=[1, 2, 1])["sha256"] != picked_part["sha256"]

    opened: list[str] = []

    def opener(run_group, source_path):
        opened.append(source_path)
        raise ValueError("no readable masks")

    now = sd.recompute_source_part(_open(path), dense_part, part="labels", mask_store_opener=opener)
    assert opened == ["subject_mask_runs/run_a"]
    assert now["sha256"] is None and "cannot be read (no readable masks)" in now["differences"][0]

    missing = {**dense_part, "arrays": [dict(dense_part["arrays"][0], path="subject_mask_runs/gone/masks_roi")]}
    now = sd.recompute_source_part(_open(path), missing, part="labels")
    assert now["differences"] == ["subject_mask_runs/gone/masks_roi: run 'subject_mask_runs/gone' is absent"]
