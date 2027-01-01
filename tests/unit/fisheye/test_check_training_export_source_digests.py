"""``fisheye.utils.check_training_export_source_digests`` against tmp_path stores.

These tests do not use an exporter (the box exporter's own are in
``test_export_detect_source_run_digests.py``; the mask exporter does not write
the record yet). Each builds a small source store and a small stand-in merged
export whose record is made by feeding the source values through
``SourceRowsHasher`` the way an exporter does: masks through
``MaskStore.read_dense`` in row chunks, then the run's small arrays, and the
image rows.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared import training_export_source_digest as sd
from fisheye.shared.mask_store import (
    open_mask_store,
    write_bitpacked_mask_store_from_dense,
    write_component_rle_mask_store_from_dense,
)
from fisheye.utils import check_training_export_source_digests as check

LABELS = ("subject_body", "eye_left", "eye_right", "swim_bladder")
RUN = "seed_001"
CROP = "crop_001"
RUN_PATH = f"subject_mask_runs/{RUN}"
CROP_PATH = f"crop_runs/{CROP}"
ROWS = 5


def _open(path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _masks(seed: int, value: int = 1) -> np.ndarray:
    drawn = np.random.default_rng(seed).random((ROWS, len(LABELS), 8, 8)) > 0.6
    return drawn.astype(np.uint8) * np.uint8(value)


def _source_store(path: Path, *, seed: int = 11, surface: str = "masks_roi", mask_value: int = 1,
                  edit_revision: int | None = None, reviews: dict | None = None) -> Path:
    root = _open(path, "w")
    run = root.create_group("subject_mask_runs").create_group(RUN)
    run.attrs.update({"mask_labels": list(LABELS), "label_schema_id": "subject_v1_lr", "source_crop_run": CROP})
    if edit_revision is not None:
        run.attrs["edit_revision"] = int(edit_revision)
    if reviews is not None:
        run.attrs["component_review_statuses"] = reviews
    _write_masks(run, _masks(seed, mask_value), surface)
    run.create_array("available_channels", data=np.asarray([True, True, True, False]))
    crop = root.create_group("crop_runs").create_group(CROP)
    crop.create_array(
        "roi_images",
        data=np.random.default_rng(seed + 1).integers(0, 255, size=(ROWS, 8, 8), dtype=np.uint8),
        chunks=(2, 8, 8),
    )
    return path


def _write_masks(run: zarr.Group, masks: np.ndarray, surface: str) -> None:
    if surface == "masks_roi":
        run.create_array("masks_roi", data=masks, chunks=(2, len(LABELS), 8, 8), overwrite=True)
    elif surface == "mask_rle":
        write_component_rle_mask_store_from_dense(run, masks, component_names=LABELS, encode_row_chunk_size=2)
    elif surface == "mask_bitpacked":
        write_bitpacked_mask_store_from_dense(run, masks, component_names=LABELS, encode_row_chunk_size=2)
    else:
        raise AssertionError(surface)


def _source_record(store: Path, source_index: int, *, row_chunk: int = 2) -> dict:
    """Read one source as the mask exporter's copy loop does and digest what was read."""

    root = _open(store)
    run, crop = root[RUN_PATH], root[CROP_PATH]
    mask_store = open_mask_store(run, source_path=f"{store}/{RUN_PATH}", prefer="dense")
    labels = sd.SourceRowsHasher("labels")
    labels.begin(f"{RUN_PATH}/{mask_store.storage_surface}", np.uint8, mask_store.shape, rows="all",
                 read="mask_store_dense")
    for start in range(0, mask_store.n_rows, row_chunk):
        labels.update(mask_store.read_dense(rows=slice(start, min(mask_store.n_rows, start + row_chunk))))
    labels.end()
    labels.add(f"{RUN_PATH}/available_channels", np.asarray(run["available_channels"][:]), rows="all")
    images = sd.SourceRowsHasher("images")
    images.add(f"{CROP_PATH}/roi_images", np.asarray(crop["roi_images"][:]), rows="all")
    return sd.build_source_record(
        source_index=source_index,
        dataset_id=f"rec_{source_index}",
        store_path=store,
        label_runs=[sd.run_reference(run, RUN_PATH)],
        image_runs=[sd.run_reference(crop, CROP_PATH)],
        labels=labels,
        images=images,
        extra={"component_review_states": sd.component_review_states(run, LABELS),
               "approval_gate_bypassed": False},
    )


def _write_export(path: Path, records: list[dict] | None, **arrays: np.ndarray) -> Path:
    root = _open(path, "w")
    training_export: dict = {"tool": "tests.stand_in_exporter", "source_count": len(records or [])}
    if records is not None:
        training_export[sd.SOURCE_RUN_DIGESTS_KEY] = sd.build_source_run_digests(
            records, export_tool="tests.stand_in_exporter")
    root.attrs["training_export"] = training_export
    for name, data in arrays.items():
        root.require_group("source_index").create_array(name, data=data)
    return path


@pytest.fixture
def stores(tmp_path: Path) -> tuple[Path, Path]:
    return (_source_store(tmp_path / "rec_a_training.zarr", seed=11),
            _source_store(tmp_path / "rec_b_training.zarr", seed=23, edit_revision=3))


@pytest.fixture
def export(tmp_path: Path, stores) -> Path:
    return _write_export(tmp_path / "merged.zarr", [_source_record(store, i) for i, store in enumerate(stores)])


def _statuses(export: Path) -> list[str]:
    return [source["status"] for source in check.check_training_export_source_digests(export)["sources"]]


def _tree_digest(*roots: Path) -> str:
    digest = hashlib.sha256()
    for root in roots:
        for path in sorted(root.rglob("*")):
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            if path.is_file():
                digest.update(path.read_bytes() + b"\0" + str(path.stat().st_mtime_ns).encode())
    return digest.hexdigest()


# --- unchanged ------------------------------------------------------------------


def test_unchanged_sources_exit_0_and_nothing_is_written(export, stores, capsys) -> None:
    before = _tree_digest(export, *stores)
    assert check.main(["--export", str(export)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        f"source 0  rec_0  unchanged  {stores[0]}",
        f"source 1  rec_1  unchanged  {stores[1]}",
        "2 sources: 2 unchanged",
    ]
    report = check.check_training_export_source_digests(export)
    assert report["status"] == "unchanged" and report["exit_code"] == 0
    assert report["counts"] == {"unchanged": 2}
    first, second = report["sources"]
    assert first["labels"]["sha256_now"] == first["labels"]["sha256_recorded"]
    assert first["images"]["sha256_now"] == first["images"]["sha256_recorded"]
    assert [(run["role"], run["path"], run["edit_revision_recorded"], run["edit_revision_now"],
             run["edit_revision_changed"]) for run in second["runs"]] == [
        ("label", RUN_PATH, 3, 3, False), ("image", CROP_PATH, None, None, False)]
    assert first["runs"][0]["edit_revision_recorded"] is None
    assert first["component_review_states"] == {"recorded": {}, "now": {}, "changed": False}
    assert _tree_digest(export, *stores) == before


def test_json_output_is_one_document(export, stores, capsys) -> None:
    assert check.main(["--export", str(export), "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["schema"] == "palette.training_export_source_digest_check.v1"
    assert document["exit_code"] == 0 and document["export"] == str(export)
    assert document["digest_schema_id"] == sd.SOURCE_ROWS_DIGEST_SCHEMA_ID
    assert [source["store_path"] for source in document["sources"]] == [str(store) for store in stores]


def test_the_record_made_by_the_stand_in_exporter(export, stores) -> None:
    record = _open(export).attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY]
    source = record["sources"][1]
    assert source["label_runs"] == [{"path": RUN_PATH, "edit_revision": 3}]
    assert source["image_runs"] == [{"path": CROP_PATH, "edit_revision": None}]
    assert source["labels"]["arrays"] == [
        {"path": f"{RUN_PATH}/masks_roi", "dtype": "|u1", "shape": [5, 4, 8, 8], "rows": "all",
         "read": "mask_store_dense"},
        {"path": f"{RUN_PATH}/available_channels", "dtype": "|b1", "shape": [4], "rows": "all",
         "read": "stored"},
    ]
    assert source["images"]["arrays"] == [
        {"path": f"{CROP_PATH}/roi_images", "dtype": "|u1", "shape": [5, 8, 8], "rows": "all", "read": "stored"},
    ]
    assert source["labels"]["byte_count"] == 5 * 4 * 8 * 8 + 4
    assert record["sources"][0]["labels"]["sha256"] != source["labels"]["sha256"]


# --- changed --------------------------------------------------------------------


def _flip_mask_value(store: Path) -> None:
    masks = _open(store, "r+")[f"{RUN_PATH}/masks_roi"]
    masks[4, 2, 7, 7] = 1 - int(masks[4, 2, 7, 7])


def _change_image_value(store: Path) -> None:
    images = _open(store, "r+")[f"{CROP_PATH}/roi_images"]
    images[0, 0, 0] = (int(images[0, 0, 0]) + 1) % 255


def test_an_edited_mask_value_is_labels_changed_only(export, stores, capsys) -> None:
    _flip_mask_value(stores[1])
    assert check.main(["--export", str(export)]) == 1
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[1] == (f"source 1  rec_1  labels_changed  {stores[1]}  "
                        "[the labels values read differ from the digest taken at export]")
    assert lines[2] == "2 sources: 1 labels_changed, 1 unchanged"
    report = check.check_training_export_source_digests(export)
    assert report["status"] == "changed" and report["exit_code"] == 1
    changed = report["sources"][1]
    assert changed["labels"]["changed"] is True and changed["images"]["changed"] is False
    assert changed["labels"]["sha256_now"] != changed["labels"]["sha256_recorded"]
    # The three kinds of difference are kept apart, and joined in ``differences``.
    assert changed["labels"]["array_differences"] == [
        "the labels values read differ from the digest taken at export"]
    assert changed["labels"]["absent_now_present"] == [] and changed["labels"]["attribute_differences"] == []
    assert changed["labels"]["differences"] == changed["labels"]["array_differences"]
    assert changed["images"]["differences"] == []
    assert _statuses(export) == ["unchanged", "labels_changed"]


def test_an_edited_image_value_is_images_changed_only(export, stores) -> None:
    _change_image_value(stores[0])
    assert _statuses(export) == ["images_changed", "unchanged"]
    assert check.main(["--export", str(export)]) == 1


def test_both_edited_is_labels_and_images_changed(export, stores) -> None:
    _flip_mask_value(stores[0])
    _change_image_value(stores[0])
    assert _statuses(export) == ["labels_and_images_changed", "unchanged"]


def test_a_changed_available_channels_is_labels_changed(export, stores) -> None:
    _open(stores[0], "r+")[f"{RUN_PATH}/available_channels"][3] = True
    assert _statuses(export) == ["labels_changed", "unchanged"]


def test_more_rows_or_another_dtype_is_a_change_with_its_reason(export, stores, capsys) -> None:
    run = _open(stores[0], "r+")[RUN_PATH]
    masks = np.asarray(run["masks_roi"][:])
    run.create_array("masks_roi", data=np.concatenate([masks, masks[:1]]), overwrite=True)
    crop = _open(stores[1], "r+")[CROP_PATH]
    crop.create_array("roi_images", data=np.asarray(crop["roi_images"][:]).astype(np.uint16), overwrite=True)

    report = check.check_training_export_source_digests(export)
    assert [source["status"] for source in report["sources"]] == ["labels_changed", "images_changed"]
    assert report["sources"][0]["labels"]["sha256_now"] is None
    assert report["sources"][0]["labels"]["differences"] == [
        f"{RUN_PATH}/masks_roi: was |u1 [5, 4, 8, 8], is |u1 [6, 4, 8, 8]"]
    assert report["sources"][1]["images"]["differences"] == [
        f"{CROP_PATH}/roi_images: was |u1 [5, 8, 8], is <u2 [5, 8, 8]"]
    assert check.main(["--export", str(export)]) == 1
    assert "was |u1 [5, 8, 8], is <u2 [5, 8, 8]" in capsys.readouterr().out


def test_a_changed_edit_revision_with_unchanged_digests_is_reported_and_exits_0(export, stores, capsys) -> None:
    _open(stores[0], "r+")[RUN_PATH].attrs["edit_revision"] = 1
    _open(stores[1], "r+")[RUN_PATH].attrs["edit_revision"] = 4
    assert check.main(["--export", str(export)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        f"source 0  rec_0  unchanged  {stores[0]}  [{RUN_PATH} edit_revision none -> 1]",
        f"source 1  rec_1  unchanged  {stores[1]}  [{RUN_PATH} edit_revision 3 -> 4]",
        "2 sources: 2 unchanged",
    ]
    report = check.check_training_export_source_digests(export)
    assert [source["runs"][0]["edit_revision_changed"] for source in report["sources"]] == [True, True]
    assert [source["runs"][1]["edit_revision_changed"] for source in report["sources"]] == [False, False]
    assert report["exit_code"] == 0


def test_an_unparsed_edit_revision_is_recorded_and_compared(tmp_path: Path, capsys) -> None:
    store = _source_store(tmp_path / "rec_a_training.zarr")
    _open(store, "r+")[RUN_PATH].attrs["edit_revision"] = "third"
    export = _write_export(tmp_path / "merged.zarr", [_source_record(store, 0)])
    record = _open(export).attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY]["sources"][0]
    assert record["label_runs"] == [
        {"path": RUN_PATH, "edit_revision": None, "edit_revision_unparsed": "'third'"}]
    run = check.check_training_export_source_digests(export)["sources"][0]["runs"][0]
    assert run["edit_revision_unparsed_recorded"] == run["edit_revision_unparsed_now"] == "'third'"
    assert run["edit_revision_changed"] is False

    _open(store, "r+")[RUN_PATH].attrs["edit_revision"] = 4
    assert check.main(["--export", str(export)]) == 0
    assert f"[{RUN_PATH} edit_revision unparsed 'third' -> 4]" in capsys.readouterr().out
    run = check.check_training_export_source_digests(export)["sources"][0]["runs"][0]
    assert run["edit_revision_changed"] is True and run["edit_revision_unparsed_now"] is None


def test_changed_digests_with_an_unchanged_edit_revision_are_still_changed(export, stores) -> None:
    # An in-place edit that did not bump the revision: the digest is what shows it.
    _flip_mask_value(stores[1])
    report = check.check_training_export_source_digests(export)
    assert report["sources"][1]["status"] == "labels_changed"
    assert report["sources"][1]["runs"][0]["edit_revision_changed"] is False


def test_recorded_review_states_are_compared_with_the_run_now(tmp_path: Path, capsys) -> None:
    reviews = {"subject_body": {"state": "approved"}, "eye_left": {"state": "Needs_Review"}}
    store = _source_store(tmp_path / "rec_a_training.zarr", reviews=reviews)
    export = _write_export(tmp_path / "merged.zarr", [_source_record(store, 0)])
    recorded = {"subject_body": "approved", "eye_left": "needs_review", "eye_right": "", "swim_bladder": ""}
    record = _open(export).attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY]["sources"][0]
    assert record["component_review_states"] == recorded and record["approval_gate_bypassed"] is False
    assert check.check_training_export_source_digests(export)["sources"][0]["component_review_states"] == {
        "recorded": recorded, "now": recorded, "changed": False}

    reviews["eye_left"] = {"state": "approved"}
    _open(store, "r+")[RUN_PATH].attrs["component_review_statuses"] = reviews
    report = check.check_training_export_source_digests(export)
    assert report["exit_code"] == 0 and report["sources"][0]["status"] == "unchanged"
    states = report["sources"][0]["component_review_states"]
    assert states["changed"] is True and states["now"]["eye_left"] == "approved"
    assert check.main(["--export", str(export)]) == 0
    assert "component_review_states" in capsys.readouterr().out


# --- missing --------------------------------------------------------------------


def test_a_moved_store_is_source_store_missing(export, stores, capsys) -> None:
    stores[0].rename(stores[0].with_name("moved_training.zarr"))
    assert check.main(["--export", str(export)]) == 1
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith(f"source 0  rec_0  source_store_missing  {stores[0]}")
    assert lines[2] == "2 sources: 1 source_store_missing, 1 unchanged"
    report = check.check_training_export_source_digests(export)
    assert "labels" not in report["sources"][0] and report["sources"][0]["runs"] == []


def _replace_with(store: Path, kind: str) -> None:
    shutil.rmtree(store)
    if kind == "empty directory":
        store.mkdir()
    elif kind == "file":
        store.write_text("not a store", encoding="utf-8")
    elif kind == "array":
        zarr.create_array(str(store), shape=(2,), dtype=np.uint8)
    elif kind == "unreadable metadata":
        store.mkdir()
        (store / "zarr.json").write_text("{not json", encoding="utf-8")
    elif kind == "metadata that is not an object":
        store.mkdir()
        (store / "zarr.json").write_text("[]", encoding="utf-8")
    else:
        raise AssertionError(kind)


@pytest.mark.parametrize("kind,reason", [
    ("empty directory", "holds no zarr group metadata"),
    ("file", "is not a directory"),
    ("array", "holds a zarr 'array', not a group"),
    ("unreadable metadata", "is not readable zarr metadata"),
    ("metadata that is not an object", "is not readable zarr metadata"),
])
def test_a_store_path_that_holds_no_zarr_group_is_source_store_missing(export, stores, kind, reason) -> None:
    # Decided from the store's metadata file, never from the exception class zarr raises.
    _replace_with(stores[0], kind)
    report = check.check_training_export_source_digests(export)
    assert [source["status"] for source in report["sources"]] == ["source_store_missing", "unchanged"]
    assert reason in report["sources"][0]["detail"][0]
    assert report["exit_code"] == 1


@pytest.mark.parametrize("kind", ["empty directory", "file", "array", "unreadable metadata"])
def test_an_export_path_that_holds_no_zarr_group_exits_2(export, kind: str, capsys) -> None:
    _replace_with(export, kind)
    assert check.main(["--export", str(export)]) == 2
    assert "the export cannot be opened" in capsys.readouterr().out
    assert check.check_training_export_source_digests(export)["status"] == "export_unreadable"


def test_the_open_does_not_depend_on_what_zarr_raises_for_a_missing_group(export, stores, monkeypatch) -> None:
    # Whatever class another zarr version raises, the answer is the same: zarr is not asked.
    opened: list[Path] = []
    real = check.open_zarr_group_direct

    def recording(path, *, mode):
        opened.append(Path(path))
        return real(path, mode=mode)

    monkeypatch.setattr(check, "open_zarr_group_direct", recording)
    _replace_with(stores[0], "empty directory")
    assert _statuses(export) == ["source_store_missing", "unchanged"]
    assert stores[0] not in opened and stores[1] in opened


def test_a_filesystem_error_while_opening_is_a_reason_and_any_other_error_surfaces(export, monkeypatch) -> None:
    def denied(path, *, mode):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(check, "open_zarr_group_direct", denied)
    report = check.check_training_export_source_digests(export)
    assert report["status"] == "export_unreadable" and "Permission denied" in report["message"]

    def broken(path, *, mode):
        raise RuntimeError("a bug")

    monkeypatch.setattr(check, "open_zarr_group_direct", broken)
    with pytest.raises(RuntimeError, match="a bug"):
        check.check_training_export_source_digests(export)


def test_a_zarr_v2_source_store_is_opened(tmp_path: Path) -> None:
    store = tmp_path / "v2_training.zarr"
    root = zarr.open_group(str(store), mode="w", zarr_format=2)
    run = root.create_group("keypoint_runs").create_group("kp_001")
    run.create_array("keypoints", data=np.arange(12, dtype=np.float32).reshape(3, 2, 2))
    crop = root.create_group("crop_runs").create_group(CROP)
    crop.create_array("roi_images", data=np.arange(48, dtype=np.uint8).reshape(3, 4, 4))
    assert (store / ".zgroup").is_file() and not (store / "zarr.json").exists()
    labels = sd.SourceRowsHasher("labels")
    labels.add("keypoint_runs/kp_001/keypoints", np.asarray(run["keypoints"][:]), rows="all")
    images = sd.SourceRowsHasher("images")
    images.add(f"{CROP_PATH}/roi_images", np.asarray(crop["roi_images"][:]), rows="all")
    record = sd.build_source_record(
        source_index=0, dataset_id="v2", store_path=store,
        label_runs=[sd.run_reference(run, "keypoint_runs/kp_001")],
        image_runs=[sd.run_reference(crop, CROP_PATH)], labels=labels, images=images)
    export = _write_export(tmp_path / "merged.zarr", [record])
    assert _statuses(export) == ["unchanged"]
    run["keypoints"][0, 0, 0] = 5.0
    assert _statuses(export) == ["labels_changed"]


@pytest.mark.parametrize("deleted", [RUN_PATH, CROP_PATH])
def test_a_deleted_run_is_source_run_missing(export, stores, deleted: str, capsys) -> None:
    shutil.rmtree(stores[1] / deleted)
    assert check.main(["--export", str(export)]) == 1
    assert f"source 1  rec_1  source_run_missing  {stores[1]}  [{deleted} is absent]" in capsys.readouterr().out
    source = check.check_training_export_source_digests(export)["sources"][1]
    assert [run["present"] for run in source["runs"]] == [deleted != RUN_PATH, deleted != CROP_PATH]
    assert "labels" not in source


def test_a_deleted_array_in_a_present_run_is_a_change(export, stores) -> None:
    shutil.rmtree(stores[0] / RUN_PATH / "available_channels")
    report = check.check_training_export_source_digests(export)
    assert report["sources"][0]["status"] == "labels_changed"
    assert report["sources"][0]["labels"]["differences"] == [f"{RUN_PATH}/available_channels: array is absent"]


# --- no record, malformed record -------------------------------------------------


def test_an_export_without_the_record_exits_2(tmp_path: Path, stores, capsys) -> None:
    export = _write_export(tmp_path / "old_merged.zarr", None)
    assert check.main(["--export", str(export)]) == 2
    out = capsys.readouterr().out
    assert "predates the record" in out and "nothing can be said" in out
    report = check.check_training_export_source_digests(export)
    assert report["status"] == "no_record" and report["exit_code"] == 2 and report["sources"] == []

    bare = tmp_path / "bare.zarr"
    _open(bare, "w")
    assert check.check_training_export_source_digests(bare)["status"] == "no_record"


def test_a_malformed_record_exits_2(export, capsys) -> None:
    root = _open(export, "r+")
    training_export = dict(root.attrs["training_export"])
    training_export[sd.SOURCE_RUN_DIGESTS_KEY]["sources"][1]["source_index"] = 0
    root.attrs["training_export"] = training_export
    assert check.main(["--export", str(export)]) == 2
    assert "malformed" in capsys.readouterr().out
    report = check.check_training_export_source_digests(export)
    assert report["status"] == "malformed_record" and report["exit_code"] == 2 and report["sources"] == []

    training_export[sd.SOURCE_RUN_DIGESTS_KEY] = "not a record"
    root.attrs["training_export"] = training_export
    assert check.check_training_export_source_digests(export)["status"] == "malformed_record"


def test_an_export_that_cannot_be_opened_exits_2(tmp_path: Path, capsys) -> None:
    assert check.main(["--export", str(tmp_path / "absent.zarr")]) == 2
    out = capsys.readouterr().out
    assert "cannot be opened" in out and "does not exist" in out


# --- compact mask surfaces, stored values ------------------------------------------


@pytest.mark.parametrize("surface", ["mask_rle", "mask_bitpacked"])
def test_a_compact_mask_source_is_checked_through_the_mask_store(tmp_path: Path, surface: str) -> None:
    store = _source_store(tmp_path / "rec_a_training.zarr", surface=surface)
    assert "masks_roi" not in _open(store)[RUN_PATH]
    export = _write_export(tmp_path / "merged.zarr", [_source_record(store, 0)])
    record = _open(export).attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY]["sources"][0]
    assert record["labels"]["arrays"][0] == {
        "path": f"{RUN_PATH}/{surface}", "dtype": "|u1", "shape": [5, 4, 8, 8], "rows": "all",
        "read": "mask_store_dense"}
    # The dense values are what is digested, whatever surface holds them.
    dense_store = _source_store(tmp_path / "dense_training.zarr", surface="masks_roi")
    dense = sd.SourceRowsHasher("labels")
    dense.add(f"{RUN_PATH}/{surface}", np.asarray(_open(dense_store)[f"{RUN_PATH}/masks_roi"][:]), rows="all",
              read="mask_store_dense")
    dense.add(f"{RUN_PATH}/available_channels", np.asarray([True, True, True, False]), rows="all")
    assert record["labels"]["sha256"] == dense.result()["sha256"]
    assert _statuses(export) == ["unchanged"]

    changed = _masks(11)
    changed[2, 1, 3, 3] = 1 - changed[2, 1, 3, 3]
    _write_masks(_open(store, "r+")[RUN_PATH], changed, surface)
    assert _statuses(export) == ["labels_changed"]
    assert check.main(["--export", str(export)]) == 1


def test_a_compact_source_later_materialised_to_dense_is_unchanged_with_a_note(tmp_path: Path) -> None:
    """For a record that names no absent surface (this stand-in's): same masks, another surface, a note.

    The real mask exporter records ``<run>/masks_roi`` absent when it reads a
    compact surface, so for its exports the same situation is a label change
    with the same note (``test_a_compact_rle_source_is_read_through_the_mask_store``
    in ``test_export_subject_mask_source_run_digests.py``).
    """

    store = _source_store(tmp_path / "rec_a_training.zarr", surface="mask_rle")
    export = _write_export(tmp_path / "merged.zarr", [_source_record(store, 0)])
    _write_masks(_open(store, "r+")[RUN_PATH], _masks(11), "masks_roi")
    source = check.check_training_export_source_digests(export)["sources"][0]
    assert source["status"] == "unchanged"
    assert source["labels"]["notes"] == [f"{RUN_PATH}/mask_rle: masks are now read from {RUN_PATH}/masks_roi"]


def test_masks_stored_as_255_are_digested_as_the_mask_store_reads_them(tmp_path: Path) -> None:
    store = _source_store(tmp_path / "rec_a_training.zarr", mask_value=255)
    assert int(np.asarray(_open(store)[f"{RUN_PATH}/masks_roi"][:]).max()) == 255
    export = _write_export(tmp_path / "merged.zarr", [_source_record(store, 0)])
    assert _statuses(export) == ["unchanged"]
    # 255 -> 1 leaves what MaskStore.read_dense returns unchanged; 255 -> 0 does not.
    masks = _open(store, "r+")[f"{RUN_PATH}/masks_roi"]
    row, channel, y, x = (int(v[0]) for v in np.nonzero(np.asarray(masks[:])))
    masks[row, channel, y, x] = 1
    assert _statuses(export) == ["unchanged"]
    masks[row, channel, y, x] = 0
    assert _statuses(export) == ["labels_changed"]


# --- selected rows -----------------------------------------------------------------


def _keypoint_store(path: Path, seed: int) -> Path:
    root = _open(path, "w")
    rng = np.random.default_rng(seed)
    run = root.create_group("keypoint_runs").create_group("kp_001")
    run.attrs["edit_revision"] = 2
    run.create_array("keypoints", data=rng.random((8, 3, 2)).astype(np.float32), chunks=(3, 3, 2))
    run.create_array("keypoint_names_code", data=np.asarray([0, 1, 2], dtype=np.int8))
    crop = root.create_group("crop_runs").create_group(CROP)
    crop.create_array("roi_images", data=rng.integers(0, 255, size=(8, 6, 6), dtype=np.uint8), chunks=(3, 6, 6))
    return path


SELECTED = {"export_array": "source_index/source_roi_idx", "source_member_array": "source_index/source_dataset_idx"}


def _selected_record(store: Path, source_index: int, rows: list[int]) -> dict:
    root = _open(store)
    run, crop = root["keypoint_runs/kp_001"], root[CROP_PATH]
    labels = sd.SourceRowsHasher("labels")
    labels.begin("keypoint_runs/kp_001/keypoints", np.float32, (len(rows), 3, 2), rows="selected")
    images = sd.SourceRowsHasher("images")
    images.begin(f"{CROP_PATH}/roi_images", np.uint8, (len(rows), 6, 6), rows="selected")
    for row in rows:  # one row at a time, in export order
        labels.update(np.asarray(run["keypoints"][row:row + 1]))
        images.update(np.asarray(crop["roi_images"][row:row + 1]))
    labels.end()
    images.end()
    labels.add("keypoint_runs/kp_001/keypoint_names_code", np.asarray(run["keypoint_names_code"][:]), rows="all")
    return sd.build_source_record(
        source_index=source_index, dataset_id=f"rec_{source_index}", store_path=store,
        label_runs=[sd.run_reference(run, "keypoint_runs/kp_001")],
        image_runs=[sd.run_reference(crop, CROP_PATH)],
        labels=labels, images=images, labels_selected_rows=SELECTED, images_selected_rows=SELECTED,
    )


@pytest.fixture
def selected_export(tmp_path: Path) -> tuple[Path, list[Path]]:
    stores = [_keypoint_store(tmp_path / "kp_a_training.zarr", 5), _keypoint_store(tmp_path / "kp_b_training.zarr", 6)]
    rows = [[6, 1, 4], [0, 7]]  # export order, not sorted
    export = _write_export(
        tmp_path / "merged_keypoints.zarr",
        [_selected_record(store, index, rows[index]) for index, store in enumerate(stores)],
        # The two sources' rows are interleaved in the export.
        source_dataset_idx=np.asarray([0, 1, 0, 0, 1], dtype=np.int32),
        source_roi_idx=np.asarray([6, 0, 1, 4, 7], dtype=np.int64),
    )
    return export, stores


def test_selected_rows_are_resolved_through_the_export_arrays(selected_export) -> None:
    export, stores = selected_export
    record = _open(export).attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY]["sources"][0]
    assert record["labels"]["selected_rows"] == SELECTED
    assert record["labels"]["arrays"][0] == {
        "path": "keypoint_runs/kp_001/keypoints", "dtype": "<f4", "shape": [3, 3, 2], "rows": "selected",
        "read": "stored"}
    assert record["label_runs"] == [{"path": "keypoint_runs/kp_001", "edit_revision": 2}]
    assert _statuses(export) == ["unchanged", "unchanged"]
    assert check.main(["--export", str(export)]) == 0

    # A row the export did not read may change.
    _open(stores[0], "r+")["keypoint_runs/kp_001/keypoints"][0, 0, 0] = 9.0
    _open(stores[0], "r+")[f"{CROP_PATH}/roi_images"][2, 0, 0] = 7
    assert _statuses(export) == ["unchanged", "unchanged"]
    # A row it read may not.
    _open(stores[0], "r+")["keypoint_runs/kp_001/keypoints"][4, 2, 1] = 9.0
    assert _statuses(export) == ["labels_changed", "unchanged"]
    _open(stores[1], "r+")[f"{CROP_PATH}/roi_images"][7, 5, 5] = 255 - int(
        _open(stores[1])[f"{CROP_PATH}/roi_images"][7, 5, 5])
    assert _statuses(export) == ["labels_changed", "images_changed"]
    # The whole-array part of the labels is covered too.
    _open(stores[1], "r+")["keypoint_runs/kp_001/keypoint_names_code"][0] = 5
    assert _statuses(export) == ["labels_changed", "labels_and_images_changed"]


def test_selected_rows_without_their_export_arrays_is_a_malformed_record(selected_export) -> None:
    export, _stores = selected_export
    shutil.rmtree(export / "source_index" / "source_roi_idx")
    report = check.check_training_export_source_digests(export)
    assert report["status"] == "malformed_record" and report["exit_code"] == 2
    assert "which the export does not hold" in report["message"]


def test_a_source_with_fewer_rows_than_were_selected_is_a_change(selected_export) -> None:
    export, stores = selected_export
    run = _open(stores[0], "r+")["keypoint_runs/kp_001"]
    run.create_array("keypoints", data=np.asarray(run["keypoints"][:5]), overwrite=True)
    source = check.check_training_export_source_digests(export)["sources"][0]
    assert source["status"] == "labels_changed"
    assert source["labels"]["differences"] == ["keypoint_runs/kp_001/keypoints: selected rows lie outside its 5 rows"]


# --- no registry -------------------------------------------------------------------


def test_the_command_imports_no_registry_or_labeling_module(export) -> None:
    script = textwrap.dedent(
        """
        import json
        import sys

        from fisheye.utils import check_training_export_source_digests as check

        code = check.main(["--export", sys.argv[1], "--json"])
        loaded = sorted(name for name in sys.modules
                        if name.startswith(("fisheye.registry", "fisheye.labeling")))
        print(json.dumps({"code": code, "loaded": loaded}), file=sys.stderr)
        raise SystemExit(code)
        """
    )
    result = subprocess.run([sys.executable, "-c", script, str(export)], check=False,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["status"] == "unchanged"
    assert json.loads(result.stderr.strip().splitlines()[-1]) == {"code": 0, "loaded": []}


# --- a second (annotation) store ----------------------------------------------------


ANNOTATED_RUN = "refined_keypoints_runs/reviewed"


def _annotation_store(path: Path, seed: int) -> Path:
    root = _open(path, "w")
    run = root.create_group("refined_keypoints_runs").create_group("reviewed")
    run.attrs["edit_revision"] = 4
    rng = np.random.default_rng(seed)
    run.create_array("keypoints_roi", data=rng.random((8, 3, 2)).astype(np.float32), chunks=(3, 3, 2))
    run.create_array("usable_keypoints", data=np.asarray([True, False] * 4))
    return path


def _two_store_record(store: Path, annotation: Path, source_index: int, rows: list[int]) -> dict:
    """Crops from ``store``; keypoints and the usable flags from ``annotation``."""

    crop = _open(store)[CROP_PATH]
    annotation_root = _open(annotation)
    run = annotation_root[ANNOTATED_RUN]
    labels = sd.SourceRowsHasher("labels")
    labels.add(f"{ANNOTATED_RUN}/keypoints_roi", np.asarray(run["keypoints_roi"][:])[rows], rows="selected",
               store="annotation")
    labels.add(f"{ANNOTATED_RUN}/usable_keypoints", np.asarray(run["usable_keypoints"][:]), rows="all",
               store="annotation")
    images = sd.SourceRowsHasher("images")
    images.add(f"{CROP_PATH}/roi_images", np.asarray(crop["roi_images"][:])[rows], rows="selected")
    return sd.build_source_record(
        source_index=source_index, dataset_id=f"rec_{source_index}", store_path=store,
        label_runs=[sd.run_reference_for_arrays(annotation_root, ANNOTATED_RUN,
                                                [f"{ANNOTATED_RUN}/keypoints_roi"], store="annotation")],
        image_runs=[sd.run_reference(crop, CROP_PATH)],
        labels=labels, images=images, labels_selected_rows=SELECTED, images_selected_rows=SELECTED,
        annotation_store_path=annotation,
    )


@pytest.fixture
def two_store_export(tmp_path: Path) -> tuple[Path, Path, Path]:
    store = _keypoint_store(tmp_path / "kp_training.zarr", 5)
    annotation = _annotation_store(tmp_path / "kp_annotations.zarr", 7)
    rows = [6, 0, 2]
    export = _write_export(
        tmp_path / "merged_two_stores.zarr", [_two_store_record(store, annotation, 0, rows)],
        source_dataset_idx=np.zeros(3, dtype=np.int32), source_roi_idx=np.asarray(rows, dtype=np.int64),
    )
    return export, store, annotation


def test_annotation_store_entries_are_read_from_the_annotation_store(two_store_export, capsys) -> None:
    export, store, annotation = two_store_export
    before = _tree_digest(export, store, annotation)
    assert check.main(["--export", str(export)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"source 0  rec_0  unchanged  {store}  annotation store {annotation}",
        "1 source: 1 unchanged",
    ]
    assert _tree_digest(export, store, annotation) == before  # nothing is written to any of the three
    report = check.check_training_export_source_digests(export)
    source = report["sources"][0]
    assert source["annotation_store_path"] == str(annotation)
    assert [(run["role"], run["path"], run.get("store"), run["edit_revision_now"]) for run in source["runs"]] == [
        ("label", ANNOTATED_RUN, "annotation", 4), ("image", CROP_PATH, None, None)]

    # The source store's own keypoint run is not what was exported.
    _open(store, "r+")["keypoint_runs/kp_001/keypoints"][6, 0, 0] = 9.0
    assert _statuses(export) == ["unchanged"]
    _open(annotation, "r+")[f"{ANNOTATED_RUN}/keypoints_roi"][1, 0, 0] = 9.0  # not an exported row
    assert _statuses(export) == ["unchanged"]
    _open(annotation, "r+")[f"{ANNOTATED_RUN}/keypoints_roi"][2, 0, 0] = 9.0
    source = check.check_training_export_source_digests(export)["sources"][0]
    assert source["status"] == "labels_changed" and source["images"]["changed"] is False


def test_a_changed_revision_in_the_annotation_store_is_reported(two_store_export, capsys) -> None:
    export, _store, annotation = two_store_export
    _open(annotation, "r+")[ANNOTATED_RUN].attrs["edit_revision"] = 5
    assert check.main(["--export", str(export)]) == 0
    assert f"[{ANNOTATED_RUN} edit_revision 4 -> 5]" in capsys.readouterr().out.splitlines()[0]


def test_a_missing_annotation_store_run_or_array_is_named(two_store_export) -> None:
    export, _store, annotation = two_store_export
    run = _open(annotation, "r+")[ANNOTATED_RUN]
    del run["usable_keypoints"]
    source = check.check_training_export_source_digests(export)["sources"][0]
    assert source["status"] == "labels_changed"
    assert source["labels"]["differences"] == [
        f"{ANNOTATED_RUN}/usable_keypoints (annotation store): array is absent"]
    shutil.rmtree(annotation / ANNOTATED_RUN)
    source = check.check_training_export_source_digests(export)["sources"][0]
    assert source["status"] == "source_run_missing"
    assert source["detail"] == [f"{ANNOTATED_RUN} is absent from the annotation store"]
    annotation.rename(annotation.with_name("moved_annotations.zarr"))
    report = check.check_training_export_source_digests(export)
    assert report["exit_code"] == 1
    assert report["sources"][0]["status"] == "source_store_missing"
    assert report["sources"][0]["detail"] == [f"annotation store: {annotation} does not exist"]


def test_a_missing_source_store_of_a_two_store_record_is_named(two_store_export) -> None:
    export, store, _annotation = two_store_export
    store.rename(store.with_name("moved_training.zarr"))
    source = check.check_training_export_source_digests(export)["sources"][0]
    assert source["status"] == "source_store_missing"
    assert source["detail"] == [f"source store: {store} does not exist"]


def test_a_one_store_report_carries_no_annotation_store(export) -> None:
    report = check.check_training_export_source_digests(export)
    assert all("annotation_store_path" not in source for source in report["sources"])
    assert all("store" not in run for source in report["sources"] for run in source["runs"])


def test_an_array_the_export_read_twice_with_other_values_is_said_whatever_the_status(tmp_path: Path, capsys) -> None:
    store = _keypoint_store(tmp_path / "kp_training.zarr", 5)
    annotation = _annotation_store(tmp_path / "kp_annotations.zarr", 7)
    rows = [6, 0, 2]
    record = _two_store_record(store, annotation, 0, rows)
    record[sd.ARRAYS_REREAD_KEY] = [
        {"path": f"{ANNOTATED_RUN}/usable_keypoints", "store": "annotation"},
        {"path": "keypoint_runs/kp_001/detection_success"},
    ]
    export = _write_export(
        tmp_path / "merged_reread.zarr", [record],
        source_dataset_idx=np.zeros(3, dtype=np.int32), source_roi_idx=np.asarray(rows, dtype=np.int64),
    )
    report = check.check_training_export_source_digests(export)
    assert (report["status"], report["exit_code"]) == ("unchanged", 0)
    tail = "twice and the two reads differed, so the export itself may be internally inconsistent"
    assert [entry["meaning"] for entry in report["sources"][0][sd.ARRAYS_REREAD_KEY]] == [
        f"the export read {ANNOTATED_RUN}/usable_keypoints (annotation store) {tail}",
        f"the export read keypoint_runs/kp_001/detection_success {tail}",
    ]
    assert check.main(["--export", str(export)]) == 0
    line = capsys.readouterr().out.splitlines()[0]
    assert "unchanged" in line and line.count(tail) == 2
