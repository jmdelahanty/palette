"""``training_export.source_run_digests`` written by the merged subject-mask export.

The merged export records, per source store, the runs it read, their edit
revisions, a digest of the label values it read (the masks as
``MaskStore.read_dense`` gave them, and the small arrays that decide
supervision and row identity) and a digest of the crops it copied
(``fisheye.shared.training_export_source_digest``).
``fisheye.utils.check_training_export_source_digests`` re-reads the sources
from that record. Everything here goes through the real exporter and the real
check command.

Every row of a source run is exported, so there is no row of the exported
run that the record leaves out; the nearest thing, a run of the same store
that was not exported, is covered below.
"""

from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pytest
import zarr
from zarr.core.attributes import Attributes

from fisheye.shared import subject_mask_seed_validity as sv
from fisheye.shared import training_export_source_digest as sd
from fisheye.shared.mask_store import (
    MaskStore,
    materialize_dense_masks_roi_from_store,
    open_mask_store,
    write_bitpacked_mask_store_from_dense,
)
from fisheye.shared.training_selection_digest import EXPORT_SOURCE_DIGESTS_KEY
from fisheye.tune import refined_subject_mask_review as review
from fisheye.utils import check_training_export_source_digests as check
from fisheye.utils import export_subject_mask_training_zarr as mod
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye import _retrain_export_fixtures as rx
from tests.unit.fisheye.test_export_subject_mask_seed_validity import _approve_all, _editable, _seeded_store
from tests.unit.fisheye.test_subject_mask_marked_absent import _digest as _selection_digest, _unseeded_editable
from tests.unit.fisheye.test_export_subject_mask_training_zarr import (
    _replace_refined_masks_with_rle,
    _write_refined_subject_source,
    _write_source_subject_zarr,
)

CROP = "crop_runs/crop_001"
RAW = "subject_mask_runs/subject_masks_001"
REFINED = "refined_subject_masks_runs/refined_subject_masks_001"
SEEDED = "refined_subject_masks_runs/refined_seed_001"
LABELS = ["subject_body", "eye_left", "eye_right", "swim_bladder"]
REFINED_OPTIONS = dict(source_stage_group="refined_subject_masks_runs", subject_run="refined_subject_masks_001",
                       subject_label_schema="subject_v1_lr")
# The keys of training_export at 5dfce0939 (before the record), for an export without the 2026-12-23 options.
KEYS_BEFORE = {
    "tool", "created_at_utc", "input_format", "label_schema_id", "mask_labels", "mask_storage_format",
    "mask_storage_surface", "mask_store_contract_encoding", "mask_storage_authority", "allow_partial_supervision",
    "source_stage", "source_count", "source_zarr_paths", "source_stage_groups", "source_subject_mask_run",
    "source_subject_mask_runs", "source_crop_run", "source_crop_runs", "source_mask_store_encoding",
    "source_mask_store_encodings", "source_mask_storage_surface", "source_mask_storage_surfaces", "split_seed",
    "split", "source_label_schema_ids", "source_projection_modes", "channel_supervision_summary",
    "training_set_id",
}


def _open(path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _refined_source(path: Path, *, seed: int = 1, dataset_id: str = "ds_refined", **refined) -> Path:
    """A refined run over a raw run and a crop run: 4 rows, 4 channels, every row with its own values."""

    _write_source_subject_zarr(path, dataset_id=dataset_id, session_uuid=dataset_id,
                               include_body=True, include_swim_bladder=True)
    _write_refined_subject_source(path, **refined)
    rng = np.random.default_rng(seed)
    root = _open(path, "r+")
    root[f"{CROP}/roi_images"][:] = rng.integers(0, 255, size=(4, 16, 16), dtype=np.uint8)
    root[f"{CROP}/bbox_norm_coords"][:] = rng.uniform(0.1, 0.9, size=(4, 4)).astype(np.float32)
    root[f"{CROP}/crop_bbox_norm_coords"][:] = rng.uniform(0.1, 0.9, size=(4, 4)).astype(np.float32)
    for run in (RAW, REFINED):
        root[f"{run}/masks_roi"][:] = rng.integers(0, 2, size=(4, 4, 16, 16), dtype=np.uint8)
    return path


@pytest.fixture
def refined(tmp_path: Path) -> Path:
    return _refined_source(tmp_path / "refined.zarr")


@pytest.fixture
def seeded(tmp_path: Path) -> Path:
    """An editable run made from a mask seed, every component approved (5 rows, some seeds empty)."""

    store = _seeded_store(tmp_path)
    _editable(store)
    _approve_all(store)
    return store


def _export(source: Path, out: Path, **options) -> Path:
    mod.export_merged_subject_mask_training_zarr(source, out, run_name="export_run", overwrite=True, **options)
    return out


def _record(export: Path) -> dict:
    return _open(export).attrs["training_export"][sd.SOURCE_RUN_DIGESTS_KEY]


def _report(export: Path) -> dict:
    return check.check_training_export_source_digests(export)


def _statuses(export: Path) -> list[str]:
    return [source["status"] for source in _report(export)["sources"]]


def _paths(part: dict) -> list[str]:
    return [entry["path"] for entry in part["arrays"]]


def _attribute(part: dict, path: str, name: str) -> dict | None:
    return next((entry for entry in part["attributes"] if (entry["path"], entry["name"]) == (path, name)), None)


def _digest_from_source(source: dict, part: str) -> str:
    """The part's digest, rebuilt here from the source store: stored arrays, and masks binarised."""

    root = _open(Path(source["store_path"]))
    hasher = sd.SourceRowsHasher(part)
    for entry in source[part]["arrays"]:
        if entry["read"] == "mask_store_dense":
            run = root[entry["path"].rpartition("/")[0]]
            values = open_mask_store(run, prefer="dense").read_dense()
        else:
            values = np.asarray(root[entry["path"]][:])
        hasher.add(entry["path"], values, rows=entry["rows"], read=entry["read"])
    return hasher.result()["sha256"]


# --- the record -------------------------------------------------------------------


def test_a_refined_dense_source_records_one_valid_entry(tmp_path: Path, refined: Path) -> None:
    _open(refined, "r+")[REFINED].attrs["edit_revision"] = 3
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    training_export = _open(export).attrs["training_export"]
    assert set(training_export) == KEYS_BEFORE | {sd.SOURCE_RUN_DIGESTS_KEY}
    record = training_export[sd.SOURCE_RUN_DIGESTS_KEY]
    assert sd.validate_source_run_digests(record) == record
    assert record["export_tool"] == "fisheye.utils.export_subject_mask_training_zarr"
    assert record["taken"] == "at_export"
    (source,) = record["sources"]
    assert (source["source_index"], source["dataset_id"], source["store_path"]) == (0, "ds_refined", str(refined))
    # The mask run first (it carries the edit revision), then the crop run the boxes came from.
    assert source["label_runs"] == [{"path": REFINED, "edit_revision": 3}, {"path": CROP, "edit_revision": None}]
    assert source["image_runs"] == [{"path": CROP, "edit_revision": None}]
    # The masks first, as MaskStore.read_dense gave them; then the other arrays in path order, whole.
    assert source["labels"]["arrays"] == [
        {"path": f"{REFINED}/masks_roi", "dtype": "|u1", "shape": [4, 4, 16, 16], "rows": "all",
         "read": "mask_store_dense"},
        {"path": f"{CROP}/bbox_norm_coords", "dtype": "<f4", "shape": [4, 4], "rows": "all", "read": "stored"},
        {"path": f"{CROP}/crop_bbox_norm_coords", "dtype": "<f4", "shape": [4, 4], "rows": "all", "read": "stored"},
        {"path": f"{CROP}/detection_source", "dtype": "|i1", "shape": [4], "rows": "all", "read": "stored"},
        {"path": f"{CROP}/frame_indices", "dtype": "<i8", "shape": [4], "rows": "all", "read": "stored"},
        {"path": f"{CROP}/source_detect_row_index", "dtype": "<i4", "shape": [4], "rows": "all", "read": "stored"},
        {"path": f"{CROP}/source_refined_row_ids", "dtype": "<i8", "shape": [4], "rows": "all", "read": "stored"},
        {"path": f"{REFINED}/available_channels", "dtype": "|b1", "shape": [4], "rows": "all", "read": "stored"},
    ]
    assert source["images"]["arrays"] == [
        {"path": f"{CROP}/roi_images", "dtype": "|u1", "shape": [4, 16, 16], "rows": "all", "read": "stored"},
    ]
    assert source["labels"]["selected_rows"] is None and source["images"]["selected_rows"] is None
    # What was looked for and not there: absent marks, seed validity, a seed in the provenance, the
    # source's own target validity, and the run's own row-identity arrays (the crop run's were used).
    # Of the crop run: the per-row pixel source codes and the crop windows, which the rule for rows
    # without named crop pixels looks for (this crop run names no row, so no row is excluded).
    assert source["labels"]["absent"] == [
        f"{CROP}/pixel_source_codes",
        f"{CROP}/roi_coordinates_full",
        *(f"{REFINED}/components/{label}/provenance" for label in sorted(LABELS)),
        f"{REFINED}/marked_absent",
        f"{REFINED}/seed_valid",
        f"{REFINED}/source_detect_row_index",
        f"{REFINED}/source_refined_row_ids",
        f"{REFINED}/target_valid_channels",
    ]
    # The rows left out for their crop pixels are left out of the images too: what the rule looked
    # for in the crop run is in both parts.
    assert source["images"]["absent"] == [f"{CROP}/pixel_source_codes", f"{CROP}/roi_coordinates_full"]
    # What the rule asks of the crop run: its compression record, its strict manifest, who wrote
    # its pixels, and how many rows its pixel array has (the row count the naming is decided on).
    crop_attributes = [
        (CROP, "acquisition_encoder_contract", False),
        (CROP, "roi_pixel_provider", False),
        (CROP, "run_manifest", False),
        (CROP, "source_crop_compression", False),
        (CROP, "source_pixels", False),
        (CROP, "training_materialization_provider", False),
        (f"{CROP}/roi_images", "@row_count", True),
        (f"{CROP}/roi_images", "@row_shape", True),
    ]
    assert _attribute(source["labels"], f"{CROP}/roi_images", "@row_count")["value"] == 4
    assert _attribute(source["images"], f"{CROP}/roi_images", "@row_shape")["value"] == [16, 16]
    assert [(entry["path"], entry["name"], entry["present"]) for entry in source["labels"]["attributes"]] == [
        ("", "dataset_id", True),
        *crop_attributes,
        (REFINED, "component_review_statuses", True),
        (REFINED, "label_schema_id", True),
        (REFINED, "marked_absent_contract", False),
        (REFINED, "mask_labels", True),
        (REFINED, "seed_validity", False),
        (REFINED, "source_crop_run", True),
        (REFINED, "source_subject_mask_method", False),
    ]
    # The crop run was the mask run's own: what named it decides the images too.
    assert [(entry["path"], entry["name"], entry["value"]) for entry in source["images"]["attributes"]] == [
        *((path, name, {"@row_count": 4, "@row_shape": [16, 16]}.get(name))
          for path, name, _present in crop_attributes),
        (REFINED, "source_crop_run", "crop_001"),
    ]
    assert {key: source[key] for key in (
        "source_stage_group", "mask_store_encoding", "mask_storage_surface", "projection_mode",
        "row_validity_rule", "approval_gate_applied", "approval_gate_bypassed", "component_review_states")} == {
        "source_stage_group": "refined_subject_masks_runs", "mask_store_encoding": "dense_uint8",
        "mask_storage_surface": "masks_roi", "projection_mode": "schema_identity", "row_validity_rule": None,
        "approval_gate_applied": True, "approval_gate_bypassed": False,
        "component_review_states": {label: "approved" for label in LABELS},
    }
    for part in sd.PARTS:
        assert _digest_from_source(source, part) == source[part]["sha256"]
    # The same record is in the run provenance of both export runs.
    for run in ("crop_runs/export_run", "subject_mask_runs/export_run"):
        assert _open(export)[run].attrs["run_provenance"]["params"][sd.SOURCE_RUN_DIGESTS_KEY] == record


def test_a_fresh_export_is_unchanged_and_the_command_exits_zero(tmp_path: Path, refined: Path, capsys) -> None:
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    report = _report(export)
    assert (report["status"], report["exit_code"]) == ("unchanged", 0)
    assert report["sources"][0]["component_review_states"]["changed"] is False
    assert check.main(["--export", str(export)]) == 0
    assert "1 source: 1 unchanged" in capsys.readouterr().out


def test_two_sources_are_recorded_in_source_order(tmp_path: Path, refined: Path) -> None:
    second = _refined_source(tmp_path / "second.zarr", seed=2, dataset_id="ds_second")
    out = tmp_path / "out.zarr"
    mod.export_merged_subject_mask_training_zarr_from_sources(
        source_specs=[mod.SubjectMergeSourceSpec(path, subject_run="refined_subject_masks_001",
                                                 stage_group="refined_subject_masks_runs")
                      for path in (refined, second)],
        out_zarr=out, subject_label_schema="subject_v1_union", run_name="export_run",
    )
    first, other = _record(out)["sources"]
    assert [first["source_index"], other["source_index"]] == [0, 1]
    assert [first["dataset_id"], other["dataset_id"]] == ["ds_refined", "ds_second"]
    assert [first["store_path"], other["store_path"]] == [str(refined), str(second)]
    assert first["labels"]["sha256"] != other["labels"]["sha256"]
    # The masks are hashed in the source's own four channels, before the projection to the union schema.
    assert first["labels"]["arrays"][0]["shape"] == [4, 4, 16, 16]
    assert first["projection_mode"] == "eyes_union_from_subject_lr"
    assert _open(out)["subject_mask_runs/export_run/masks_roi"].shape == (8, 3, 16, 16)
    assert _statuses(out) == ["unchanged", "unchanged"]
    for source in (first, other):
        for part in sd.PARTS:
            assert _digest_from_source(source, part) == source[part]["sha256"]
    # A change in the second source leaves the first unchanged.
    _open(second, "r+")[f"{CROP}/roi_images"][3, 0, 0] ^= 1
    assert _statuses(out) == ["unchanged", "images_changed"]


def test_a_raw_run_chosen_by_latest_records_what_chose_it(tmp_path: Path, refined: Path) -> None:
    """No run and no crop run named: the parent's ``latest`` and the run's ``source_crop_run`` decide."""

    export = _export(refined, tmp_path / "out.zarr", subject_label_schema="subject_v1_lr")
    (source,) = _record(export)["sources"]
    assert source["label_runs"][0] == {"path": RAW, "edit_revision": None}
    assert (source["approval_gate_applied"], source["approval_gate_bypassed"]) == (False, False)
    assert source["component_review_states"] == {}
    for part in ("labels", "images"):
        assert _attribute(source[part], "subject_mask_runs", "latest")["value"] == "subject_masks_001"
        assert _attribute(source[part], RAW, "source_crop_run")["value"] == "crop_001"
    # A raw run has no approval gate: its review statuses are not read and not recorded as deciding.
    assert _attribute(source["labels"], RAW, "component_review_statuses") is None
    # What decides whether a raw run is a mask seed.
    for name in ("run_semantics", "method", "seed_validity_contract"):
        assert _attribute(source["labels"], RAW, name)["present"] is False
    assert f"{RAW}/seed_valid" in source["labels"]["absent"]
    assert _statuses(export) == ["unchanged"]

    # Another run becomes the latest: a re-export would read other masks and, through it, other crops.
    root = _open(refined, "r+")
    newer = root["subject_mask_runs"].create_group("subject_masks_002")
    newer.attrs.update(dict(root[RAW].attrs))
    root["subject_mask_runs"].attrs["latest"] = "subject_masks_002"
    report = _report(export)["sources"][0]
    assert report["status"] == "labels_and_images_changed"
    assert any("subject_mask_runs latest" in line for line in report["labels"]["attribute_differences"])


def test_a_named_run_does_not_depend_on_latest(tmp_path: Path, refined: Path) -> None:
    export = _export(refined, tmp_path / "out.zarr", crop_run="crop_001", **REFINED_OPTIONS)
    (source,) = _record(export)["sources"]
    assert _attribute(source["labels"], "refined_subject_masks_runs", "latest") is None
    assert _attribute(source["labels"], REFINED, "source_crop_run") is None
    # Nothing chose the crop run; of it, only what the rule for rows without named pixels asked.
    assert {entry["path"] for entry in source["images"]["attributes"]} == {CROP, f"{CROP}/roi_images"}
    root = _open(refined, "r+")
    root["refined_subject_masks_runs"].create_group("refined_subject_masks_002")
    root["refined_subject_masks_runs"].attrs["latest"] = "refined_subject_masks_002"
    root[REFINED].attrs["source_crop_run"] = "crop_other"
    assert _statuses(export) == ["unchanged"]


def test_the_listed_runs_are_recorded_when_latest_names_none(tmp_path: Path, refined: Path) -> None:
    root = _open(refined, "r+")
    del root["subject_mask_runs"].attrs["latest"]
    del root["crop_runs"].attrs["latest"]
    del root[RAW].attrs["source_crop_run"]
    export = _export(refined, tmp_path / "out.zarr", subject_label_schema="subject_v1_lr")
    (source,) = _record(export)["sources"]
    for part in ("labels", "images"):
        assert _attribute(source[part], "subject_mask_runs", "latest")["present"] is False
        assert _attribute(source[part], "subject_mask_runs", "@members")["value"] == ["subject_masks_001"]
        assert _attribute(source[part], RAW, "source_crop_run")["present"] is False
        assert _attribute(source[part], "crop_runs", "latest")["present"] is False
        assert _attribute(source[part], "crop_runs", "@members")["value"] == ["crop_001"]
    assert _statuses(export) == ["unchanged"]
    # A crop run added later would be the last by name: a re-export would read it.
    _open(refined, "r+")["crop_runs"].create_group("crop_002")
    assert _statuses(export) == ["labels_and_images_changed"]


# --- what a change in the source gives -----------------------------------------------


def test_an_edited_mask_pixel_is_a_label_change_only(tmp_path: Path, refined: Path, capsys) -> None:
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    masks = _open(refined, "r+")[f"{REFINED}/masks_roi"]
    masks[2, 1, 5, 5] = 1 - int(masks[2, 1, 5, 5])
    report = _report(export)
    source = report["sources"][0]
    assert (report["status"], report["exit_code"], source["status"]) == ("changed", 1, "labels_changed")
    assert source["labels"]["array_differences"] == ["the labels values read differ from the digest taken at export"]
    assert source["images"]["changed"] is False
    assert check.main(["--export", str(export)]) == 1
    assert "labels_changed" in capsys.readouterr().out
    # The exporter's own comparison of the export with its sources agrees.
    compared = mod.compare_export_with_sources(export, [refined])
    assert compared["equal"] is False and "masks differ" in compared["problems"][0]


def test_an_edit_outside_the_exported_runs_is_unchanged(tmp_path: Path, refined: Path) -> None:
    """Every row of the exported run is exported; what the record leaves out is the other runs."""

    root = _open(refined, "r+")
    other = root["crop_runs"].create_group("crop_other")
    other.create_array("roi_images", data=np.zeros((4, 16, 16), dtype=np.uint8))
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    root = _open(refined, "r+")
    root[f"{RAW}/masks_roi"][0, 1, 0, 0] = 1 - int(root[f"{RAW}/masks_roi"][0, 1, 0, 0])
    root[f"{RAW}/available_channels"][0] = False
    root["crop_runs/crop_other/roi_images"][0, 0, 0] = 9
    assert _statuses(export) == ["unchanged"]
    assert mod.compare_export_with_sources(export, [refined])["equal"] is True


def test_a_stored_255_and_a_stored_1_give_the_same_digest(tmp_path: Path) -> None:
    """``mask_store_dense``: the exporter reads binarised masks, so the stored value above 0 does not matter."""

    exports = {}
    for value in (1, 255):
        folder = tmp_path / f"stored_{value}"
        folder.mkdir()
        source = _refined_source(folder / "refined.zarr")
        masks = _open(source, "r+")[f"{REFINED}/masks_roi"]
        masks[:] = np.asarray(masks[:]) * value
        assert int(np.asarray(masks[:]).max()) == value
        exports[value] = _export(source, folder / "out.zarr", **REFINED_OPTIONS)
    one, other = (_record(exports[value])["sources"][0] for value in (1, 255))
    assert one["labels"]["sha256"] == other["labels"]["sha256"]
    assert np.array_equal(_open(exports[1])["subject_mask_runs/export_run/masks_roi"][:],
                          _open(exports[255])["subject_mask_runs/export_run/masks_roi"][:])
    # Rewriting the stored 1s as 255s after the export is not a change either.
    masks = _open(Path(one["store_path"]), "r+")[f"{REFINED}/masks_roi"]
    masks[:] = np.asarray(masks[:]) * 255
    assert _statuses(exports[1]) == ["unchanged"]


def test_a_flipped_available_channel_is_a_label_change(tmp_path: Path, refined: Path) -> None:
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    _open(refined, "r+")[f"{REFINED}/available_channels"][3] = False
    assert _statuses(export) == ["labels_changed"]


@pytest.mark.parametrize("name", ["seed_valid", "edit_applied"])
def test_a_flipped_seed_validity_value_is_a_label_change(tmp_path: Path, seeded: Path, name: str) -> None:
    export = _export(seeded, tmp_path / "out.zarr", source_stage_group="refined_subject_masks_runs",
                     subject_run="refined_seed_001", subject_label_schema="subject_v1_lr")
    (source,) = _record(export)["sources"]
    assert source["row_validity_rule"] == "supervised_where_seed_valid_or_edit_applied"
    for array in ("seed_valid", "edit_applied"):
        assert {"path": f"{SEEDED}/{array}", "dtype": "|b1", "shape": [5, 4], "rows": "all",
                "read": "stored"} in source["labels"]["arrays"]
    # The record the editable run carries about its seed validity is read to check the array against.
    assert _attribute(source["labels"], SEEDED, "seed_validity")["value"]["source_run"] == "seed_001"
    assert _statuses(export) == ["unchanged"]
    array = _open(seeded, "r+")[f"{SEEDED}/{name}"]
    array[2, 1] = not bool(array[2, 1])
    report = _report(export)["sources"][0]
    assert report["status"] == "labels_changed" and report["images"]["changed"] is False


def test_a_seed_run_exported_directly_records_its_seed_validity(tmp_path: Path, seeded: Path) -> None:
    export = _export(seeded, tmp_path / "out.zarr", source_stage_group="subject_mask_runs", subject_run="seed_001",
                     subject_label_schema="subject_v1_lr")
    (source,) = _record(export)["sources"]
    run = "subject_mask_runs/seed_001"
    assert f"{run}/seed_valid" in _paths(source["labels"])
    assert _attribute(source["labels"], run, "seed_validity_contract")["present"] is True
    assert _attribute(source["labels"], run, "run_semantics")["value"] == "promptable_subject_mask_seed"
    assert _statuses(export) == ["unchanged"]
    array = _open(seeded, "r+")[f"{run}/seed_valid"]
    array[0, 0] = not bool(array[0, 0])
    assert _statuses(export) == ["labels_changed"]


def test_an_export_used_as_a_source_records_its_target_validity(tmp_path: Path, seeded: Path) -> None:
    first = _export(seeded, tmp_path / "out1.zarr", source_stage_group="refined_subject_masks_runs",
                    subject_run="refined_seed_001", subject_label_schema="subject_v1_lr")
    second = _export(first, tmp_path / "out2.zarr", source_stage_group="subject_mask_runs", subject_run="export_run",
                     crop_run="export_run", subject_label_schema="subject_v1_lr")
    (source,) = _record(second)["sources"]
    run = "subject_mask_runs/export_run"
    assert source["row_validity_rule"] == "supervised_only_where_source_target_valid_channels"
    assert {"path": f"{run}/target_valid_channels", "dtype": "|b1", "shape": [5, 4], "rows": "all",
            "read": "stored"} in source["labels"]["arrays"]
    assert f"{run}/target_valid_channels" not in source["labels"]["absent"]
    assert _statuses(second) == ["unchanged"]
    array = _open(first, "r+")[f"{run}/target_valid_channels"]
    array[0, 0] = not bool(array[0, 0])
    assert _statuses(second) == ["labels_changed"]


def test_an_edited_crop_pixel_is_an_image_change_only(tmp_path: Path, refined: Path) -> None:
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    _open(refined, "r+")[f"{CROP}/roi_images"][1, 7, 7] ^= 1
    report = _report(export)["sources"][0]
    assert report["status"] == "images_changed"
    assert report["labels"]["changed"] is False and report["labels"]["sha256_now"] == report["labels"]["sha256_recorded"]
    assert report["images"]["array_differences"] == ["the images values read differ from the digest taken at export"]


def test_an_edited_box_is_a_label_change_only(tmp_path: Path, refined: Path) -> None:
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    _open(refined, "r+")[f"{CROP}/bbox_norm_coords"][0, 0] = 0.123
    assert _statuses(export) == ["labels_changed"]


def test_a_changed_dataset_id_is_reported(tmp_path: Path, refined: Path) -> None:
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    _open(refined, "r+").attrs["dataset_id"] = "ds_renamed"
    report = _report(export)["sources"][0]
    assert report["status"] == "labels_changed"
    assert report["labels"]["attribute_differences"] == ['(store root) dataset_id was "ds_refined", is "ds_renamed"']


def test_a_store_without_a_dataset_id_records_how_far_the_lookup_went(tmp_path: Path, refined: Path) -> None:
    del _open(refined, "r+").attrs["dataset_id"]
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    (source,) = _record(export)["sources"]
    assert source["dataset_id"] == "ds_refined"  # the session_uuid
    assert _attribute(source["labels"], "", "dataset_id")["present"] is False
    assert _attribute(source["labels"], "", "session_uuid")["value"] == "ds_refined"
    assert _attribute(source["labels"], "", "session_id") is None


# --- the approval gate ----------------------------------------------------------------


def test_a_review_state_changed_after_the_export_is_a_label_change(tmp_path: Path, refined: Path, capsys) -> None:
    """The gate read the review statuses and would now refuse: the source does not read ``unchanged``."""

    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    run = _open(refined, "r+")[REFINED]
    reviews = dict(run.attrs["component_review_statuses"])
    reviews["eye_left"] = {**reviews["eye_left"], "state": "needs_review"}
    run.attrs["component_review_statuses"] = reviews
    with pytest.raises(ValueError, match="not approved for training export"):
        _export(refined, tmp_path / "again.zarr", **REFINED_OPTIONS)
    report = _report(export)["sources"][0]
    assert report["status"] == "labels_changed"
    assert report["labels"]["array_differences"] == [] and report["images"]["changed"] is False
    (difference,) = report["labels"]["attribute_differences"]
    assert difference.startswith(f"{REFINED} component_review_statuses was ")
    states = report["component_review_states"]
    assert states["changed"] is True
    assert (states["recorded"]["eye_left"], states["now"]["eye_left"]) == ("approved", "needs_review")
    assert check.main(["--export", str(export)]) == 1
    assert "component_review_states" in capsys.readouterr().out


def test_a_bypassed_gate_is_recorded_and_its_states_decide_nothing(tmp_path: Path) -> None:
    source_path = _refined_source(tmp_path / "pending.zarr", review_state="pending")
    with pytest.raises(ValueError, match="not approved for training export"):
        _export(source_path, tmp_path / "refused.zarr", **REFINED_OPTIONS)
    export = _export(source_path, tmp_path / "out.zarr", allow_unapproved_refined=True, **REFINED_OPTIONS)
    (source,) = _record(export)["sources"]
    assert (source["approval_gate_applied"], source["approval_gate_bypassed"]) == (False, True)
    assert source["component_review_states"] == {label: "pending" for label in LABELS}
    # The gate did not run, so the attribute decided nothing and is not among the deciding attributes.
    assert _attribute(source["labels"], REFINED, "component_review_statuses") is None
    run = _open(source_path, "r+")[REFINED]
    run.attrs["component_review_statuses"] = {
        label: {**payload, "state": "approved"} for label, payload in run.attrs["component_review_statuses"].items()
    }
    report = _report(export)["sources"][0]
    assert report["status"] == "unchanged"
    assert report["component_review_states"]["changed"] is True


# --- what was looked for and absent ---------------------------------------------------


@pytest.mark.parametrize(
    ("path", "values"),
    [
        (f"{REFINED}/target_valid_channels", np.ones((4, 4), dtype=np.bool_)),
        (f"{REFINED}/source_refined_row_ids", np.arange(4, dtype=np.int64)),
        (f"{REFINED}/source_detect_row_index", np.arange(4, dtype=np.int32)),
        (f"{REFINED}/seed_valid", np.ones((4, 4), dtype=np.bool_)),
        # All false: no mark. The record still tells an array that is there from one that is not.
        (f"{REFINED}/marked_absent", np.zeros((4, 4), dtype=np.bool_)),
        (f"{REFINED}/available_channels", np.ones((4,), dtype=np.bool_)),
        (f"{CROP}/crop_bbox_norm_coords", np.zeros((4, 4), dtype=np.float32)),
        (f"{CROP}/frame_indices", np.arange(4, dtype=np.int64)),
        (f"{CROP}/detection_source", np.zeros((4,), dtype=np.int8)),
    ],
)
def test_an_optional_array_that_appears_after_the_export_is_a_label_change(
    tmp_path: Path, refined: Path, path: str, values: np.ndarray
) -> None:
    root = _open(refined, "r+")
    for optional in ("available_channels",):
        del root[f"{REFINED}/{optional}"]
    for optional in ("crop_bbox_norm_coords", "frame_indices", "detection_source"):
        del root[f"{CROP}/{optional}"]
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    (source,) = _record(export)["sources"]
    assert path in source["labels"]["absent"] and path not in _paths(source["labels"])
    assert _statuses(export) == ["unchanged"]
    _open(refined, "r+").create_array(path, data=values)
    report = _report(export)["sources"][0]
    assert report["status"] == "labels_changed"
    assert report["labels"]["absent_now_present"] == [f"{path} is now present; it was absent at export"]
    assert report["labels"]["array_differences"] == [] and report["images"]["changed"] is False


def test_a_component_provenance_that_appears_is_a_label_change(tmp_path: Path, refined: Path) -> None:
    """A run with no seed validity is exported whole unless its provenance names a mask seed."""

    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    root = _open(refined, "r+")
    # Contours under components/ decide nothing; a provenance group does.
    root[REFINED].create_group("components").create_group("eye_left").create_group("contours")
    assert _statuses(export) == ["unchanged"]
    provenance = root[f"{REFINED}/components/eye_left"].create_group("provenance")
    provenance.attrs["source_method"] = "promptable_subject_mask_seed_sam3"
    with pytest.raises(ValueError, match="carries no seed validity"):
        _export(refined, tmp_path / "again.zarr", **REFINED_OPTIONS)
    assert _statuses(export) == ["labels_changed"]


def test_a_recorded_provenance_that_comes_to_name_a_seed_is_a_label_change(tmp_path: Path, refined: Path) -> None:
    root = _open(refined, "r+")
    provenance = root[REFINED].create_group("components").create_group("eye_left").create_group("provenance")
    provenance.attrs["source_method"] = "unet_subject_masks"
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    (source,) = _record(export)["sources"]
    path = f"{REFINED}/components/eye_left/provenance"
    assert _attribute(source["labels"], path, "source_method")["value"] == "unet_subject_masks"
    assert _attribute(source["labels"], path, "upstream_component_provenance")["present"] is False
    assert path not in source["labels"]["absent"]
    assert _statuses(export) == ["unchanged"]
    _open(refined, "r+")[path].attrs["upstream_component_provenance"] = {
        "source_method": "promptable_subject_mask_seed_sam3"}
    assert _statuses(export) == ["labels_changed"]


# --- absent marks -----------------------------------------------------------------------

SEEDED_OPTIONS = dict(source_stage_group="refined_subject_masks_runs", subject_run="refined_seed_001",
                      subject_label_schema="subject_v1_lr")
MARKS = f"{SEEDED}/marked_absent"
UNSEEDED = "refined_subject_masks_runs/refined_older"


def _mark(store: Path, component: str, rows: list[int], flags: list[bool], *, refined_run: str = "refined_seed_001",
          subject_run: str = "seed_001") -> None:
    """Apply ``rows`` of ``component`` with their pixels as they are and these absent flags, as the editor does."""

    root = _open(store, "r+")
    source, refined = review.prepare_refined_subject_run(root, subject_run=subject_run, refined_run=refined_run)
    batch = np.stack([np.asarray(refined.group["masks_roi"][int(row)], dtype=np.uint8) for row in rows], axis=0)
    review._apply_refined_subject_roi_rows(
        source=source, refined=refined, roi_indices=list(rows), edited_masks_batch=batch,
        component_names=(component,), update_mode="browser_session_apply", update_method="pytest_apply",
        derived_update_policy=review.DERIVED_UPDATE_POLICY_AUTHORITY_ONLY, marked_absent=list(flags),
    )


def _unseeded_marked_store(folder: Path, *, marked: bool = True) -> Path:
    """An approved editable run of a subject run that is not a seed (no seed validity), ``eye_left`` marked on row 2."""

    store = _seeded_store(folder)
    _editable(store)
    _unseeded_editable(store)
    if marked:
        _mark(store, "eye_left", [2], [True], refined_run="refined_older", subject_run="older_001")
    _approve_all(store, "refined_older")
    return store


def _stored_contract(store: Path, run: str) -> dict:
    return dict(_open(store)[run].attrs[sv.MARKED_ABSENT_CONTRACT_ATTR])


def test_a_source_without_marks_records_that_it_has_none(tmp_path: Path, seeded: Path) -> None:
    export = _export(seeded, tmp_path / "out.zarr", **SEEDED_OPTIONS)
    (source,) = _record(export)["sources"]
    assert MARKS in source["labels"]["absent"] and MARKS not in _paths(source["labels"])
    assert _attribute(source["labels"], SEEDED, sv.MARKED_ABSENT_CONTRACT_ATTR) == {
        "path": SEEDED, "name": sv.MARKED_ABSENT_CONTRACT_ATTR, "present": False, "value": None}
    assert source["row_validity_rule"] == sv.EXPORT_RULE
    assert _statuses(export) == ["unchanged"]


def test_a_source_with_marks_records_them_and_is_unchanged(tmp_path: Path, seeded: Path) -> None:
    _mark(seeded, "eye_left", [2], [True])
    _approve_all(seeded)
    export = _export(seeded, tmp_path / "out.zarr", **SEEDED_OPTIONS)
    (source,) = _record(export)["sources"]
    assert {"path": MARKS, "dtype": "|b1", "shape": [5, 4], "rows": "all", "read": "stored"} in source["labels"]["arrays"]
    assert MARKS not in source["labels"]["absent"]
    # The contract as the run stores it; which components it names is the run's affair.
    contract = _attribute(source["labels"], SEEDED, sv.MARKED_ABSENT_CONTRACT_ATTR)
    assert contract["present"] is True and contract["value"] == _stored_contract(seeded, SEEDED)
    assert source["row_validity_rule"] == sv.MARKED_ABSENT_RULE
    for part in sd.PARTS:
        assert _digest_from_source(source, part) == source[part]["sha256"]
    report = _report(export)
    assert (report["status"], report["exit_code"]) == ("unchanged", 0)


def test_a_first_mark_after_the_export_is_a_label_change(tmp_path: Path, seeded: Path) -> None:
    """The array is created by the first true mark: a path recorded absent that is there now."""

    export = _export(seeded, tmp_path / "out.zarr", **SEEDED_OPTIONS)
    selection_before = _selection_digest(seeded)
    _mark(seeded, "eye_left", [2], [True])
    source = _report(export)["sources"][0]
    assert source["status"] == "labels_changed" and source["images"]["changed"] is False
    assert source["labels"]["absent_now_present"] == [f"{MARKS} is now present; it was absent at export"]
    assert any(line.startswith(f"{SEEDED} {sv.MARKED_ABSENT_CONTRACT_ATTR} was absent, is ")
               for line in source["labels"]["attribute_differences"])
    # The arrays the export read are as they were: the mark is in an array it could not read then.
    assert source["labels"]["array_differences"] == []

    # The mark withdrawn: the array stays, all false. The selection digest, which hashes the marks
    # only when a selected row holds a true one, is the one from before; this record is a
    # different one and still says the source is not what was read (there was no array).
    _mark(seeded, "eye_left", [2], [False])
    marks = np.asarray(_open(seeded)[MARKS][:])
    assert marks.shape == (5, 4) and not marks.any()
    assert _selection_digest(seeded)["tree_sha256"] == selection_before["tree_sha256"]
    source = _report(export)["sources"][0]
    assert source["status"] == "labels_changed"
    assert source["labels"]["absent_now_present"] == [f"{MARKS} is now present; it was absent at export"]
    assert source["labels"]["array_differences"] == []


@pytest.mark.parametrize(
    ("component", "row", "flag"),
    [pytest.param("swim_bladder", 3, True, id="a-later-mark"), pytest.param("eye_left", 2, False, id="an-unmark")],
)
def test_a_mark_set_or_withdrawn_after_the_export_is_a_label_change(
    tmp_path: Path, seeded: Path, component: str, row: int, flag: bool
) -> None:
    _mark(seeded, "eye_left", [2], [True])
    _approve_all(seeded)
    export = _export(seeded, tmp_path / "out.zarr", **SEEDED_OPTIONS)
    assert _statuses(export) == ["unchanged"]
    _mark(seeded, component, [row], [flag])
    source = _report(export)["sources"][0]
    assert source["status"] == "labels_changed" and source["images"]["changed"] is False
    assert source["labels"]["array_differences"] == ["the labels values read differ from the digest taken at export"]
    assert source["labels"]["absent_now_present"] == []


def test_a_mark_on_a_run_without_seed_validity_is_a_label_change(tmp_path: Path) -> None:
    """Such a run is exported whole, marked or not, but a marked cell with pixels refuses it: the marks are read."""

    store = _unseeded_marked_store(tmp_path, marked=False)
    options = {**SEEDED_OPTIONS, "subject_run": "refined_older"}
    export = _export(store, tmp_path / "out.zarr", **options)
    (source,) = _record(export)["sources"]
    assert source["row_validity_rule"] is None
    assert f"{UNSEEDED}/marked_absent" in source["labels"]["absent"]
    assert _attribute(source["labels"], UNSEEDED, sv.MARKED_ABSENT_CONTRACT_ATTR)["present"] is False
    assert _statuses(export) == ["unchanged"]

    _mark(store, "eye_left", [2], [True], refined_run="refined_older", subject_run="older_001")
    report = _report(export)["sources"][0]
    assert report["status"] == "labels_changed"
    assert report["labels"]["absent_now_present"] == [
        f"{UNSEEDED}/marked_absent is now present; it was absent at export"]

    # Exported with the mark, it records the array, and a later mark is a change of its values.
    _approve_all(store, "refined_older")
    marked_export = _export(store, tmp_path / "marked.zarr", **options)
    (source,) = _record(marked_export)["sources"]
    assert f"{UNSEEDED}/marked_absent" in _paths(source["labels"]) and source["row_validity_rule"] is None
    assert _statuses(marked_export) == ["unchanged"]
    _mark(store, "swim_bladder", [3], [True], refined_run="refined_older", subject_run="older_001")
    assert _report(marked_export)["sources"][0]["labels"]["array_differences"] == [
        "the labels values read differ from the digest taken at export"]


def test_a_changed_mark_contract_is_a_label_change(tmp_path: Path, seeded: Path) -> None:
    """No reader decides on the contract today; it is the run's statement of how its marks are read."""

    _mark(seeded, "eye_left", [2], [True])
    _approve_all(seeded)
    export = _export(seeded, tmp_path / "out.zarr", **SEEDED_OPTIONS)
    run = _open(seeded, "r+")[SEEDED]
    contract = _stored_contract(seeded, SEEDED)
    # One markable component fewer, whichever they are for this run.
    run.attrs[sv.MARKED_ABSENT_CONTRACT_ATTR] = {
        **contract, "markable_components": list(contract["markable_components"])[:-1]}
    source = _report(export)["sources"][0]
    assert source["status"] == "labels_changed" and source["labels"]["array_differences"] == []
    (difference,) = source["labels"]["attribute_differences"]
    assert difference.startswith(f"{SEEDED} {sv.MARKED_ABSENT_CONTRACT_ATTR} was ")


def test_the_masks_of_marked_cells_are_read_again_and_digested_once(tmp_path: Path, seeded: Path, monkeypatch) -> None:
    """The refusal of a marked cell with pixels reads those cells; the copy reads every row after it.

    The digest is of the copy's read alone: it is the digest of the masks as
    one read of the store gives them, with or without the refusal's read.
    """

    _mark(seeded, "eye_left", [2], [True])
    _mark(seeded, "swim_bladder", [3], [True])
    _approve_all(seeded)
    reads: list[tuple[object, object]] = []
    read_dense = MaskStore.read_dense

    def logged(self, rows=None, channels=None):
        reads.append((rows, channels))
        return read_dense(self, rows=rows, channels=channels)

    with monkeypatch.context() as patched:
        patched.setattr(MaskStore, "read_dense", logged)
        export = _export(seeded, tmp_path / "out.zarr", **SEEDED_OPTIONS)
    labels = [str(label) for label in _open(seeded)[SEEDED].attrs["mask_labels"]]
    chunk = int(_open(export)["subject_mask_runs/export_run/masks_roi"].chunks[0])
    assert reads == [
        ([2], [labels.index("eye_left")]),
        ([3], [labels.index("swim_bladder")]),
        *((slice(start, min(5, start + chunk)), None) for start in range(0, 5, chunk)),
    ]
    (source,) = _record(export)["sources"]
    assert source["labels"]["arrays"][0]["shape"] == [5, 4, 64, 64]
    assert _digest_from_source(source, "labels") == source["labels"]["sha256"]

    # The same store exported without the refusal's read gives the same record of its labels.
    with monkeypatch.context() as patched:
        patched.setattr(mod, "refuse_marked_nonempty_masks",
                        lambda group, *, read_masks, **kwargs: sv.marked_absent_matrix(group, **kwargs))
        again = _export(seeded, tmp_path / "again.zarr", **SEEDED_OPTIONS)
    (other,) = _record(again)["sources"]
    assert other["labels"] == source["labels"]


# --- compact sources ------------------------------------------------------------------


def test_a_compact_rle_source_is_read_through_the_mask_store(tmp_path: Path, refined: Path) -> None:
    dense_export = _export(refined, tmp_path / "dense.zarr", **REFINED_OPTIONS)
    dense_masks = np.asarray(_open(dense_export)["subject_mask_runs/export_run/masks_roi"][:])
    _replace_refined_masks_with_rle(refined)
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    assert np.array_equal(_open(export)["subject_mask_runs/export_run/masks_roi"][:], dense_masks)
    (source,) = _record(export)["sources"]
    assert source["labels"]["arrays"][0] == {
        "path": f"{REFINED}/mask_rle", "dtype": "|u1", "shape": [4, 4, 16, 16], "rows": "all",
        "read": "mask_store_dense"}
    assert (source["mask_store_encoding"], source["mask_storage_surface"]) == ("component_rle_v1", "mask_rle")
    # The surfaces the store would have read first.
    assert f"{REFINED}/masks_roi" in source["labels"]["absent"]
    assert f"{REFINED}/mask_bitpacked" in source["labels"]["absent"]
    assert _digest_from_source(source, "labels") == source["labels"]["sha256"]
    assert _statuses(export) == ["unchanged"]

    # Dense masks with the same values appear: a re-export would read them, and records another surface.
    materialize_dense_masks_roi_from_store(_open(refined, "r+")[REFINED])
    report = _report(export)["sources"][0]
    assert report["status"] == "labels_changed"
    assert report["labels"]["absent_now_present"] == [f"{REFINED}/masks_roi is now present; it was absent at export"]
    assert report["labels"]["array_differences"] == []  # the values the store gives are the same
    assert report["labels"]["sha256_now"] == source["labels"]["sha256"]
    assert report["labels"]["notes"] == [f"{REFINED}/mask_rle: masks are now read from {REFINED}/masks_roi"]


def test_an_edited_compact_mask_is_a_label_change(tmp_path: Path, refined: Path) -> None:
    masks = _replace_refined_masks_with_rle(refined)
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    assert _statuses(export) == ["unchanged"]
    # The same run re-encoded from masks that differ in one pixel.
    masks[1, 2, 3, 3] = 1 - masks[1, 2, 3, 3]
    run = _open(refined, "r+")[REFINED]
    run.create_array("masks_roi", data=masks)
    _replace_refined_masks_with_rle(refined)
    report = _report(export)["sources"][0]
    assert report["status"] == "labels_changed"
    assert report["labels"]["array_differences"] == ["the labels values read differ from the digest taken at export"]
    assert report["labels"]["absent_now_present"] == []


def _bitpacked_only(source: Path) -> None:
    run = _open(source, "r+")[REFINED]
    masks = np.asarray(run["masks_roi"][:], dtype=np.uint8)
    write_bitpacked_mask_store_from_dense(run, masks, component_names=[str(label) for label in run.attrs["mask_labels"]])
    del run["masks_roi"]


def test_a_compact_bitpacked_source_is_read_through_the_mask_store(tmp_path: Path, refined: Path) -> None:
    dense_export = _export(refined, tmp_path / "dense.zarr", **REFINED_OPTIONS)
    dense = _record(dense_export)["sources"][0]
    _bitpacked_only(refined)
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    (source,) = _record(export)["sources"]
    assert source["labels"]["arrays"][0]["path"] == f"{REFINED}/mask_bitpacked"
    assert source["labels"]["arrays"][0]["read"] == "mask_store_dense"
    assert source["mask_storage_surface"] == "mask_bitpacked"
    assert f"{REFINED}/masks_roi" in source["labels"]["absent"]
    assert f"{REFINED}/mask_bitpacked" not in source["labels"]["absent"]
    # The same values under another surface name: the surface is part of what is hashed.
    assert source["labels"]["byte_count"] == dense["labels"]["byte_count"]
    assert source["labels"]["sha256"] != dense["labels"]["sha256"]
    assert source["images"]["sha256"] == dense["images"]["sha256"]
    assert _digest_from_source(source, "labels") == source["labels"]["sha256"]
    assert _statuses(export) == ["unchanged"]
    packed = _open(refined, "r+")[f"{REFINED}/mask_bitpacked/masks_packed"]
    packed[0, 0, 0, 0] = int(packed[0, 0, 0, 0]) ^ 0b10000000
    assert _statuses(export) == ["labels_changed"]


def test_a_refused_bitpacked_surface_is_recorded_when_rle_is_read(tmp_path: Path, refined: Path) -> None:
    run = _open(refined, "r+")[REFINED]
    masks = np.asarray(run["masks_roi"][:], dtype=np.uint8)
    labels = [str(label) for label in run.attrs["mask_labels"]]
    write_bitpacked_mask_store_from_dense(run, masks, component_names=labels)
    good_shape = list(run["mask_bitpacked"].attrs["logical_shape"])
    _replace_refined_masks_with_rle(refined)
    _open(refined, "r+")[f"{REFINED}/mask_bitpacked"].attrs["logical_shape"] = [4, 4, 16]
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    (source,) = _record(export)["sources"]
    assert source["mask_storage_surface"] == "mask_rle"
    assert f"{REFINED}/mask_bitpacked" not in source["labels"]["absent"]
    assert _attribute(source["labels"], f"{REFINED}/mask_bitpacked", "logical_shape")["value"] == [4, 4, 16]
    assert _attribute(source["labels"], f"{REFINED}/mask_bitpacked/masks_packed", "@row_shape")["value"] == [4, 16, 2]
    assert _statuses(export) == ["unchanged"]
    # The bitpacked surface becomes readable: a re-export would read it in place of the RLE.
    _open(refined, "r+")[f"{REFINED}/mask_bitpacked"].attrs["logical_shape"] = good_shape
    assert _statuses(export) == ["labels_changed"]


# --- reads ----------------------------------------------------------------------------


def test_the_masks_are_read_once_in_the_blocks_the_copy_uses(tmp_path: Path, refined: Path, monkeypatch) -> None:
    """A source without absent marks. One with marks has its marked cells read once more
    (``test_the_masks_of_marked_cells_are_read_again_and_digested_once``)."""

    blocks: list[slice] = []
    read_dense = MaskStore.read_dense

    def counted(self, rows=None, channels=None):
        blocks.append(rows)
        return read_dense(self, rows=rows, channels=channels)

    monkeypatch.setattr(MaskStore, "read_dense", counted)
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    chunk = int(_open(export)["subject_mask_runs/export_run/masks_roi"].chunks[0])
    assert blocks == [slice(start, min(4, start + chunk)) for start in range(0, 4, chunk)]


def test_a_crop_run_without_its_own_crop_boxes_reads_the_boxes_once(tmp_path: Path, refined: Path) -> None:
    del _open(refined, "r+")[f"{CROP}/crop_bbox_norm_coords"]
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    (source,) = _record(export)["sources"]
    assert f"{CROP}/crop_bbox_norm_coords" in source["labels"]["absent"]
    assert f"{CROP}/crop_bbox_norm_coords" not in _paths(source["labels"])
    out = _open(export)
    boxes = np.asarray(_open(refined)[f"{CROP}/bbox_norm_coords"][:])
    assert np.array_equal(out["crop_runs/export_run/bbox_norm_coords"][:], boxes)
    assert np.array_equal(out["crop_runs/export_run/crop_bbox_norm_coords"][:], boxes)


# --- beside the selection receipt -------------------------------------------------------


def test_a_recorded_selection_keeps_its_own_digests_and_gains_the_record(tmp_path: Path) -> None:
    """``--record-source-selection``: both records are written; neither replaces the other."""

    stores = rx.reviewed_stores(tmp_path)
    out = tmp_path / "datasets" / "set_merged.zarr"
    rx.export(stores, out)
    training_export = _open(out).attrs["training_export"]
    assert EXPORT_SOURCE_DIGESTS_KEY in training_export and "selection_receipt" in training_export
    record = training_export[sd.SOURCE_RUN_DIGESTS_KEY]
    assert [source["dataset_id"] for source in record["sources"]] == ["ds_recA", "ds_recB", "ds_recC"]
    run = f"refined_subject_masks_runs/{rx.REFINED_RUN}"
    crop = f"crop_runs/{fx.CROP_RUN}"
    for source in record["sources"]:
        # The run's own crop rows and frames are read to check that exported rows are the crop rows.
        assert {f"{run}/source_crop_row_ids", f"{run}/frame_indices"} <= set(_paths(source["labels"]))
        # The run was named, but the run's own crop run must be the one read: it decides both parts.
        for part in ("labels", "images"):
            assert _attribute(source[part], run, "source_crop_run")["value"] == fx.CROP_RUN
        assert source["label_runs"][0]["path"] == run
        assert source["image_runs"] == [{"path": crop, "edit_revision": None}]
    assert _statuses(out) == ["unchanged", "unchanged", "unchanged"]

    # A row drawn and applied in one store after the export.
    summary = review.write_refined_subject_mask_edit(
        stores["recB"], refined_run=rx.REFINED_RUN, component_name="swim_bladder", roi_index=3,
        mask=fx.disk(fx.BLADDER_XY, 3).astype(np.uint8), expected_row_revision=0,
    )
    assert summary["ok"] is True
    report = _report(out)
    assert [source["status"] for source in report["sources"]] == ["unchanged", "labels_changed", "unchanged"]
    changed = report["sources"][1]
    assert changed["labels"]["array_differences"] == ["the labels values read differ from the digest taken at export"]
    assert changed["images"]["changed"] is False
    # This writer leaves the run's edit revision and review states as they were: the digest is what shows the edit.
    assert changed["runs"][0]["edit_revision_changed"] is False
    assert changed["component_review_states"]["changed"] is False


# --- a source that can no longer be read ------------------------------------------------


def _chunk_files(store: Path, array_path: str) -> list[Path]:
    return [path for path in sorted((store / array_path).rglob("*")) if path.is_file() and path.name != "zarr.json"]


def _garbage_chunks(store: Path, array_path: str) -> None:
    files = _chunk_files(store, array_path)
    assert files
    for path in files:
        path.write_bytes(b"\0garbage")


def _delete_chunks(store: Path, array_path: str) -> None:
    files = _chunk_files(store, array_path)
    assert files
    for path in files:
        path.unlink()


def _garbage_metadata(store: Path, node_path: str) -> None:
    metadata = store / node_path / "zarr.json"
    assert metadata.is_file()
    metadata.write_text("{not json", encoding="utf-8")


RLE = f"{REFINED}/mask_rle"
RLE_BODY = f"{RLE}/components/00_subject_body"
PACKED = f"{REFINED}/mask_bitpacked/masks_packed"


def _edit_one_run_length(store: Path) -> None:
    counts = _open(store, "r+")[f"{RLE_BODY}/counts"]
    counts[0] = int(counts[0]) + 1


def _shorten_indptr(store: Path) -> None:
    component = _open(store, "r+")[f"{RLE}/components/01_eye_left"]
    values = np.asarray(component["indptr"][:])
    del component["indptr"]
    component.create_array("indptr", data=values[:-2])


def _remove_counts(store: Path) -> None:
    del _open(store, "r+")[f"{RLE}/components/02_eye_right"]["counts"]


def _remove_component(store: Path) -> None:
    del _open(store, "r+")[f"{RLE}/components"]["03_swim_bladder"]


def _shape_attribute_without_a_width(store: Path) -> None:
    _open(store, "r+")[RLE].attrs["encoded_shape_hw"] = [16, None]


DECODED = "the run's masks can no longer be decoded ("
OPENED = "the run's masks cannot be read ("
UNDECODABLE = [
    # (surface, what happens to the source after the export, what the difference says)
    pytest.param("mask_rle", _edit_one_run_length, DECODED + "ValueError: RLE counts sum to 257, expected 256",
                 id="rle-one-run-length-edited"),
    pytest.param("mask_rle", lambda store: _delete_chunks(store, f"{RLE_BODY}/counts"),
                 DECODED + "ValueError: RLE counts sum to 0, expected 256", id="rle-counts-chunk-missing"),
    pytest.param("mask_rle", lambda store: _garbage_chunks(store, f"{RLE_BODY}/counts"), DECODED,
                 id="rle-counts-chunk-corrupt"),
    pytest.param("mask_rle", lambda store: _garbage_chunks(store, f"{RLE_BODY}/indptr"), DECODED,
                 id="rle-indptr-chunk-corrupt"),
    pytest.param("mask_rle", _shorten_indptr, DECODED, id="rle-indptr-shorter"),
    pytest.param("mask_rle", _remove_counts, DECODED + "KeyError: 'counts'", id="rle-counts-array-gone"),
    pytest.param("mask_rle", _remove_component, DECODED + "MaskStoreError: ", id="rle-component-gone"),
    pytest.param("mask_rle", lambda store: _garbage_metadata(store, f"{RLE_BODY}/counts"), DECODED,
                 id="rle-counts-metadata-corrupt"),
    pytest.param("mask_rle", _shape_attribute_without_a_width, OPENED + "TypeError: ", id="rle-shape-attribute-broken"),
    pytest.param("mask_bitpacked", lambda store: _garbage_chunks(store, PACKED), DECODED,
                 id="bitpacked-chunk-corrupt"),
    pytest.param("mask_bitpacked", lambda store: _garbage_metadata(store, PACKED), OPENED,
                 id="bitpacked-metadata-corrupt"),
    pytest.param("masks_roi", lambda store: _garbage_chunks(store, f"{REFINED}/masks_roi"), DECODED,
                 id="dense-chunk-corrupt"),
    pytest.param("masks_roi", lambda store: _garbage_metadata(store, f"{REFINED}/masks_roi"), OPENED,
                 id="dense-metadata-corrupt"),
]


@pytest.mark.parametrize(("surface", "damage", "reason"), UNDECODABLE)
def test_masks_that_can_no_longer_be_decoded_are_a_label_change_not_a_crash(
    tmp_path: Path, refined: Path, capsys, surface: str, damage, reason: str
) -> None:
    """Whatever the mask store raises while the check re-reads it is reported, in words, as a change."""

    if surface == "mask_rle":
        _replace_refined_masks_with_rle(refined)
    elif surface == "mask_bitpacked":
        _bitpacked_only(refined)
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    assert _statuses(export) == ["unchanged"]
    damage(refined)
    report = _report(export)
    source = report["sources"][0]
    assert (report["status"], report["exit_code"], source["status"]) == ("changed", 1, "labels_changed")
    (difference,) = source["labels"]["array_differences"]
    assert difference.startswith(f"{REFINED}/{surface}: {reason}"), difference
    assert source["labels"]["sha256_now"] is None
    assert source["images"]["changed"] is False
    # The command says so in its lines and in its JSON, and exits 1.
    capsys.readouterr()
    assert check.main(["--export", str(export)]) == 1
    lines = capsys.readouterr().out
    assert "labels_changed" in lines and difference in lines and "Traceback" not in lines
    assert check.main(["--export", str(export), "--json"]) == 1
    document = json.loads(capsys.readouterr().out)
    assert document["sources"][0]["labels"]["array_differences"] == [difference]


@pytest.mark.parametrize("surface", ["masks_roi", "mask_bitpacked"])
def test_a_missing_mask_chunk_reads_as_empty_masks_and_is_a_label_change(
    tmp_path: Path, refined: Path, surface: str
) -> None:
    """A chunk that is gone reads as the fill value: the digest shows it, nothing is raised."""

    if surface == "mask_bitpacked":
        _bitpacked_only(refined)
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    _delete_chunks(refined, PACKED if surface == "mask_bitpacked" else f"{REFINED}/masks_roi")
    source = _report(export)["sources"][0]
    assert source["status"] == "labels_changed"
    assert source["labels"]["array_differences"] == ["the labels values read differ from the digest taken at export"]


@pytest.mark.parametrize(
    ("array", "damage", "status"),
    [
        (f"{REFINED}/available_channels", _garbage_chunks, "labels_changed"),
        (f"{CROP}/bbox_norm_coords", _garbage_metadata, "labels_changed"),
        (f"{CROP}/roi_images", _garbage_chunks, "images_changed"),
        # The row count of the crop images is what the rule for rows without named crop pixels
        # decides on, so it is recorded with the labels too: crop images whose metadata no
        # longer parses can no longer say which label rows a re-export would leave out.
        (f"{CROP}/roi_images", _garbage_metadata, "labels_and_images_changed"),
    ],
)
def test_a_stored_array_that_can_no_longer_be_read_is_a_change_not_a_crash(
    tmp_path: Path, refined: Path, capsys, array: str, damage, status: str
) -> None:
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    damage(refined, array)
    source = _report(export)["sources"][0]
    assert source["status"] == status
    part = "labels" if status == "labels_changed" else "images"
    if status == "labels_and_images_changed":
        assert source["labels"]["array_differences"] == []
        (row_count,) = [line for line in source["labels"]["attribute_differences"] if "@row_count" in line]
        assert row_count.startswith(f"{array} @row_count was 4, can no longer be read (")
    (difference,) = source[part]["array_differences"]
    assert difference.startswith(f"{array}: the array can no longer be read (")
    assert check.main(["--export", str(export), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["sources"][0][part]["array_differences"] == [difference]


@pytest.mark.parametrize("run", [REFINED, CROP])
def test_a_run_whose_metadata_can_no_longer_be_read_is_reported_with_the_missing_runs(
    tmp_path: Path, refined: Path, capsys, run: str
) -> None:
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    _garbage_metadata(refined, run)
    source = _report(export)["sources"][0]
    assert source["status"] == "source_run_missing"
    (detail,) = source["detail"]  # the crop run is a label run and the image run: said once
    assert detail.startswith(f"{run} can no longer be read (")
    assert check.main(["--export", str(export)]) == 1
    assert detail in capsys.readouterr().out


def test_a_run_whose_edit_revision_can_no_longer_be_read_is_reported_too(tmp_path: Path, refined: Path, monkeypatch) -> None:
    """The groups inside a run that are asked for its revision can fail to read as well."""

    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    reference = check.run_reference_for_arrays

    def unreadable(root, path, arrays, **kwargs):
        if path == REFINED:
            raise RuntimeError("group metadata cannot be read")
        return reference(root, path, arrays, **kwargs)

    monkeypatch.setattr(check, "run_reference_for_arrays", unreadable)
    source = _report(export)["sources"][0]
    assert source["status"] == "source_run_missing"
    assert source["detail"] == [f"{REFINED} can no longer be read (RuntimeError: group metadata cannot be read)"]


def test_an_absent_path_that_appears_unreadable_is_a_label_change(tmp_path: Path, refined: Path) -> None:
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    for name in ("target_valid_channels", "components"):
        (refined / REFINED / name).mkdir()
        (refined / REFINED / name / "zarr.json").write_text("{not json", encoding="utf-8")
    source = _report(export)["sources"][0]
    assert source["status"] == "labels_changed"
    present = source["labels"]["absent_now_present"]
    assert any(line.startswith(f"{REFINED}/target_valid_channels is now present but cannot be read (")
               for line in present)
    # Nothing is at components/<label>/provenance, but the group above it cannot be read.
    assert any(line.startswith(f"{REFINED}/components/eye_left/provenance was absent at export; "
                               f"{REFINED}/components above it can no longer be read (") for line in present)


def test_an_attribute_of_a_node_that_can_no_longer_be_read_is_a_label_change(tmp_path: Path, refined: Path) -> None:
    root = _open(refined, "r+")
    provenance = root[REFINED].create_group("components").create_group("eye_left").create_group("provenance")
    provenance.attrs["source_method"] = "unet_subject_masks"
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)
    assert _statuses(export) == ["unchanged"]
    _garbage_metadata(refined, f"{REFINED}/components/eye_left/provenance")
    source = _report(export)["sources"][0]
    assert source["status"] == "labels_changed"
    assert any(line.startswith(f'{REFINED}/components/eye_left/provenance source_method was "unet_subject_masks", '
                               "can no longer be read (") for line in source["labels"]["attribute_differences"])


def test_running_out_of_memory_while_re_reading_is_raised_not_reported(tmp_path: Path, refined: Path, monkeypatch) -> None:
    export = _export(refined, tmp_path / "out.zarr", **REFINED_OPTIONS)

    def exhausted(self, rows=None, channels=None):
        raise MemoryError("no memory for the block")

    monkeypatch.setattr(MaskStore, "read_dense", exhausted)
    with pytest.raises(MemoryError):
        _report(export)


# --- guard: nothing is read from a source without being recorded ------------------------


class _SourceAccess:
    """What is read from, and looked for in, zarr stores while it is installed.

    ``read``: ``(store root, array path)`` of every array whose values are
    read, through any of the ``zarr.Array`` read methods. ``missing``:
    ``(store root, path)`` of every path looked up in a group (``in``,
    ``get``, ``[]``) that is not there. ``attributes``: ``(store root, node
    path, name)`` of every attribute of a group or array that is asked for by
    name (``attrs[name]``, ``attrs.get(name)``, ``name in attrs``), present
    or not. ``attributes_whole``: ``(store root, node path)`` of every node
    whose attributes are read all at once (``dict(attrs)``, ``attrs.items()``,
    ``attrs.asdict()``): which of them the reader then uses cannot be seen.
    """

    _ARRAY_READS = ("__getitem__", "get_basic_selection", "get_orthogonal_selection", "get_mask_selection",
                    "get_coordinate_selection", "get_block_selection")

    def __init__(self, monkeypatch) -> None:
        self.read: set[tuple[str, str]] = set()
        self.missing: set[tuple[str, str]] = set()
        access = self

        def where(node, name: str | None = None) -> tuple[str, str]:
            parts = [str(node.path).strip("/"), *([str(name).strip("/")] if name is not None else [])]
            return str(getattr(node.store, "root", "")), "/".join(part for part in parts if part)

        def reading(original):
            def wrapper(self, *args, **kwargs):
                access.read.add(where(self))
                return original(self, *args, **kwargs)
            return wrapper

        for name in self._ARRAY_READS:
            monkeypatch.setattr(zarr.Array, name, reading(getattr(zarr.Array, name)))

        getitem, contains, get = zarr.Group.__getitem__, zarr.Group.__contains__, zarr.Group.get

        def traced_getitem(self, path):
            try:
                return getitem(self, path)
            except KeyError:
                access.missing.add(where(self, path))
                raise

        def traced_contains(self, member):
            found = contains(self, member)
            if not found:
                access.missing.add(where(self, member))
            return found

        def traced_get(self, path, default=None):
            found = get(self, path, default)
            if found is default:
                access.missing.add(where(self, path))
            return found

        monkeypatch.setattr(zarr.Group, "__getitem__", traced_getitem)
        monkeypatch.setattr(zarr.Group, "__contains__", traced_contains)
        monkeypatch.setattr(zarr.Group, "get", traced_get)

        self.attributes: set[tuple[str, str, str]] = set()
        self.attributes_whole: set[tuple[str, str]] = set()
        # A whole read fetches every name: attrs.items() fetches each while it iterates,
        # dict(attrs) lists the names first and fetches them next, in the same order.
        # Those fetches are the whole read, not attributes asked for by name.
        whole_in_progress: Counter = Counter()
        fetched_meanwhile: dict[tuple[str, str], set[str]] = {}
        still_to_fetch: dict[tuple[str, str], deque[str]] = {}
        attr_getitem, attr_iter, attr_asdict = Attributes.__getitem__, Attributes.__iter__, Attributes.asdict

        def traced_attr_getitem(self, name):
            node = where(self._obj)
            pending = still_to_fetch.get(node)
            if whole_in_progress[node]:
                fetched_meanwhile.setdefault(node, set()).add(str(name))
            elif pending and pending[0] == str(name):
                pending.popleft()
            else:
                if pending:
                    pending.clear()  # the listing was not followed by its fetches
                access.attributes.add((*node, str(name)))
            return attr_getitem(self, name)

        def traced_attr_iter(self):
            node = where(self._obj)
            access.attributes_whole.add(node)
            whole_in_progress[node] += 1
            fetched_meanwhile[node] = set()
            listed: list[str] = []
            try:
                for name in attr_iter(self):
                    listed.append(str(name))
                    yield name
            finally:
                whole_in_progress[node] -= 1
                still_to_fetch[node] = deque(name for name in listed if name not in fetched_meanwhile[node])

        def traced_attr_asdict(self):
            access.attributes_whole.add(where(self._obj))
            return attr_asdict(self)

        monkeypatch.setattr(Attributes, "__getitem__", traced_attr_getitem)
        monkeypatch.setattr(Attributes, "__iter__", traced_attr_iter)
        monkeypatch.setattr(Attributes, "asdict", traced_attr_asdict)

    def of(self, store: str) -> tuple[set[str], set[str]]:
        return ({path for root, path in self.read if root == store},
                {path for root, path in self.missing if root == store})

    def attributes_of(self, store: str) -> tuple[set[tuple[str, str]], set[str]]:
        """``({(node path, name)}, {node path read whole})`` for one store."""

        return ({(path, name) for root, path, name in self.attributes if root == store},
                {path for root, path in self.attributes_whole if root == store})


def _unrecorded_access(source: dict, read: set[str], missing: set[str]) -> dict[str, list[str]]:
    """What was read from or looked for in a source and is not in its record, and the reverse.

    A read under a ``mask_store_dense`` path (the arrays of a compact
    surface) belongs to that entry. A path looked for and missing is
    accounted for by an ``absent`` entry at it or below it (``components``
    by ``components/<label>/provenance``).
    """

    entries = [entry for part in sd.PARTS for entry in source[part]["arrays"]]
    recorded = {entry["path"] for entry in entries}
    surfaces = [entry["path"] for entry in entries if entry["read"] == "mask_store_dense"]
    absent = {path for part in sd.PARTS for path in source[part]["absent"]}

    def entry_of(path: str) -> str:
        return next((surface for surface in surfaces if path.startswith(f"{surface}/")), path)

    read_entries = {entry_of(path) for path in read}
    return {
        "read_but_not_recorded": sorted(read_entries - recorded),
        "recorded_but_not_seen_read": sorted(recorded - read_entries),
        "looked_for_missing_and_not_recorded": sorted(
            path for path in missing
            if path not in absent and not any(other.startswith(f"{path}/") for other in absent)
        ),
        "recorded_absent_but_not_seen_looked_for": sorted(
            path for path in absent
            if path not in missing and not any(path.startswith(f"{parent}/") for parent in missing)
        ),
    }


# The attributes ``run_reference`` asks a run for (``fisheye.shared.rowset_fingerprint``).
_REVISION_ATTRIBUTES = ("edit_revision", "authoring_revision", "rowset_revision")


def _unrecorded_attribute_access(
    source: dict, asked: set[tuple[str, str]], whole: set[str]
) -> dict[str, list]:
    """Attributes of a source the export asked for that are not among its record's ``attributes``, and the reverse.

    Asked for by name and accounted for elsewhere in the record, so not
    reported here (each decides nothing about what is exported):

    - a run's ``edit_revision``, ``authoring_revision`` and ``rowset_revision``:
      they are the run's ``edit_revision`` in ``label_runs`` / ``image_runs``,
      which the check reports beside the status and never as a change;
    - the mask run's ``component_review_statuses`` when the approval gate did
      not run: it is the ``component_review_states`` key of the record. When
      the gate ran it is among the attributes like any other.

    Read whole (``dict(attrs)``), where the names used cannot be seen, and
    expected: the mask run and the groups of a compact surface, by the mask
    store (of the run it uses ``mask_labels``, which is recorded, and
    ``mask_rle_stale``; of a surface its shape and component names; the check
    re-reads through the same store, so each shows there); and a component's
    ``provenance`` group, of which ``source_method`` and
    ``upstream_component_provenance`` are used and recorded. A whole read of
    any other node is reported.
    """

    recorded = {(entry["path"], entry["name"]) for part in sd.PARTS for entry in source[part]["attributes"]
                if not entry["name"].startswith("@")}
    mask_run = source["label_runs"][0]["path"]
    runs = {reference["path"] for key in ("label_runs", "image_runs") for reference in source[key]}
    elsewhere = {(run, name) for run in runs for name in _REVISION_ATTRIBUTES}
    if not source["approval_gate_applied"]:
        elsewhere.add((mask_run, "component_review_statuses"))
    surfaces = (f"{mask_run}/mask_rle", f"{mask_run}/mask_bitpacked")

    def expected_whole(path: str) -> bool:
        return (
            path == mask_run
            or any(path == surface or path.startswith(f"{surface}/") for surface in surfaces)
            or (path.startswith(f"{mask_run}/components/") and path.endswith("/provenance"))
        )

    return {
        "asked_for_but_not_recorded": sorted(asked - recorded - elsewhere),
        # A recorded attribute of a node that was read whole was read with the rest.
        "recorded_but_not_seen_asked_for": sorted(item for item in recorded - asked if item[0] not in whole),
        "read_whole_and_not_expected": sorted(path for path in whole if not expected_whole(path)),
    }


def _guard_case(tmp_path: Path, case: str) -> tuple[list[Path], dict]:
    """The source stores and export options of one guard case (only that case is built)."""

    def refined_store(**options) -> Path:
        return _refined_source(tmp_path / "refined.zarr", **options)

    def seeded_store() -> Path:
        store = _seeded_store(tmp_path)
        _editable(store)
        _approve_all(store)
        return store

    seeded_options = dict(source_stage_group="refined_subject_masks_runs", subject_run="refined_seed_001",
                          subject_label_schema="subject_v1_lr")
    selection_options = dict(
        source_stage_group="refined_subject_masks_runs", subject_run=rx.REFINED_RUN,
        subject_label_schema="subject_v1_lr", split_strategy="by_recording", test_recordings=["recC"],
        record_source_selection=True)
    if case == "raw_latest":
        return [refined_store()], dict(subject_label_schema="subject_v1_lr")
    if case == "refined_dense":
        return [refined_store()], REFINED_OPTIONS
    if case == "refined_union":
        return [refined_store()], {**REFINED_OPTIONS, "subject_label_schema": "subject_v1_union"}
    if case == "refined_unapproved":
        return [refined_store(review_state="pending")], {**REFINED_OPTIONS, "allow_unapproved_refined": True}
    if case == "seeded_editable":
        return [seeded_store()], seeded_options
    if case == "seed_run":
        return [seeded_store()], dict(source_stage_group="subject_mask_runs", subject_run="seed_001",
                                      subject_label_schema="subject_v1_lr")
    if case == "rle":
        store = refined_store()
        _replace_refined_masks_with_rle(store)
        return [store], REFINED_OPTIONS
    if case == "bitpacked":
        store = refined_store()
        _bitpacked_only(store)
        return [store], REFINED_OPTIONS
    if case == "export_as_source":
        first = _export(seeded_store(), tmp_path / "first.zarr", **seeded_options)
        return [first], dict(source_stage_group="subject_mask_runs", subject_run="export_run",
                             crop_run="export_run", subject_label_schema="subject_v1_lr")
    if case == "seeded_marked":
        store = seeded_store()
        _mark(store, "eye_left", [2], [True])
        _mark(store, "swim_bladder", [3], [True])
        _approve_all(store)
        return [store], seeded_options
    if case == "unseeded_marked":
        return [_unseeded_marked_store(tmp_path)], {**seeded_options, "subject_run": "refined_older"}
    if case == "provenance":
        store = refined_store()
        group = _open(store, "r+")[REFINED].create_group("components").create_group("eye_left")
        group.create_group("provenance").attrs["source_method"] = "unet_subject_masks"
        return [store], REFINED_OPTIONS
    if case == "crop_run_named_by_row":
        # A crop run of the acquisition-hybrid provider with full-frame fallback rows: the rule for
        # rows without named crop pixels reads its row evidence. It also holds an identity array
        # (source_refined_row_ids) the mask run supplies itself, which must not be read.
        from tests.unit.fisheye.test_row_validity_excludes_unnamed_crop_rows import _hybrid_seeded

        store = _hybrid_seeded(tmp_path)
        _editable(store)
        _approve_all(store)
        return [store], seeded_options
    if case in ("crop_run_refused_for_its_contract", "crop_run_refused_for_its_manifest"):
        # A crop run whose declared state the pixel reader refuses (as on real July 2026 runs):
        # the run is not from a v4 seed, so it is exported, and what the reader asked before
        # it refused, and what the refusal then asked of the mask run, must be in the record.
        from tests.unit.fisheye.test_crop_run_rows_excluded_for_unnamed_pixels import (
            crop_video_run_with_a_contract_of_another_shape_attrs,
            run_manifest_of_another_schema,
        )

        store = refined_store()
        _open(store, "r+")[CROP].attrs.update(
            crop_video_run_with_a_contract_of_another_shape_attrs() if case.endswith("contract")
            else {"run_manifest": run_manifest_of_another_schema("crop_001")})
        return [store], REFINED_OPTIONS
    if case == "selection":
        return list(rx.reviewed_stores(tmp_path).values()), selection_options
    if case == "selection_marked":
        # The selection digest reads the marks too, when a selected row holds one.
        stores = rx.reviewed_stores(tmp_path)
        _mark(stores["recB"], "eye_left", [2], [True], refined_run=rx.REFINED_RUN)
        _approve_all(stores["recB"], rx.REFINED_RUN)
        return list(stores.values()), selection_options
    raise AssertionError(case)


GUARD_CASES = ["raw_latest", "refined_dense", "refined_union", "refined_unapproved", "seeded_editable", "seed_run",
               "rle", "bitpacked", "export_as_source", "seeded_marked", "unseeded_marked", "provenance", "selection",
               "selection_marked", "crop_run_named_by_row", "crop_run_refused_for_its_contract",
               "crop_run_refused_for_its_manifest"]
# Paths the export looks for in a source run that decide nothing in that case, with why.
# Anything else it looks for and does not find must be in the record's ``absent``.
UNDECIDING_LOOKUPS = {
    # open_mask_store looks at all three surfaces before it chooses; with dense masks there,
    # the compact ones are not read whether or not they exist.
    "mask_bitpacked": "dense masks were read",
    "mask_rle": "dense masks or bitpacked masks were read",
}


@pytest.mark.parametrize("case", GUARD_CASES)
def test_everything_the_export_reads_from_a_source_is_in_its_record(tmp_path: Path, monkeypatch, case: str) -> None:
    """Fails when the exporter, or anything it calls, reads or looks for something it does not note.

    Every array of a source store whose values are read during the export
    must be a recorded array (or part of the recorded mask surface), and
    every path looked for and not found must be recorded ``absent``. So a
    new per-row array read by ``training_row_validity`` or at source
    resolution, present or not, fails here until it is noted. Every
    attribute of a source node asked for by name must be among the record's
    ``attributes`` (or accounted for elsewhere in the record, see
    ``_unrecorded_attribute_access``). The reverse of each is asserted too,
    so that the guard cannot pass by seeing nothing.
    """

    stores, options = _guard_case(tmp_path, case)
    out = tmp_path / "guard_out.zarr"
    with monkeypatch.context() as patched:
        access = _SourceAccess(patched)
        mod.export_merged_subject_mask_training_zarr_from_sources(
            source_specs=[mod.SubjectMergeSourceSpec(
                store, subject_run=options.get("subject_run"), crop_run=options.get("crop_run"),
                stage_group=options.get("source_stage_group", "subject_mask_runs"),
                allow_unapproved_refined=bool(options.get("allow_unapproved_refined", False)),
            ) for store in stores],
            out_zarr=out, run_name="export_run",
            **{key: value for key, value in options.items()
               if key not in {"subject_run", "crop_run", "source_stage_group", "allow_unapproved_refined"}},
        )
    sources = _record(out)["sources"]
    assert len(sources) == len(stores)
    for source in sources:
        read, missing = access.of(source["store_path"])
        run = source["label_runs"][0]["path"]
        surface = source["mask_storage_surface"]
        undeciding = {f"{run}/{name}" for name in UNDECIDING_LOOKUPS
                      if (name, surface) in {("mask_bitpacked", "masks_roi"), ("mask_rle", "masks_roi"),
                                             ("mask_rle", "mask_bitpacked")}}
        assert _unrecorded_access(source, read, missing - undeciding) == {
            "read_but_not_recorded": [], "recorded_but_not_seen_read": [],
            "looked_for_missing_and_not_recorded": [], "recorded_absent_but_not_seen_looked_for": [],
        }
        assert _unrecorded_attribute_access(source, *access.attributes_of(source["store_path"])) == {
            "asked_for_but_not_recorded": [], "recorded_but_not_seen_asked_for": [],
            "read_whole_and_not_expected": [],
        }


def test_the_guard_sees_an_unrecorded_read_and_an_unrecorded_lookup(tmp_path: Path, refined: Path, monkeypatch) -> None:
    """The guard itself: an array read, or looked for, behind the record's back is reported."""

    root = _open(refined, "r+")
    root[REFINED].create_array("not_yet_noted", data=np.zeros((4, 4), dtype=np.bool_))
    validity = mod.training_row_validity

    def also_reads_unrecorded_arrays(group, **kwargs):
        if "not_yet_noted" in group:
            np.asarray(group["not_yet_noted"][:])
        _ = "another_optional_array" in group
        _ = group.attrs.get("not_yet_noted_rule")  # an attribute the run does not have
        _ = group.attrs.get("method")  # one it has, asked for after the mask store read them all
        return validity(group, **kwargs)

    out = tmp_path / "out.zarr"
    with monkeypatch.context() as patched:
        patched.setattr(mod, "training_row_validity", also_reads_unrecorded_arrays)
        access = _SourceAccess(patched)
        _export(refined, out, **REFINED_OPTIONS)
    (source,) = _record(out)["sources"]
    # The record does not show it: a test that pins the recorded arrays passes with or without such a read.
    assert f"{REFINED}/not_yet_noted" not in _paths(source["labels"])
    assert f"{REFINED}/another_optional_array" not in source["labels"]["absent"]
    assert _attribute(source["labels"], REFINED, "not_yet_noted_rule") is None
    read, missing = access.of(source["store_path"])
    undeciding = {f"{REFINED}/mask_bitpacked", f"{REFINED}/mask_rle"}
    found = _unrecorded_access(source, read, missing - undeciding)
    assert found["read_but_not_recorded"] == [f"{REFINED}/not_yet_noted"]
    assert found["looked_for_missing_and_not_recorded"] == [f"{REFINED}/another_optional_array"]
    assert found["recorded_but_not_seen_read"] == [] and found["recorded_absent_but_not_seen_looked_for"] == []
    # An attribute asked for by name behind the record's back is named too.
    attributes = _unrecorded_attribute_access(source, *access.attributes_of(source["store_path"]))
    assert attributes["asked_for_but_not_recorded"] == [(REFINED, "method"), (REFINED, "not_yet_noted_rule")]
    assert attributes["recorded_but_not_seen_asked_for"] == [] and attributes["read_whole_and_not_expected"] == []
