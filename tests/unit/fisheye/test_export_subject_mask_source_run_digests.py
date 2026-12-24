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

from pathlib import Path

import numpy as np
import pytest
import zarr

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
    # What was looked for and not there: seed validity, a seed in the provenance, the source's own
    # target validity, and the run's own row-identity arrays (the crop run's were used).
    assert source["labels"]["absent"] == [
        *(f"{REFINED}/components/{label}/provenance" for label in sorted(LABELS)),
        f"{REFINED}/seed_valid",
        f"{REFINED}/source_detect_row_index",
        f"{REFINED}/source_refined_row_ids",
        f"{REFINED}/target_valid_channels",
    ]
    assert source["images"]["absent"] == []
    assert [(entry["path"], entry["name"], entry["present"]) for entry in source["labels"]["attributes"]] == [
        ("", "dataset_id", True),
        (REFINED, "component_review_statuses", True),
        (REFINED, "label_schema_id", True),
        (REFINED, "mask_labels", True),
        (REFINED, "seed_validity", False),
        (REFINED, "source_crop_run", True),
        (REFINED, "source_subject_mask_method", False),
    ]
    # The crop run was the mask run's own: what named it decides the images too.
    assert [(entry["path"], entry["name"], entry["value"]) for entry in source["images"]["attributes"]] == [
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
    assert source["images"]["attributes"] == []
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
